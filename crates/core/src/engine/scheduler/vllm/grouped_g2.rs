// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-FileCopyrightText: Copyright contributors to the vLLM project
// SPDX-License-Identifier: Apache-2.0
// Modified store, lookup and load rules of the vLLM offloading connector for
// hybrid models, from vLLM main at 5a6706eb7264f6906bc32e39863abf7625d59605:
// vllm/distributed/kv_transfer/kv_connector/v1/offloading/scheduler.py,
// offloading/state.py and offloading/store_triggers/. See THIRD_PARTY_NOTICES.md.

//! G2 of a grouped prefix cache, modeled on vLLM's offloading connector for
//! hybrid models: every cache group offloads the blocks that G1 publishes for
//! a prompt, a state group its checkpoints, and a waiting request restores the
//! hit that G1 and G2 hold together.
//!
//! Each G2 entry is one G1 page of one group, keyed by its group and prefix
//! hash. A lookup runs the hit rules of G1 over both tiers, so a hit needs
//! every cacheable group at its end, a state group included, and lands where
//! a G1 hit can land: on a block boundary, or on a hash boundary inside a
//! block where G1 published a prompt's partial tail. The H2D load copies the
//! pages that G1 lacks into blocks the request holds from the load's start,
//! then publishes them in G1. The request is admitted after the load, through
//! its ordinary G1 lookup.

use std::sync::{Arc, Mutex};

use rustc_hash::{FxHashMap, FxHashSet};
use uuid::Uuid;

use crate::engine::cache::vllm_block_pool::{
    BlockCopyId, CacheKey, GroupedPublication, KeyInBlock,
};
use crate::engine::common::hashing::SequenceHash;
use crate::engine::common::protocols::MockEngineArgs;
use crate::engine::host_offload::{
    CompletedTransfer, G2Binding, GroupedHostLayout, GroupedKeyIndex, HostBlockKey, HostClient,
    HostTier, LoadOutcome, Lookup, StoreOutcome, TransferId,
};
use crate::engine::kv_manager::{
    BlockRequestLease, G1Manager, GroupedRestore, GroupedTierView, RestoreSearch, RestoreStart,
};
use crate::engine::{G2Scope, NativeHostOffloadConfig};

/// What a store too large for G2 depended on.
#[derive(Clone, Copy, PartialEq, Eq)]
struct Oversized {
    capacity: usize,
    len: usize,
    keys: (usize, u64),
}

/// Whether G2 took a store.
enum Stored {
    Yes,
    /// G2 has no room now; `oversized` when it could not hold the store even
    /// empty.
    NoRoom {
        oversized: bool,
    },
}

/// What the scheduler does with a waiting request after its G2 lookup.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) enum Probe {
    /// Admit it through G1: G2 extends nothing, or its load has landed.
    Proceed,
    /// Skip it until G2 progresses: its load is in flight.
    Wait,
}

fn host_key(group: u16, hash: SequenceHash) -> HostBlockKey {
    HostBlockKey::state(hash, usize::from(group))
}

fn grouped(key: CacheKey) -> (u16, SequenceHash) {
    match key {
        CacheKey::Grouped { group, hash } => (group, hash),
        _ => unreachable!("a grouped cache keys every block by its group"),
    }
}

/// The keys of G2 as the G1 hit search reads them.
struct View<'a> {
    tier: &'a HostTier,
    index: &'a GroupedKeyIndex,
}

impl GroupedTierView for View<'_> {
    /// A key whose store is still in flight counts too, as vLLM's
    /// offloading lookup does: a restore that selects it waits until it lands.
    fn resident(&self, group: u16, hash: SequenceHash) -> bool {
        self.tier.lookup(host_key(group, hash)) != Lookup::Miss
    }

    fn offsets(&self, group: u16, first: SequenceHash) -> &[(u32, usize)] {
        self.index.offsets(group, first)
    }

    fn epoch(&self) -> u64 {
        // The index changes with the tier's entries: on a store's admission
        // and on an eviction.
        self.tier.lookup_epoch()
    }
}

/// A restore whose H2D copy is in flight.
struct Loading {
    transfer_id: TransferId,
    restore: GroupedRestore,
    /// Where each restored key lies inside its block, read when the copy
    /// starts: a peer can evict the key from G2 before the copy lands.
    places: Vec<Option<KeyInBlock>>,
}

pub(super) struct GroupedG2 {
    host: HostClient,
    /// Where the stored keys lie inside their blocks, shared by the ranks of
    /// a cluster-shared pool.
    index: Arc<Mutex<GroupedKeyIndex>>,
    /// The G1 blocks that each store in flight copies.
    stores: FxHashMap<TransferId, Vec<BlockCopyId>>,
    loading: FxHashMap<Uuid, Loading>,
    loading_keys: FxHashSet<HostBlockKey>,
    /// The blocks that the restores in flight and landed still need for
    /// their whole prompts (each [`GroupedRestore::remaining`]).
    reserved: usize,
    /// The last restore search of each waiting request without a restore,
    /// which an unchanged retry reuses.
    searches: FxHashMap<Uuid, RestoreSearch>,
    /// Restores whose blocks the request holds until it is admitted.
    landed: FxHashMap<Uuid, GroupedRestore>,
    /// The publications of each request that G2 had no room to store yet.
    retries: FxHashMap<Uuid, Vec<GroupedPublication>>,
    /// Each retry that G2 could not hold even when empty, with what that
    /// depended on: the pool's capacity, the retry's size and the grouped
    /// keys that G1 shows. It is offered again only once one of them changes.
    oversized: FxHashMap<Uuid, Oversized>,
    /// The pages that G2 admitted for each request.
    #[cfg(test)]
    stored_pages: FxHashMap<Option<Uuid>, usize>,
}

impl GroupedG2 {
    /// One G2 entry holds one page of `page_size_bytes`.
    pub(super) fn new(
        config: &NativeHostOffloadConfig,
        args: &MockEngineArgs,
        binding: Option<&G2Binding>,
    ) -> anyhow::Result<Self> {
        let page = usize::try_from(args.kv_cache_groups[0].page_size_bytes)?;
        let hash_block_tokens = args
            .prefix_match_unit
            .expect("validated grouped hash block");
        let shared = config.scope == G2Scope::ClusterShared;
        let layout = shared.then(|| GroupedHostLayout {
            vllm_version: args
                .vllm_version
                .clone()
                .expect("validated grouped vLLM version"),
            hash_block_tokens,
            groups: args.kv_cache_groups.clone(),
        });
        let host = HostClient::with_layout(config, hash_block_tokens, page, binding, layout)?;
        host.lock().record_removals();
        let index = if shared {
            binding
                .expect("validated shared binding")
                .registry
                .grouped_index()
        } else {
            Arc::default()
        };
        Ok(Self {
            host,
            index,
            stores: FxHashMap::default(),
            loading: FxHashMap::default(),
            loading_keys: FxHashSet::default(),
            reserved: 0,
            searches: FxHashMap::default(),
            landed: FxHashMap::default(),
            retries: FxHashMap::default(),
            oversized: FxHashMap::default(),
            #[cfg(test)]
            stored_pages: FxHashMap::default(),
        })
    }

    /// Look up a waiting request after its G1 lookup, and start its restore
    /// when G2 extends its hit. A restore another request is loading defers
    /// it, as vLLM delays a request whose hit chunks are being loaded.
    /// The restore starts only when the request's whole prompt fits beside
    /// what the other restores still need, so that the restores that hold G1
    /// can always be admitted in turn.
    pub(super) fn probe(
        &mut self,
        uuid: Uuid,
        kv: &mut G1Manager,
        lease: &BlockRequestLease,
        known: usize,
        now_ms: f64,
    ) -> Probe {
        if self.loading.contains_key(&uuid) {
            return Probe::Wait;
        }
        if self.landed.contains_key(&uuid) {
            return Probe::Proceed;
        }
        let mut tier = self.host.lock();
        let index = self.index.lock().unwrap();
        let view = View {
            tier: &tier,
            index: &index,
        };
        let search = self.searches.entry(uuid).or_default();
        let loading_keys = &self.loading_keys;
        let stored = &*tier;
        // A selected key that another restore is loading, or that a store has
        // not written yet, is unreadable: the restore waits for it.
        let loading = |key: CacheKey| {
            let (group, hash) = grouped(key);
            let key = host_key(group, hash);
            loading_keys.contains(&key) || stored.lookup(key) != Lookup::Hit
        };
        let restore =
            match kv.start_grouped_restore(lease, known, &view, self.reserved, search, &loading) {
                None => return Probe::Proceed,
                // The stamped search stays: a retry reuses it until G1 or G2
                // changes.
                Some(RestoreStart::Busy) => return Probe::Wait,
                Some(RestoreStart::Started(restore)) => restore,
            };
        self.searches.remove(&uuid);
        let places: Vec<Option<KeyInBlock>> = restore
            .keys
            .iter()
            .map(|&key| {
                let (group, hash) = grouped(key);
                index.at(host_key(group, hash))
            })
            .collect();
        drop(index);
        let keys: Vec<HostBlockKey> = restore
            .keys
            .iter()
            .map(|&key| {
                let (group, hash) = grouped(key);
                host_key(group, hash)
            })
            .collect();
        match tier.schedule_load(self.host.id(), uuid, &keys, now_ms, now_ms) {
            LoadOutcome::Queued(transfer_id) => {
                self.loading_keys.extend(keys);
                self.reserved += restore.remaining;
                self.loading.insert(
                    uuid,
                    Loading {
                        transfer_id,
                        restore,
                        places,
                    },
                );
                Probe::Wait
            }
            LoadOutcome::Miss => {
                kv.release_grouped_blocks(restore.held);
                Probe::Proceed
            }
        }
    }

    /// Offer G2 the prompt blocks that G1 published since the last call, one
    /// store per request in scheduler order, as vLLM's offloading connector
    /// offers each scheduled request's new blocks. Their G1 blocks are held
    /// until the copy completes. A store without room stays with its request
    /// and is offered again on the request's next pass in `scheduled`, which
    /// lists this pass's requests in scheduler order, limited to the keys
    /// that G1 still shows. The key index learns the place of an admitted key
    /// in its block, and forgets evicted keys.
    pub(super) fn store(&mut self, kv: &mut G1Manager, scheduled: &[Uuid], now_ms: f64) {
        // Each request's earlier publications that found no room come first,
        // then its new ones, request by request in scheduler order. Requests
        // that left the running queue this pass follow in the order they
        // published, then the keys that restore landings published.
        let mut fresh: FxHashMap<Uuid, Vec<GroupedPublication>> = FxHashMap::default();
        let mut publishers = Vec::new();
        let mut unowned = Vec::new();
        for (owner, publications) in kv.take_grouped_publications() {
            match owner {
                Some(owner) => fresh
                    .entry(owner)
                    .or_insert_with(|| {
                        publishers.push(owner);
                        Vec::new()
                    })
                    .extend(publications),
                None => unowned.push((None, publications)),
            }
        }
        let mut cohorts = Vec::new();
        for &owner in scheduled {
            let retry = self.retries.remove(&owner);
            let new = fresh.remove(&owner);
            if retry.is_some() || new.is_some() {
                let changed = new.is_some();
                let mut publications = retry.unwrap_or_default();
                publications.extend(new.unwrap_or_default());
                if changed {
                    self.oversized.remove(&owner);
                }
                cohorts.push((Some(owner), publications));
            }
        }
        for owner in publishers {
            if let Some(publications) = fresh.remove(&owner) {
                self.oversized.remove(&owner);
                cohorts.push((Some(owner), publications));
            }
        }
        cohorts.extend(unowned);
        let capacity = self.host.read().capacity_blocks();
        let keys = kv.grouped_keys();
        for (owner, publications) in cohorts {
            // A cohort larger than G2 waits, without another scan or store
            // attempt, until the pool grows, its publications change or G1's
            // keys change.
            if let Some(owner) = owner
                && self.oversized.get(&owner)
                    == Some(&Oversized {
                        capacity,
                        len: publications.len(),
                        keys,
                    })
            {
                self.retries.insert(owner, publications);
                continue;
            }
            let publications: Vec<GroupedPublication> = publications
                .into_iter()
                .filter(|publication| {
                    kv.has_grouped_key(CacheKey::Grouped {
                        group: publication.group,
                        hash: publication.hash,
                    })
                })
                .collect();
            if publications.is_empty() {
                if let Some(owner) = owner {
                    self.oversized.remove(&owner);
                }
                continue;
            }
            // Unrelated G1 changes can invalidate the fast path. Without
            // new publications, filtering can only remove keys, so an
            // unchanged length still describes the same oversized store.
            if let Some(owner) = owner
                && let Some(previous) = self.oversized.get_mut(&owner)
                && previous.capacity == capacity
                && previous.len == publications.len()
            {
                previous.keys = kv.grouped_keys();
                self.retries.insert(owner, publications);
                continue;
            }
            match self.store_cohort(kv, owner, &publications, now_ms) {
                Stored::Yes => {
                    if let Some(owner) = owner {
                        self.oversized.remove(&owner);
                    }
                }
                Stored::NoRoom { oversized } => {
                    if let Some(owner) = owner {
                        if oversized {
                            self.oversized.insert(
                                owner,
                                Oversized {
                                    capacity,
                                    len: publications.len(),
                                    keys: kv.grouped_keys(),
                                },
                            );
                        } else {
                            self.oversized.remove(&owner);
                        }
                        self.retries.insert(owner, publications);
                    }
                }
            }
        }
    }

    /// Offer one request's publications as one store.
    fn store_cohort(
        &mut self,
        kv: &mut G1Manager,
        #[cfg_attr(not(test), allow(unused_variables))] owner: Option<Uuid>,
        published: &[GroupedPublication],
        now_ms: f64,
    ) -> Stored {
        let mut keys = Vec::with_capacity(published.len());
        let mut sources = Vec::with_capacity(published.len());
        let mut places = Vec::new();
        let mut seen = FxHashSet::default();
        for publication in published {
            let (group, hash) = (publication.group, publication.hash);
            if !seen.insert((group, hash)) {
                continue;
            }
            let key = host_key(group, hash);
            if let Some(at) = publication.at {
                places.push((key, group, at));
            }
            keys.push(key);
            sources.push(CacheKey::Grouped { group, hash });
        }
        // The tier lock is held through the index update, so that a peer
        // cannot re-admit a key this rank evicted before its entry is gone.
        let mut tier = self.host.lock();
        // The store copies only the keys that G2 lacks; G1 holds only those.
        let copied: Vec<CacheKey> = keys
            .iter()
            .zip(&sources)
            .filter(|&(&key, _)| tier.lookup(key) == Lookup::Miss)
            .map(|(_, &source)| source)
            .collect();
        let outcome = tier.prepare_store(self.host.id(), Uuid::nil(), &keys, None, now_ms);
        let removed = tier.take_removed();
        let mut index = self.index.lock().unwrap();
        for key in removed {
            index.remove(key);
        }
        match outcome {
            StoreOutcome::Prepared { transfer_id, .. } => {
                for (key, group, at) in places {
                    index.record(key, group, at);
                }
                drop(index);
                drop(tier);
                let held = kv.hold_grouped_keys(&copied);
                self.stores.insert(transfer_id, held);
                #[cfg(test)]
                {
                    *self.stored_pages.entry(owner).or_default() += copied.len();
                }
                Stored::Yes
            }
            StoreOutcome::AlreadyPresent => Stored::Yes,
            StoreOutcome::RetryCapacity {
                structurally_unfittable,
            } => Stored::NoRoom {
                oversized: structurally_unfittable,
            },
        }
    }

    /// Complete the transfers due by `now_ms`. Returns the requests whose
    /// restore landed in G1, and whether any transfer of the pool completed.
    pub(super) fn advance(&mut self, kv: &mut G1Manager, now_ms: f64) -> (Vec<Uuid>, bool) {
        let (completed, any) = self.host.lock().tick(self.host.id(), now_ms);
        let mut landed = Vec::new();
        for transfer in completed {
            match transfer {
                CompletedTransfer::Store { transfer_id, .. } => {
                    if let Some(held) = self.stores.remove(&transfer_id) {
                        kv.release_grouped_blocks(held);
                    }
                }
                CompletedTransfer::Load {
                    request_id, blocks, ..
                } => {
                    for key in &blocks {
                        self.loading_keys.remove(key);
                    }
                    let Loading {
                        mut restore,
                        places,
                        ..
                    } = self
                        .loading
                        .remove(&request_id)
                        .expect("a completed G2 load has its request");
                    kv.land_grouped_restore(&mut restore, &places);
                    self.landed.insert(request_id, restore);
                    landed.push(request_id);
                }
            }
        }
        (landed, any)
    }

    /// Submit the stores that the completed pass prepared.
    pub(super) fn submit_stores(&mut self, now_ms: f64) {
        self.host
            .lock()
            .submit_prepared_stores(self.host.id(), now_ms);
    }

    /// Release the restored blocks of the landed requests that `admitted`
    /// names: their own allocation holds them now.
    pub(super) fn release_admitted(
        &mut self,
        kv: &mut G1Manager,
        admitted: impl Fn(&Uuid) -> bool,
    ) {
        self.searches.retain(|uuid, _| !admitted(uuid));
        let done: Vec<Uuid> = self.landed.keys().copied().filter(&admitted).collect();
        for uuid in done {
            let restore = self.landed.remove(&uuid).expect("listed above");
            self.reserved -= restore.remaining;
            kv.release_grouped_blocks(restore.held);
        }
    }

    /// Drop the restore of a request that leaves. A load in flight is
    /// cancelled at the command's mutation and observation times, defaulting
    /// to the tier's clock, as native offload cancels its loads. Returns
    /// whether the request held a restore.
    pub(super) fn forget(
        &mut self,
        uuid: Uuid,
        kv: &mut G1Manager,
        mutation_now_ms: Option<f64>,
        observed_at_ms: Option<f64>,
    ) -> bool {
        self.searches.remove(&uuid);
        self.retries.remove(&uuid);
        self.oversized.remove(&uuid);
        if let Some(Loading {
            transfer_id,
            restore,
            ..
        }) = self.loading.remove(&uuid)
        {
            self.reserved -= restore.remaining;
            let mut tier = self.host.lock();
            let mutation_now_ms = mutation_now_ms.unwrap_or_else(|| tier.current_time_ms());
            let observed_at_ms = observed_at_ms.unwrap_or(mutation_now_ms);
            tier.cancel_load(self.host.id(), transfer_id, mutation_now_ms, observed_at_ms);
            for key in &restore.keys {
                let (group, hash) = grouped(*key);
                self.loading_keys.remove(&host_key(group, hash));
            }
            drop(tier);
            kv.release_grouped_blocks(restore.held);
            return true;
        }
        self.landed
            .remove(&uuid)
            .map(|restore| {
                self.reserved -= restore.remaining;
                kv.release_grouped_blocks(restore.held);
            })
            .is_some()
    }

    /// Whether a store waits for room.
    pub(super) fn has_retries(&self) -> bool {
        !self.retries.is_empty()
    }

    /// Whether a request waits with a landed restore, which holds G1.
    pub(super) fn has_landed(&self) -> bool {
        !self.landed.is_empty()
    }

    #[cfg(test)]
    pub(super) fn set_observer(
        &self,
        observer: Arc<dyn crate::engine::host_offload::HostOffloadObserver>,
    ) {
        self.host.lock().set_observer(observer);
    }

    /// The pages that G2 admitted for the request `owner`.
    #[cfg(test)]
    pub(super) fn stored_pages(&self, owner: Option<Uuid>) -> usize {
        self.stored_pages.get(&owner).copied().unwrap_or_default()
    }

    /// Whether a store of `owner` waits for room.
    #[cfg(test)]
    pub(super) fn has_retry(&self, owner: Uuid) -> bool {
        self.retries.contains_key(&owner)
    }

    /// The stores in flight.
    #[cfg(test)]
    pub(super) fn stores_in_flight(&self) -> usize {
        self.stores.len()
    }

    /// The pages that G2 admitted for every request.
    #[cfg(test)]
    pub(super) fn all_stored_pages(&self) -> usize {
        self.stored_pages.values().sum()
    }

    #[cfg(test)]
    pub(super) fn loads_in_flight(&self) -> usize {
        self.loading.len()
    }

    /// Whether each store in flight holds as many G1 blocks as it copies.
    #[cfg(test)]
    pub(super) fn stores_hold_only_their_copies(&self) -> bool {
        let tier = self.host.read();
        self.stores.iter().all(|(&transfer_id, held)| {
            tier.transfer_blocks(transfer_id)
                .is_none_or(|copied| copied == held.len())
        })
    }

    #[cfg(test)]
    pub(super) fn indexed_keys(&self) -> usize {
        self.index.lock().unwrap().len()
    }

    /// Whether `uuid` waits with a landed restore.
    pub(super) fn is_landed(&self, uuid: &Uuid) -> bool {
        self.landed.contains_key(uuid)
    }

    pub(super) fn next_deadline(&self) -> Option<f64> {
        self.host.next_deadline()
    }

    pub(super) fn has_work(&self) -> bool {
        self.host.read().has_pending_work(self.host.id())
    }

    pub(super) fn per_rank_cache_metrics(&self) -> crate::engine::HostCacheMetrics {
        self.host
            .read()
            .metrics(crate::engine::G2Scope::DpRankLocal)
    }

    pub(super) fn is_shared(&self) -> bool {
        self.host.read().is_shared()
    }
}
