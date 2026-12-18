// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! G2 pool ownership: private per DP rank, or one cluster-shared pool per
//! Replay deployment or per [`SharedG2Pool`] handle.

use std::ops::Deref;
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::{Arc, LockResult, Mutex, MutexGuard};

use anyhow::{Result, ensure};

use super::{HostBlockKey, HostEviction, HostLink, HostPolicy, HostTier, HostTierConfig};
use crate::engine::cache::vllm_block_pool::KeyInBlock;
use crate::engine::common::hashing::SequenceHash;
use crate::engine::{G2Scope, NativeHostOffloadConfig};
use crate::perfmodel::FpmCacheGroup;

/// Everything that must agree before ranks may share stored KV blocks.
#[derive(Clone, Debug, PartialEq)]
struct Contract {
    kv_layout_id: String,
    tensor_parallel_size: u32,
    block_size: usize,
    block_bytes: usize,
    grouped_layout: Option<GroupedHostLayout>,
    /// The pool's blocks, or with `grows` each participant's share.
    capacity_blocks: usize,
    /// Each participant adds `capacity_blocks` to the pool.
    grows: bool,
    shared_d2h_bandwidth_gbps: f64,
    shared_h2d_bandwidth_gbps: f64,
}

/// Group order and hash geometry are part of each stored key's meaning.
#[derive(Clone, Debug, PartialEq)]
pub(crate) struct GroupedHostLayout {
    pub(crate) vllm_version: String,
    pub(crate) hash_block_tokens: usize,
    pub(crate) groups: Vec<FpmCacheGroup>,
}

/// A G2 or G3 tier and an epoch that moves each time the tier is locked for change,
/// which tells a rank whether the deadline it last read can have moved.
pub(crate) struct Pool<T = HostTier> {
    tier: Mutex<T>,
    epoch: AtomicU64,
}

impl<T> Pool<T> {
    pub(crate) fn new(tier: T) -> Arc<Self> {
        Arc::new(Self {
            tier: Mutex::new(tier),
            epoch: AtomicU64::new(0),
        })
    }

    /// The tier, for change. Its holders take turns, so the epoch needs no
    /// atomic add.
    pub(crate) fn lock(&self) -> LockResult<MutexGuard<'_, T>> {
        let tier = self.tier.lock();
        let epoch = self.epoch.load(Ordering::Relaxed);
        self.epoch.store(epoch + 1, Ordering::Relaxed);
        tier
    }

    /// The tier, for queries only, which leave the epoch alone.
    pub(crate) fn read(&self) -> impl Deref<Target = T> {
        self.tier.lock().unwrap()
    }

    /// The count of locks for change so far.
    pub(crate) fn epoch(&self) -> u64 {
        self.epoch.load(Ordering::Relaxed)
    }
}

#[derive(Default)]
struct RegistryState {
    pool: Option<(Contract, Arc<Pool>)>,
    next_client: u64,
}

/// Deployment-owned cluster-shared G2. A fresh Replay starts with a fresh pool.
#[derive(Default)]
pub(crate) struct G2Registry {
    state: Mutex<RegistryState>,
    grouped_index: Arc<Mutex<GroupedKeyIndex>>,
}

/// Where the grouped keys of a G2 pool lie inside their G1 blocks, so that a
/// rank that did not store a key finds it as G1 finds a partial tail. It
/// holds the keys that a store admitted until the tier evicts them.
#[derive(Default)]
pub(crate) struct GroupedKeyIndex {
    at: rustc_hash::FxHashMap<HostBlockKey, (u16, KeyInBlock)>,
    /// Ascending offsets under the first hash of a block, each with the count
    /// of its keys: prompts that share the first hash of a block can diverge
    /// before the same offset, as the G1 index counts them.
    in_block: rustc_hash::FxHashMap<(u16, SequenceHash), Vec<(u32, usize)>>,
}

impl GroupedKeyIndex {
    pub(crate) fn record(&mut self, key: HostBlockKey, group: u16, at: KeyInBlock) {
        if let std::collections::hash_map::Entry::Vacant(slot) = self.at.entry(key) {
            slot.insert((group, at));
            let offsets = self.in_block.entry((group, at.first)).or_default();
            match offsets.binary_search_by_key(&at.offset, |&(offset, _)| offset) {
                Ok(i) => offsets[i].1 += 1,
                Err(i) => offsets.insert(i, (at.offset, 1)),
            }
        }
    }

    /// Forget a key that the tier no longer holds.
    pub(crate) fn remove(&mut self, key: HostBlockKey) {
        let Some((group, at)) = self.at.remove(&key) else {
            return;
        };
        let offsets = self
            .in_block
            .get_mut(&(group, at.first))
            .expect("a recorded key is listed under its block");
        let i = offsets
            .binary_search_by_key(&at.offset, |&(offset, _)| offset)
            .expect("a recorded key is listed");
        offsets[i].1 -= 1;
        if offsets[i].1 == 0 {
            offsets.remove(i);
        }
        if offsets.is_empty() {
            self.in_block.remove(&(group, at.first));
        }
    }

    pub(crate) fn at(&self, key: HostBlockKey) -> Option<KeyInBlock> {
        self.at.get(&key).map(|&(_, at)| at)
    }

    pub(crate) fn offsets(&self, group: u16, first: SequenceHash) -> &[(u32, usize)] {
        self.in_block
            .get(&(group, first))
            .map_or(&[], Vec::as_slice)
    }

    #[cfg(test)]
    pub(crate) fn len(&self) -> usize {
        self.at.len()
    }
}

impl G2Registry {
    /// The key index that every rank of the shared pool reads.
    pub(crate) fn grouped_index(&self) -> Arc<Mutex<GroupedKeyIndex>> {
        Arc::clone(&self.grouped_index)
    }
}

impl G2Registry {
    /// Join the deployment pool, creating it from the first participant.
    fn join(&self, contract: Contract, link: HostLink) -> Result<HostClient> {
        let mut state = self.state.lock().unwrap();
        let joins_existing = state.pool.is_some();
        let share = contract.grows.then_some(contract.capacity_blocks);
        let tier = match &state.pool {
            Some((existing, tier)) => {
                ensure!(
                    *existing == contract,
                    "cluster_shared host_offload participants are incompatible: {existing:?} vs {contract:?}"
                );
                Arc::clone(tier)
            }
            None => {
                let tier = Pool::new(HostTier::new(HostTierConfig {
                    capacity_blocks: contract.capacity_blocks,
                    block_bytes: contract.block_bytes,
                    shared_gbps: Some((
                        contract.shared_d2h_bandwidth_gbps,
                        contract.shared_h2d_bandwidth_gbps,
                    )),
                    policy: HostPolicy::CohortLru,
                    eviction: HostEviction::TierLru,
                })?);
                tier
            }
        };
        let id = state.next_client;
        let mut joined = tier.lock().unwrap();
        joined.register(id, link)?;
        if let Some(blocks) = share
            && let Err(error) = joined.contribute(id, blocks, joins_existing)
        {
            joined.retire(id);
            return Err(error);
        }
        drop(joined);
        if !joins_existing {
            state.pool = Some((contract, Arc::clone(&tier)));
        }
        state.next_client += 1;
        Ok(HostClient::of(tier, id))
    }

    /// `(capacity, resident, used)` blocks of the shared pool, if one exists.
    pub(crate) fn occupancy(&self) -> Option<(usize, usize, usize)> {
        let state = self.state.lock().unwrap();
        let tier = state.pool.as_ref()?.1.read();
        let (resident, used) = tier.occupancy();
        Some((tier.capacity_blocks(), resident, used))
    }

    pub(crate) fn metrics(&self) -> Option<crate::engine::HostCacheMetrics> {
        let state = self.state.lock().unwrap();
        let tier = state.pool.as_ref()?.1.read();
        Some(tier.metrics(G2Scope::ClusterShared))
    }
}

/// One cluster-shared G2 pool that engines built by separate
/// [`EngineFactory`](crate::engine::EngineFactory) instances can join.
///
/// Replay creates and binds its deployment pool itself. Drivers that run
/// several engines outside Replay, such as live serving with multiple workers
/// in one process, share one handle with
/// [`EngineFactory::with_shared_g2_pool`](crate::engine::EngineFactory::with_shared_g2_pool).
/// Participants must agree on the pool contract; the first engine to join
/// fixes it. Transfer and residency completions are applied when any
/// participant advances the pool, so a driver must re-query each engine's
/// internal deadline after a peer advanced it.
#[derive(Clone, Default)]
pub struct SharedG2Pool(pub(crate) Arc<G2Registry>);

impl SharedG2Pool {
    /// A pool with no participants. The first joiner sets the capacity policy.
    pub fn new() -> Self {
        Self::default()
    }

    /// `(capacity, resident, used)` blocks, once an engine has joined.
    pub fn occupancy(&self) -> Option<(usize, usize, usize)> {
        self.0.occupancy()
    }
}

/// Deployment binding for ranks whose role selects cluster-shared G2.
#[derive(Clone)]
pub(crate) struct G2Binding {
    pub(crate) registry: Arc<G2Registry>,
    pub(crate) tensor_parallel_size: u32,
}

/// Stands for no deadline in [`HostClient::deadline`]: a NaN, which no tier
/// time is.
const NO_DEADLINE: u64 = u64::MAX;

/// One DP rank's handle on its G2 pool. Dropping it retires the rank.
pub(crate) struct HostClient {
    tier: Arc<Pool>,
    id: u64,
    /// Bits of the deadline this rank last read, or [`NO_DEADLINE`].
    deadline: AtomicU64,
    /// The pool's epoch when `deadline` was read.
    deadline_epoch: AtomicU64,
}

impl HostClient {
    pub(crate) fn new(
        config: &NativeHostOffloadConfig,
        block_size: usize,
        kv_bytes_per_token: usize,
        binding: Option<&G2Binding>,
    ) -> Result<Self> {
        let block_bytes = block_size
            .checked_mul(kv_bytes_per_token)
            .ok_or_else(|| anyhow::anyhow!("native host block byte size overflow"))?;
        Self::with_layout(config, block_size, block_bytes, binding, None)
    }

    pub(crate) fn with_layout(
        config: &NativeHostOffloadConfig,
        block_size: usize,
        block_bytes: usize,
        binding: Option<&G2Binding>,
        grouped_layout: Option<GroupedHostLayout>,
    ) -> Result<Self> {
        let capacity_blocks = config.host_blocks(block_bytes)?;
        let link = HostLink {
            d2h_bandwidth_gbps: config.d2h_bandwidth_gbps,
            h2d_bandwidth_gbps: config.h2d_bandwidth_gbps,
            latency_to_first_byte_ms: config.latency_to_first_byte_ms,
        };
        match config.scope {
            G2Scope::DpRankLocal => {
                let mut tier = HostTier::new(HostTierConfig {
                    capacity_blocks,
                    block_bytes,
                    shared_gbps: None,
                    policy: config.connector.rules().policy,
                    eviction: HostEviction::TierLru,
                })?;
                tier.register(0, link)?;
                Ok(Self::of(Pool::new(tier), 0))
            }
            G2Scope::ClusterShared => {
                let binding = binding.ok_or_else(|| {
                    anyhow::anyhow!(
                        "cluster_shared host_offload requires a shared G2 pool; construct it through ReplaySpec or EngineFactory::with_shared_g2_pool"
                    )
                })?;
                // Replay validates this; a pool bound directly must not let an
                // invalid participant fix the contract for later joiners.
                ensure!(
                    binding.tensor_parallel_size > 0,
                    "native tensor_parallel_size must be positive"
                );
                binding.registry.join(
                    Contract {
                        kv_layout_id: config.kv_layout_id.clone().unwrap_or_default(),
                        tensor_parallel_size: binding.tensor_parallel_size,
                        block_size,
                        block_bytes,
                        grouped_layout,
                        capacity_blocks,
                        grows: config.capacity_gb_per_gpu.is_some(),
                        shared_d2h_bandwidth_gbps: config.shared_d2h_bandwidth_gbps,
                        shared_h2d_bandwidth_gbps: config.shared_h2d_bandwidth_gbps,
                    },
                    link,
                )
            }
        }
    }

    fn of(tier: Arc<Pool>, id: u64) -> Self {
        Self {
            tier,
            id,
            deadline: AtomicU64::new(NO_DEADLINE),
            // No pool reaches this epoch, so the first read misses.
            deadline_epoch: AtomicU64::new(u64::MAX),
        }
    }

    pub(crate) fn id(&self) -> u64 {
        self.id
    }

    pub(crate) fn lock(&self) -> MutexGuard<'_, HostTier> {
        self.tier.lock().unwrap()
    }

    pub(crate) fn read(&self) -> impl Deref<Target = HostTier> {
        self.tier.read()
    }

    /// [`HostTier::next_deadline`] of this rank. Replay asks every idle rank
    /// several times per timestamp, so the answer is kept until the pool is
    /// next locked for change.
    pub(crate) fn next_deadline(&self) -> Option<f64> {
        let epoch = || self.tier.epoch.load(Ordering::Relaxed);
        let seen = self.deadline_epoch.load(Ordering::Acquire);
        if seen == epoch() {
            let bits = self.deadline.load(Ordering::Relaxed);
            let deadline = (bits != NO_DEADLINE).then(|| f64::from_bits(bits));
            debug_assert!({
                let tier = self.read();
                epoch() != seen || tier.next_deadline(self.id) == deadline
            });
            return deadline;
        }
        // The epoch cannot move while this holds the tier.
        let tier = self.read();
        let deadline = tier.next_deadline(self.id);
        self.deadline.store(
            deadline.map_or(NO_DEADLINE, f64::to_bits),
            Ordering::Relaxed,
        );
        self.deadline_epoch.store(epoch(), Ordering::Release);
        deadline
    }

    pub(crate) fn tier_handle(&self) -> HostTierHandle {
        HostTierHandle(Arc::clone(&self.tier))
    }
}

impl Drop for HostClient {
    fn drop(&mut self) {
        if let Ok(mut tier) = self.tier.lock() {
            tier.retire(self.id);
        }
    }
}

/// Shared handle on one private G2 tier for KVCR peer reads; dropping it does not
/// retire the rank. Lock the rank's own tier, then the KVCR registry, then a source
/// rank's tier. Of the registry's own methods, only `register_worker` locks tiers,
/// before the new worker's ranks run. This is deadlock-free only because Replay
/// drives all ranks on one thread.
#[derive(Clone)]
pub(crate) struct HostTierHandle(Arc<Pool>);

impl HostTierHandle {
    pub(crate) fn lock(&self) -> MutexGuard<'_, HostTier> {
        self.0.lock().unwrap()
    }

    pub(crate) fn new(tier: HostTier) -> Self {
        Self(Pool::new(tier))
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn grouped_key_index_keeps_an_offset_while_one_branch_holds_it() {
        // Two prompts share the first hash of a block and diverge before the
        // partial tail at offset 16: their tails are two keys at one offset.
        let at = KeyInBlock {
            first: 7,
            offset: 16,
        };
        let (a, b) = (HostBlockKey::new(1), HostBlockKey::new(2));
        let mut index = GroupedKeyIndex::default();
        index.record(a, 0, at);
        index.record(b, 0, at);
        index.record(b, 0, at);
        assert_eq!(index.offsets(0, 7), [(16, 2)]);
        // Evicting one branch keeps the other's tail findable.
        index.remove(a);
        assert_eq!(index.offsets(0, 7), [(16, 1)]);
        assert!(index.at(b).is_some_and(|found| found.offset == 16));
        index.remove(b);
        assert!(index.offsets(0, 7).is_empty());
        index.remove(b);
        assert_eq!(index.len(), 0);
    }

    /// Participant TP size, `(block_size, bytes_per_token)` and host config
    /// edit, then the one pool-contract field that edit changes.
    type ContractCase = (
        u32,
        (usize, usize),
        fn(&mut NativeHostOffloadConfig),
        fn(&mut Contract),
    );

    /// 4-token blocks of 1,000 bytes per token.
    const GEOMETRY: (usize, usize) = (4, 1_000);

    fn join(
        binding: Option<&G2Binding>,
        (block_size, bytes_per_token): (usize, usize),
        edit: impl FnOnce(&mut NativeHostOffloadConfig),
    ) -> Result<HostClient> {
        let mut config = NativeHostOffloadConfig::new(8).cluster_shared("tp1");
        edit(&mut config);
        HostClient::new(&config, block_size, bytes_per_token, binding)
    }

    #[test]
    fn capacity_per_gpu_sizes_a_rank_and_grows_a_shared_pool_per_participant() {
        // 4,000-byte blocks: 0.0001 GB per GPU holds 25 blocks.
        let local = NativeHostOffloadConfig::new(0).with_capacity_gb_per_gpu(0.0001);
        let client = HostClient::new(&local, 4, 1_000, None).unwrap();
        assert_eq!(client.read().capacity_blocks(), 25);
        let binding = G2Binding {
            registry: Arc::default(),
            tensor_parallel_size: 1,
        };
        let _first = join(Some(&binding), GEOMETRY, |c| {
            *c = c.clone().with_capacity_gb_per_gpu(0.0001);
        })
        .unwrap();
        assert_eq!(binding.registry.occupancy(), Some((25, 0, 0)));
        let _second = join(Some(&binding), GEOMETRY, |c| {
            *c = c.clone().with_capacity_gb_per_gpu(0.0001);
        })
        .unwrap();
        assert_eq!(binding.registry.occupancy(), Some((50, 0, 0)));
        let tiny = NativeHostOffloadConfig::new(0).with_capacity_gb_per_gpu(1e-9);
        assert!(HostClient::new(&tiny, 4, 1_000, None).is_err());
    }

    #[test]
    fn a_replacement_rank_takes_the_capacity_of_the_rank_it_replaces() {
        // 25 blocks per GPU. The sole rank retires and a replacement joins:
        // the pool keeps 25 blocks rather than charging a second GPU. A rank
        // that joins beside it then grows the pool.
        let binding = G2Binding {
            registry: Arc::default(),
            tensor_parallel_size: 1,
        };
        let per_gpu = |c: &mut NativeHostOffloadConfig| {
            *c = c.clone().with_capacity_gb_per_gpu(0.0001);
        };
        let first = join(Some(&binding), GEOMETRY, per_gpu).unwrap();
        drop(first);
        let _replacement = join(Some(&binding), GEOMETRY, per_gpu).unwrap();
        assert_eq!(binding.registry.occupancy(), Some((25, 0, 0)));
        let _second = join(Some(&binding), GEOMETRY, per_gpu).unwrap();
        assert_eq!(binding.registry.occupancy(), Some((50, 0, 0)));
    }

    #[test]
    fn shared_clients_join_one_pool_only_under_an_equal_contract() {
        let binding = G2Binding {
            registry: Arc::default(),
            tensor_parallel_size: 1,
        };
        // Access links and latency are per client and may differ.
        let first = join(Some(&binding), GEOMETRY, |_| {}).unwrap();
        let second = join(Some(&binding), GEOMETRY, |config| {
            config.d2h_bandwidth_gbps = 4.0;
            config.h2d_bandwidth_gbps = 2.0;
            config.latency_to_first_byte_ms = 1.0;
        })
        .unwrap();
        assert!(Arc::ptr_eq(&first.tier, &second.tier));
        assert_eq!((first.id(), second.id()), (0, 1));
        assert_eq!(binding.registry.occupancy(), Some((8, 0, 0)));

        let pool = Contract {
            kv_layout_id: "tp1".into(),
            tensor_parallel_size: 1,
            block_size: 4,
            block_bytes: 4_000,
            grouped_layout: None,

            capacity_blocks: 8,
            grows: false,
            shared_d2h_bandwidth_gbps: 80.0,
            shared_h2d_bandwidth_gbps: 80.0,
        };
        // Each participant differs from the pool contract in exactly one field.
        let cases: &[ContractCase] = &[
            (
                1,
                GEOMETRY,
                |c| c.kv_layout_id = Some("tp2".into()),
                |c| c.kv_layout_id = "tp2".into(),
            ),
            (2, GEOMETRY, |_| {}, |c| c.tensor_parallel_size = 2),
            (1, (8, 500), |_| {}, |c| c.block_size = 8),
            (1, (4, 2_000), |_| {}, |c| c.block_bytes = 8_000),
            (
                1,
                GEOMETRY,
                |c| c.num_host_blocks = 9,
                |c| c.capacity_blocks = 9,
            ),
            (
                1,
                GEOMETRY,
                |c| c.shared_d2h_bandwidth_gbps = 1.0,
                |c| c.shared_d2h_bandwidth_gbps = 1.0,
            ),
            (
                1,
                GEOMETRY,
                |c| c.shared_h2d_bandwidth_gbps = 1.0,
                |c| c.shared_h2d_bandwidth_gbps = 1.0,
            ),
        ];
        for &(tensor_parallel_size, geometry, edit, differ) in cases {
            let binding = G2Binding {
                tensor_parallel_size,
                ..binding.clone()
            };
            let mut other = pool.clone();
            differ(&mut other);
            assert_eq!(
                join(Some(&binding), geometry, edit)
                    .err()
                    .unwrap()
                    .to_string(),
                format!(
                    "cluster_shared host_offload participants are incompatible: {pool:?} vs {other:?}"
                )
            );
        }
        // Rejected participants never registered with the pool.
        assert_eq!(join(Some(&binding), GEOMETRY, |_| {}).unwrap().id(), 2);
        assert_eq!(
            join(None, GEOMETRY, |_| {}).err().unwrap().to_string(),
            "cluster_shared host_offload requires a shared G2 pool; construct it through ReplaySpec or EngineFactory::with_shared_g2_pool"
        );
        // Per-rank caches never join the deployment pool.
        let per_rank = join(Some(&binding), GEOMETRY, |c| c.scope = G2Scope::DpRankLocal).unwrap();
        assert!(!Arc::ptr_eq(&per_rank.tier, &first.tier));
    }

    #[test]
    fn dropping_a_tier_handle_does_not_retire_the_rank() {
        let client = join(None, GEOMETRY, |c| c.scope = G2Scope::DpRankLocal).unwrap();
        drop(client.tier_handle());
        // A retired rank would panic here: "host client is not registered".
        client.lock().tick(client.id(), 0.0);
    }
}
