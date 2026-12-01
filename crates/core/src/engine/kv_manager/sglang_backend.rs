// SPDX-FileCopyrightText: Copyright (c) 2024-2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! SGLang KV manager — wraps [`RadixCache`] with request-level lifecycle
//! operations and KV event publishing.

use crate::engine::belady::BeladyOracle;
use crate::engine::cache::radix_cache::{KvPageId, NodeId, PageKey, RadixCache};
use crate::engine::common::hashing::{
    LocalBlockHash, SequenceHash, compute_block_hash_for_seq, compute_next_seq_hash,
};
use crate::engine::common::kv_cache_trace;
use crate::engine::common::protocols::KvEventPublishers;
use crate::engine::{KvBlock, KvEvent, KvEventData, StoredBlocks};
use rustc_hash::FxHashMap;
use std::sync::Arc;

#[cfg(test)]
#[path = "radix_lifecycle_evidence.rs"]
mod radix_lifecycle_evidence;

/// Move-only ownership of a request's SGLang KV state.
///
/// Logical page hashes survive retraction so re-admission never rescans the
/// prompt. Physical pages and the radix lock exist only while the lease is
/// active.
#[derive(Debug, Default)]
#[must_use = "an active KV lease must be finished, aborted, or retracted"]
pub(crate) struct RadixRequestLease {
    pages: Vec<KvPageId>,
    materialized_tokens: usize,
    cached_tokens: usize,
    /// Radix-cache prefix matched when the request was admitted from the waiting queue. Unlike
    /// `cached_tokens`, this never grows with the request's own chunks or outputs.
    admission_reused_tokens: usize,
    // Native inserts retain only their copied suffix, so the lease normally
    // remains the sole owner between calls. Growth can append without copying.
    page_hashes: Arc<Vec<LocalBlockHash>>,
    last_node: Option<NodeId>,
}

/// Metadata used only with the matching KV-manager admission checkpoint.
pub(crate) struct RadixLeaseCheckpoint {
    pages_len: usize,
    materialized_tokens: usize,
    cached_tokens: usize,
    admission_reused_tokens: usize,
    page_hashes_len: usize,
    last_node: Option<NodeId>,
}

impl RadixRequestLease {
    pub(crate) fn admission_checkpoint(&self) -> RadixLeaseCheckpoint {
        RadixLeaseCheckpoint {
            pages_len: self.pages.len(),
            materialized_tokens: self.materialized_tokens,
            cached_tokens: self.cached_tokens,
            admission_reused_tokens: self.admission_reused_tokens,
            page_hashes_len: self.page_hashes.len(),
            last_node: self.last_node,
        }
    }

    /// Restore only after the matching manager checkpoint has been rolled back.
    /// Admission only appends pages or fills an empty, inactive lease; it never
    /// changes the existing page IDs. Prefix canonicalization happens after commit.
    pub(crate) fn restore_admission(&mut self, checkpoint: RadixLeaseCheckpoint) {
        debug_assert!(self.pages.len() >= checkpoint.pages_len);
        self.pages.truncate(checkpoint.pages_len);
        self.materialized_tokens = checkpoint.materialized_tokens;
        self.cached_tokens = checkpoint.cached_tokens;
        self.admission_reused_tokens = checkpoint.admission_reused_tokens;
        Arc::make_mut(&mut self.page_hashes).truncate(checkpoint.page_hashes_len);
        self.last_node = checkpoint.last_node;
    }

    #[cfg(test)]
    pub(crate) fn pages(&self) -> &[KvPageId] {
        &self.pages
    }

    pub(crate) fn len(&self) -> usize {
        self.materialized_tokens
    }

    #[cfg(any(test, debug_assertions))]
    pub(crate) fn page_count(&self) -> usize {
        self.pages.len()
    }

    pub(crate) fn cached_tokens(&self) -> usize {
        self.cached_tokens
    }

    /// Prefix reused from the radix cache at admission (excludes the request's own chunks).
    pub(crate) fn admission_reused_tokens(&self) -> usize {
        self.admission_reused_tokens
    }

    pub(crate) fn page_hashes(&self) -> &[LocalBlockHash] {
        &self.page_hashes
    }

    pub(crate) fn reserve_page_hashes(&mut self, complete_pages: usize) {
        let additional = complete_pages.saturating_sub(self.page_hashes.len());
        Arc::make_mut(&mut self.page_hashes).reserve_exact(additional);
    }

    #[cfg(test)]
    pub(crate) fn page_hash_capacity(&self) -> usize {
        self.page_hashes.capacity()
    }

    pub(crate) fn ensure_page_hashes(&mut self, token_ids: &[u32], page_size: usize) {
        let complete_pages = token_ids.len() / page_size;
        if self.page_hashes.len() >= complete_pages {
            return;
        }
        let first_new_token = self.page_hashes.len() * page_size;
        Arc::make_mut(&mut self.page_hashes).extend(compute_block_hash_for_seq(
            &token_ids[first_new_token..complete_pages * page_size],
            page_size,
        ));
    }

    fn page_hashes_through(&self, token_count: usize, page_size: usize) -> &[LocalBlockHash] {
        &self.page_hashes[..token_count / page_size]
    }

    pub(crate) fn is_active(&self) -> bool {
        self.last_node.is_some()
    }

    fn last_node(&self) -> NodeId {
        self.last_node
            .expect("active KV lease must retain a radix path")
    }

    #[cfg(test)]
    pub(crate) fn from_parts(
        pages: Vec<KvPageId>,
        materialized_tokens: usize,
        cached_tokens: usize,
        last_node: NodeId,
    ) -> Self {
        Self {
            pages,
            materialized_tokens,
            cached_tokens,
            admission_reused_tokens: cached_tokens,
            page_hashes: Arc::default(),
            last_node: Some(last_node),
        }
    }
}

/// Result of `allocate_for_request`.
#[cfg(test)]
pub(crate) struct AllocResult {
    /// Number of tokens matched from the prefix cache.
    pub(crate) prefix_len: usize,
    pub(crate) lease: RadixRequestLease,
}

pub struct SglangKvManager {
    cache: RadixCache,
    enable_prefix_caching: bool,
    emit_token_ids: bool,
    kv_event_publishers: KvEventPublishers,
    dp_rank: u32,
    next_event_id: u64,
    /// Maps each dense physical page ID to the block hash assigned during
    /// Stored events, so Removed events can use the same block hash.
    page_to_block_hash: Vec<Option<SequenceHash>>,
    /// Tracks how many live pool slots currently advertise the same logical
    /// block hash so router events reflect logical block visibility, not
    /// transient slot ownership.
    block_hash_refcounts: FxHashMap<SequenceHash, usize>,
    pending_admission: Option<PendingAdmission>,
}

#[must_use = "admission must be committed or rolled back"]
pub(crate) struct SglangAdmission(());

struct PendingAdmission {
    checkpoint: Option<SglangAdmissionCheckpoint>,
    events: Vec<KvEvent>,
}

struct SglangAdmissionCheckpoint {
    cache: RadixCache,
    next_event_id: u64,
    page_to_block_hash: Vec<Option<SequenceHash>>,
    block_hash_refcounts: FxHashMap<SequenceHash, usize>,
}

pub struct DecodeTokenReservation {
    pages: Vec<KvPageId>,
    next: usize,
}

pub struct SglangDestinationReservation {
    pub(crate) prefix_len: usize,
    prefix_pages: Vec<KvPageId>,
    last_node: NodeId,
    unpublished_pages: Vec<KvPageId>,
    page_size: usize,
    missing_tokens: usize,
    pub(crate) allocated_tokens: usize,
}

impl SglangDestinationReservation {
    pub(crate) fn transferable_prompt_tokens(&self) -> usize {
        self.unpublished_pages.len() * self.page_size
    }

    #[cfg(test)]
    pub(crate) fn pages(&self) -> Vec<KvPageId> {
        self.prefix_pages
            .iter()
            .chain(&self.unpublished_pages)
            .copied()
            .collect()
    }
}

impl DecodeTokenReservation {
    fn take_page(&mut self) -> KvPageId {
        let page = *self
            .pages
            .get(self.next)
            .expect("reserved decode page allocation must be infallible");
        self.next += 1;
        page
    }

    pub(crate) fn len(&self) -> usize {
        self.pages.len() - self.next
    }
}

impl SglangKvManager {
    #[cfg(test)]
    pub fn new(
        total_tokens: usize,
        page_size: usize,
        kv_event_publishers: KvEventPublishers,
        dp_rank: u32,
    ) -> Self {
        Self::new_with_prefix_caching(
            total_tokens,
            page_size,
            kv_event_publishers,
            dp_rank,
            true,
            false,
        )
    }

    pub(crate) fn new_with_prefix_caching(
        total_tokens: usize,
        page_size: usize,
        kv_event_publishers: KvEventPublishers,
        dp_rank: u32,
        enable_prefix_caching: bool,
        emit_token_ids: bool,
    ) -> Self {
        let kv_event_publishers = if enable_prefix_caching {
            kv_event_publishers
        } else {
            KvEventPublishers::default()
        };
        let page_to_block_hash = if kv_event_publishers.is_empty() {
            Vec::new()
        } else {
            vec![None; total_tokens / page_size]
        };
        Self {
            cache: RadixCache::new(total_tokens, page_size),
            enable_prefix_caching,
            emit_token_ids,
            kv_event_publishers,
            dp_rank,
            next_event_id: 0,
            page_to_block_hash,
            block_hash_refcounts: FxHashMap::default(),
            pending_admission: None,
        }
    }

    #[cfg(test)]
    fn page_metadata_len(&self) -> usize {
        self.page_to_block_hash.len()
    }

    pub fn cache(&self) -> &RadixCache {
        &self.cache
    }

    pub(crate) fn set_belady_oracle(&mut self, oracle: BeladyOracle) {
        self.cache.set_belady_oracle(oracle);
    }

    /// Hold speculative events until the timing provider accepts the admitted batch.
    pub(crate) fn begin_admission(&mut self) -> SglangAdmission {
        assert!(self.pending_admission.is_none(), "nested KV admission");
        self.pending_admission = Some(PendingAdmission {
            checkpoint: None,
            events: Vec::new(),
        });
        SglangAdmission(())
    }

    /// Admission can reject all waiting requests without changing the cache.
    /// Snapshot only before the first allocation or extension can mutate it.
    /// Any new mutating path inside admission must checkpoint before its first change.
    fn checkpoint_admission(&mut self) {
        let Some(admission) = self.pending_admission.as_mut() else {
            return;
        };
        if admission.checkpoint.is_some() {
            return;
        }
        admission.checkpoint = Some(SglangAdmissionCheckpoint {
            cache: self.cache.admission_checkpoint(),
            next_event_id: self.next_event_id,
            page_to_block_hash: self.page_to_block_hash.clone(),
            block_hash_refcounts: self.block_hash_refcounts.clone(),
        });
    }

    pub(crate) fn commit_admission(&mut self, _admission: SglangAdmission) {
        let admission = self.pending_admission.take().expect("active KV admission");
        for event in admission.events {
            self.publish_event(event);
        }
    }

    pub(crate) fn rollback_admission(&mut self, _admission: SglangAdmission) {
        let admission = self.pending_admission.take().expect("active KV admission");
        if let Some(checkpoint) = admission.checkpoint {
            self.cache = checkpoint.cache;
            self.next_event_id = checkpoint.next_event_id;
            self.page_to_block_hash = checkpoint.page_to_block_hash;
            self.block_hash_refcounts = checkpoint.block_hash_refcounts;
        } else {
            debug_assert!(
                admission.events.is_empty(),
                "events without a KV checkpoint"
            );
        }
        self.log_trace("admission_rollback", 0);
    }

    fn publish_event(&mut self, event: KvEvent) {
        if let Some(admission) = self.pending_admission.as_mut() {
            debug_assert!(admission.checkpoint.is_some(), "event before KV checkpoint");
            admission.events.push(event);
        } else if let Err(error) = self.kv_event_publishers.publish(event, None) {
            tracing::warn!("Failed to publish SGLang KV event: {error}");
        }
    }

    #[cfg(test)]
    pub fn cache_mut(&mut self) -> &mut RadixCache {
        &mut self.cache
    }

    /// Match and protect a reusable prefix, evict other cached pages if needed,
    /// then allocate KV pages for a new request.
    ///
    /// Returns `None` if protected and free capacity cannot satisfy the request.
    #[cfg(test)]
    pub(crate) fn allocate_for_request_lease(
        &mut self,
        token_ids: &[u32],
        lease: &mut RadixRequestLease,
    ) -> Option<usize> {
        self.allocate_for_request_lease_capped(token_ids, lease, token_ids.len())
    }

    /// Like [`Self::allocate_for_request_lease`], but the prefix match never extends past
    /// `max_prefix_tokens`. SGLang matches at most `input_len - 1` tokens
    /// (`Req.init_next_round_input`), so the last token of a fully cached prompt is still
    /// computed and owns its own KV slot.
    pub(crate) fn allocate_for_request_lease_capped(
        &mut self,
        token_ids: &[u32],
        lease: &mut RadixRequestLease,
        max_prefix_tokens: usize,
    ) -> Option<usize> {
        assert!(!lease.is_active(), "request KV lease is already active");
        debug_assert!(lease.pages.is_empty(), "inactive KV lease retains pages");
        let page_size = self.cache.page_size();
        lease.ensure_page_hashes(token_ids, page_size);
        let materialized_hashes = lease.page_hashes_through(token_ids.len(), page_size);
        // Prefix matching can split, touch and lock radix nodes even when the
        // following capacity check rejects the allocation.
        let (prefix_len, last_node, mut pages) = if self.enable_prefix_caching {
            self.checkpoint_admission();
            let key = PageKey::shared(
                Arc::clone(&lease.page_hashes),
                max_prefix_tokens.min(token_ids.len()) / page_size,
            );
            self.cache.match_prefix_key_and_lock(&key)
        } else {
            (0, self.cache.root(), Vec::new())
        };
        let required_pages = token_ids.len().div_ceil(page_size) - prefix_len / page_size;
        let required_tokens = required_pages * page_size;

        // Protect the matched path before making room. Otherwise an LRU
        // eviction can remove the prefix used to size this allocation, and a
        // second match would require more pages than were freed.
        let reservable = self.cache.available_tokens() + self.cache.evictable_size();
        if required_tokens > reservable {
            self.cache.dec_lock_ref(last_node);
            return None;
        }
        // Without prefix caching, matching and the capacity check are read-only.
        if !self.enable_prefix_caching {
            self.checkpoint_admission();
        }
        let available = self.cache.available_tokens();
        if required_tokens > available {
            self.evict(required_tokens - available);
        }
        let available_before = self.cache.available_tokens();
        let Some(mut new_pages) = self.cache.page_pool.allocate_pages(required_pages) else {
            self.cache.dec_lock_ref(last_node);
            return None;
        };
        pages.append(&mut new_pages);
        let allocated_tokens = available_before - self.cache.available_tokens();

        // Observer-visible KV events are complete-block only.
        self.publish_stored_hashes(materialized_hashes, &pages, prefix_len, token_ids);

        self.log_trace("allocation", allocated_tokens);

        lease.pages = pages;
        lease.materialized_tokens = token_ids.len();
        lease.cached_tokens = prefix_len;
        lease.admission_reused_tokens = prefix_len;
        lease.last_node = Some(last_node);
        Some(prefix_len)
    }

    #[cfg(test)]
    pub(crate) fn allocate_for_request(&mut self, token_ids: &[u32]) -> Option<AllocResult> {
        let mut lease = RadixRequestLease::default();
        let prefix_len = self.allocate_for_request_lease(token_ids, &mut lease)?;
        Some(AllocResult { prefix_len, lease })
    }

    /// Continue an in-flight request from an already materialized prefix.
    ///
    /// This is used by chunked-prefill continuation where the request still
    /// owns token slots for a prefix that may extend past the radix-tree's
    /// page-aligned cached prefix.
    ///
    /// SGLang matches the whole prompt once, when the request is admitted from
    /// the waiting queue (`Req.init_next_round_input(tree_cache)`); a chunked
    /// continuation is re-initialised without the tree cache and never
    /// re-matches, so this only extends the request's own pages. Eviction for
    /// the new pages happens here, after the request's path is already locked.
    /// Returns the owned prefix length, or `None` if protected and free capacity
    /// cannot satisfy the extension. A `None` result may already have evicted
    /// cached pages; callers must not assume the cache is unchanged.
    pub(crate) fn extend_allocation(
        &mut self,
        token_ids: &[u32],
        lease: &mut RadixRequestLease,
    ) -> Option<usize> {
        let prefix_len = lease.materialized_tokens;
        assert!(
            lease.is_active() && prefix_len <= token_ids.len(),
            "invalid SGLang KV lease extension: active={}, owned_tokens={prefix_len}, target_tokens={}",
            lease.is_active(),
            token_ids.len()
        );
        let page_size = self.cache.page_size();
        let target_pages = token_ids.len().div_ceil(page_size);
        let new_pages = target_pages.saturating_sub(lease.pages.len());
        let required_tokens = new_pages * page_size;
        let reservable = self.cache.available_tokens() + self.cache.evictable_size();
        if required_tokens > reservable {
            return None;
        }
        self.checkpoint_admission();
        let available = self.cache.available_tokens();
        if required_tokens > available {
            self.evict(required_tokens - available);
        }
        let available_before = self.cache.available_tokens();
        let mut allocated_pages = self.cache.page_pool.allocate_pages(new_pages)?;
        lease.pages.append(&mut allocated_pages);
        lease.materialized_tokens = token_ids.len();
        lease.ensure_page_hashes(token_ids, page_size);
        let allocated_tokens = available_before - self.cache.available_tokens();

        self.publish_stored_hashes(
            lease.page_hashes_through(token_ids.len(), page_size),
            &lease.pages,
            prefix_len,
            token_ids,
        );
        self.log_trace("allocation", allocated_tokens);
        Some(prefix_len)
    }

    pub(crate) fn extend_cached_prefix(
        &mut self,
        token_ids: &[u32],
        lease: &mut RadixRequestLease,
    ) {
        if !self.enable_prefix_caching {
            return;
        }
        lease.ensure_page_hashes(token_ids, self.cache.page_size());
        let complete_len = token_ids.len() / self.cache.page_size() * self.cache.page_size();
        if complete_len <= lease.cached_tokens {
            return;
        }
        assert!(
            lease.is_active() && complete_len <= lease.len(),
            "invalid SGLang KV lease cache extension: active={}, cached_tokens={}, complete_tokens={complete_len}, owned_tokens={}",
            lease.is_active(),
            lease.cached_tokens,
            lease.len()
        );
        let last_node = lease.last_node();
        let complete_pages = complete_len / self.cache.page_size();
        let first_new_page = lease.cached_tokens / self.cache.page_size();
        // The lease binds last_node to the immutable cached hash prefix. Give
        // exclusive growth only its new suffix, avoiding prefix validation and
        // a full-path lock handoff. Interleaved inserts still reconcile below.
        if let Some(new_last_node) = self.cache.append_locked_leaf(
            last_node,
            &lease.page_hashes[first_new_page..complete_pages],
            &lease.pages[first_new_page..complete_pages],
        ) {
            self.publish_stored_hashes(
                &lease.page_hashes[..complete_pages],
                &lease.pages,
                lease.cached_tokens,
                token_ids,
            );
            lease.last_node = Some(new_last_node);
            lease.cached_tokens = complete_len;
            return;
        }
        let page_hashes = PageKey::shared(Arc::clone(&lease.page_hashes), complete_pages);
        let pages = &mut lease.pages[..complete_pages];
        let new_last_node = self.cache_unfinished_hashes(
            page_hashes,
            pages,
            last_node,
            lease.cached_tokens,
            token_ids,
        );
        lease.last_node = Some(new_last_node);
        lease.cached_tokens = complete_len;
    }

    pub(crate) fn extend_decode(
        &mut self,
        lease: &mut RadixRequestLease,
        reservation: &mut DecodeTokenReservation,
    ) {
        debug_assert!(lease.is_active());
        if lease
            .materialized_tokens
            .is_multiple_of(self.cache.page_size())
        {
            lease.pages.push(reservation.take_page());
        }
        lease.materialized_tokens += 1;
    }

    pub(crate) fn finish(&mut self, token_ids: &[u32], mut lease: RadixRequestLease) {
        let Some(last_node) = lease.last_node.take() else {
            debug_assert!(lease.pages.is_empty());
            debug_assert_eq!(lease.materialized_tokens, 0);
            debug_assert_eq!(lease.cached_tokens, 0);
            return;
        };
        if !self.enable_prefix_caching {
            self.free_pages(&lease.pages);
            self.cache.dec_lock_ref(last_node);
            return;
        }
        let complete_len =
            token_ids.len().min(lease.len()) / self.cache.page_size() * self.cache.page_size();
        assert!(
            lease.cached_tokens <= complete_len,
            "invalid SGLang KV lease finish: cached_tokens={}, complete_tokens={complete_len}, owned_tokens={}",
            lease.cached_tokens,
            lease.len()
        );
        let complete_pages = complete_len / self.cache.page_size();
        self.free_pages(&lease.pages[complete_pages..]);
        lease.pages.truncate(complete_pages);
        lease.materialized_tokens = complete_len;

        if complete_len == 0 {
            self.cache.dec_lock_ref(last_node);
            return;
        }
        self.cache_finished_hashes(
            PageKey::shared(lease.page_hashes, complete_pages),
            &lease.pages,
            last_node,
            lease.cached_tokens,
            token_ids,
        );
    }

    pub(crate) fn abort(&mut self, mut lease: RadixRequestLease) -> bool {
        self.release_active_lease(&mut lease)
    }

    pub(crate) fn retract_in_place(&mut self, lease: &mut RadixRequestLease) -> bool {
        self.release_active_lease(lease)
    }

    #[cfg(test)]
    pub(crate) fn retract(&mut self, mut lease: RadixRequestLease) -> bool {
        self.release_active_lease(&mut lease)
    }

    /// Cache a completed request's full sequence into the radix tree.
    ///
    /// Inserts the full token sequence so future requests can reuse it,
    /// then unlocks the path. A fully cached completion refreshes only the retained
    /// endpoint in LRU order; adding a complete page refreshes the full path.
    fn cache_finished_hashes(
        &mut self,
        key: PageKey,
        pages: &[KvPageId],
        last_node: NodeId,
        first_new_token: usize,
        token_ids: &[u32],
    ) {
        let page_hashes = key.as_ref();
        self.publish_stored_hashes(page_hashes, pages, first_new_token, token_ids);
        let chunked = first_new_token == page_hashes.len() * self.cache.page_size();
        let insert = self.cache.insert_page_hashes_from_node(
            last_node,
            first_new_token,
            key,
            pages,
            chunked,
        );
        self.free_pages(&insert.unretained_pages);
        self.cache.dec_lock_ref(last_node);
    }

    /// Cache a partial sequence after a chunked prefill step.
    ///
    /// Inserts the partial sequence, then transfers the lock from the old
    /// path to the new (extended) path. The request is still active, so the
    /// new deepest node stays locked.
    ///
    /// Returns the new `last_node` that the caller should use for
    /// subsequent calls.
    fn cache_unfinished_hashes(
        &mut self,
        key: PageKey,
        pages: &mut [KvPageId],
        last_node: NodeId,
        first_new_token: usize,
        token_ids: &[u32],
    ) -> NodeId {
        let page_hashes = key.as_ref();
        let block_size = self.cache.page_size();
        let complete_len = page_hashes.len() * block_size;
        assert!(
            first_new_token.is_multiple_of(block_size)
                && first_new_token <= complete_len
                && complete_len / block_size <= pages.len(),
            "invalid SGLang canonicalization range: first_new_token={first_new_token}, complete_len={complete_len}, pages={}",
            pages.len()
        );

        self.publish_stored_hashes(page_hashes, pages, first_new_token, token_ids);
        // Shared or overlapping growth takes this fallback after exclusive
        // append declines it. Preserve the full retained path's access update.
        let chunked = first_new_token == complete_len;
        let insert = self.cache.insert_page_hashes_from_node(
            last_node,
            first_new_token,
            key,
            pages,
            chunked,
        );
        let new_last_node = insert.last_node;

        // An interleaved insert can retain different physical pages for the same prefix.
        // Move the active request to canonical pages before releasing its duplicates.
        // Acquire the extended path before releasing the old prefix so
        // destination activation never leaves valid transferred KV unprotected.
        if new_last_node != last_node {
            self.cache.inc_lock_ref(new_last_node);
        }
        let first_new_page = first_new_token / block_size;
        let suffix_end = first_new_page + insert.canonical_suffix.len();
        assert_eq!(
            suffix_end,
            complete_len / block_size,
            "SGLang core returned a canonical suffix with the wrong length"
        );
        pages[first_new_page..suffix_end].copy_from_slice(&insert.canonical_suffix);
        self.free_pages(&insert.unretained_pages);
        if new_last_node != last_node {
            self.cache.dec_lock_ref(last_node);
        }

        new_last_node
    }

    pub fn reserve_decode_pages(&mut self, count: usize) -> Option<DecodeTokenReservation> {
        let pages = self.cache.page_pool.allocate_pages(count)?;
        if !pages.is_empty() {
            self.log_trace("allocation", pages.len() * self.cache.page_size());
        }
        Some(DecodeTokenReservation { pages, next: 0 })
    }

    pub(crate) fn reserve_destination_lease(
        &mut self,
        lease: &RadixRequestLease,
        token_count: usize,
    ) -> Option<SglangDestinationReservation> {
        let (prefix_len, last_node, prefix_pages) = if self.enable_prefix_caching {
            let key = PageKey::shared(
                Arc::clone(&lease.page_hashes),
                token_count / self.cache.page_size(),
            );
            self.cache.match_prefix_key_and_lock(&key)
        } else {
            (0, self.cache.root(), Vec::new())
        };

        let allocated_tokens = if token_count == 0 {
            0
        } else {
            token_count.div_ceil(self.cache.page_size()) * self.cache.page_size()
        };
        let fresh_tokens = allocated_tokens.saturating_sub(prefix_len);
        let fresh_pages = fresh_tokens / self.cache.page_size();
        let reservable = self.cache.available_tokens() + self.cache.evictable_size();
        if fresh_tokens > reservable {
            self.cache.dec_lock_ref(last_node);
            return None;
        }
        let available = self.cache.available_tokens();
        if fresh_tokens > available {
            self.evict(fresh_tokens - available);
        }
        let Some(unpublished_pages) = self.cache.page_pool.allocate_pages(fresh_pages) else {
            self.cache.dec_lock_ref(last_node);
            return None;
        };
        self.log_trace("reserve_destination", fresh_tokens);
        Some(SglangDestinationReservation {
            prefix_len,
            prefix_pages,
            last_node,
            unpublished_pages,
            page_size: self.cache.page_size(),
            missing_tokens: token_count.saturating_sub(prefix_len),
            allocated_tokens,
        })
    }

    pub(crate) fn activate_destination_lease(
        &mut self,
        reservation: SglangDestinationReservation,
        token_ids: &[u32],
        lease: &mut RadixRequestLease,
    ) -> usize {
        let token_count = token_ids.len();
        let SglangDestinationReservation {
            prefix_len,
            mut prefix_pages,
            last_node,
            mut unpublished_pages,
            page_size: _,
            missing_tokens,
            allocated_tokens: _,
        } = reservation;
        prefix_pages.append(&mut unpublished_pages);
        let complete_len = token_count / self.cache.page_size() * self.cache.page_size();
        let (new_last_node, cached_tokens) =
            if self.enable_prefix_caching && prefix_len == complete_len {
                // No complete suffix pages were transferred. Preserve the retained
                // anchor's recency if this destination is canceled before running.
                (last_node, complete_len)
            } else if self.enable_prefix_caching {
                (
                    self.cache_unfinished_hashes(
                        PageKey::shared(
                            Arc::clone(&lease.page_hashes),
                            token_count / self.cache.page_size(),
                        ),
                        &mut prefix_pages,
                        last_node,
                        prefix_len,
                        token_ids,
                    ),
                    complete_len,
                )
            } else {
                (last_node, 0)
            };
        self.log_trace("activate_destination", missing_tokens);
        lease.pages = prefix_pages;
        lease.materialized_tokens = token_count;
        lease.cached_tokens = cached_tokens;
        lease.last_node = Some(new_last_node);
        prefix_len
    }

    pub(crate) fn cancel_destination(&mut self, reservation: SglangDestinationReservation) {
        self.cache.dec_lock_ref(reservation.last_node);
        self.release_unpublished_pages(reservation.unpublished_pages);
    }

    pub fn release_decode_reservation(&mut self, reservation: DecodeTokenReservation) {
        let pages = &reservation.pages[reservation.next..];
        if pages.is_empty() {
            return;
        }
        self.cache.page_pool.free_pages(pages);
        self.log_trace("release_unpublished", pages.len() * self.cache.page_size());
    }

    fn release_unpublished_pages(&mut self, pages: Vec<KvPageId>) {
        if pages.is_empty() {
            return;
        }
        self.cache.page_pool.free_pages(&pages);
        self.log_trace("release_unpublished", pages.len() * self.cache.page_size());
    }

    fn release_active_lease(&mut self, lease: &mut RadixRequestLease) -> bool {
        let Some(last_node) = lease.last_node.take() else {
            debug_assert!(lease.pages.is_empty());
            debug_assert_eq!(lease.materialized_tokens, 0);
            debug_assert_eq!(lease.cached_tokens, 0);
            return false;
        };
        assert!(
            lease.cached_tokens <= lease.len(),
            "invalid SGLang KV lease release: cached_tokens={}, owned_tokens={}",
            lease.cached_tokens,
            lease.len()
        );
        let first_owned_page = lease.cached_tokens / self.cache.page_size();
        let owned_suffix = &lease.pages[first_owned_page..];
        let capacity_improved = !owned_suffix.is_empty() || last_node != self.cache.root();
        self.free_pages(owned_suffix);
        self.cache.dec_lock_ref(last_node);
        lease.pages.clear();
        lease.materialized_tokens = 0;
        lease.cached_tokens = 0;
        capacity_improved
    }

    /// Evict tokens from the cache, publish BlockRemoved events, and log a trace.
    pub fn evict(&mut self, num_tokens: usize) {
        let (evicted, evicted_pages) = self.cache.evict(num_tokens);
        if !evicted_pages.is_empty() {
            self.publish_removed_pages(&evicted_pages);
        }
        self.log_trace("eviction", evicted);
    }

    fn free_pages(&mut self, pages: &[KvPageId]) {
        if pages.is_empty() {
            return;
        }
        self.cache.page_pool.free_pages(pages);
        self.publish_removed_pages(pages);
        self.log_trace("free", pages.len() * self.cache.page_size());
    }

    fn log_trace(&self, event: &str, num_tokens: usize) {
        kv_cache_trace::log_sglang_trace(&kv_cache_trace::SglangCacheState {
            event,
            dp_rank: self.dp_rank,
            num_tokens,
            page_size: self.cache.page_size(),
            available_tokens: self.cache.available_tokens(),
            evictable_tokens: self.cache.evictable_size(),
            protected_tokens: self.cache.protected_size(),
            total_tokens: self.cache.total_tokens(),
        });
    }

    /// Publish complete materialized blocks. `token_ids` must start at sequence
    /// position zero and cover all supplied page hashes when token emission is enabled.
    fn publish_stored_hashes(
        &mut self,
        page_hashes: &[LocalBlockHash],
        pages: &[KvPageId],
        first_new_token: usize,
        token_ids: &[u32],
    ) -> usize {
        if self.kv_event_publishers.is_empty() {
            return 0;
        }
        if self.page_to_block_hash.is_empty() {
            self.page_to_block_hash
                .resize(self.cache.total_tokens() / self.cache.page_size(), None);
        }

        let block_size = self.cache.page_size();
        let complete_len = page_hashes.len() * block_size;
        if complete_len == 0 || first_new_token >= complete_len {
            return 0;
        }
        let complete_pages = complete_len / block_size;
        assert!(
            pages.len() >= complete_pages,
            "not enough KV pages for Stored event: need {complete_pages}, got {}",
            pages.len()
        );
        assert!(
            !self.emit_token_ids || token_ids.len() >= complete_len,
            "not enough token IDs for Stored event: need {complete_len}, got {}",
            token_ids.len()
        );

        let first_page = first_new_token / block_size;
        let Some(first_unpublished_page) = (first_page..complete_pages)
            .find(|&page_idx| self.page_to_block_hash[pages[page_idx].index()].is_none())
        else {
            return 0;
        };

        let local_hashes = &page_hashes[first_unpublished_page..complete_pages];
        let mut parent_hash = None;
        let mut blocks = Vec::new();
        let mut publishing = false;

        for (block_idx, tokens_hash) in local_hashes.iter().copied().enumerate() {
            let page_idx = first_unpublished_page + block_idx;
            let page = pages[page_idx];
            let page_slot = page.index();
            if self.page_to_block_hash[page_slot].is_some() {
                continue;
            }

            let block_parent_hash = if page_idx == 0 {
                None
            } else {
                self.page_to_block_hash[pages[page_idx - 1].index()]
            };
            let block_hash = match block_parent_hash {
                Some(parent_hash) => compute_next_seq_hash(parent_hash, tokens_hash),
                None => tokens_hash.0,
            };

            self.page_to_block_hash[page_slot] = Some(block_hash);
            let refcount = self.block_hash_refcounts.entry(block_hash).or_default();
            *refcount += 1;
            if *refcount == 1 && !publishing {
                publishing = true;
                parent_hash = block_parent_hash;
            }
            if publishing {
                blocks.push(KvBlock {
                    block_hash,
                    tokens_hash: tokens_hash.0,
                    token_ids: self.emit_token_ids.then(|| {
                        token_ids[page_idx * block_size..(page_idx + 1) * block_size].to_vec()
                    }),
                });
            }
        }

        let hashed_blocks = local_hashes.len();
        if blocks.is_empty() {
            return hashed_blocks;
        }

        let event = KvEvent {
            event_id: self.next_event_id,
            data: KvEventData::Stored(StoredBlocks {
                parent_hash,
                start_position: None,
                blocks,
            }),
            dp_rank: self.dp_rank,
        };
        self.next_event_id += 1;

        self.publish_event(event);

        hashed_blocks
    }

    fn publish_removed_pages(&mut self, evicted_pages: &[KvPageId]) {
        if self.kv_event_publishers.is_empty() {
            return;
        }

        let mut block_hashes = Vec::new();
        for (page_idx, &page) in evicted_pages.iter().enumerate() {
            let Some(block_hash) = self.page_to_block_hash[page.index()].take() else {
                continue;
            };
            if let std::collections::hash_map::Entry::Occupied(mut entry) =
                self.block_hash_refcounts.entry(block_hash)
            {
                if *entry.get() > 1 {
                    *entry.get_mut() -= 1;
                } else {
                    entry.remove();
                    if block_hashes.is_empty() {
                        block_hashes.reserve_exact(evicted_pages.len() - page_idx);
                    }
                    block_hashes.push(block_hash);
                }
            }
        }

        if block_hashes.is_empty() {
            return;
        }

        let event = KvEvent {
            event_id: self.next_event_id,
            data: KvEventData::Removed { block_hashes },
            dp_rank: self.dp_rank,
        };
        self.next_event_id += 1;

        self.publish_event(event);
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::sync::Arc;
    use std::sync::Mutex;

    use crate::engine::common::hashing::{compute_block_hash_for_seq, compute_seq_hash_for_block};
    use crate::engine::common::protocols::KvCacheEventSink;
    use crate::engine::{KvEvent, KvEventData};

    fn lease_with_hashes(tokens: &[u32], page_size: usize) -> RadixRequestLease {
        let mut lease = RadixRequestLease::default();
        lease.ensure_page_hashes(tokens, page_size);
        lease
    }

    #[test]
    fn scoped_review_warm_admission_and_destination_reuse_matched_pages_in_path_order() {
        let mut mgr = SglangKvManager::new(32, 2, KvEventPublishers::default(), 0);
        let prompt = [1, 2, 3, 4, 5, 6];
        let cold = mgr.allocate_for_request(&prompt).unwrap();
        let expected = cold.lease.pages().to_vec();
        mgr.finish(&prompt, cold.lease);
        // Normal matching splits the compressed path into competing branches.
        let branch = [1, 2, 9, 10];
        let cold = mgr.allocate_for_request(&branch).unwrap();
        mgr.finish(&branch, cold.lease);
        let extended = [1, 2, 3, 4, 5, 6, 7];
        let warm = mgr.allocate_for_request(&extended).unwrap();
        assert_eq!(warm.prefix_len, 6);
        assert_eq!(&warm.lease.pages()[..3], expected.as_slice());
        mgr.abort(warm.lease);
        let lease = lease_with_hashes(&prompt, 2);
        let destination = mgr
            .reserve_destination_lease(&lease, extended.len())
            .unwrap();
        assert_eq!(destination.prefix_len, 6);
        assert_eq!(destination.prefix_pages, expected);
        assert_eq!(&destination.pages()[..3], expected.as_slice());
        mgr.cancel_destination(destination);
        mgr.evict(32);
        assert_eq!(mgr.cache().available_tokens(), 32);
        assert_eq!(mgr.cache().protected_size(), 0);
    }

    struct MockSink {
        events: Mutex<Vec<KvEvent>>,
    }

    impl MockSink {
        fn new() -> Self {
            Self {
                events: Mutex::new(Vec::new()),
            }
        }

        fn event_count(&self) -> usize {
            self.events.lock().unwrap().len()
        }

        fn clone_events(&self) -> Vec<KvEvent> {
            self.events.lock().unwrap().clone()
        }
    }

    impl KvCacheEventSink for MockSink {
        fn publish(&self, event: KvEvent) -> anyhow::Result<()> {
            self.events.lock().unwrap().push(event);
            Ok(())
        }
    }

    #[test]
    fn prefix_disabled_admission_checkpoints_only_allocations_that_fit() {
        let mut mgr = SglangKvManager::new_with_prefix_caching(
            8,
            4,
            KvEventPublishers::default(),
            0,
            false,
            false,
        );
        let mut lease = RadixRequestLease::default();
        let before = lease.admission_checkpoint();
        let admission = mgr.begin_admission();
        assert_eq!(mgr.allocate_for_request_lease(&[1; 9], &mut lease), None);
        assert!(mgr.pending_admission.as_ref().unwrap().checkpoint.is_none());
        mgr.rollback_admission(admission);
        lease.restore_admission(before);
        assert_eq!(mgr.cache.available_tokens(), 8);
        assert!(!lease.is_active());
        assert!(lease.pages.is_empty());

        let before = lease.admission_checkpoint();
        let admission = mgr.begin_admission();
        assert_eq!(mgr.allocate_for_request_lease(&[1; 8], &mut lease), Some(0));
        assert!(mgr.pending_admission.as_ref().unwrap().checkpoint.is_some());
        assert_eq!(mgr.cache.available_tokens(), 0);
        mgr.rollback_admission(admission);
        lease.restore_admission(before);
        assert_eq!(mgr.cache.available_tokens(), 8);
        assert!(!lease.is_active());
        assert!(lease.pages.is_empty());
    }

    #[test]
    fn dense_page_metadata_is_allocated_only_for_kv_events() {
        let disabled = SglangKvManager::new(64, 4, KvEventPublishers::default(), 0);
        assert_eq!(disabled.page_metadata_len(), 0);

        let sink = Arc::new(MockSink::new());
        let enabled = SglangKvManager::new(64, 4, KvEventPublishers::new(Some(sink)), 0);
        assert_eq!(enabled.page_metadata_len(), 16);
    }

    #[test]
    fn active_kv_lease_retains_one_id_per_physical_page() {
        let mut mgr = SglangKvManager::new(64, 16, KvEventPublishers::default(), 0);
        let mut tokens = vec![1; 33];
        let mut alloc = mgr.allocate_for_request(&tokens).unwrap();

        assert_eq!(alloc.lease.len(), 33);
        assert_eq!(alloc.lease.page_count(), 3);
        assert_eq!(mgr.cache().available_tokens(), 16);

        tokens.resize(48, 2);
        assert!(mgr.extend_allocation(&tokens, &mut alloc.lease).is_some());
        assert_eq!(alloc.lease.page_count(), 3);
        assert_eq!(mgr.cache().available_tokens(), 16);

        tokens.push(3);
        assert!(mgr.extend_allocation(&tokens, &mut alloc.lease).is_some());
        assert_eq!(alloc.lease.page_count(), 4);
        assert_eq!(mgr.cache().available_tokens(), 0);
    }

    #[test]
    fn active_partial_page_owns_full_capacity_and_extends_in_place() {
        let mut mgr = SglangKvManager::new(12, 4, KvEventPublishers::default(), 0);
        let mut alloc = mgr.allocate_for_request(&[1]).unwrap();
        assert_eq!(mgr.cache().available_tokens(), 8);

        assert!(
            mgr.extend_allocation(&[1, 2, 3, 4], &mut alloc.lease)
                .is_some()
        );
        assert_eq!(
            mgr.cache().available_tokens(),
            8,
            "filling an owned partial page must not allocate another page"
        );

        assert!(
            mgr.extend_allocation(&[1, 2, 3, 4, 5], &mut alloc.lease)
                .is_some()
        );
        assert_eq!(mgr.cache().available_tokens(), 4);
        assert!(mgr.retract(alloc.lease));
        assert_eq!(mgr.cache().available_tokens(), 12);
    }

    #[test]
    fn page_native_extension_oom_is_atomic() {
        let mut mgr = SglangKvManager::new(8, 4, KvEventPublishers::default(), 0);
        let mut alloc = mgr.allocate_for_request(&[1]).unwrap();
        let blocker = mgr.allocate_for_request(&[9]).unwrap();
        let pages_before = alloc.lease.pages().to_vec();

        assert!(
            mgr.extend_allocation(&[1, 2, 3, 4, 5], &mut alloc.lease)
                .is_none()
        );
        assert_eq!(alloc.lease.pages(), pages_before);
        assert_eq!(alloc.lease.len(), 1);
        assert_eq!(mgr.cache().available_tokens(), 0);

        mgr.abort(alloc.lease);
        mgr.abort(blocker.lease);
    }

    #[test]
    fn fresh_allocation_protects_matched_prefix_before_eviction() {
        let mut mgr = SglangKvManager::new(12, 4, KvEventPublishers::default(), 0);
        let prefix = [1, 2, 3, 4];
        let other = [9, 10, 11, 12, 13, 14, 15, 16];

        let prefix_alloc = mgr.allocate_for_request(&prefix).unwrap();
        mgr.finish(&prefix, prefix_alloc.lease);
        let other_alloc = mgr.allocate_for_request(&other).unwrap();
        mgr.finish(&other, other_alloc.lease);
        // Make `prefix` the LRU victim. The new request must protect it before
        // evicting one of `other`'s pages to satisfy its suffix allocation.
        assert_eq!(mgr.cache_mut().match_prefix(&other).0, other.len());
        assert_eq!(mgr.cache().available_tokens(), 0);

        let extended = [1, 2, 3, 4, 5, 6, 7, 8];
        let alloc = mgr
            .allocate_for_request(&extended)
            .expect("protected prefix plus one evicted page should fit");

        assert_eq!(alloc.prefix_len, prefix.len());
        assert_eq!(mgr.cache().prefix_match_len(&prefix), prefix.len());
        // The SGLang core evicts the complete two-page compressed leaf, then
        // the new request consumes one of those pages.
        assert_eq!(mgr.cache().available_tokens(), 4);
    }

    #[test]
    fn finish_drops_partial_tail_page_and_caches_compact_complete_page() {
        let mut mgr = SglangKvManager::new(12, 4, KvEventPublishers::default(), 0);
        let tokens = [1, 2, 3, 4, 5];
        let alloc = mgr.allocate_for_request(&tokens).unwrap();
        assert_eq!(mgr.cache().available_tokens(), 4);

        mgr.finish(&tokens, alloc.lease);

        assert_eq!(mgr.cache().available_tokens(), 8);
        let (matched, node) = mgr.cache_mut().match_prefix(&tokens);
        assert_eq!(matched, 4);
        assert_eq!(mgr.cache().node(node).key.len(), 1);
        assert_eq!(mgr.cache().node(node).value.len(), 1);
    }

    #[test]
    fn partially_consumed_decode_reservation_releases_only_unused_slots() {
        let mut mgr = SglangKvManager::new(4, 1, KvEventPublishers::default(), 0);
        let mut reservation = mgr.reserve_decode_pages(3).unwrap();
        let consumed = reservation.take_page();
        assert_eq!(reservation.len(), 2);
        let mut expected_unused = reservation.pages[reservation.next..].to_vec();

        mgr.release_decode_reservation(reservation);
        assert_eq!(mgr.cache().available_tokens(), 3);

        let mut reallocated = mgr
            .cache_mut()
            .page_pool
            .allocate_pages(expected_unused.len())
            .unwrap();
        expected_unused.sort_unstable();
        reallocated.sort_unstable();
        assert_eq!(reallocated, expected_unused);
        assert!(reallocated.windows(2).all(|pair| pair[0] != pair[1]));
        assert!(!reallocated.contains(&consumed));
    }

    #[test]
    fn retract_lease_releases_only_the_uncached_suffix() {
        let mut mgr = SglangKvManager::new(16, 4, KvEventPublishers::default(), 0);
        let mut alloc = mgr.allocate_for_request(&[1, 2, 3, 4]).unwrap();
        mgr.extend_cached_prefix(&[1, 2, 3, 4], &mut alloc.lease);
        assert!(
            mgr.extend_allocation(&[1, 2, 3, 4, 5, 6], &mut alloc.lease)
                .is_some()
        );

        assert_eq!(alloc.lease.cached_tokens(), 4);
        assert_eq!(alloc.lease.len(), 6);
        assert!(mgr.retract(alloc.lease));

        assert_eq!(mgr.cache().page_pool.available(), 12);
        assert_eq!(mgr.cache().protected_size(), 0);
        assert_eq!(mgr.cache().evictable_size(), 4);
        assert_eq!(mgr.cache().prefix_match_len(&[1, 2, 3, 4]), 4);
    }

    #[test]
    fn destination_activation_bounds_hashes_to_materialized_tokens() {
        for emit_token_ids in [false, true] {
            let sink = Arc::new(MockSink::new());
            let mut mgr = SglangKvManager::new_with_prefix_caching(
                8,
                4,
                KvEventPublishers::new(Some(sink.clone())),
                0,
                true,
                emit_token_ids,
            );
            let tokens = [1, 2, 3, 4, 5, 6, 7, 8];
            let mut lease = RadixRequestLease::default();
            lease.ensure_page_hashes(&tokens, 4);

            let reservation = mgr.reserve_destination_lease(&lease, 4).unwrap();
            assert_eq!(
                mgr.activate_destination_lease(reservation, &tokens[..4], &mut lease),
                0
            );

            let events = sink.clone_events();
            let [
                KvEvent {
                    data: KvEventData::Stored(stored),
                    ..
                },
            ] = events.as_slice()
            else {
                panic!("expected one activation store");
            };
            assert_eq!(stored.blocks.len(), 1);
            assert_eq!(stored.blocks[0].tokens_hash, lease.page_hashes()[0].0);
            assert_eq!(
                stored.blocks[0].token_ids.as_deref(),
                emit_token_ids.then_some(&tokens[..4])
            );
            assert_eq!(lease.page_count(), 1);
            assert_eq!(lease.cached_tokens(), 4);
            assert_eq!(mgr.cache().prefix_match_len(&tokens[..4]), 4);
            assert_eq!(mgr.cache().prefix_match_len(&tokens), 4);
            mgr.abort(lease);
        }
    }

    #[test]
    fn retract_and_readmit_reuses_cached_page_hashes() {
        let mut mgr = SglangKvManager::new(8, 4, KvEventPublishers::default(), 0);
        let tokens = [1, 2, 3, 4, 5, 6, 7, 8];
        let mut lease = RadixRequestLease::default();
        assert_eq!(mgr.allocate_for_request_lease(&tokens, &mut lease), Some(0));
        mgr.extend_cached_prefix(&tokens, &mut lease);

        let hashes = lease.page_hashes().to_vec();
        let hash_storage = lease.page_hashes().as_ptr();
        let hash_capacity = lease.page_hashes.capacity();
        assert!(mgr.retract_in_place(&mut lease));
        assert_eq!(lease.page_hashes(), hashes);

        assert_eq!(
            mgr.allocate_for_request_lease(&tokens, &mut lease),
            Some(tokens.len())
        );
        assert_eq!(lease.page_hashes(), hashes);
        assert_eq!(lease.page_hashes().as_ptr(), hash_storage);
        assert_eq!(lease.page_hashes.capacity(), hash_capacity);
        mgr.abort(lease);
    }

    #[test]
    fn retained_tail_child_releases_leases_before_eviction() {
        let mut mgr = SglangKvManager::new(16, 4, KvEventPublishers::default(), 0);

        let first_tokens = [1, 2, 3, 4, 5, 6, 7, 8];
        let mut first = mgr.allocate_for_request(&first_tokens[..4]).unwrap();
        mgr.extend_cached_prefix(&first_tokens[..4], &mut first.lease);
        let retained_tail = first.lease.last_node();
        assert!(
            mgr.extend_allocation(&first_tokens, &mut first.lease)
                .is_some()
        );
        mgr.extend_cached_prefix(&first_tokens, &mut first.lease);

        let extended_tail = first.lease.last_node();
        assert_ne!(extended_tail, retained_tail);
        assert_eq!(mgr.cache().num_nodes(), 3);
        let second_tokens = [1, 2, 3, 4, 9, 10, 11, 12];
        let mut second = mgr.allocate_for_request(&second_tokens).unwrap();
        assert_eq!(second.prefix_len, 4);
        assert_eq!(first.lease.last_node(), extended_tail);
        assert_eq!(mgr.cache().num_nodes(), 3);
        mgr.extend_cached_prefix(&second_tokens, &mut second.lease);
        assert_eq!(mgr.cache().num_nodes(), 4);
        mgr.finish(&first_tokens, first.lease);
        assert!(mgr.retract(second.lease));
        assert_eq!(mgr.cache().protected_size(), 0);
        assert_eq!(mgr.cache().evictable_size(), 12);

        mgr.evict(12);
        assert_eq!(mgr.cache().page_pool.available(), 16);
        assert_eq!(mgr.cache().protected_size(), 0);
        assert_eq!(mgr.cache().evictable_size(), 0);
        assert_eq!(mgr.cache().num_nodes(), 1);
    }

    #[rstest::rstest]
    fn exclusive_growth_reads_only_suffix_and_preserves_path_locks(
        #[values(false, true)] belady: bool,
    ) {
        for growth_pages in [32, 256, 1024] {
            let mut mgr = SglangKvManager::new(8192, 4, KvEventPublishers::default(), 0);
            if belady {
                mgr.set_belady_oracle(BeladyOracle::new(Vec::new()).unwrap());
            }
            let mut tokens: Vec<u32> = (0..256).collect();
            let mut alloc = mgr.allocate_for_request(&tokens).unwrap();
            mgr.extend_cached_prefix(&tokens, &mut alloc.lease);
            let original_anchor = alloc.lease.last_node();
            alloc.lease.reserve_page_hashes(64 + growth_pages);
            let buffer = alloc.lease.page_hashes().as_ptr();
            for _ in 0..growth_pages {
                let start = tokens.len() as u32;
                tokens.extend(start..start + 4);
                mgr.extend_allocation(&tokens, &mut alloc.lease).unwrap();
                PageKey::take_borrowed_key_atoms();
                mgr.extend_cached_prefix(&tokens, &mut alloc.lease);
                // Unlike allocation counts, this includes the borrowed key
                // atoms exposed to native anchor validation and child lookups.
                assert!(PageKey::take_borrowed_key_atoms() < 32);
                assert_eq!(alloc.lease.page_hashes().as_ptr(), buffer);
                assert_eq!(mgr.cache().protected_size(), tokens.len());
                assert_eq!(mgr.cache().evictable_size(), 0);
            }
            mgr.cache().assert_invariants();
            let mut node = alloc.lease.last_node();
            loop {
                let snapshot = mgr.cache().node(node);
                assert_eq!(snapshot.lock_ref, 1, "each ancestor retains one lease lock");
                if node == original_anchor {
                    break;
                }
                node = snapshot.parent.unwrap();
            }
            mgr.finish(&tokens, alloc.lease);
            assert_eq!(mgr.cache().protected_size(), 0);
            let repeat = mgr.allocate_for_request(&tokens).unwrap();
            assert_eq!(repeat.prefix_len, tokens.len());
            mgr.abort(repeat.lease);
            mgr.evict(8192);
            assert_eq!(mgr.cache().available_tokens(), 8192);
        }
    }

    #[rstest::rstest]
    fn exclusive_growth_reconciles_overlaps_and_shared_anchors(
        #[values(false, true)] belady: bool,
    ) {
        let sink = Arc::new(MockSink::new());
        let mut mgr = SglangKvManager::new(64, 4, KvEventPublishers::new(Some(sink.clone())), 0);
        if belady {
            mgr.set_belady_oracle(BeladyOracle::new(Vec::new()).unwrap());
        }
        let tokens: Vec<u32> = (0..24).collect();
        let mut first = mgr.allocate_for_request(&tokens[..8]).unwrap().lease;
        mgr.extend_cached_prefix(&tokens[..8], &mut first);
        let anchor = first.last_node();
        // A second active lease makes the anchor shared. Its extension must
        // retain both locks on the prefix, acquiring only its own suffix lock.
        let mut second = mgr.allocate_for_request(&tokens[..8]).unwrap().lease;
        assert_eq!(mgr.cache().node(anchor).lock_ref, 2);
        mgr.extend_allocation(&tokens[..12], &mut second).unwrap();
        mgr.extend_cached_prefix(&tokens[..12], &mut second);
        assert_eq!(mgr.cache().node(anchor).lock_ref, 2);
        assert_eq!(mgr.cache().node(second.last_node()).lock_ref, 1);
        mgr.extend_allocation(&tokens[..16], &mut first).unwrap();
        mgr.extend_cached_prefix(&tokens[..16], &mut first);
        assert_eq!(&first.pages()[..3], second.pages());
        assert_eq!(mgr.cache().node(anchor).lock_ref, 2);
        // Further exclusive extension above a shared ancestor is safe. Drop
        // the other lease, retract, readmit, and continue from the matched leaf.
        mgr.extend_allocation(&tokens[..20], &mut first).unwrap();
        mgr.extend_cached_prefix(&tokens[..20], &mut first);
        assert_eq!(mgr.cache().node(anchor).lock_ref, 2);
        mgr.abort(second);
        assert!(mgr.retract_in_place(&mut first));
        assert_eq!(mgr.cache().protected_size(), 0);
        assert_eq!(
            mgr.allocate_for_request_lease(&tokens[..20], &mut first),
            Some(20)
        );
        mgr.extend_allocation(&tokens, &mut first).unwrap();
        mgr.extend_cached_prefix(&tokens, &mut first);
        mgr.cache().assert_invariants();
        mgr.finish(&tokens, first);
        mgr.evict(64);
        assert_eq!(mgr.cache().available_tokens(), 64);
        assert_eq!(mgr.cache().protected_size(), 0);
        mgr.cache().assert_invariants();
        let mut stored = Vec::new();
        let mut removed = Vec::new();
        for event in sink.clone_events() {
            match event.data {
                KvEventData::Stored(blocks) => {
                    stored.extend(blocks.blocks.iter().map(|block| block.block_hash));
                }
                KvEventData::Removed { block_hashes } => removed.extend(block_hashes),
            }
        }
        let mut expected = compute_seq_hash_for_block(&compute_block_hash_for_seq(&tokens, 4));
        assert_eq!(stored, expected);
        removed.sort_unstable();
        expected.sort_unstable();
        assert_eq!(removed, expected);
    }

    #[test]
    fn test_allocate_cache_miss() {
        let mut mgr = SglangKvManager::new(100, 1, KvEventPublishers::default(), 0);

        let result = mgr.allocate_for_request(&[1, 2, 3, 4, 5]).unwrap();
        assert_eq!(result.prefix_len, 0);
        assert_eq!(result.lease.pages.len(), 5);
        assert_eq!(mgr.cache().page_pool.available(), 95);
    }

    #[test]
    fn test_allocate_cache_hit() {
        let mut mgr = SglangKvManager::new(100, 1, KvEventPublishers::default(), 0);

        // First request: allocate and cache
        let r1 = mgr.allocate_for_request(&[1, 2, 3, 4, 5]).unwrap();
        assert_eq!(r1.lease.pages.len(), 5);
        mgr.finish(&[1, 2, 3, 4, 5], r1.lease);

        // Second request with shared prefix
        let r2 = mgr.allocate_for_request(&[1, 2, 3, 4, 5, 6, 7]).unwrap();
        assert_eq!(r2.prefix_len, 5);
        assert_eq!(r2.lease.pages.len(), 7);
        assert_eq!(mgr.cache().page_pool.available(), 93); // 100 - 5 - 2
    }

    #[test]
    fn destination_transfer_footprint_uses_missing_physical_pages() {
        let mut mgr = SglangKvManager::new(64, 4, KvEventPublishers::default(), 0);
        let prompt = (0..10).collect::<Vec<_>>();

        let cold_lease = lease_with_hashes(&prompt, 4);
        let cold = mgr
            .reserve_destination_lease(&cold_lease, prompt.len())
            .expect("cold destination reservation should fit");
        assert_eq!(cold.transferable_prompt_tokens(), 12);
        mgr.cancel_destination(cold);

        let prefix_tokens = &prompt[..4];
        let prefix = mgr
            .allocate_for_request(prefix_tokens)
            .expect("prefix allocation should fit");
        mgr.finish(prefix_tokens, prefix.lease);
        let partial_lease = lease_with_hashes(&prompt, 4);
        let partial = mgr
            .reserve_destination_lease(&partial_lease, prompt.len())
            .expect("partially cached destination reservation should fit");
        assert_eq!(partial.transferable_prompt_tokens(), 8);
        mgr.cancel_destination(partial);

        let aligned_tokens = (20..28).collect::<Vec<_>>();
        let aligned = mgr
            .allocate_for_request(&aligned_tokens)
            .expect("aligned prompt allocation should fit");
        mgr.finish(&aligned_tokens, aligned.lease);
        let full_hit_lease = lease_with_hashes(&aligned_tokens, 4);
        let full_hit = mgr
            .reserve_destination_lease(&full_hit_lease, aligned_tokens.len())
            .expect("fully cached destination reservation should fit");
        assert_eq!(full_hit.transferable_prompt_tokens(), 0);
    }

    #[test]
    fn finish_refreshes_only_endpoint_unless_it_adds_a_complete_page() {
        for suffix_tokens in [0, 1, 4] {
            let mut mgr = SglangKvManager::new(32, 4, KvEventPublishers::default(), 0);
            let tokens = [1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12];
            // Separate inserts create a retained path with two nodes.
            for len in [4, 8] {
                let alloc = mgr.allocate_for_request(&tokens[..len]).unwrap();
                mgr.finish(&tokens[..len], alloc.lease);
            }
            let len = 8 + suffix_tokens;
            let alloc = mgr.allocate_for_request(&tokens[..len]).unwrap();
            assert_eq!(alloc.prefix_len, 8);
            let endpoint = alloc.lease.last_node();
            let parent = mgr.cache().node(endpoint).parent.unwrap();
            assert_ne!(parent, mgr.cache().root());
            let parent_before = mgr.cache().node(parent).last_access_counter;
            let endpoint_before = mgr.cache().node(endpoint).last_access_counter;

            mgr.finish(&tokens[..len], alloc.lease);

            assert!(mgr.cache().node(endpoint).last_access_counter > endpoint_before);
            let parent_after = mgr.cache().node(parent).last_access_counter;
            if suffix_tokens == 4 {
                assert!(parent_after > parent_before);
            } else {
                assert_eq!(parent_after, parent_before);
            }
            assert_eq!(mgr.cache().protected_size(), 0);
            assert_eq!(mgr.cache().evictable_size(), len / 4 * 4);
            assert_eq!(mgr.cache().available_tokens(), 32 - len / 4 * 4);
        }
    }

    #[test]
    fn repair_review_shared_growth_refreshes_ancestors_before_eviction() {
        let sink = Arc::new(MockSink::new());
        let mut mgr = SglangKvManager::new(24, 4, KvEventPublishers::new(Some(sink.clone())), 0);
        let tokens: Vec<u32> = (1..=12).collect();
        let b = [20, 21, 22, 23];
        for len in [4, 8] {
            let initial = mgr.allocate_for_request(&tokens[..len]).unwrap();
            mgr.finish(&tokens[..len], initial.lease);
        }
        let mut first = mgr.allocate_for_request(&tokens[..8]).unwrap().lease;
        let second = mgr.allocate_for_request(&tokens[..8]).unwrap().lease;
        let q = first.last_node();
        let p = mgr.cache().node(q).parent.unwrap();
        assert_ne!(p, mgr.cache().root());
        assert_eq!(mgr.cache().node(q).lock_ref, 2);
        let unrelated = mgr.allocate_for_request(&b).unwrap();
        mgr.finish(&b, unrelated.lease);
        let unrelated = mgr.allocate_for_request(&b).unwrap().lease;

        mgr.extend_allocation(&tokens, &mut first).unwrap();
        mgr.extend_cached_prefix(&tokens, &mut first);
        assert!(
            mgr.cache().node(p).last_access_counter
                > mgr.cache().node(unrelated.last_node()).last_access_counter
        );
        mgr.abort(first);
        mgr.abort(second);
        let start = sink.clone_events().len();
        mgr.evict(8);
        mgr.abort(unrelated);
        mgr.evict(4);
        let removed: Vec<_> = sink.clone_events()[start..]
            .iter()
            .flat_map(|event| match &event.data {
                KvEventData::Removed { block_hashes } => block_hashes.clone(),
                _ => panic!("eviction must publish only removals"),
            })
            .collect();
        let hashes = compute_seq_hash_for_block(&compute_block_hash_for_seq(&tokens, 4));
        let b_hash = compute_seq_hash_for_block(&compute_block_hash_for_seq(&b, 4))[0];
        assert_eq!(removed, vec![hashes[2], hashes[1], b_hash]);
        let repeat = mgr.allocate_for_request(&tokens[..4]).unwrap();
        assert_eq!(repeat.prefix_len, 4);
        mgr.abort(repeat.lease);
        mgr.evict(24);
        assert_eq!(mgr.cache().available_tokens(), 24);
        mgr.cache().assert_invariants();
    }

    #[test]
    fn repair_review_full_hit_activation_and_cancel_preserve_recency() {
        let sink = Arc::new(MockSink::new());
        let mut mgr = SglangKvManager::new(24, 4, KvEventPublishers::new(Some(sink.clone())), 0);
        let a = [1, 2, 3, 4];
        let b = [20, 21, 22, 23];
        let initial = mgr.allocate_for_request(&a).unwrap();
        mgr.finish(&a, initial.lease);
        let mut lease = lease_with_hashes(&a, 4);
        let reservation = mgr.reserve_destination_lease(&lease, a.len()).unwrap();
        assert_eq!(reservation.transferable_prompt_tokens(), 0);
        let anchor = reservation.last_node;
        let recency = mgr.cache().node(anchor).last_access_counter;
        let unrelated = mgr.allocate_for_request(&b).unwrap();
        mgr.finish(&b, unrelated.lease);
        let start = sink.clone_events().len();
        assert_eq!(
            mgr.activate_destination_lease(reservation, &a, &mut lease),
            4
        );
        assert_eq!(mgr.cache().node(anchor).last_access_counter, recency);
        mgr.abort(lease);
        mgr.evict(4);
        let removed: Vec<_> = sink.clone_events()[start..]
            .iter()
            .flat_map(|event| match &event.data {
                KvEventData::Removed { block_hashes } => block_hashes.clone(),
                _ => panic!("empty activation must not publish stored pages"),
            })
            .collect();
        assert_eq!(
            removed,
            compute_seq_hash_for_block(&compute_block_hash_for_seq(&a, 4))
        );
        for (prompt, expected_reuse) in [(&a, 0), (&b, 4)] {
            let repeat = mgr.allocate_for_request(prompt).unwrap();
            assert_eq!(repeat.prefix_len, expected_reuse);
            mgr.abort(repeat.lease);
        }
        mgr.evict(24);
        assert_eq!(mgr.cache().available_tokens(), 24);
        mgr.cache().assert_invariants();
    }

    #[test]
    fn incremental_growth_does_not_recopy_or_retain_request_hash_buffer() {
        for prompt_len in [512, 8192] {
            let mut mgr = SglangKvManager::new(65536, 4, KvEventPublishers::default(), 0);
            let mut tokens: Vec<u32> = (0..prompt_len).collect();
            let mut alloc = mgr.allocate_for_request(&tokens).unwrap();
            alloc
                .lease
                .reserve_page_hashes(prompt_len as usize / 4 + 16);
            let buffer = alloc.lease.page_hashes().as_ptr();
            mgr.extend_cached_prefix(&tokens, &mut alloc.lease);
            for page in 0..16 {
                let start = tokens.len() as u32;
                tokens.extend(start..start + 4);
                mgr.extend_allocation(&tokens, &mut alloc.lease).unwrap();
                if page == 0 {
                    // Another request caches the same suffix before this lease.
                    // Growth must adopt its canonical pages and free duplicates.
                    let overlapping = mgr.allocate_for_request(&tokens).unwrap();
                    let canonical = overlapping.lease.pages().to_vec();
                    mgr.finish(&tokens, overlapping.lease);
                    mgr.extend_cached_prefix(&tokens, &mut alloc.lease);
                    assert_eq!(alloc.lease.pages(), canonical);
                } else {
                    PageKey::take_owned_key_atoms();
                    mgr.extend_cached_prefix(&tokens, &mut alloc.lease);
                    // Include the native child-map keys. Only the new page
                    // may be materialized, independent of the retained prompt.
                    assert!(PageKey::take_owned_key_atoms() < 16);
                }
                assert_eq!(alloc.lease.page_hashes().as_ptr(), buffer);
                // A native node or resumable walk retaining the full query
                // would make the next Arc::make_mut copy the growing prefix.
                assert_eq!(Arc::strong_count(&alloc.lease.page_hashes), 1);
                assert_eq!(alloc.lease.cached_tokens(), tokens.len());
            }
            mgr.finish(&tokens, alloc.lease);
            let repeat = mgr.allocate_for_request(&tokens).unwrap();
            assert_eq!(repeat.prefix_len, tokens.len());
            mgr.abort(repeat.lease);
            mgr.evict(65536);
            assert_eq!(mgr.cache.available_tokens(), 65536);
        }
    }

    #[test]
    fn test_free_request_without_caching() {
        let mut mgr = SglangKvManager::new(100, 1, KvEventPublishers::default(), 0);

        let result = mgr.allocate_for_request(&[1, 2, 3]).unwrap();
        assert!(mgr.abort(result.lease));

        // The request path is unlocked and its private pages are returned.
        assert_eq!(mgr.cache().protected_size(), 0);
    }

    #[test]
    fn stored_token_ids_follow_materialized_pages_when_enabled() {
        for emit_token_ids in [false, true] {
            let sink = Arc::new(MockSink::new());
            let mut mgr = SglangKvManager::new_with_prefix_caching(
                16,
                4,
                KvEventPublishers::new(Some(sink.clone())),
                0,
                true,
                emit_token_ids,
            );
            let tokens = [1, 2, 3, 4, 5, 6, 7, 8, 9];
            let mut alloc = mgr.allocate_for_request(&tokens[..4]).unwrap();
            mgr.extend_cached_prefix(&tokens[..4], &mut alloc.lease);
            mgr.extend_allocation(&tokens, &mut alloc.lease).unwrap();
            mgr.finish(&tokens, alloc.lease);
            let events = sink.clone_events();
            let stored = events
                .iter()
                .filter_map(|event| match &event.data {
                    KvEventData::Stored(data) => Some(data),
                    _ => None,
                })
                .collect::<Vec<_>>();
            assert_eq!(stored.len(), 2);
            assert_eq!(stored[1].parent_hash, Some(stored[0].blocks[0].block_hash));
            for (index, data) in stored.iter().enumerate() {
                assert_eq!(data.blocks.len(), 1);
                assert_eq!(
                    data.blocks[0].token_ids.as_deref(),
                    emit_token_ids.then_some(&tokens[index * 4..(index + 1) * 4])
                );
            }
            let event_count = sink.event_count();
            let cached = mgr.allocate_for_request(&tokens[..8]).unwrap();
            assert_eq!(cached.prefix_len, 8);
            mgr.finish(&tokens[..8], cached.lease);
            assert_eq!(sink.event_count(), event_count);
            mgr.evict(8);
            let reused = mgr.allocate_for_request(&tokens[..4]).unwrap();
            mgr.finish(&tokens[..4], reused.lease);
            let events = sink.clone_events();
            let KvEventData::Stored(stored) = &events.last().unwrap().data else {
                panic!("expected a store after eviction");
            };
            assert_eq!(
                stored.blocks[0].token_ids.as_deref(),
                emit_token_ids.then_some(&tokens[..4])
            );
        }
    }

    #[test]
    #[should_panic(expected = "not enough token IDs for Stored event: need 4, got 3")]
    fn stored_token_ids_must_cover_materialized_blocks() {
        let mut mgr = SglangKvManager::new_with_prefix_caching(
            8,
            4,
            KvEventPublishers::new(Some(Arc::new(MockSink::new()))),
            0,
            true,
            true,
        );
        let tokens = [1, 2, 3, 4];
        let hashes = compute_block_hash_for_seq(&tokens, 4);
        let pages = mgr.cache_mut().page_pool.allocate_pages(1).unwrap();
        mgr.publish_stored_hashes(&hashes, &pages, 0, &tokens[..3]);
    }

    #[test]
    fn test_event_publishing() {
        let sink = Arc::new(MockSink::new());
        let mut mgr = SglangKvManager::new(100, 1, KvEventPublishers::new(Some(sink.clone())), 0);

        let r = mgr.allocate_for_request(&[1, 2, 3]).unwrap();
        assert_eq!(sink.event_count(), 1); // BlockStored for 3 new pages

        mgr.finish(&[1, 2, 3], r.lease);

        // Second request with full cache hit → no new events
        let r2 = mgr.allocate_for_request(&[1, 2, 3]).unwrap();
        assert_eq!(r2.prefix_len, 3);
        assert_eq!(sink.event_count(), 1); // no new event
    }

    #[test]
    fn reused_physical_page_replaces_dense_event_metadata() {
        let sink = Arc::new(MockSink::new());
        let mut mgr = SglangKvManager::new(1, 1, KvEventPublishers::new(Some(sink.clone())), 0);

        let first = mgr.allocate_for_request(&[1]).unwrap();
        let page = first.lease.pages()[0];
        assert!(mgr.abort(first.lease));

        let second = mgr.allocate_for_request(&[2]).unwrap();
        assert_eq!(second.lease.pages(), &[page]);

        let events = sink.clone_events();
        assert_eq!(events.len(), 3);
        assert_eq!(events[0].event_id, 0);
        assert_eq!(events[1].event_id, 1);
        assert_eq!(events[2].event_id, 2);
        let KvEventData::Stored(first_store) = &events[0].data else {
            panic!("expected first stored event");
        };
        let KvEventData::Removed { block_hashes } = &events[1].data else {
            panic!("expected removal before page reuse");
        };
        let KvEventData::Stored(second_store) = &events[2].data else {
            panic!("expected replacement stored event");
        };
        assert_eq!(block_hashes, &vec![first_store.blocks[0].block_hash]);
        assert_ne!(
            first_store.blocks[0].block_hash,
            second_store.blocks[0].block_hash
        );
    }

    #[test]
    fn test_event_publishing_uses_native_block_hashes() {
        let sink = Arc::new(MockSink::new());
        let mut mgr = SglangKvManager::new(100, 4, KvEventPublishers::new(Some(sink.clone())), 0);

        let r = mgr.allocate_for_request(&[1, 2, 3, 4, 5, 6]).unwrap();
        mgr.finish(&[1, 2, 3, 4, 5, 6], r.lease);

        let events = sink.clone_events();
        assert_eq!(events.len(), 1);
        let KvEventData::Stored(store) = &events[0].data else {
            panic!("expected stored event");
        };
        assert_eq!(store.blocks.len(), 1);

        let expected_local = compute_block_hash_for_seq(&[1, 2, 3, 4], 4);
        let expected_sequence = compute_seq_hash_for_block(&expected_local);
        assert_eq!(store.blocks[0].tokens_hash, expected_local[0].0);
        assert_eq!(store.blocks[0].block_hash, expected_sequence[0]);
    }

    #[test]
    fn test_published_prefix_hashes_only_unseen_suffix() {
        let sink = Arc::new(MockSink::new());
        let mut mgr = SglangKvManager::new(16, 4, KvEventPublishers::new(Some(sink.clone())), 0);
        let tokens = [1, 2, 3, 4, 5, 6, 7, 8];
        let pages = mgr.cache_mut().page_pool.allocate_pages(2).unwrap();
        let lease = lease_with_hashes(&tokens, 4);

        assert_eq!(
            mgr.publish_stored_hashes(lease.page_hashes_through(4, 4), &pages[..1], 0, &tokens),
            1
        );
        assert_eq!(
            mgr.publish_stored_hashes(lease.page_hashes_through(8, 4), &pages, 0, &tokens),
            1
        );
        assert_eq!(
            mgr.publish_stored_hashes(lease.page_hashes_through(8, 4), &pages, 0, &tokens),
            0
        );

        let events = sink.clone_events();
        assert_eq!(events.len(), 2);
        let KvEventData::Stored(first) = &events[0].data else {
            panic!("expected first stored event");
        };
        let KvEventData::Stored(second) = &events[1].data else {
            panic!("expected suffix stored event");
        };
        assert_eq!(first.blocks.len(), 1);
        assert_eq!(second.blocks.len(), 1);
        assert_eq!(second.parent_hash, Some(first.blocks[0].block_hash));
    }

    #[test]
    fn test_cache_materialization_processes_only_newly_completed_blocks() {
        let sink = Arc::new(MockSink::new());
        let mut mgr = SglangKvManager::new(100, 2, KvEventPublishers::default(), 0);
        let tokens = [1, 2, 3, 4, 5, 6];

        let mut alloc = mgr.allocate_for_request(&tokens[..2]).unwrap();
        mgr.extend_cached_prefix(&tokens[..2], &mut alloc.lease);
        mgr.kv_event_publishers = KvEventPublishers::new(Some(sink.clone()));

        assert!(
            mgr.extend_allocation(&tokens[..4], &mut alloc.lease)
                .is_some()
        );
        mgr.extend_cached_prefix(&tokens[..4], &mut alloc.lease);
        let events = sink.clone_events();
        assert_eq!(events.len(), 1);
        let KvEventData::Stored(first_store) = &events[0].data else {
            panic!("expected first cache event to be Stored");
        };
        assert_eq!(
            first_store.blocks.len(),
            1,
            "first unfinished cache should store only the newly completed block"
        );

        assert!(mgr.extend_allocation(&tokens, &mut alloc.lease).is_some());
        mgr.finish(&tokens, alloc.lease);
        let events = sink.clone_events();
        assert_eq!(events.len(), 2);
        let KvEventData::Stored(final_store) = &events[1].data else {
            panic!("expected final cache event to be Stored");
        };
        assert_eq!(
            final_store.blocks.len(),
            1,
            "finished cache should store only the newly completed block"
        );
    }

    #[test]
    fn test_duplicate_logical_blocks_publish_once_and_remove_once() {
        let sink = Arc::new(MockSink::new());
        let mut mgr = SglangKvManager::new(100, 1, KvEventPublishers::new(Some(sink.clone())), 0);

        let req1 = mgr.allocate_for_request(&[1, 2, 3]).unwrap();
        let req2 = mgr.allocate_for_request(&[1, 2, 3]).unwrap();

        let events = sink.clone_events();
        assert_eq!(events.len(), 1);
        let KvEventData::Stored(store) = &events[0].data else {
            panic!("expected stored event");
        };
        assert_eq!(store.blocks.len(), 3);

        mgr.free_pages(&req1.lease.pages);
        assert_eq!(sink.event_count(), 1);

        mgr.free_pages(&req2.lease.pages);
        let events = sink.clone_events();
        assert_eq!(events.len(), 2);
        let KvEventData::Removed { block_hashes } = &events[1].data else {
            panic!("expected removed event");
        };
        assert_eq!(block_hashes.len(), 3);
    }

    #[test]
    #[should_panic(expected = "insert continuation anchor")]
    fn invalid_canonical_path_is_fatal() {
        let mut mgr = SglangKvManager::new(8, 4, KvEventPublishers::default(), 0);
        let mut pages = mgr.cache_mut().page_pool.allocate_pages(1).unwrap();
        let root = mgr.cache().root();
        let page_hashes = compute_block_hash_for_seq(&[1, 2, 3, 4], 4);

        mgr.cache_unfinished_hashes(page_hashes.into(), &mut pages, root, 4, &[1, 2, 3, 4]);
    }

    #[test]
    fn cache_unfinished_rejects_invalid_range_before_publishing() {
        let sink = Arc::new(MockSink::new());
        let mut mgr = SglangKvManager::new(8, 4, KvEventPublishers::new(Some(sink.clone())), 0);
        let tokens = [1, 2, 3, 4];
        let mut alloc = mgr.allocate_for_request(&tokens).unwrap();
        let events_before = sink.event_count();
        let last_node = alloc.lease.last_node();
        let page_hashes = alloc.lease.page_hashes().to_vec();

        let result = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
            mgr.cache_unfinished_hashes(
                page_hashes.into(),
                &mut alloc.lease.pages,
                last_node,
                2,
                &tokens,
            )
        }));

        assert!(result.is_err());
        assert_eq!(sink.event_count(), events_before);
    }

    #[test]
    fn cache_unfinished_rejects_short_page_list_before_publishing() {
        let sink = Arc::new(MockSink::new());
        let mut mgr = SglangKvManager::new(8, 4, KvEventPublishers::new(Some(sink.clone())), 0);
        let tokens = [1, 2, 3, 4, 5, 6, 7, 8];
        let mut alloc = mgr.allocate_for_request(&tokens).unwrap();
        alloc.lease.pages.truncate(1);
        let events_before = sink.event_count();
        let last_node = alloc.lease.last_node();
        let page_hashes = alloc.lease.page_hashes().to_vec();

        let result = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
            mgr.cache_unfinished_hashes(
                page_hashes.into(),
                &mut alloc.lease.pages,
                last_node,
                0,
                &tokens,
            )
        }));

        assert!(result.is_err());
        assert_eq!(sink.event_count(), events_before);
    }

    #[test]
    fn test_allocate_oom() {
        let mut mgr = SglangKvManager::new(3, 1, KvEventPublishers::default(), 0);

        let _r = mgr.allocate_for_request(&[1, 2, 3]).unwrap();
        // Pool is full
        let result = mgr.allocate_for_request(&[4, 5, 6]);
        assert!(result.is_none());
    }

    #[test]
    fn destination_reservation_borrows_prepared_hashes_on_miss_and_oom() {
        for prefix_caching in [false, true] {
            for fits in [false, true] {
                for prompt_len in [512, 8192] {
                    let capacity = if fits { 16384 } else { 8 };
                    let mut mgr = SglangKvManager::new_with_prefix_caching(
                        capacity,
                        4,
                        KvEventPublishers::default(),
                        0,
                        prefix_caching,
                        false,
                    );
                    let prompt = (0..prompt_len).collect::<Vec<_>>();
                    let lease = lease_with_hashes(&prompt, 4);
                    let buffer = lease.page_hashes().as_ptr();
                    PageKey::take_owned_key_atoms();
                    let reservation = mgr.reserve_destination_lease(&lease, prompt.len());
                    assert_eq!(reservation.is_some(), fits);
                    assert_eq!(PageKey::take_owned_key_atoms(), 0);
                    assert_eq!(lease.page_hashes().as_ptr(), buffer);
                    assert_eq!(Arc::strong_count(&lease.page_hashes), 1);
                    if let Some(reservation) = reservation {
                        assert_eq!(reservation.prefix_len, 0);
                        mgr.cancel_destination(reservation);
                    }
                    assert_eq!(mgr.cache().available_tokens(), capacity);
                    assert_eq!(mgr.cache().protected_size(), 0);
                }
            }
        }
    }

    #[test]
    fn destination_reservation_bounds_prepared_hashes_to_prompt_length() {
        let mut mgr = SglangKvManager::new(64, 4, KvEventPublishers::default(), 0);
        let tokens = (0..16).collect::<Vec<_>>();
        let alloc = mgr.allocate_for_request(&tokens).unwrap();
        mgr.finish(&tokens, alloc.lease);
        let lease = lease_with_hashes(&tokens, 4);
        let reservation = mgr.reserve_destination_lease(&lease, 8).unwrap();
        assert_eq!(reservation.prefix_len, 8);
        assert_eq!(reservation.pages().len(), 2);
        mgr.cancel_destination(reservation);
        mgr.evict(64);
        assert_eq!(mgr.cache().available_tokens(), 64);
    }

    #[test]
    fn cold_admission_reuses_prepared_lease_hashes() {
        for prompt_len in [512, 8192] {
            let mut mgr = SglangKvManager::new(16384, 4, KvEventPublishers::default(), 0);
            let prompt = (0..prompt_len).collect::<Vec<_>>();
            let mut lease = lease_with_hashes(&prompt, 4);
            let buffer = lease.page_hashes().as_ptr();
            PageKey::take_owned_key_atoms();

            assert_eq!(
                mgr.allocate_for_request_lease_capped(&prompt, &mut lease, prompt.len() - 1),
                Some(0)
            );
            assert_eq!(PageKey::take_owned_key_atoms(), 0);
            assert_eq!(lease.page_hashes().as_ptr(), buffer);
            assert_eq!(Arc::strong_count(&lease.page_hashes), 1);
            assert_eq!(lease.pages().len(), prompt.len() / 4);
            assert_eq!(mgr.cache().protected_size(), 0);
            assert!(mgr.abort(lease));
            assert_eq!(mgr.cache().available_tokens(), 16384);
        }
    }

    #[test]
    fn allocation_match_is_capped_like_sglang() {
        // A fully cached five-token prompt admitted with SGLang's `input_len - 1` cap reuses four
        // tokens and owns a fresh slot for the fifth: physical ownership and `cached_tokens`
        // honour the same cap, not just the prefill accounting.
        let mut mgr = SglangKvManager::new(64, 1, KvEventPublishers::default(), 0);
        let prompt: Vec<u32> = (1..=5).collect();
        let cached = mgr.allocate_for_request(&prompt).unwrap();
        mgr.finish(&prompt, cached.lease);
        let available_before = mgr.cache().available_tokens();

        let mut lease = RadixRequestLease::default();
        let prefix_len = mgr
            .allocate_for_request_lease_capped(&prompt, &mut lease, prompt.len() - 1)
            .unwrap();
        assert_eq!(prefix_len, 4);
        assert_eq!(lease.cached_tokens(), 4);
        assert_eq!(lease.len(), 5);
        assert_eq!(lease.pages().len(), 5);
        assert_eq!(mgr.cache().protected_size(), 4);
        assert_eq!(available_before - mgr.cache().available_tokens(), 1);
        assert!(mgr.abort(lease));
    }

    #[test]
    fn chunked_continuation_extends_own_pages_without_rematching() {
        // SGLang never re-matches a chunked continuation against the tree, even when another
        // request has since cached a longer prefix: the continuation extends its own pages.
        let mut mgr = SglangKvManager::new(64, 1, KvEventPublishers::default(), 0);
        let a: Vec<u32> = (1..=8).collect();
        let alloc_a = mgr.allocate_for_request(&a).unwrap();
        mgr.finish(&a, alloc_a.lease);

        let b: Vec<u32> = (1..=10).collect();
        let mut alloc_b = mgr.allocate_for_request(&b[..4]).unwrap();
        assert_eq!(alloc_b.prefix_len, 4);
        mgr.extend_cached_prefix(&b[..4], &mut alloc_b.lease);
        let available_before = mgr.cache().available_tokens();

        let prefix_len = mgr
            .extend_allocation(&b, &mut alloc_b.lease)
            .expect("extension fits");
        assert_eq!(prefix_len, 4, "continuation keeps the owned prefix");
        assert_eq!(alloc_b.lease.len(), 10);
        assert_eq!(
            available_before - mgr.cache().available_tokens(),
            6,
            "the six remaining tokens are newly allocated"
        );
        assert!(mgr.abort(alloc_b.lease));
    }

    #[test]
    fn test_chunked_prefill_parent_hash() {
        let sink = Arc::new(MockSink::new());
        let mut mgr = SglangKvManager::new(32, 1, KvEventPublishers::new(Some(sink.clone())), 0);
        let tokens = [11, 22, 33, 44, 55, 66];
        let chunk1_len = 3;
        let chunk2_len = 6;

        let mut alloc1 = mgr.allocate_for_request(&tokens[..chunk1_len]).unwrap();
        mgr.extend_cached_prefix(&tokens[..chunk1_len], &mut alloc1.lease);

        let alloc2 = mgr.allocate_for_request(&tokens[..chunk2_len]).unwrap();
        assert!(mgr.abort(alloc1.lease));

        let events = sink.events.lock().unwrap();
        assert_eq!(events.len(), 2, "expected two stored events");

        let KvEventData::Stored(store1) = &events[0].data else {
            panic!("expected first event to be Stored");
        };
        let KvEventData::Stored(store2) = &events[1].data else {
            panic!("expected second event to be Stored");
        };

        assert!(
            store1.parent_hash.is_none(),
            "first chunk should start from the root"
        );

        let last_block_hash = store1
            .blocks
            .last()
            .expect("first chunk should store at least one block")
            .block_hash;
        assert_eq!(
            store2.parent_hash,
            Some(last_block_hash),
            "second chunk should chain from the last block of chunk 1"
        );
        assert_eq!(
            store2.blocks.len(),
            chunk2_len - chunk1_len,
            "second chunk should only emit new blocks"
        );
        assert_eq!(
            alloc2.prefix_len, chunk1_len,
            "second chunk should reuse the cached partial prefix"
        );
    }
}
