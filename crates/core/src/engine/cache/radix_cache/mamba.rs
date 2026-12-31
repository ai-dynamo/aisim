// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-FileCopyrightText: Copyright 2023-2026 SGLang Team
// SPDX-License-Identifier: Apache-2.0
// Modified behavioral adaptation of SGLang v0.5.23; see THIRD_PARTY_NOTICES.md.
// Source: https://github.com/sgl-project/sglang/tree/297e54fd105e974cdf401e5b4d20253a22c16f90

//! Hybrid recurrent (Mamba/GDN) states on the SGLang radix tree, after SGLang v0.5.23
//! `mem_cache/unified_cache/components/mamba.py` and `unified_cache/unified_tree_core.py`.
//!
//! A state is valid only at its node's end, so a prefix match ends on the deepest node that
//! holds one. Device states keep their own LRU, apart from the KV leaf LRU:
//! - a match refreshes only the state it ends on (`refresh_lru`, `MATCH_END`), not the path;
//! - an insert sets or refreshes the state at its tail (`commit_insert_component_data`);
//! - a lock pins only its anchor's state (`acquire_component_lock`).
//!
//! With HiCache a node backed up while it holds a device state keeps a host copy. A host copy
//! still ends a match once the device copy is gone, and host-only copies form a host LRU
//! (`evict_component`, `_demote`).

use super::{KvPageId, LocalBlockHash, NodeId, RadixCache};
use rustc_hash::FxHashMap;
use std::collections::BTreeSet;

#[derive(Default)]
pub(super) struct MambaStates {
    clock: u64,
    /// LRU stamp of every device state.
    device: FxHashMap<NodeId, u64>,
    /// Device states no lock pins, least recently used first.
    device_lru: BTreeSet<(u64, NodeId)>,
    /// Lock counts at lock anchors. A node without a state can hold one.
    locks: FxHashMap<NodeId, usize>,
    /// Host copies; `Some(stamp)` once the device copy is gone and the copy is in `host_lru`.
    host: FxHashMap<NodeId, Option<u64>>,
    /// Host-only states, least recently demoted first.
    host_lru: BTreeSet<(u64, NodeId)>,
}

impl MambaStates {
    fn tick(&mut self) -> u64 {
        self.clock += 1;
        self.clock
    }

    /// The device copy is gone; a host copy now stands alone.
    fn demote_host_copy(&mut self, id: NodeId) {
        let stamp = self.clock + 1;
        if let Some(slot) = self.host.get_mut(&id)
            && slot.is_none()
        {
            *slot = Some(stamp);
            self.clock = stamp;
            self.host_lru.insert((stamp, id));
        }
    }
}

/// A prefix match bounded by recurrent states (SGLang `_match_prefix_helper` with the Mamba
/// validator). Lengths are in pages.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub(crate) struct MambaMatch {
    /// The deepest fully matched node that holds a state, and its depth.
    pub(crate) node: Option<NodeId>,
    pub(crate) state_pages: usize,
    /// The device-resident KV prefix.
    pub(crate) device_pages: usize,
    /// The full KV match, device and host (SGLang `full_kv_hit_length`).
    pub(crate) kv_pages: usize,
}

impl RadixCache {
    pub(crate) fn enable_mamba_states(&mut self) {
        self.mamba.get_or_insert_with(Default::default);
    }

    pub(crate) fn mamba_checkpoint_count(&self) -> usize {
        self.mamba.as_ref().map_or(0, |states| states.device.len())
    }

    pub(crate) fn mamba_host_state_count(&self) -> usize {
        self.mamba.as_ref().map_or(0, |states| states.host.len())
    }

    pub(crate) fn has_device_mamba_state(&self, id: NodeId) -> bool {
        self.mamba
            .as_ref()
            .is_some_and(|states| states.device.contains_key(&id))
    }

    pub(crate) fn has_mamba_host_state(&self, id: NodeId) -> bool {
        self.mamba
            .as_ref()
            .is_some_and(|states| states.host.contains_key(&id))
    }

    /// SGLang `create_match_validator`: a device state, or its host copy.
    pub(crate) fn has_mamba_state(&self, id: NodeId) -> bool {
        self.mamba
            .as_ref()
            .is_some_and(|states| states.device.contains_key(&id) || states.host.contains_key(&id))
    }

    pub(crate) fn contains_node(&self, id: NodeId) -> bool {
        self.nodes.contains_key(id)
    }

    fn mamba_locked(&self, id: NodeId) -> bool {
        self.mamba
            .as_ref()
            .is_some_and(|states| states.locks.contains_key(&id))
    }

    pub(super) fn lock_mamba_state(&mut self, id: NodeId) {
        if id == self.root {
            return;
        }
        let Some(states) = &mut self.mamba else {
            return;
        };
        let count = states.locks.entry(id).or_insert(0);
        *count += 1;
        if *count == 1
            && let Some(&stamp) = states.device.get(&id)
        {
            states.device_lru.remove(&(stamp, id));
        }
    }

    pub(super) fn unlock_mamba_state(&mut self, id: NodeId) {
        let Some(states) = &mut self.mamba else {
            return;
        };
        let Some(count) = states.locks.get_mut(&id) else {
            return;
        };
        *count -= 1;
        if *count == 0 {
            states.locks.remove(&id);
            if let Some(&stamp) = states.device.get(&id) {
                states.device_lru.insert((stamp, id));
            }
        }
    }

    /// Set the state at `id`'s end, or refresh it if present (SGLang
    /// `commit_insert_component_data`). Returns whether the state is new.
    pub(crate) fn mark_mamba_checkpoint(&mut self, id: NodeId) -> bool {
        if id == self.root {
            return false;
        }
        let locked = self.mamba_locked(id);
        let states = self.mamba.as_mut().expect("Mamba states are enabled");
        let stamp = states.tick();
        let previous = states.device.insert(id, stamp);
        if !locked {
            if let Some(previous) = previous {
                states.device_lru.remove(&(previous, id));
            }
            states.device_lru.insert((stamp, id));
        }
        if previous.is_some() {
            return false;
        }
        // A host copy beside a device copy is not host-only.
        if let Some(slot) = states.host.get_mut(&id)
            && let Some(host_stamp) = slot.take()
        {
            states.host_lru.remove(&(host_stamp, id));
        }
        true
    }

    /// SGLang `MambaComponent.refresh_lru(MATCH_END)`: only the state a match uses.
    pub(crate) fn touch_mamba_state(&mut self, id: NodeId) {
        let locked = self.mamba_locked(id);
        let Some(states) = &mut self.mamba else {
            return;
        };
        if !states.device.contains_key(&id) {
            return;
        }
        let stamp = states.tick();
        let previous = states
            .device
            .insert(id, stamp)
            .expect("touched state exists");
        if !locked {
            states.device_lru.remove(&(previous, id));
            states.device_lru.insert((stamp, id));
        }
    }

    /// The least recently used unpinned device state not in `skipped`
    /// (SGLang `get_lru_no_lock`).
    pub(crate) fn mamba_lru_victim(&self, skipped: &[NodeId]) -> Option<NodeId> {
        self.mamba
            .as_ref()?
            .device_lru
            .iter()
            .map(|&(_, id)| id)
            .find(|id| !skipped.contains(id))
    }

    /// Free a device state but keep the node's KV (SGLang's internal-node tombstone). A host
    /// copy stays and joins the host LRU.
    pub(crate) fn drop_mamba_state(&mut self, id: NodeId) {
        let Some(states) = &mut self.mamba else {
            return;
        };
        let Some(stamp) = states.device.remove(&id) else {
            return;
        };
        states.device_lru.remove(&(stamp, id));
        states.demote_host_copy(id);
    }

    /// The node left the tree or its end moved: both copies are gone.
    pub(super) fn forget_mamba_node(&mut self, id: NodeId) {
        let Some(states) = &mut self.mamba else {
            return;
        };
        if let Some(stamp) = states.device.remove(&id) {
            states.device_lru.remove(&(stamp, id));
        }
        if let Some(Some(stamp)) = states.host.remove(&id) {
            states.host_lru.remove(&(stamp, id));
        }
        debug_assert!(
            !states.locks.contains_key(&id),
            "a locked node cannot leave the tree"
        );
    }

    /// Record the host copy a backup of `id` makes of its device state.
    pub(crate) fn set_mamba_host_state(&mut self, id: NodeId) {
        let on_device = self.has_device_mamba_state(id);
        let states = self.mamba.as_mut().expect("Mamba states are enabled");
        states.host.entry(id).or_insert(None);
        if !on_device {
            states.demote_host_copy(id);
        }
    }

    /// The least recently demoted host-only state pinned by neither a load nor a Mamba match
    /// (SGLang `get_lru_no_host_lock`).
    pub(crate) fn mamba_host_victim(&self) -> Option<NodeId> {
        self.mamba
            .as_ref()?
            .host_lru
            .iter()
            .map(|&(_, id)| id)
            .find(|&id| !self.host_locked(id) && !self.mamba_locked(id))
    }

    /// Free a host copy but keep the node (SGLang's host tombstone).
    pub(crate) fn drop_mamba_host_state(&mut self, id: NodeId) {
        let Some(states) = &mut self.mamba else {
            return;
        };
        if let Some(Some(stamp)) = states.host.remove(&id) {
            states.host_lru.remove(&(stamp, id));
        }
    }

    /// SGLang `--mamba-max-states-per-path` (`_evict_excess_path_states`): after `tail` gains
    /// a state, free the shallowest device states on its path beyond `cap`. The tail, forks,
    /// leaves and locked states stay, and so does every node's KV.
    pub(crate) fn evict_excess_path_states(&mut self, tail: NodeId, cap: usize) {
        let holders = std::iter::successors(Some(tail), |&id| self.nodes[id].parent)
            .take_while(|&id| id != self.root)
            .filter(|&id| self.has_device_mamba_state(id))
            .collect::<Vec<_>>();
        let mut excess = holders.len().saturating_sub(cap);
        for &id in holders.iter().rev() {
            if excess == 0 || id == tail {
                break;
            }
            if self.mamba_locked(id)
                || self.nodes[id].children.len() != 1
                || self.is_evictable_leaf(id)
            {
                continue;
            }
            self.drop_mamba_state(id);
            excess -= 1;
        }
    }

    /// Walk `page_keys` and stop at the deepest node holding a state. With `through_host`, a
    /// host-backed edge also matches (SGLang's HiCache validators); otherwise only device KV.
    pub(crate) fn mamba_match(
        &self,
        page_keys: &[LocalBlockHash],
        through_host: bool,
    ) -> MambaMatch {
        let mut current = self.root;
        let mut matched = MambaMatch::default();
        let mut host_only = false;
        while matched.kv_pages < page_keys.len() {
            let Some(&child) = self.nodes[current]
                .children
                .get(&page_keys[matched.kv_pages])
            else {
                break;
            };
            let node = &self.nodes[child];
            if node.value.is_empty() {
                if !through_host
                    || self.host_backup(child) != Some(super::hicache::HostBackup::Resident)
                {
                    break;
                }
                host_only = true;
            }
            let common = Self::key_match(&node.key, &page_keys[matched.kv_pages..]);
            matched.kv_pages += common;
            if !host_only {
                matched.device_pages = matched.kv_pages;
            }
            if common != node.key.len() {
                break;
            }
            current = child;
            if self.has_mamba_state(child) {
                matched.node = Some(child);
                matched.state_pages = matched.kv_pages;
            }
        }
        matched
    }

    /// Hybrid reuse needs KV and a recurrent state at the same endpoint. Return the
    /// state-bounded device prefix and the full device KV match, in tokens.
    pub(crate) fn mamba_prefix_match(&self, page_keys: &[LocalBlockHash]) -> (usize, usize) {
        let matched = self.mamba_match(page_keys, false);
        (
            matched.state_pages * self.page_size,
            matched.kv_pages * self.page_size,
        )
    }

    /// Delete an unlocked device leaf whole, KV and state, when the state pool picks it
    /// (SGLang `_delete_unbacked_device_leaf`). Without HiCache only.
    pub(crate) fn evict_device_leaf(&mut self, victim: NodeId) -> Vec<KvPageId> {
        assert!(self.hicache.is_none() && self.belady.is_none());
        assert!(self.is_evictable_leaf(victim));
        self.remove_evictable_leaf(victim);
        self.forget_mamba_node(victim);
        self.forget_swa_boundary(victim);
        let node = self
            .nodes
            .remove(victim)
            .expect("evictable leaf is in the tree");
        self.evictable_size -= node.key.len() * self.page_size;
        self.page_pool.free_pages(&node.value);
        let parent = node.parent.expect("a leaf has a parent");
        self.nodes[parent].children.remove(&node.key[0]);
        if self.is_evictable_leaf(parent) {
            self.insert_evictable_leaf(parent);
        }
        #[cfg(test)]
        self.debug_assert_evictable_index();
        node.value
    }
}
