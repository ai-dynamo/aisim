// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

use std::collections::{BTreeMap, BTreeSet, VecDeque};

pub(super) fn folded<'a>(names: impl Iterator<Item = &'a String>) -> Vec<String> {
    names
        .map(|s| s.to_ascii_lowercase())
        .collect::<BTreeSet<_>>()
        .into_iter()
        .collect()
}

/// The oldest anonymous projection retained only the union of several workers' folded names.
#[derive(Clone, Copy, PartialEq, Eq, PartialOrd, Ord)]
pub(super) struct Key<'a> {
    pub names: &'a [String],
    pub exact: bool,
    pub subset: bool,
}

impl Key<'_> {
    pub fn overlaps(&self, other: &Self) -> bool {
        if self.exact && other.exact {
            return self.names.join(",") == other.names.join(",");
        }
        let components = |names: &[String]| {
            names
                .iter()
                .flat_map(|n| n.split(',').map(str::to_ascii_lowercase))
                .collect::<BTreeSet<_>>()
        };
        let a = components(self.names);
        let b = components(other.names);
        // Membership of each comma-delimited component survives case folding.
        let possible = match (self.subset, other.subset) {
            (true, true) => !a.is_disjoint(&b),
            (true, false) => b.is_subset(&a),
            (false, true) => a.is_subset(&b),
            (false, false) => a == b,
        };
        if !possible
            || !self
                .names
                .iter()
                .chain(other.names)
                .any(|n| n.contains(','))
        {
            return possible;
        }
        if self.names == other.names
            || self.subset && other.subset && self.names.iter().any(|n| other.names.contains(n))
        {
            return true;
        }
        compatible_ends(self, other) && possible_join(self, other)
    }
}

// Removing an independent set of comma-delimited components from either wire
// preserves the order of everything else. Each remaining mandatory component
// group must have a possible common first and last word, however names were cased.
fn compatible_ends(left: &Key, right: &Key) -> bool {
    let lowercase = |k: &Key| {
        k.names
            .iter()
            .map(|n| n.to_ascii_lowercase())
            .collect::<Vec<_>>()
    };
    let a = lowercase(left);
    let b = lowercase(right);
    fn ends(names: &[String], first: bool) -> BTreeSet<&str> {
        names
            .iter()
            .map(|n| {
                let mut parts = n.split(',');
                if first {
                    parts.next().unwrap()
                } else {
                    parts.next_back().unwrap()
                }
            })
            .collect()
    }
    let first = &ends(&a, true) & &ends(&b, true);
    let last = &ends(&a, false) & &ends(&b, false);
    if first.is_empty() || last.is_empty() {
        return false;
    }
    if left.subset || right.subset {
        return true;
    }
    let mut links: BTreeMap<&str, Vec<&str>> = BTreeMap::new();
    for name in a.iter().chain(&b) {
        let mut parts = name.split(',');
        let head = parts.next().unwrap();
        links.entry(head).or_default();
        for part in parts {
            links.entry(head).or_default().push(part);
            links.entry(part).or_default().push(head);
        }
    }
    while let Some((word, mut pending)) = links.pop_first() {
        let mut has_first = first.contains(word);
        let mut has_last = last.contains(word);
        while let Some(next) = pending.pop() {
            if let Some(mut neighbors) = links.remove(next) {
                pending.append(&mut neighbors);
                has_first |= first.contains(next);
                has_last |= last.contains(next);
            }
        }
        if !has_first || !has_last {
            return false;
        }
    }
    true
}

#[derive(Clone, Default)]
struct Prefix {
    wire: String,
    last: usize,
    used: u64,
}

impl Prefix {
    fn complete(&self, key: &Key) -> bool {
        !self.wire.is_empty()
            && (key.exact || key.subset || self.used.count_ones() as usize == key.names.len())
    }
}

// Walk both partitions of the same wire string, extending only its shorter prefix.
// Against an exact peer the substrings give the original spelling and sort order.
// Two lossy peers can only exclude an order when the smallest case spelling of one
// name already sorts after the largest spelling of the next. Case and multiplicity
// were both lost. Keep the match inconclusive when the bounded exclusions run out.
fn possible_join(left: &Key, right: &Key) -> bool {
    let keys = [left, right];
    const MAX_WIRE: usize = 4096;
    if keys.iter().any(|k| {
        (!k.exact && k.names.len() > 64)
            || k.names.iter().map(String::len).sum::<usize>() + k.names.len() > MAX_WIRE
    }) {
        return true;
    }
    let fixed = |k: &Key| {
        if k.exact {
            Prefix {
                wire: k.names.join(","),
                ..Default::default()
            }
        } else {
            Prefix::default()
        }
    };
    let mut pending = VecDeque::from([[fixed(left), fixed(right)]]);
    let mut steps = 0;
    while let Some(parts) = pending.pop_front() {
        if parts[0].wire == parts[1].wire && parts.iter().zip(keys).all(|(p, k)| p.complete(k)) {
            return true;
        }
        let i = if left.exact || !right.exact && parts[1].wire.len() < parts[0].wire.len() {
            1
        } else {
            0
        };
        let current = &parts[i];
        let peer = &parts[1 - i];
        let start = current.wire.len() + usize::from(!current.wire.is_empty());
        if keys[1 - i].exact && start >= peer.wire.len() {
            continue;
        }
        for (id, name) in keys[i].names.iter().enumerate() {
            steps += 1;
            if steps > 8192 {
                return true;
            }
            let fixed_peer = keys[1 - i].exact;
            let candidate = if fixed_peer {
                let Some(actual) = peer
                    .wire
                    .get(start..start + name.len())
                    .filter(|s| s.eq_ignore_ascii_case(name))
                else {
                    continue;
                };
                actual
            } else {
                name
            };
            if !current.wire.is_empty() {
                let last = &current.wire[current.last..];
                if if fixed_peer {
                    last >= candidate
                } else {
                    last.to_ascii_uppercase().as_str() >= candidate
                } {
                    continue;
                }
            }
            let mut next = current.clone();
            if start != 0 {
                next.wire.push(',')
            }
            next.last = start;
            next.wire.push_str(candidate);
            next.used |= 1 << id;
            let (short, long) = if next.wire.len() <= peer.wire.len() {
                (&next.wire, &peer.wire)
            } else {
                (&peer.wire, &next.wire)
            };
            if !short.is_empty()
                && !(short == long
                    || long
                        .strip_prefix(short)
                        .is_some_and(|tail| tail.starts_with(',')))
            {
                continue;
            }
            if next.wire.len() > MAX_WIRE || pending.len() >= 256 {
                return true;
            }
            let mut pair = parts.clone();
            pair[i] = next;
            pending.push_back(pair);
        }
    }
    false
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn complete_historical_compounds_keep_mandatory_component_order() {
        let mut left: Vec<_> = (0..64).map(|i| format!("q{i:02}")).collect();
        left.push("shared,custom".into());
        let mut right = left.clone();
        left.push("kv,index".into());
        right.push("index,kv".into());
        left.sort();
        right.sort();
        let old = |names| Key {
            names,
            exact: false,
            subset: false,
        };
        assert!(!old(&left).overlaps(&old(&right)));
        assert!(old(&left).overlaps(&old(&left)));
    }

    #[test]
    fn a_long_name_can_remain_ambiguous_after_the_original_case_was_lost() {
        let suffix = "z".repeat(50_000);
        let left = [format!("{suffix},v"), "u".into()];
        let right = [format!("u,{suffix}"), "v".into()];
        let key = |names| Key {
            names,
            exact: false,
            subset: false,
        };
        assert!(key(&left).overlaps(&key(&right)));
    }
}
