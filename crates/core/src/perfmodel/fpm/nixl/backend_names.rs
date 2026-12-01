// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

use std::collections::{BTreeMap, BTreeSet, VecDeque};

use serde::{Deserialize, Serialize};
use serde_json::Value;

pub(super) fn folded<'a>(names: impl Iterator<Item = &'a String>) -> Vec<String> {
    names
        .map(|s| s.to_ascii_lowercase())
        .collect::<BTreeSet<_>>()
        .into_iter()
        .collect()
}

/// On 0.31 NIXL takes one name per distinct static attention class. The GPU
/// runner uses the same layer getter unless FastPrefill substitutes a wrapper.
/// Group ownership can prove a minimum even when the full static context was lost.
#[derive(Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Deserialize, Serialize)]
pub(super) struct ClassCount {
    pub count: usize,
    pub complete: bool,
}

impl ClassCount {
    pub fn observed(rank: &Value, names: &[String]) -> Option<Self> {
        if names.is_empty()
            || rank
                .pointer("/resolved_config/cache_config/kv_sharing_fast_prefill")?
                .as_bool()?
        {
            return None;
        }
        let groups = rank["attention_groups"].as_array()?;
        let mut layers = BTreeMap::new();
        let mut classes = BTreeSet::new();
        for group in groups {
            let class = group["backend_class"].as_str()?;
            let id = group["kv_cache_group_id"].as_u64()?;
            let group_layers = group["layer_names"].as_array()?;
            if !class.contains('.') || group_layers.is_empty() {
                return None;
            }
            for layer in group_layers {
                let layer = layer.as_str().filter(|s| super::known(s))?;
                if layers.insert(layer, id).is_some() {
                    return None;
                }
            }
            classes.insert(class);
        }
        if classes.len() < names.len() {
            return None;
        }
        for path in ["/cache/groups", "/raw_cache_config/groups"] {
            if let Some(groups) = rank.pointer(path) {
                let mut physical = BTreeMap::new();
                for (id, group) in groups.as_array()?.iter().enumerate() {
                    for layer in group["layer_names"].as_array()? {
                        if physical.insert(layer.as_str()?, id as u64).is_some() {
                            return None;
                        }
                    }
                }
                if physical != layers {
                    return None;
                }
            }
        }
        // NIXL inspects all attention layers in static_forward_context, including
        // layers outside the physical cache. A complete static inventory bounds
        // the count above. Physical group membership alone only bounds it below.
        let context = rank
            .pointer("/resolved_config/compilation_config/static_forward_context")
            .and_then(Value::as_object);
        if context.is_some_and(|ctx| layers.keys().any(|name| !ctx.contains_key(*name))) {
            return None;
        }
        let complete = context.is_some_and(|ctx| ctx.len() == layers.len());
        (complete || classes.len() > names.len()).then_some(Self {
            count: classes.len(),
            complete,
        })
    }
}

/// The oldest anonymous projection retained only the union of several workers' folded names.
#[derive(Clone, Copy, PartialEq, Eq, PartialOrd, Ord)]
pub(super) struct Key<'a> {
    pub names: &'a [String],
    pub exact: bool,
    pub subset: bool,
    // None uses the distinct-name rule of 0.32 and 0.33.
    pub classes: Option<ClassCount>,
}

impl Key<'_> {
    pub fn fixed(&self) -> bool {
        self.exact
            && self.classes.is_none_or(|n| {
                n.complete && (n.count == self.names.len() || self.names.len() == 1)
            })
    }

    fn wire_names(&self) -> impl Iterator<Item = &str> {
        let count = self.classes.map_or(self.names.len(), |n| n.count);
        self.names.iter().cycle().take(count).map(String::as_str)
    }

    fn wire_bytes(&self) -> impl Iterator<Item = u8> {
        self.wire_names()
            .flat_map(|n| n.bytes().chain(std::iter::once(b',')))
    }

    pub fn overlaps(&self, other: &Self) -> bool {
        if self.fixed() && other.fixed() {
            // Compare joined bytes, since display names can themselves contain commas.
            if let ([a], [b]) = (self.names, other.names) {
                let length = |k: &Self| {
                    (k.names[0].len() as u128 + 1) * k.classes.map_or(1, |n| n.count) as u128
                };
                // Repeated strings of equal length match exactly when their periods commute.
                return length(self) == length(other) && format!("{a},{b}") == format!("{b},{a}");
            }
            return self.wire_bytes().eq(other.wire_bytes());
        }
        let case_known = self.exact && other.exact;
        let components = |names: &[String]| {
            names
                .iter()
                .flat_map(|n| {
                    n.split(',').map(|s| {
                        if case_known {
                            s.to_owned()
                        } else {
                            s.to_ascii_lowercase()
                        }
                    })
                })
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
        if !possible {
            return false;
        }
        let same_count_possible = |a: &Self, b: &Self| {
            // Only an exact wire or a verified complete class inventory sets an upper bound.
            let max = if a.fixed() {
                Some(a.classes.map_or(a.names.len(), |n| n.count))
            } else {
                a.classes.filter(|n| n.complete).map(|n| n.count)
            };
            let min = b
                .classes
                .map_or(if b.subset { 1 } else { b.names.len() }, |n| n.count);
            max.is_none_or(|upper| upper >= min)
        };
        if !self
            .names
            .iter()
            .chain(other.names)
            .any(|n| n.contains(','))
        {
            return same_count_possible(self, other) && same_count_possible(other, self);
        }
        if self.names == other.names
            && same_count_possible(self, other)
            && same_count_possible(other, self)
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
    count: usize,
}

impl Prefix {
    fn complete(&self, key: &Key) -> bool {
        !self.wire.is_empty()
            && (key.fixed() || key.subset || self.used.count_ones() as usize == key.names.len())
            && key.classes.is_none_or(|n| self.count >= n.count)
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
        (!k.fixed() && k.names.len() > 64)
            || k.classes.is_some_and(|n| {
                n.count > MAX_WIRE
                    || k.names.len() == 1 && n.count.saturating_mul(k.names[0].len() + 1) > MAX_WIRE
            })
            || k.names.iter().map(String::len).sum::<usize>() + k.names.len() > MAX_WIRE
    }) {
        return true;
    }
    let fixed = |k: &Key| {
        if k.fixed() {
            Prefix {
                wire: k.wire_names().collect::<Vec<_>>().join(","),
                count: k.classes.map_or(k.names.len(), |n| n.count),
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
        let i = if left.fixed() || !right.fixed() && parts[1].wire.len() < parts[0].wire.len() {
            1
        } else {
            0
        };
        let current = &parts[i];
        let peer = &parts[1 - i];
        let start = current.wire.len() + usize::from(!current.wire.is_empty());
        if keys[i]
            .classes
            .is_some_and(|n| n.complete && current.count >= n.count)
            || keys[1 - i].fixed() && start >= peer.wire.len()
        {
            continue;
        }
        for (id, name) in keys[i].names.iter().enumerate() {
            steps += 1;
            if steps > 8192 {
                return true;
            }
            let fixed_peer = keys[1 - i].fixed();
            let case_known = keys.iter().all(|k| k.exact);
            let folded;
            let candidate = if fixed_peer {
                let Some(actual) = peer.wire.get(start..start + name.len()).filter(|s| {
                    if keys[i].exact {
                        *s == name
                    } else {
                        s.eq_ignore_ascii_case(name)
                    }
                }) else {
                    continue;
                };
                actual
            } else if case_known {
                name
            } else {
                folded = name.to_ascii_lowercase();
                &folded
            };
            if !current.wire.is_empty() {
                let last = &current.wire[current.last..];
                let increasing = if fixed_peer || case_known {
                    last.cmp(candidate)
                } else {
                    last.to_ascii_uppercase().as_str().cmp(candidate)
                };
                if increasing.is_gt() || increasing.is_eq() && keys[i].classes.is_none() {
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
            next.count += 1;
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
            classes: None,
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
            classes: None,
        };
        assert!(key(&left).overlaps(&key(&right)));
    }
}
