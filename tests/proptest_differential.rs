//! Differential property tests: random sequences of operations are applied to both
//! an `ASTrie` and a reference `std::collections::BTreeMap`, then compared for equivalence.
//! This exercises the adaptive trie<->B+tree conversion machinery against randomized,
//! shared-prefix-heavy key distributions that unit tests don't naturally cover.

use astrie::ASTrie;
use proptest::prelude::*;
use std::collections::BTreeMap;

#[derive(Debug, Clone)]
enum Op {
    Insert(String, i32),
    Update(String, i32),
    Delete(String),
    Get(String),
    ContainsKey(String),
    Range(String, String),
}

/// Small alphabet and lengths up to 16 bytes so shared prefixes (and prefixes longer
/// than the trie's depth threshold) occur often, exercising adaptive conversion.
fn key_strategy() -> impl Strategy<Value = String> {
    "[a-c]{1,16}"
}

fn op_strategy() -> impl Strategy<Value = Op> {
    prop_oneof![
        (key_strategy(), any::<i32>()).prop_map(|(k, v)| Op::Insert(k, v)),
        (key_strategy(), any::<i32>()).prop_map(|(k, v)| Op::Update(k, v)),
        key_strategy().prop_map(Op::Delete),
        key_strategy().prop_map(Op::Get),
        key_strategy().prop_map(Op::ContainsKey),
        (key_strategy(), key_strategy()).prop_map(|(a, b)| if a <= b {
            Op::Range(a, b)
        } else {
            Op::Range(b, a)
        }),
    ]
}

proptest! {
    #[test]
    fn differential_matches_btreemap(ops in prop::collection::vec(op_strategy(), 0..200)) {
        let trie: ASTrie<String, i32> = ASTrie::new();
        let mut reference: BTreeMap<String, i32> = BTreeMap::new();

        for op in ops {
            match op {
                Op::Insert(k, v) => {
                    let expected = reference.insert(k.clone(), v);
                    let actual = trie.insert(k, v);
                    prop_assert_eq!(actual, expected);
                }
                Op::Update(k, v) => {
                    // Contract: only replaces an existing key's value; no-op otherwise.
                    let expected = if reference.contains_key(&k) {
                        reference.insert(k.clone(), v)
                    } else {
                        None
                    };
                    let actual = trie.update(&k, v);
                    prop_assert_eq!(actual, expected);
                }
                Op::Delete(k) => {
                    let expected = reference.remove(&k);
                    let actual = trie.delete(&k);
                    prop_assert_eq!(actual, expected);
                }
                Op::Get(k) => {
                    let expected = reference.get(&k).copied();
                    let actual = trie.get(&k);
                    prop_assert_eq!(actual, expected);
                }
                Op::ContainsKey(k) => {
                    let expected = reference.contains_key(&k);
                    let actual = trie.contains_key(&k);
                    prop_assert_eq!(actual, expected);
                }
                Op::Range(start, end) => {
                    let expected: Vec<(String, i32)> = reference
                        .range(start.clone()..=end.clone())
                        .map(|(k, v)| (k.clone(), *v))
                        .collect();
                    let actual = trie.range(&start, &end);
                    prop_assert_eq!(actual, expected);
                }
            }
        }

        let expected_entries: Vec<(String, i32)> =
            reference.iter().map(|(k, v)| (k.clone(), *v)).collect();
        prop_assert_eq!(trie.entries(), expected_entries);
        prop_assert_eq!(trie.len(), reference.len());
    }
}
