use astrie::ASTrie;
use criterion::{criterion_group, criterion_main, BenchmarkId, Criterion};
use std::collections::{BTreeMap, HashMap};
use std::hint::black_box;

fn sample_keys(n: usize) -> Vec<String> {
    (0..n).map(|i| format!("key{:08}", i)).collect()
}

fn bench_insert(c: &mut Criterion) {
    let mut group = c.benchmark_group("insert");
    for size in [100usize, 1_000, 10_000] {
        let keys = sample_keys(size);

        group.bench_with_input(BenchmarkId::new("ASTrie", size), &keys, |b, keys| {
            b.iter(|| {
                let trie = ASTrie::<String, usize>::new();
                for (i, key) in keys.iter().enumerate() {
                    trie.insert(key.clone(), i);
                }
                black_box(&trie);
            });
        });

        group.bench_with_input(BenchmarkId::new("BTreeMap", size), &keys, |b, keys| {
            b.iter(|| {
                let mut map = BTreeMap::new();
                for (i, key) in keys.iter().enumerate() {
                    map.insert(key.clone(), i);
                }
                black_box(&map);
            });
        });

        group.bench_with_input(BenchmarkId::new("HashMap", size), &keys, |b, keys| {
            b.iter(|| {
                let mut map = HashMap::new();
                for (i, key) in keys.iter().enumerate() {
                    map.insert(key.clone(), i);
                }
                black_box(&map);
            });
        });
    }
    group.finish();
}

fn bench_get(c: &mut Criterion) {
    let mut group = c.benchmark_group("get");
    for size in [100usize, 1_000, 10_000] {
        let keys = sample_keys(size);

        let trie = ASTrie::<String, usize>::new();
        let mut btree = BTreeMap::new();
        let mut hash = HashMap::new();
        for (i, key) in keys.iter().enumerate() {
            trie.insert(key.clone(), i);
            btree.insert(key.clone(), i);
            hash.insert(key.clone(), i);
        }

        group.bench_with_input(BenchmarkId::new("ASTrie", size), &keys, |b, keys| {
            b.iter(|| {
                for key in keys {
                    black_box(trie.get(key));
                }
            });
        });

        group.bench_with_input(BenchmarkId::new("BTreeMap", size), &keys, |b, keys| {
            b.iter(|| {
                for key in keys {
                    black_box(btree.get(key));
                }
            });
        });

        group.bench_with_input(BenchmarkId::new("HashMap", size), &keys, |b, keys| {
            b.iter(|| {
                for key in keys {
                    black_box(hash.get(key));
                }
            });
        });
    }
    group.finish();
}

fn bench_range(c: &mut Criterion) {
    let mut group = c.benchmark_group("range");
    for size in [1_000usize, 10_000] {
        let keys = sample_keys(size);
        let start = keys[size / 4].clone();
        let end = keys[size / 2].clone();

        let trie = ASTrie::<String, usize>::new();
        let mut btree = BTreeMap::new();
        for (i, key) in keys.iter().enumerate() {
            trie.insert(key.clone(), i);
            btree.insert(key.clone(), i);
        }

        group.bench_with_input(BenchmarkId::new("ASTrie", size), &size, |b, _| {
            b.iter(|| black_box(trie.range(&start, &end)));
        });

        group.bench_with_input(BenchmarkId::new("BTreeMap", size), &size, |b, _| {
            b.iter(|| {
                let range: Vec<_> = btree.range(start.clone()..=end.clone()).collect();
                black_box(range);
            });
        });
    }
    group.finish();
}

criterion_group!(benches, bench_insert, bench_get, bench_range);
criterion_main!(benches);
