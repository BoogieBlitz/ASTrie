# Changelog
All notable changes to the ASTrie project will be documented in this file.

The format is based on [Keep a Changelog](https://keepachangelog.com/en/1.0.0/),
and this project adheres to [Semantic Versioning](https://semver.org/spec/v2.0.0.html).

## [Unreleased]

### Added
- `examples/` folder with runnable scenarios: key-value store, IP routing table,
  autocomplete, concurrent access, and custom key types
- `rust-version = "1.88.0"` MSRV pin, enforced by a dedicated CI job
- Differential property tests (`proptest`) comparing `ASTrie` against `BTreeMap` across
  randomized insert/update/delete/get/contains_key/range sequences

### Fixed
- `update()` no longer creates a phantom entry when called on a key that doesn't exist but
  happens to be a byte-prefix of another existing key's still-unconverted trie path (found by
  the new property tests); it's now a correct no-op per its documented contract

## [1.0.0] - 2026-12-13

### Added
- `ASTrie::len()` and `ASTrie::is_empty()`
- `ASTrie::contains_key()` for existence checks without cloning the value
- `ASTrie::entries()`, `ASTrie::keys()`, `ASTrie::values()` for full, sorted snapshots
- `Default`, `Debug`, `IntoIterator for &ASTrie`, `FromIterator<(K, V)>`, and
  `Extend<(K, V)>` implementations
- Criterion benchmarks (`benches/astrie_benchmarks.rs`) comparing insert/get/range against
  `BTreeMap` and `HashMap`
- CI workflow (test, clippy, fmt) and a crates.io publish workflow gated to the `main` branch
- `VERSION` file tracking the released version, kept in sync with `Cargo.toml`

### Fixed
- `ASTrie::len()` and `ASTrie::is_empty()`
- `ASTrie::contains_key()` for existence checks without cloning the value
- `ASTrie::entries()`, `ASTrie::keys()`, `ASTrie::values()` for full, sorted snapshots
- `Default`, `Debug`, `IntoIterator for &ASTrie`, `FromIterator<(K, V)>`, and
  `Extend<(K, V)>` implementations

### Fixed
- `insert` no longer double-counts size when overwriting an existing key
- B+ tree leaf nodes are now rebalanced/merged on underflow after delete (previously only
  internal nodes triggered `merge_btree_nodes`, so leaves could grow sparse indefinitely)
- Lock poisoning from a panicking thread no longer permanently breaks the structure; all
  internal lock acquisitions now recover the poisoned guard instead of panicking or silently
  dropping data
- `range()` no longer silently drops data from subtrees that were adaptively converted to a
  B+ tree (`collect_trie_range` previously only recursed into `Trie` children)
- B+ tree nodes now carry the trie depth they replaced, fixing key/index corruption when a
  node below the real root (the only way conversion ever triggers in practice, since
  `TRIE_DEPTH_THRESHOLD` is never reached by the root itself) converts back to a trie
- Trie-to-B+tree conversion (`convert_to_btree`) now reconstructs full keys using the
  ancestor prefix instead of only the local subtree suffix, which previously corrupted or
  dropped every key converted below the root
- B+ tree occupancy check now compares against `BTREE_MAX_KEYS` instead of `NODE_SIZE`,
  matching the documented intent of the occupancy ratio

### Changed
- `range()`'s internal DFS reuses a single prefix buffer instead of cloning it at every
  trie node, and pre-sizes its result vector using the current element count
- `collect_trie_range`/`collect_btree_range` now take an `Option` bound pair instead of
  required `start`/`end`, so the new unbounded `entries()` shares the same traversal code
  as `range()`
- README's concurrency description corrected: the structure uses fine-grained per-node
  locking (`Arc<RwLock<T>>`), not lock-free atomics as previously stated

### Known limitations
- A B+ tree internal node whose child previously reverted to a trie still reconstructs that
  child's keys from an empty prefix during `range()`, which can misplace results for that
  narrow case. Fixing this robustly requires storing the original key alongside the value in
  `TrieNode` instead of reconstructing it from accumulated path bytes.


## [0.2.0] - 2025-02-10

### Added
- Update functionality for existing key-value pairs
  - In-place value updates for both trie and B+ tree nodes
  - Returns previous value if key existed
  - Thread-safe implementation with proper locking
- Delete functionality for removing key-value pairs
  - Complete key-value pair removal
  - Returns removed value if key existed
  - Automatic node cleanup and merging
  - B+ tree rebalancing after deletion
- New helper methods for B+ tree maintenance
  - `merge_btree_nodes` for handling underflow
  - Node borrowing from siblings
  - Automatic node consolidation
- Comprehensive cleanup utilities
  - Empty node removal
  - Path cleanup after deletion
  - Memory optimization

### Changed
- Improved B+ tree node handling
  - Better sibling borrowing strategy
  - More efficient node merging
  - Optimized parent node updates
- Enhanced thread safety
  - Improved lock handling
  - Better concurrency support
  - Reduced lock contention

### Fixed
- Memory leaks in node deletion
- Lock handling in node merging
- Edge cases in B+ tree rebalancing

## [0.1.0] - 2025-02-01

### Added
- Initial release of ASTrie data structure
- Core insertion functionality
  - Support for both trie and B+ tree nodes
  - Automatic node type conversion
  - Thread-safe insertion
- Get operation implementation
  - Efficient key lookup
  - Support for both node types
  - Thread-safe retrieval
- Range query support
  - Inclusive range queries
  - Ordered result sets
  - Efficient traversal
- Key type abstractions
  - ToBytes trait for key serialization
  - FromBytes trait for key deserialization
  - Support for custom key types
- Thread safety features
  - Read-write locking
  - Atomic operations
  - Concurrent access support
- Node type conversion
  - Trie to B+ tree conversion
  - Adaptive node type selection
  - Performance-based switching

### Testing
- Unit tests for core operations
- Integration tests
- Concurrent operation tests
- Custom type tests
