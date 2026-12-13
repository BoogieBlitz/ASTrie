//! Concurrent access: ASTrie uses fine-grained per-node locking, so independent
//! branches of the structure can be read and written from multiple threads at once.
//!
//! Run with: cargo run --example concurrent_access

use astrie::ASTrie;
use std::sync::Arc;
use std::thread;

fn main() {
    let counters: Arc<ASTrie<String, u64>> = Arc::new(ASTrie::new());

    let mut handles = Vec::new();
    for worker_id in 0..8 {
        let counters = Arc::clone(&counters);
        // Each thread only touches its own key, so read-then-insert is race-free here;
        // concurrent read-modify-write on the *same* key still needs external synchronization.
        handles.push(thread::spawn(move || {
            let key = format!("worker-{worker_id}");
            for _ in 0..1000 {
                let current = counters.get(&key).unwrap_or(0);
                counters.insert(key.clone(), current + 1);
            }
        }));
    }

    for handle in handles {
        handle.join().unwrap();
    }

    println!("Total counters tracked: {}", counters.len());
    for (key, value) in counters.entries() {
        println!("  {key} = {value}");
    }
}
