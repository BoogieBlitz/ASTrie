//! Basic key-value store: the most common ASTrie use case.
//!
//! Run with: cargo run --example key_value_store

use astrie::ASTrie;

fn main() {
    let store: ASTrie<String, String> = ASTrie::new();

    store.insert("user:1:name".to_string(), "Alice".to_string());
    store.insert("user:1:email".to_string(), "alice@example.com".to_string());
    store.insert("user:2:name".to_string(), "Bob".to_string());
    store.insert("user:2:email".to_string(), "bob@example.com".to_string());

    println!("user:1:name = {:?}", store.get(&"user:1:name".to_string()));
    println!(
        "contains user:2:name: {}",
        store.contains_key(&"user:2:name".to_string())
    );

    // Update in place, returning the previous value
    let previous = store.update(
        &"user:1:email".to_string(),
        "alice@newdomain.com".to_string(),
    );
    println!("previous email: {:?}", previous);

    // Range query: all keys for user 1
    let user1_fields = store.range(&"user:1:".to_string(), &"user:1:~".to_string());
    println!("user 1 fields:");
    for (key, value) in &user1_fields {
        println!("  {key} -> {value}");
    }

    store.delete(&"user:2:email".to_string());
    println!("total entries: {}", store.len());
}
