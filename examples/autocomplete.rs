//! Auto-complete: use a range query bounded by a prefix to find every word
//! that starts with it, exploiting the trie's fast prefix locality.
//!
//! Run with: cargo run --example autocomplete

use astrie::ASTrie;

/// Returns [prefix, prefix + one past the highest possible byte] as inclusive range bounds
fn prefix_bounds(prefix: &str) -> (String, String) {
    let mut upper = prefix.to_string();
    upper.push('\u{10FFFF}');
    (prefix.to_string(), upper)
}

fn main() {
    let dictionary: ASTrie<String, u32> = ASTrie::new();

    for (word, frequency) in [
        ("rust", 100),
        ("rusty", 12),
        ("rustic", 8),
        ("ruby", 40),
        ("run", 75),
        ("running", 30),
    ] {
        dictionary.insert(word.to_string(), frequency);
    }

    for query in ["rus", "run", "xyz"] {
        let (start, end) = prefix_bounds(query);
        let mut matches = dictionary.range(&start, &end);
        matches.sort_by_key(|a| std::cmp::Reverse(a.1)); // most frequent first

        println!("Suggestions for '{query}':");
        if matches.is_empty() {
            println!("  (none)");
        }
        for (word, frequency) in matches {
            println!("  {word} ({frequency})");
        }
    }
}
