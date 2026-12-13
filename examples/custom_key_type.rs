//! Custom key types: implement ToBytes/FromBytes to use your own struct as a key,
//! then use entries()/keys()/values() and iteration helpers.
//!
//! Run with: cargo run --example custom_key_type

use astrie::{ASTrie, FromBytes, ToBytes};

#[derive(Clone, Ord, PartialOrd, Eq, PartialEq, Debug)]
struct OrderId {
    region: u16,
    sequence: u64,
}

impl ToBytes for OrderId {
    fn to_bytes(&self) -> Vec<u8> {
        let mut bytes = Vec::with_capacity(10);
        bytes.extend_from_slice(&self.region.to_be_bytes());
        bytes.extend_from_slice(&self.sequence.to_be_bytes());
        bytes
    }
}

impl FromBytes for OrderId {
    fn from_bytes(bytes: &[u8]) -> Option<Self> {
        if bytes.len() != 10 {
            return None;
        }
        Some(OrderId {
            region: u16::from_be_bytes(bytes[0..2].try_into().ok()?),
            sequence: u64::from_be_bytes(bytes[2..10].try_into().ok()?),
        })
    }
}

fn main() {
    let orders: ASTrie<OrderId, &str> = ASTrie::new();

    orders.insert(
        OrderId {
            region: 1,
            sequence: 1001,
        },
        "pending",
    );
    orders.insert(
        OrderId {
            region: 1,
            sequence: 1002,
        },
        "shipped",
    );
    orders.insert(
        OrderId {
            region: 2,
            sequence: 1,
        },
        "pending",
    );

    println!("all orders, sorted by (region, sequence):");
    for (order_id, status) in orders.entries() {
        println!("  {order_id:?} -> {status}");
    }

    println!("region 1 orders only:");
    let region_start = OrderId {
        region: 1,
        sequence: 0,
    };
    let region_end = OrderId {
        region: 1,
        sequence: u64::MAX,
    };
    for (order_id, status) in orders.range(&region_start, &region_end) {
        println!("  {order_id:?} -> {status}");
    }

    // Build a second trie directly from an iterator
    let archive: ASTrie<OrderId, &str> = orders
        .entries()
        .into_iter()
        .filter(|(_, status)| *status == "shipped")
        .collect();
    println!("archived (shipped) orders: {}", archive.len());
}
