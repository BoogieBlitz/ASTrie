//! Network routing table: IPv4 addresses stored as u32 keys, with range queries
//! used to find all addresses within a CIDR-style block.
//!
//! Run with: cargo run --example ip_routing_table

use astrie::ASTrie;

fn ipv4_to_u32(a: u8, b: u8, c: u8, d: u8) -> u32 {
    u32::from_be_bytes([a, b, c, d])
}

fn main() {
    let routes: ASTrie<u32, &str> = ASTrie::new();

    routes.insert(ipv4_to_u32(10, 0, 0, 1), "gateway");
    routes.insert(ipv4_to_u32(10, 0, 0, 2), "host-a");
    routes.insert(ipv4_to_u32(10, 0, 0, 3), "host-b");
    routes.insert(ipv4_to_u32(10, 0, 1, 1), "other-subnet");

    // Find every address in the 10.0.0.0/24 block
    let subnet_start = ipv4_to_u32(10, 0, 0, 0);
    let subnet_end = ipv4_to_u32(10, 0, 0, 255);
    let in_subnet = routes.range(&subnet_start, &subnet_end);

    println!("Addresses in 10.0.0.0/24:");
    for (addr, name) in &in_subnet {
        let [a, b, c, d] = addr.to_be_bytes();
        println!("  {a}.{b}.{c}.{d} -> {name}");
    }

    let lookup = ipv4_to_u32(10, 0, 0, 2);
    println!("Lookup 10.0.0.2: {:?}", routes.get(&lookup));
}
