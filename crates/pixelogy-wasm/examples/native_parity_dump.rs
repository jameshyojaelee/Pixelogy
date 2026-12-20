#![forbid(unsafe_code)]

use pixelogy_engine::fixtures::list_fixtures;
use pixelogy_wasm::compute_fixture_parity_digest;

fn main() {
    let mut digests = Vec::new();
    for desc in list_fixtures() {
        let digest = compute_fixture_parity_digest(&desc.id)
            .unwrap_or_else(|e| panic!("failed to compute parity digest for {}: {e}", desc.id));
        digests.push(digest);
    }
    let json = serde_json::to_string_pretty(&digests).expect("serialize parity digests");
    println!("{json}");
}
