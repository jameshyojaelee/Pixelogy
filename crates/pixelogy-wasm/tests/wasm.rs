#![cfg(target_arch = "wasm32")]
#![forbid(unsafe_code)]

use js_sys::{Uint16Array, Uint8Array};
use pixelogy_codecs::encode_tiff_u16;
use pixelogy_wasm::{
    compute_bytes_provenance_json, compute_fixture_parity_digest_json, compute_histogram_u16_json,
    decode_bytes_wasm, detect_saturation_u16_json, generate_fixture_wasm, list_fixtures_json,
    run_colocalization_json, run_reviewer2_audit_json, run_segmentation_wasm, sniff_format_json,
};
use wasm_bindgen::JsCast;
use wasm_bindgen_test::*;

wasm_bindgen_test_configure!(run_in_browser);

#[wasm_bindgen_test]
fn wasm_lists_and_generates_all_five_fixtures_without_base64() {
    let list_json = list_fixtures_json().expect("list_fixtures_json");
    let descriptors: Vec<serde_json::Value> = serde_json::from_str(&list_json).expect("parse list");
    assert_eq!(descriptors.len(), 5);

    for desc in &descriptors {
        let id = desc["id"].as_str().expect("fixture id");
        let fx = generate_fixture_wasm(id).expect("generate_fixture_wasm");
        assert!(fx.plane_count() >= 1);

        let prov: serde_json::Value =
            serde_json::from_str(&fx.provenance_json().expect("prov")).expect("parse prov");
        let sha = prov["sha256"].as_str().expect("sha256");
        assert_eq!(sha.len(), 64);

        let pixels = fx.plane_pixels(0).expect("plane_pixels(0)");
        assert!(
            pixels.is_instance_of::<Uint16Array>() || pixels.is_instance_of::<Uint8Array>(),
            "expected native TypedArray without base64 for {id}"
        );
    }

    // Run full parity digest on dna_gel_digest_v1 inside headless Chrome WASM
    let digest_json = compute_fixture_parity_digest_json("dna_gel_digest_v1")
        .expect("compute_fixture_parity_digest_json");
    let digest: serde_json::Value = serde_json::from_str(&digest_json).expect("parse digest");
    assert_eq!(
        digest["descriptor"]["id"].as_str(),
        Some("dna_gel_digest_v1")
    );
    assert_eq!(
        digest["provenance"]["sha256"].as_str().map(str::len),
        Some(64)
    );
}

#[wasm_bindgen_test]
fn wasm_sniff_decode_tiff_and_compute_metrics() {
    let pixels: Vec<u16> = (0..64 * 64).map(|i| ((i * 17) % 65536) as u16).collect();
    let tiff_bytes =
        encode_tiff_u16(64, 64, 1, &pixels, Some("Pixelogy WASM test")).expect("encode_tiff_u16");

    let sniff_json = sniff_format_json(&tiff_bytes, Some("test.tif".into())).expect("sniff");
    let sniff: serde_json::Value = serde_json::from_str(&sniff_json).expect("parse sniff");
    assert_eq!(sniff["format"].as_str(), Some("tiff"));

    let decoded = decode_bytes_wasm(&tiff_bytes, Some("test.tif".into())).expect("decode");
    assert_eq!(decoded.plane_count(), 1);
    let arr: Uint16Array = decoded
        .plane_pixels(0)
        .expect("plane_pixels")
        .dyn_into()
        .expect("Uint16Array");
    assert_eq!(arr.length(), 64 * 64);
    assert_eq!(arr.get_index(0), pixels[0]);
    assert_eq!(arr.get_index(123), pixels[123]);

    let hist_json = compute_histogram_u16_json(&pixels, 64).expect("histogram");
    let hist: serde_json::Value = serde_json::from_str(&hist_json).expect("parse hist");
    assert_eq!(hist["count"].as_u64(), Some(4096));

    let sat_json = detect_saturation_u16_json(&pixels, 64, 64, 16).expect("saturation");
    let sat: serde_json::Value = serde_json::from_str(&sat_json).expect("parse sat");
    assert!(sat["detector_ceiling"].as_f64().unwrap_or(0.0) > 0.0);

    let prov_json = compute_bytes_provenance_json(&tiff_bytes).expect("bytes prov");
    let prov: serde_json::Value = serde_json::from_str(&prov_json).expect("parse bytes prov");
    assert_eq!(prov["byte_len"].as_u64(), Some(tiff_bytes.len() as u64));

    // Colocalization sanity check
    let a: Vec<f64> = (0..32 * 32).map(|i| (i % 64) as f64 + 10.0).collect();
    let coloc_json = run_colocalization_json(&a, &a, 32, 32, None, None).expect("coloc");
    let coloc: serde_json::Value = serde_json::from_str(&coloc_json).expect("parse coloc");
    assert!((coloc["pearson_r"].as_f64().unwrap() - 1.0).abs() < 1e-9);

    // Segmentation sanity check
    let mut nuc = vec![0.0_f64; 64 * 64];
    for y in 20..36 {
        for x in 20..36 {
            nuc[y * 64 + x] = 5000.0;
        }
    }
    let seg = run_segmentation_wasm(&nuc, 64, 64, None).expect("segmentation");
    assert!(seg.object_count() >= 1);
    assert_eq!(seg.nuclei_labels_u32().length(), 64 * 64);

    // Reviewer #2 audit sanity check
    let audit_input = serde_json::json!({
        "journal_profile": "nature_portfolio",
        "strict_cvd": false,
        "panels": [],
        "technical_spec": null
    });
    let audit_json = run_reviewer2_audit_json(&audit_input.to_string()).expect("audit");
    let audit: serde_json::Value = serde_json::from_str(&audit_json).expect("parse audit");
    assert_eq!(audit["error_count"].as_u64(), Some(0));
}
