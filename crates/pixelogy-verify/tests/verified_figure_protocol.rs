//! Comprehensive integration and adversarial tamper tests for `pixelogy-verify`
//! (Verified Figure Protocol / C2PA-for-Science).

use std::collections::BTreeMap;
use std::io::Write;

use flate2::write::ZlibEncoder;
use flate2::{Compression, Crc};
use pixelogy_verify::{
    canonical_signing_payload, crc32_ieee, detect_artifact_format, embed_pdf_receipt,
    embed_png_receipt, embed_svg_receipt, extract_pdf_receipt, extract_png_receipt,
    extract_svg_receipt, hash_bytes_sha256, hash_raw_asset, pdf_pre_trailer_sha256,
    png_pixel_payload_sha256, sign_and_embed_pdf, sign_and_embed_png, sign_and_embed_svg,
    sign_receipt, signing_key_from_seed, svg_canonical_payload_sha256, verify_artifact_bytes,
    verify_receipt, ArtifactFormat, CropRegionPx, LinearLutBound, ManuscriptScannerStatus,
    ManuscriptScannerVerdict, VerificationStatus, VerifiedFigureReceipt, PDF_METADATA_MARKER,
    PNG_ITXT_KEYWORD, PNG_SIGNATURE, SVG_METADATA_ID, VERIFIED_FIGURE_SCHEMA_VERSION,
};

fn demo_signing_key() -> pixelogy_verify::SigningKey {
    signing_key_from_seed([0x42u8; 32])
}

fn build_demo_receipt(pixel_payload_sha256: &str) -> VerifiedFigureReceipt {
    let mut raw_assets = BTreeMap::new();
    raw_assets.insert(
        "raw_blot_ch0.ome.tif".to_string(),
        hash_raw_asset(b"OME-TIFF-RAW-16BIT-PAYLOAD-CH0"),
    );
    raw_assets.insert(
        "raw_dapi_ch1.ome.tif".to_string(),
        hash_raw_asset(b"OME-TIFF-RAW-16BIT-PAYLOAD-CH1"),
    );

    VerifiedFigureReceipt::new(
        "fig_1a_western_blot",
        "0.3.0",
        raw_assets,
        hash_bytes_sha256(b"quant-dag-v1-canonical"),
        hash_bytes_sha256(b"display-dag-v1-canonical"),
        vec![
            LinearLutBound {
                channel: "C0_GAPDH".to_string(),
                min: 350.0,
                max: 35_000.0,
                gamma: 1.0,
            },
            LinearLutBound {
                channel: "C1_pERK".to_string(),
                min: 120.0,
                max: 18_500.0,
                gamma: 1.0,
            },
        ],
        vec![CropRegionPx {
            panel_id: "panel_a".to_string(),
            x: 160,
            y: 200,
            width: 480,
            height: 360,
        }],
        true,
        Some(52.4),
        ManuscriptScannerVerdict {
            status: ManuscriptScannerStatus::Pass,
            scanner_version: "2.0.0".to_string(),
            findings_count: 0,
            summary: Some("0 duplications & 0 splice seams (<0.01 threshold)".to_string()),
        },
        pixel_payload_sha256,
    )
}

fn make_png_chunk(chunk_type: [u8; 4], data: &[u8]) -> Vec<u8> {
    let mut out = Vec::with_capacity(data.len() + 12);
    out.extend_from_slice(&(data.len() as u32).to_be_bytes());
    out.extend_from_slice(&chunk_type);
    out.extend_from_slice(data);
    let crc = crc32_ieee(&[&chunk_type, data]);
    out.extend_from_slice(&crc.to_be_bytes());
    out
}

/// Build a valid 4x4 8-bit RGB PNG split across two `IDAT` chunks plus a `pHYs` chunk.
fn build_valid_test_png() -> Vec<u8> {
    let mut png = Vec::new();
    png.extend_from_slice(&PNG_SIGNATURE);

    // IHDR: width=4, height=4, bit_depth=8, color_type=2 (RGB), comp=0, filter=0, interlace=0
    let mut ihdr = Vec::with_capacity(13);
    ihdr.extend_from_slice(&4u32.to_be_bytes());
    ihdr.extend_from_slice(&4u32.to_be_bytes());
    ihdr.extend_from_slice(&[8, 2, 0, 0, 0]);
    png.extend_from_slice(&make_png_chunk(*b"IHDR", &ihdr));

    // pHYs: 300 DPI = 11811 px/m
    let mut phys = Vec::with_capacity(9);
    phys.extend_from_slice(&11811u32.to_be_bytes());
    phys.extend_from_slice(&11811u32.to_be_bytes());
    phys.push(1);
    png.extend_from_slice(&make_png_chunk(*b"pHYs", &phys));

    // Scanlines: 4 rows * (1 filter byte + 4*3 RGB bytes)
    let mut scanlines = Vec::new();
    for y in 0u8..4 {
        scanlines.push(0u8); // filter type None
        for x in 0u8..4 {
            scanlines.push(x.wrapping_mul(50).wrapping_add(10));
            scanlines.push(y.wrapping_mul(60).wrapping_add(20));
            scanlines.push((x + y).wrapping_mul(30));
        }
    }
    let mut enc = ZlibEncoder::new(Vec::new(), Compression::default());
    enc.write_all(&scanlines).unwrap();
    let compressed = enc.finish().unwrap();

    // Split across two IDAT chunks to test multi-IDAT concatenation.
    let mid = compressed.len() / 2;
    png.extend_from_slice(&make_png_chunk(*b"IDAT", &compressed[..mid]));
    png.extend_from_slice(&make_png_chunk(*b"IDAT", &compressed[mid..]));
    png.extend_from_slice(&make_png_chunk(*b"IEND", &[]));
    png
}

/// Build a valid classic PDF 1.4 with exact `xref` byte offsets, a `/FlateDecode` stream,
/// `trailer`, `startxref`, and `%%EOF`.
fn build_valid_classic_pdf() -> Vec<u8> {
    let mut pdf = Vec::new();
    pdf.extend_from_slice(b"%PDF-1.4\n%\xE2\xE3\xCF\xD3\n");

    let mut offsets = Vec::new();
    offsets.push(pdf.len());
    pdf.extend_from_slice(b"1 0 obj\n<< /Type /Catalog /Pages 2 0 R >>\nendobj\n");

    offsets.push(pdf.len());
    pdf.extend_from_slice(b"2 0 obj\n<< /Type /Pages /Kids [3 0 R] /Count 1 >>\nendobj\n");

    offsets.push(pdf.len());
    pdf.extend_from_slice(
        b"3 0 obj\n<< /Type /Page /Parent 2 0 R /MediaBox [0 0 240 156] /Contents 4 0 R >>\nendobj\n",
    );

    let mut enc = ZlibEncoder::new(Vec::new(), Compression::default());
    enc.write_all(b"q 100 0 0 100 10 10 cm /Im0 Do Q\n")
        .unwrap();
    let flate_stream = enc.finish().unwrap();
    offsets.push(pdf.len());
    pdf.extend_from_slice(
        format!(
            "4 0 obj\n<< /Length {} /Filter /FlateDecode >>\nstream\n",
            flate_stream.len()
        )
        .as_bytes(),
    );
    pdf.extend_from_slice(&flate_stream);
    pdf.extend_from_slice(b"\nendstream\nendobj\n");

    let xref_offset = pdf.len();
    pdf.extend_from_slice(b"xref\n0 5\n0000000000 65535 f \n");
    for off in &offsets {
        pdf.extend_from_slice(format!("{off:010} 00000 n \n").as_bytes());
    }
    pdf.extend_from_slice(
        format!("trailer\n<< /Size 5 /Root 1 0 R >>\nstartxref\n{xref_offset}\n%%EOF\n").as_bytes(),
    );
    pdf
}

/// Build a PDF 1.7 cross-reference-stream PDF (like `krilla` output, no `trailer` keyword).
fn build_valid_xref_stream_pdf() -> Vec<u8> {
    let mut pdf = Vec::new();
    pdf.extend_from_slice(b"%PDF-1.7\n%\xE2\xE3\xCF\xD3\n");
    pdf.extend_from_slice(b"1 0 obj\n<< /Type /Catalog /Pages 2 0 R >>\nendobj\n");
    pdf.extend_from_slice(b"2 0 obj\n<< /Type /Pages /Kids [] /Count 0 >>\nendobj\n");
    let xref_obj_offset = pdf.len();
    pdf.extend_from_slice(
        b"3 0 obj\n<< /Type /XRef /Size 4 /Root 1 0 R /W [1 2 1] /Length 4 >>\nstream\n\x00\x00\x00\x01\nendstream\nendobj\n",
    );
    pdf.extend_from_slice(format!("startxref\n{xref_obj_offset}\n%%EOF\n").as_bytes());
    pdf
}

fn build_valid_test_svg() -> Vec<u8> {
    br##"<?xml version="1.0" encoding="UTF-8"?>
<!-- Pixelogy editable publication SVG -->
<svg xmlns="http://www.w3.org/2000/svg" width="85mm" height="55mm" viewBox="0 0 85 55">
  <g id="layer_panels">
    <rect x="12" y="8" width="32" height="24" fill="#102030" />
    <text x="12" y="6" font-family="Arial" font-size="3">a</text>
  </g>
</svg>
"##
    .to_vec()
}

/// Helper to locate the byte offset of the first `IDAT` data byte and its CRC offset.
fn find_first_idat_offsets(png: &[u8]) -> (usize, usize, usize) {
    let mut pos = 8usize;
    while pos + 12 <= png.len() {
        let len = u32::from_be_bytes([png[pos], png[pos + 1], png[pos + 2], png[pos + 3]]) as usize;
        let ctype = &png[pos + 4..pos + 8];
        if ctype == b"IDAT" {
            return (pos + 4, pos + 8, pos + 8 + len);
        }
        pos += 12 + len;
    }
    panic!("IDAT chunk not found");
}

/// Helper to locate the `iTXt` chunk type, data, and CRC offsets.
fn find_itxt_offsets(png: &[u8]) -> (usize, usize, usize) {
    let mut pos = 8usize;
    while pos + 12 <= png.len() {
        let len = u32::from_be_bytes([png[pos], png[pos + 1], png[pos + 2], png[pos + 3]]) as usize;
        let ctype = &png[pos + 4..pos + 8];
        if ctype == b"iTXt" {
            return (pos + 4, pos + 8, pos + 8 + len);
        }
        pos += 12 + len;
    }
    panic!("iTXt chunk not found");
}

// ---------------------------------------------------------------------------
// 1. CRC-32 & Canonical Payload Determinism Tests
// ---------------------------------------------------------------------------

#[test]
fn crc32_ieee_matches_standard_vector_and_flate2() {
    assert_eq!(crc32_ieee(&[b"123456789"]), 0xCBF4_3926);

    let payload = b"pixelogy.verified.v1\x00\x00\x00\x00\x00{\"hello\":\"world\"}";
    let mut flate_crc = Crc::new();
    flate_crc.update(b"iTXt");
    flate_crc.update(payload);
    assert_eq!(crc32_ieee(&[b"iTXt", payload]), flate_crc.sum());
}

#[test]
fn canonical_signing_payload_is_deterministic_and_rejects_non_finite() {
    let key = demo_signing_key();
    let mut r1 = build_demo_receipt(&hash_bytes_sha256(b"pixels"));
    let p_before = canonical_signing_payload(&r1).unwrap();

    // Reconstruct with reversed BTreeMap insertion order and -0.0
    let mut raw_rev = BTreeMap::new();
    raw_rev.insert(
        "raw_dapi_ch1.ome.tif".to_string(),
        hash_raw_asset(b"OME-TIFF-RAW-16BIT-PAYLOAD-CH1"),
    );
    raw_rev.insert(
        "raw_blot_ch0.ome.tif".to_string(),
        hash_raw_asset(b"OME-TIFF-RAW-16BIT-PAYLOAD-CH0"),
    );
    let mut r2 = r1.clone();
    r2.raw_asset_hashes = raw_rev;
    assert_eq!(p_before, canonical_signing_payload(&r2).unwrap());

    // Canonical payload is invariant before and after signing.
    sign_receipt(&mut r1, &key).unwrap();
    assert_eq!(p_before, canonical_signing_payload(&r1).unwrap());
    assert_eq!(r1.schema_version, VERIFIED_FIGURE_SCHEMA_VERSION);
    assert!(r1.signer_pubkey_hex.is_some());
    assert!(r1.signature_hex.is_some());

    // -0.0 and +0.0 serialize identically.
    let mut r_neg_zero = build_demo_receipt(&hash_bytes_sha256(b"pixels"));
    r_neg_zero.linear_lut_bounds[0].min = -0.0;
    let mut r_pos_zero = r_neg_zero.clone();
    r_pos_zero.linear_lut_bounds[0].min = 0.0;
    assert_eq!(
        canonical_signing_payload(&r_neg_zero).unwrap(),
        canonical_signing_payload(&r_pos_zero).unwrap()
    );

    // NaN / Inf must be rejected.
    let mut r_nan = r1.clone();
    r_nan.representative_rank_percentile = Some(f64::NAN);
    assert!(canonical_signing_payload(&r_nan).is_err());

    let mut r_inf = r1.clone();
    r_inf.linear_lut_bounds[0].max = f64::INFINITY;
    assert!(canonical_signing_payload(&r_inf).is_err());
}

// ---------------------------------------------------------------------------
// 2. PNG Lossless Embed, Verify, Bit-Flip & Receipt-Tamper Tests
// ---------------------------------------------------------------------------

#[test]
fn png_sign_embed_verify_roundtrip_zero_pixel_alteration() {
    let raw_png = build_valid_test_png();
    let orig_idat_hash = png_pixel_payload_sha256(&raw_png).unwrap();

    let key = demo_signing_key();
    let mut receipt = build_demo_receipt(&orig_idat_hash);
    let signed_png = sign_and_embed_png(&raw_png, &mut receipt, &key).unwrap();

    // ZERO pixel alteration: IDAT bytes and SHA-256 are bit-for-bit identical.
    assert_eq!(
        png_pixel_payload_sha256(&signed_png).unwrap(),
        orig_idat_hash
    );

    // Extracted receipt matches exactly.
    let extracted = extract_png_receipt(&signed_png).unwrap().unwrap();
    assert_eq!(extracted, receipt);

    // Auto-detection (both with and without filename hint) returns Verified.
    let verdict = verify_artifact_bytes(&signed_png, None);
    assert_eq!(verdict.status, VerificationStatus::Verified);
    assert_eq!(verdict.detected_format, Some(ArtifactFormat::Png));
    assert!(verdict.checks.iter().all(|c| c.passed));

    let verdict_hint = verify_artifact_bytes(&signed_png, Some("figure1.png"));
    assert_eq!(verdict_hint.status, VerificationStatus::Verified);

    // Re-embedding is idempotent (replaces existing chunk, no duplicate iTXt).
    let re_embedded = embed_png_receipt(&signed_png, &receipt).unwrap();
    assert_eq!(re_embedded, signed_png);
    assert_eq!(
        verify_artifact_bytes(&re_embedded, None).status,
        VerificationStatus::Verified
    );
}

#[test]
fn png_flip_one_bit_in_idat_returns_tampered_pixel_mismatch() {
    let raw_png = build_valid_test_png();
    let key = demo_signing_key();
    let mut receipt = build_demo_receipt("");
    let signed_png = sign_and_embed_png(&raw_png, &mut receipt, &key).unwrap();

    let (type_off, data_off, crc_off) = find_first_idat_offsets(&signed_png);

    // Case A: Naive raw 1-bit flip in IDAT payload (CRC not updated).
    let mut naive_tampered = signed_png.clone();
    naive_tampered[data_off] ^= 0x01;
    let verdict_naive = verify_artifact_bytes(&naive_tampered, Some("fig1.png"));
    assert_eq!(
        verdict_naive.status,
        VerificationStatus::TamperedPixelMismatch,
        "1-bit raw IDAT flip MUST return TamperedPixelMismatch; checks: {:?}",
        verdict_naive.checks
    );

    // Case B: Sophisticated 1-bit flip in IDAT payload WITH recalculated valid CRC-32.
    let mut smart_tampered = signed_png.clone();
    smart_tampered[data_off + 1] ^= 0x01;
    let new_crc = crc32_ieee(&[&smart_tampered[type_off..crc_off]]);
    smart_tampered[crc_off..crc_off + 4].copy_from_slice(&new_crc.to_be_bytes());
    let verdict_smart = verify_artifact_bytes(&smart_tampered, None);
    assert_eq!(
        verdict_smart.status,
        VerificationStatus::TamperedPixelMismatch,
        "1-bit CRC-recomputed IDAT flip MUST return TamperedPixelMismatch; checks: {:?}",
        verdict_smart.checks
    );
}

#[test]
fn png_modify_one_char_in_receipt_returns_invalid_signature() {
    let raw_png = build_valid_test_png();
    let key = demo_signing_key();
    let mut receipt = build_demo_receipt("");
    let signed_png = sign_and_embed_png(&raw_png, &mut receipt, &key).unwrap();

    // Case A: Modify 1 char in receipt field (`figure_id`) and re-embed cleanly.
    let mut tampered_receipt = receipt.clone();
    tampered_receipt.figure_id = "fig_1b_western_blot".to_string(); // 'a' -> 'b'
    let tampered_png = embed_png_receipt(&signed_png, &tampered_receipt).unwrap();
    let verdict = verify_artifact_bytes(&tampered_png, None);
    assert_eq!(
        verdict.status,
        VerificationStatus::InvalidSignature,
        "1-char receipt tamper MUST return InvalidSignature; checks: {:?}",
        verdict.checks
    );

    // Case B: Modify 1 char of `pixel_payload_sha256` inside the signed receipt.
    let mut tampered_hash_receipt = receipt.clone();
    let mut chars: Vec<char> = tampered_hash_receipt.pixel_payload_sha256.chars().collect();
    chars[0] = if chars[0] == 'a' { 'b' } else { 'a' };
    tampered_hash_receipt.pixel_payload_sha256 = chars.into_iter().collect();
    let tampered_hash_png = embed_png_receipt(&signed_png, &tampered_hash_receipt).unwrap();
    assert_eq!(
        verify_artifact_bytes(&tampered_hash_png, None).status,
        VerificationStatus::InvalidSignature
    );

    // Case C: Raw 1-byte mutation inside iTXt chunk JSON (with CRC recomputed).
    let mut raw_mutated = signed_png.clone();
    let (type_off, data_off, crc_off) = find_itxt_offsets(&raw_mutated);
    let needle = b"fig_1a_western_blot";
    let rel = raw_mutated[data_off..crc_off]
        .windows(needle.len())
        .position(|w| w == needle)
        .expect("figure_id in iTXt");
    raw_mutated[data_off + rel + 4] = b'2'; // '1' -> '2'
    let new_crc = crc32_ieee(&[&raw_mutated[type_off..crc_off]]);
    raw_mutated[crc_off..crc_off + 4].copy_from_slice(&new_crc.to_be_bytes());
    assert_eq!(
        verify_artifact_bytes(&raw_mutated, None).status,
        VerificationStatus::InvalidSignature
    );
}

#[test]
fn png_unsigned_missing_compressed_and_duplicate_edge_cases() {
    let raw_png = build_valid_test_png();
    // Missing receipt
    assert_eq!(
        verify_artifact_bytes(&raw_png, None).status,
        VerificationStatus::MissingReceipt
    );

    // Unsigned provenance-only receipt
    let idat_hash = png_pixel_payload_sha256(&raw_png).unwrap();
    let unsigned_receipt = build_demo_receipt(&idat_hash);
    let unsigned_png = embed_png_receipt(&raw_png, &unsigned_receipt).unwrap();
    assert_eq!(
        verify_artifact_bytes(&unsigned_png, None).status,
        VerificationStatus::UnsignedProvenanceOnly
    );

    // Unsigned receipt with 1-bit flipped IDAT -> TamperedPixelMismatch
    let (_, data_off, _) = find_first_idat_offsets(&unsigned_png);
    let mut unsigned_tampered = unsigned_png.clone();
    unsigned_tampered[data_off] ^= 0x01;
    assert_eq!(
        verify_artifact_bytes(&unsigned_tampered, None).status,
        VerificationStatus::TamperedPixelMismatch
    );

    // Zlib-compressed iTXt chunk (compression_flag = 1) extracts and verifies cleanly
    let key = demo_signing_key();
    let mut signed_receipt = build_demo_receipt(&idat_hash);
    sign_receipt(&mut signed_receipt, &key).unwrap();
    let json = serde_json::to_string(&signed_receipt).unwrap();
    let mut enc = ZlibEncoder::new(Vec::new(), Compression::default());
    enc.write_all(json.as_bytes()).unwrap();
    let zjson = enc.finish().unwrap();

    let mut comp_itxt = Vec::new();
    comp_itxt.extend_from_slice(PNG_ITXT_KEYWORD.as_bytes());
    comp_itxt.extend_from_slice(&[0, 1, 0, 0, 0]); // NUL, comp_flag=1, method=0, empty lang, empty trans
    comp_itxt.extend_from_slice(&zjson);
    let comp_chunk = make_png_chunk(*b"iTXt", &comp_itxt);

    // Insert compressed iTXt right before the 12-byte IEND chunk
    let iend_start = raw_png.len() - 12;
    let mut comp_png = Vec::new();
    comp_png.extend_from_slice(&raw_png[..iend_start]);
    comp_png.extend_from_slice(&comp_chunk);
    comp_png.extend_from_slice(&raw_png[iend_start..]);
    assert_eq!(
        verify_artifact_bytes(&comp_png, None).status,
        VerificationStatus::Verified
    );

    // Duplicate iTXt chunks -> InvalidSignature
    let mut dup_png = Vec::new();
    dup_png.extend_from_slice(&raw_png[..iend_start]);
    dup_png.extend_from_slice(&comp_chunk);
    dup_png.extend_from_slice(&comp_chunk);
    dup_png.extend_from_slice(&raw_png[iend_start..]);
    assert_eq!(
        verify_artifact_bytes(&dup_png, None).status,
        VerificationStatus::InvalidSignature
    );
}

// ---------------------------------------------------------------------------
// 3. SVG Lossless Embed, Verify, Tamper & XML-Escaping Tests
// ---------------------------------------------------------------------------

#[test]
fn svg_sign_embed_verify_roundtrip_and_tamper_detection() {
    let raw_svg = build_valid_test_svg();
    let orig_hash = svg_canonical_payload_sha256(&raw_svg).unwrap();

    let key = demo_signing_key();
    let mut receipt = build_demo_receipt(&orig_hash);
    let signed_svg = sign_and_embed_svg(&raw_svg, &mut receipt, &key).unwrap();
    let signed_svg_str = std::str::from_utf8(&signed_svg).unwrap();

    // Verify metadata tag is cleanly embedded inside <svg>
    assert!(signed_svg_str.contains(&format!(r#"<metadata id="{SVG_METADATA_ID}">"#)));
    assert!(signed_svg_str.contains("</metadata>"));

    // Canonical hash excluding metadata matches pre-embed hash exactly
    assert_eq!(
        svg_canonical_payload_sha256(&signed_svg).unwrap(),
        orig_hash
    );

    // Extracted receipt matches (including XML-escaped `<` and `&` in summary!)
    let extracted = extract_svg_receipt(&signed_svg).unwrap().unwrap();
    assert_eq!(extracted, receipt);

    // Full-chain auto-detected verification passes
    let verdict = verify_artifact_bytes(&signed_svg, None);
    assert_eq!(verdict.status, VerificationStatus::Verified);
    assert_eq!(verdict.detected_format, Some(ArtifactFormat::Svg));
    assert!(verdict.checks.iter().all(|c| c.passed));

    // CRLF transit normalization preserves verification
    let crlf_svg = signed_svg_str.replace('\n', "\r\n").into_bytes();
    assert_eq!(
        verify_artifact_bytes(&crlf_svg, Some("fig1.svg")).status,
        VerificationStatus::Verified
    );

    // Tamper 1 char in SVG artwork -> TamperedPixelMismatch
    let tampered_art = signed_svg_str
        .replacen("#102030", "#102031", 1)
        .into_bytes();
    assert_eq!(
        verify_artifact_bytes(&tampered_art, None).status,
        VerificationStatus::TamperedPixelMismatch
    );

    // Modify 1 char in embedded SVG receipt -> InvalidSignature
    let tampered_receipt = signed_svg_str
        .replacen("fig_1a_western_blot", "fig_1z_western_blot", 1)
        .into_bytes();
    assert_eq!(
        verify_artifact_bytes(&tampered_receipt, None).status,
        VerificationStatus::InvalidSignature
    );

    // Unsigned SVG receipt -> UnsignedProvenanceOnly
    let unsigned_receipt = build_demo_receipt(&orig_hash);
    let unsigned_svg = embed_svg_receipt(&raw_svg, &unsigned_receipt).unwrap();
    assert_eq!(
        verify_artifact_bytes(&unsigned_svg, None).status,
        VerificationStatus::UnsignedProvenanceOnly
    );

    // Plain SVG -> MissingReceipt
    assert_eq!(
        verify_artifact_bytes(&raw_svg, None).status,
        VerificationStatus::MissingReceipt
    );
}

// ---------------------------------------------------------------------------
// 4. PDF Lossless Embed, Verify, Offset Preservation & Tamper Tests
// ---------------------------------------------------------------------------

#[test]
fn pdf_classic_and_xref_stream_sign_embed_verify_roundtrip_and_tamper() {
    for (label, raw_pdf) in [
        ("classic_pdf_1.4", build_valid_classic_pdf()),
        ("xref_stream_pdf_1.7", build_valid_xref_stream_pdf()),
    ] {
        let orig_hash = pdf_pre_trailer_sha256(&raw_pdf).unwrap();
        let key = demo_signing_key();
        let mut receipt = build_demo_receipt(&orig_hash);
        let signed_pdf = sign_and_embed_pdf(&raw_pdf, &mut receipt, &key).unwrap();

        // Marker present and pre-trailer bytes are untouched (all xref/startxref offsets preserved).
        assert!(
            signed_pdf
                .windows(PDF_METADATA_MARKER.len())
                .any(|w| w == PDF_METADATA_MARKER.as_bytes()),
            "{label}: missing PDF metadata marker"
        );
        assert_eq!(
            pdf_pre_trailer_sha256(&signed_pdf).unwrap(),
            orig_hash,
            "{label}: pre-trailer digest shifted after embedding"
        );

        // Verify startxref still points to the exact same original offset and ends with %%EOF.
        let orig_tail = std::str::from_utf8(&raw_pdf[raw_pdf.len() - 32..]).unwrap();
        let signed_tail = std::str::from_utf8(&signed_pdf[signed_pdf.len() - 32..]).unwrap();
        let orig_sxref = orig_tail.find("startxref").unwrap();
        let signed_sxref = signed_tail.find("startxref").unwrap();
        assert_eq!(
            &orig_tail[orig_sxref..],
            &signed_tail[signed_sxref..],
            "{label}: startxref/%%EOF footer was altered"
        );

        // Extracted receipt matches exactly.
        let extracted = extract_pdf_receipt(&signed_pdf).unwrap().unwrap();
        assert_eq!(extracted, receipt, "{label}: extracted receipt mismatch");

        // Full-chain auto-detected verification passes.
        let verdict = verify_artifact_bytes(&signed_pdf, None);
        assert_eq!(
            verdict.status,
            VerificationStatus::Verified,
            "{label}: expected Verified, checks: {:?}",
            verdict.checks
        );
        assert_eq!(verdict.detected_format, Some(ArtifactFormat::Pdf));
        assert!(verdict.checks.iter().all(|c| c.passed));

        // Re-embedding is idempotent.
        let re_embedded = embed_pdf_receipt(&signed_pdf, &receipt).unwrap();
        assert_eq!(re_embedded, signed_pdf);

        // Tamper 1 bit in PDF body object -> TamperedPixelMismatch.
        let mut tampered_body = signed_pdf.clone();
        let obj_pos = tampered_body
            .windows(b"/Catalog".len())
            .position(|w| w == b"/Catalog")
            .unwrap();
        tampered_body[obj_pos + 1] ^= 0x01;
        assert_eq!(
            verify_artifact_bytes(&tampered_body, Some("figure1.pdf")).status,
            VerificationStatus::TamperedPixelMismatch,
            "{label}: 1-bit PDF body tamper must return TamperedPixelMismatch"
        );

        // Modify 1 char inside embedded PDF receipt -> InvalidSignature.
        let mut tampered_receipt = signed_pdf.clone();
        let fid_pos = tampered_receipt
            .windows(b"fig_1a_western_blot".len())
            .position(|w| w == b"fig_1a_western_blot")
            .unwrap();
        tampered_receipt[fid_pos + 5] = b'z';
        assert_eq!(
            verify_artifact_bytes(&tampered_receipt, None).status,
            VerificationStatus::InvalidSignature,
            "{label}: 1-char PDF receipt tamper must return InvalidSignature"
        );

        // Unsigned PDF receipt -> UnsignedProvenanceOnly.
        let unsigned_receipt = build_demo_receipt(&orig_hash);
        let unsigned_pdf = embed_pdf_receipt(&raw_pdf, &unsigned_receipt).unwrap();
        assert_eq!(
            verify_artifact_bytes(&unsigned_pdf, None).status,
            VerificationStatus::UnsignedProvenanceOnly
        );

        // Plain PDF -> MissingReceipt.
        assert_eq!(
            verify_artifact_bytes(&raw_pdf, None).status,
            VerificationStatus::MissingReceipt
        );
    }
}

// ---------------------------------------------------------------------------
// 5. Standalone JSON Receipt & Format Auto-Detection Tests
// ---------------------------------------------------------------------------

#[test]
fn standalone_json_receipt_and_format_autodetection() {
    let key = demo_signing_key();
    let other_key = signing_key_from_seed([0x99u8; 32]);
    let pixel_hash = hash_bytes_sha256(b"standalone-figure-pixels");
    let mut receipt = build_demo_receipt(&pixel_hash);

    // Unsigned standalone JSON
    let unsigned_json = serde_json::to_vec_pretty(&receipt).unwrap();
    assert_eq!(
        detect_artifact_format(&unsigned_json, None),
        Some(ArtifactFormat::JsonReceipt)
    );
    let unsigned_verdict = verify_artifact_bytes(&unsigned_json, None);
    assert_eq!(
        unsigned_verdict.status,
        VerificationStatus::UnsignedProvenanceOnly
    );

    // Signed standalone JSON
    sign_receipt(&mut receipt, &key).unwrap();
    let signed_json = serde_json::to_vec(&receipt).unwrap();
    let signed_verdict = verify_artifact_bytes(&signed_json, Some("fig1.receipt.json"));
    assert_eq!(signed_verdict.status, VerificationStatus::Verified);
    assert_eq!(
        signed_verdict.detected_format,
        Some(ArtifactFormat::JsonReceipt)
    );

    // Modify 1 char in JSON receipt -> InvalidSignature
    let mut modified = receipt.clone();
    modified.blinded_analysis = false;
    let modified_json = serde_json::to_vec(&modified).unwrap();
    assert_eq!(
        verify_artifact_bytes(&modified_json, None).status,
        VerificationStatus::InvalidSignature
    );

    // Swap signer public key to a different valid Ed25519 key -> InvalidSignature
    let mut wrong_key_receipt = receipt.clone();
    wrong_key_receipt.signer_pubkey_hex = Some(pixelogy_verify::verifying_key_to_hex(
        &other_key.verifying_key(),
    ));
    assert_eq!(
        verify_receipt(&wrong_key_receipt, Some(&pixel_hash)).status,
        VerificationStatus::InvalidSignature
    );

    // Incomplete signature (pubkey present, signature missing) -> InvalidSignature
    let mut half_signed = receipt.clone();
    half_signed.signature_hex = None;
    assert_eq!(
        verify_receipt(&half_signed, Some(&pixel_hash)).status,
        VerificationStatus::InvalidSignature
    );

    // Unrelated JSON -> MissingReceipt
    assert_eq!(
        verify_artifact_bytes(br#"{"not":"a receipt"}"#, Some("other.json")).status,
        VerificationStatus::MissingReceipt
    );

    // Random garbage -> MissingReceipt
    assert_eq!(
        verify_artifact_bytes(b"\x00\x01\x02\x03not a figure", None).status,
        VerificationStatus::MissingReceipt
    );
}
