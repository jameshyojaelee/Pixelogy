use pixelogy_codecs::lif::{decode_lif_series, LIF_MARKER, LIF_TEST_CODE};
use pixelogy_codecs::lsm::{
    LSM_DETECTION_CHANNEL_NAME, LSM_DETECTION_DYE_NAME, LSM_DETECTION_FILTER_NAME,
    LSM_DETECTION_PINHOLE, LSM_ENTRY_TYPE_ASCII, LSM_ENTRY_TYPE_LONG, LSM_ENTRY_TYPE_RATIONAL,
    LSM_ENTRY_TYPE_SUBBLOCK, LSM_ILLUM_ACQUIRE, LSM_ILLUM_WAVELENGTH, LSM_MAGIC_V2,
    LSM_RECORDING_NAME, LSM_RECORDING_OBJECTIVE, LSM_SUBBLOCK_DETECTION_CHANNEL, LSM_SUBBLOCK_END,
    LSM_SUBBLOCK_ILLUMINATION_CHANNEL, LSM_SUBBLOCK_RECORDING,
};
use pixelogy_codecs::nd2::{
    ND2_CHUNK_MAGIC, ND2_CHUNK_MAP_SIGNATURE, ND2_COMPRESSION_LOSSY, ND2_COMPRESSION_NONE,
    ND2_COMPRESSION_ZLIB, ND2_COMPRESSION_ZSTD, ND2_FILE_SIGNATURE_NAME,
};
use pixelogy_codecs::olympus::{
    decode_ets_tile, decode_vsi_tile, ETS_COMP_DEFLATE, ETS_COMP_JPEG2000, ETS_COMP_JPEG_LOSSLESS,
    ETS_COMP_PNG, ETS_COMP_RAW, ETS_HEADER_MAGIC, ETS_PIXEL_U16, ETS_SIS_MAGIC, OIR_BLOCK_INDEX,
    OIR_BLOCK_PIXEL_FRAME, OIR_BLOCK_XML, OIR_COMP_NONE, OIR_COMP_ZLIB, OIR_COMP_ZSTD, OIR_MAGIC,
    OLE2_MAGIC, TAG_VSI_ETS_DATA,
};
use pixelogy_codecs::scn::{BIORAD_COMP_NONE, BIORAD_COMP_ZLIB, BIORAD_SCND_MAGIC};
use pixelogy_codecs::tiff_io::{
    encode_tiff_pages, TiffExtraTagValue, TiffWritePage, TAG_CZ_LSMINFO, TAG_NEW_SUBFILE_TYPE,
};
use pixelogy_codecs::{
    decode_bytes, encode_tiff_u16, sniff_format, CodecError, DetectedFormat, PixelBuffer, PixelType,
};
use std::io::Cursor;

// ============================================================================
// Synthetic Binary Fixture Builders
// ============================================================================

fn encode_utf16le(s: &str, nul_terminated: bool) -> Vec<u8> {
    let mut out = Vec::with_capacity((s.len() + usize::from(nul_terminated)) * 2);
    for u in s.encode_utf16() {
        out.extend_from_slice(&u.to_le_bytes());
    }
    if nul_terminated {
        out.extend_from_slice(&0u16.to_le_bytes());
    }
    out
}

fn push_clx_item(buf: &mut Vec<u8>, type_id: u8, name: &str, value_bytes: &[u8]) {
    let name_utf16 = encode_utf16le(name, true);
    let name_units = (name_utf16.len() / 2) as u8;
    buf.push(type_id);
    buf.push(name_units);
    buf.extend_from_slice(&name_utf16);
    buf.extend_from_slice(value_bytes);
}

fn push_clx_u32(buf: &mut Vec<u8>, name: &str, v: u32) {
    push_clx_item(buf, 3, name, &v.to_le_bytes());
}

fn push_clx_f64(buf: &mut Vec<u8>, name: &str, v: f64) {
    push_clx_item(buf, 6, name, &v.to_le_bytes());
}

fn push_clx_string(buf: &mut Vec<u8>, name: &str, val: &str) {
    let utf16 = encode_utf16le(val, true);
    push_clx_item(buf, 8, name, &utf16);
}

fn push_clx_level(buf: &mut Vec<u8>, name: &str, child_count: u32, children_bytes: &[u8]) {
    let mut val = Vec::with_capacity(12 + children_bytes.len());
    val.extend_from_slice(&child_count.to_le_bytes());
    val.extend_from_slice(&(children_bytes.len() as u64).to_le_bytes());
    val.extend_from_slice(children_bytes);
    push_clx_item(buf, 11, name, &val);
}

fn push_clx_compress(buf: &mut Vec<u8>, name: &str, inner_clx: &[u8]) {
    let compressed = miniz_oxide::deflate::compress_to_vec_zlib(inner_clx, 6);
    let mut val = Vec::with_capacity(8 + compressed.len());
    val.extend_from_slice(&(compressed.len() as u64).to_le_bytes());
    val.extend_from_slice(&compressed);
    push_clx_item(buf, 12, name, &val);
}

fn push_nd2_chunk(buf: &mut Vec<u8>, name: &str, payload: &[u8]) -> (usize, usize) {
    let start = buf.len();
    let mut name_bytes = name.as_bytes().to_vec();
    name_bytes.push(0); // NUL-terminated chunk name in header
    buf.extend_from_slice(&ND2_CHUNK_MAGIC);
    buf.extend_from_slice(&(name_bytes.len() as u32).to_le_bytes());
    buf.extend_from_slice(&(payload.len() as u64).to_le_bytes());
    buf.extend_from_slice(&name_bytes);
    buf.extend_from_slice(payload);
    (start, buf.len() - start)
}

fn build_synthetic_nd2(chunks: &[(&str, Vec<u8>)], with_chunk_map: bool) -> Vec<u8> {
    let mut buf = Vec::new();
    let _ = push_nd2_chunk(
        &mut buf,
        ND2_FILE_SIGNATURE_NAME,
        b"ND2 FILE SIGNATURE CHUNK NAME01!Ver3.0\0",
    );

    let mut map_entries = Vec::new();
    for (name, data) in chunks {
        let (off, sz) = push_nd2_chunk(&mut buf, name, data);
        map_entries.push((*name, off as u64, sz as u64));
    }

    if with_chunk_map {
        let mut map_payload = Vec::new();
        for (name, off, sz) in map_entries {
            map_payload.extend_from_slice(name.as_bytes());
            map_payload.extend_from_slice(&off.to_le_bytes());
            map_payload.extend_from_slice(&sz.to_le_bytes());
        }
        let (map_off, _) =
            push_nd2_chunk(&mut buf, "ND2 CHUNK MAP SIGNATURE 0000001!", &map_payload);
        buf.extend_from_slice(ND2_CHUNK_MAP_SIGNATURE);
        buf.extend_from_slice(&(map_off as u64).to_le_bytes());
    }

    buf
}

fn build_synthetic_lif(xml: &str, mem_blocks: &[(&str, Vec<u8>)], v2: bool) -> Vec<u8> {
    let mut buf = Vec::new();
    let xml_utf16 = encode_utf16le(xml, false);
    let xml_chars = (xml_utf16.len() / 2) as u32;
    let xml_block_len = 1u32 + 4 + xml_utf16.len() as u32;
    buf.extend_from_slice(&LIF_TEST_CODE.to_le_bytes());
    buf.extend_from_slice(&xml_block_len.to_le_bytes());
    buf.push(LIF_MARKER);
    buf.extend_from_slice(&xml_chars.to_le_bytes());
    buf.extend_from_slice(&xml_utf16);

    for (block_id, data) in mem_blocks {
        let id_utf16 = encode_utf16le(block_id, false);
        let id_chars = (id_utf16.len() / 2) as u32;
        let hdr_len = if v2 {
            1u32 + 8 + 1 + 4 + id_utf16.len() as u32
        } else {
            1u32 + 4 + 1 + 4 + id_utf16.len() as u32
        };
        buf.extend_from_slice(&LIF_TEST_CODE.to_le_bytes());
        buf.extend_from_slice(&hdr_len.to_le_bytes());
        buf.push(LIF_MARKER);
        if v2 {
            buf.extend_from_slice(&(data.len() as u64).to_le_bytes());
        } else {
            buf.extend_from_slice(&(data.len() as u32).to_le_bytes());
        }
        buf.push(LIF_MARKER);
        buf.extend_from_slice(&id_chars.to_le_bytes());
        buf.extend_from_slice(&id_utf16);
        buf.extend_from_slice(data);
    }

    buf
}

struct SyntheticScndSpec<'a> {
    width: u32,
    height: u32,
    channels: u16,
    bits_per_sample: u16,
    compression: u16,
    pixel_size_um: f64,
    xml: &'a str,
    raw_pixels: &'a [u8],
}

fn build_synthetic_biorad_scnd(spec: &SyntheticScndSpec<'_>) -> Vec<u8> {
    let SyntheticScndSpec {
        width,
        height,
        channels,
        bits_per_sample,
        compression,
        pixel_size_um,
        xml,
        raw_pixels,
    } = *spec;
    let mut buf = Vec::new();
    buf.extend_from_slice(b"\x01\x00\x00\x00Generated by Image Lab 6.1.0\x00");
    while buf.len() < 64 {
        buf.push(0);
    }
    let scnd_pos = buf.len();
    buf.resize(scnd_pos + 48, 0);
    buf.extend_from_slice(xml.as_bytes());
    buf.push(0);

    let payload = if compression == BIORAD_COMP_ZLIB {
        miniz_oxide::deflate::compress_to_vec_zlib(raw_pixels, 6)
    } else {
        raw_pixels.to_vec()
    };
    let data_offset = buf.len() as u64;
    let data_length = payload.len() as u64;
    buf.extend_from_slice(&payload);

    // Fill 48-byte SCND header
    buf[scnd_pos..scnd_pos + 4].copy_from_slice(BIORAD_SCND_MAGIC);
    buf[scnd_pos + 4..scnd_pos + 6].copy_from_slice(&1u16.to_le_bytes());
    buf[scnd_pos + 6..scnd_pos + 8].copy_from_slice(&compression.to_le_bytes());
    buf[scnd_pos + 8..scnd_pos + 12].copy_from_slice(&width.to_le_bytes());
    buf[scnd_pos + 12..scnd_pos + 16].copy_from_slice(&height.to_le_bytes());
    buf[scnd_pos + 16..scnd_pos + 18].copy_from_slice(&bits_per_sample.to_le_bytes());
    buf[scnd_pos + 18..scnd_pos + 20].copy_from_slice(&channels.to_le_bytes());
    buf[scnd_pos + 20..scnd_pos + 22].copy_from_slice(&1u16.to_le_bytes()); // unsigned int
    buf[scnd_pos + 24..scnd_pos + 32].copy_from_slice(&data_offset.to_le_bytes());
    buf[scnd_pos + 32..scnd_pos + 40].copy_from_slice(&data_length.to_le_bytes());
    buf[scnd_pos + 40..scnd_pos + 48].copy_from_slice(&pixel_size_um.to_le_bytes());
    buf
}

fn push_lsm_scan_entry(buf: &mut Vec<u8>, id: u32, entry_type: u32, payload: &[u8]) {
    buf.extend_from_slice(&id.to_le_bytes());
    buf.extend_from_slice(&entry_type.to_le_bytes());
    buf.extend_from_slice(&(payload.len() as u32).to_le_bytes());
    buf.extend_from_slice(payload);
}

fn build_synthetic_zeiss_lsm(
    width: u32,
    height: u32,
    z0_interleaved_u16: &[u16],
    z1_interleaved_u16: &[u16],
) -> Vec<u8> {
    // 1. Build base TIFF with 2 full-res 2-channel 16-bit Z slices + 2 thumbnail IFDs
    //    and a 224-byte placeholder CZ-LSMINFO tag 34412 on IFD0.
    let mut lsminfo = vec![0u8; 224];
    lsminfo[0..4].copy_from_slice(&LSM_MAGIC_V2.to_le_bytes());
    lsminfo[4..8].copy_from_slice(&224i32.to_le_bytes());
    lsminfo[8..12].copy_from_slice(&(width as i32).to_le_bytes());
    lsminfo[12..16].copy_from_slice(&(height as i32).to_le_bytes());
    lsminfo[16..20].copy_from_slice(&2i32.to_le_bytes()); // dim Z = 2
    lsminfo[20..24].copy_from_slice(&2i32.to_le_bytes()); // dim C = 2
    lsminfo[24..28].copy_from_slice(&1i32.to_le_bytes()); // dim T = 1
    lsminfo[28..32].copy_from_slice(&2i32.to_le_bytes()); // data_type = 2 (12-bit stored in 16-bit)
    lsminfo[40..48].copy_from_slice(&0.25e-6f64.to_le_bytes()); // 0.25 µm in meters
    lsminfo[48..56].copy_from_slice(&0.25e-6f64.to_le_bytes());
    lsminfo[56..64].copy_from_slice(&0.80e-6f64.to_le_bytes()); // 0.80 µm Z step
    lsminfo[88..90].copy_from_slice(&0u16.to_le_bytes()); // XY-Z scan
    lsminfo[112..120].copy_from_slice(&2.5f64.to_le_bytes()); // 2.5 s time interval

    let mut page0 = TiffWritePage::from_u16(width, height, 2, z0_interleaved_u16, None).unwrap();
    page0
        .extra_tags
        .insert(TAG_CZ_LSMINFO, TiffExtraTagValue::Bytes(lsminfo.clone()));

    let mut thumb0 = TiffWritePage::from_u8(2, 2, 1, &[1, 2, 3, 4], None).unwrap();
    thumb0
        .extra_tags
        .insert(TAG_NEW_SUBFILE_TYPE, TiffExtraTagValue::Long(vec![1]));

    let page1 = TiffWritePage::from_u16(width, height, 2, z1_interleaved_u16, None).unwrap();

    let mut thumb1 = TiffWritePage::from_u8(2, 2, 1, &[5, 6, 7, 8], None).unwrap();
    thumb1
        .extra_tags
        .insert(TAG_NEW_SUBFILE_TYPE, TiffExtraTagValue::Long(vec![1]));

    let mut tiff = encode_tiff_pages(&[page0, thumb0, page1, thumb1], false).unwrap();

    // Locate the 224-byte CZ-LSMINFO payload inside the encoded TIFF so we can patch real offsets
    let lsm_tag_off = tiff
        .windows(12)
        .position(|w| {
            w[0..4] == LSM_MAGIC_V2.to_le_bytes()
                && w[4..8] == 224i32.to_le_bytes()
                && w[8..12] == (width as i32).to_le_bytes()
        })
        .expect("CZ-LSMINFO payload must exist in encoded TIFF");

    // Append ChannelColors block at EOF
    let colors_off = tiff.len() as u32;
    let mut colors_blk = Vec::new();
    let colors_rel = 24i32;
    let names_rel = 24i32 + 8; // 2 * 4 bytes
    let ch0_name = b"DAPI\0";
    let ch1_name = b"GFP\0";
    let blk_size = names_rel + 4 + ch0_name.len() as i32 + 4 + ch1_name.len() as i32;
    colors_blk.extend_from_slice(&blk_size.to_le_bytes());
    colors_blk.extend_from_slice(&2i32.to_le_bytes()); // num_colors
    colors_blk.extend_from_slice(&2i32.to_le_bytes()); // num_names
    colors_blk.extend_from_slice(&colors_rel.to_le_bytes());
    colors_blk.extend_from_slice(&names_rel.to_le_bytes());
    colors_blk.extend_from_slice(&0i32.to_le_bytes()); // mono
    colors_blk.extend_from_slice(&0x00FF_0000u32.to_le_bytes()); // BGR Blue -> #0000FF
    colors_blk.extend_from_slice(&0x0000_FF00u32.to_le_bytes()); // BGR Green -> #00FF00
    colors_blk.extend_from_slice(&(ch0_name.len() as u32).to_le_bytes());
    colors_blk.extend_from_slice(ch0_name);
    colors_blk.extend_from_slice(&(ch1_name.len() as u32).to_le_bytes());
    colors_blk.extend_from_slice(ch1_name);
    tiff.extend_from_slice(&colors_blk);

    // Append ChannelWavelength block at EOF
    let wl_off = tiff.len() as u32;
    tiff.extend_from_slice(&2i32.to_le_bytes());
    tiff.extend_from_slice(&430e-9f64.to_le_bytes());
    tiff.extend_from_slice(&470e-9f64.to_le_bytes()); // midpoint 450 nm
    tiff.extend_from_slice(&505e-9f64.to_le_bytes());
    tiff.extend_from_slice(&545e-9f64.to_le_bytes()); // midpoint 525 nm

    // Append Timestamps block at EOF
    let ts_off = tiff.len() as u32;
    tiff.extend_from_slice(&24i32.to_le_bytes());
    tiff.extend_from_slice(&2i32.to_le_bytes());
    tiff.extend_from_slice(&0.0f64.to_le_bytes());
    tiff.extend_from_slice(&2.5f64.to_le_bytes());

    // Append hierarchical ScanInformation block at EOF
    let scan_off = tiff.len() as u32;
    let mut scan = Vec::new();
    push_lsm_scan_entry(
        &mut scan,
        LSM_SUBBLOCK_RECORDING,
        LSM_ENTRY_TYPE_SUBBLOCK,
        &[],
    );
    push_lsm_scan_entry(
        &mut scan,
        LSM_RECORDING_NAME,
        LSM_ENTRY_TYPE_ASCII,
        b"HeLa_Confocal_Stack\0",
    );
    push_lsm_scan_entry(
        &mut scan,
        LSM_RECORDING_OBJECTIVE,
        LSM_ENTRY_TYPE_ASCII,
        b"Plan-Apochromat 63x/1.4 Oil\0",
    );
    // Detection channel 0
    push_lsm_scan_entry(
        &mut scan,
        LSM_SUBBLOCK_DETECTION_CHANNEL,
        LSM_ENTRY_TYPE_SUBBLOCK,
        &[],
    );
    push_lsm_scan_entry(
        &mut scan,
        LSM_DETECTION_CHANNEL_NAME,
        LSM_ENTRY_TYPE_ASCII,
        b"Ch1-DAPI\0",
    );
    push_lsm_scan_entry(
        &mut scan,
        LSM_DETECTION_DYE_NAME,
        LSM_ENTRY_TYPE_ASCII,
        b"DAPI\0",
    );
    push_lsm_scan_entry(
        &mut scan,
        LSM_DETECTION_FILTER_NAME,
        LSM_ENTRY_TYPE_ASCII,
        b"BP 420-480\0",
    );
    push_lsm_scan_entry(
        &mut scan,
        LSM_DETECTION_PINHOLE,
        LSM_ENTRY_TYPE_RATIONAL,
        &52.0f64.to_le_bytes(),
    );
    push_lsm_scan_entry(&mut scan, LSM_SUBBLOCK_END, 0, &[]);
    // Detection channel 1
    push_lsm_scan_entry(
        &mut scan,
        LSM_SUBBLOCK_DETECTION_CHANNEL,
        LSM_ENTRY_TYPE_SUBBLOCK,
        &[],
    );
    push_lsm_scan_entry(
        &mut scan,
        LSM_DETECTION_DYE_NAME,
        LSM_ENTRY_TYPE_ASCII,
        b"Alexa Fluor 488\0",
    );
    push_lsm_scan_entry(&mut scan, LSM_SUBBLOCK_END, 0, &[]);
    // Illumination channels (excitation 405 nm & 488 nm)
    push_lsm_scan_entry(
        &mut scan,
        LSM_SUBBLOCK_ILLUMINATION_CHANNEL,
        LSM_ENTRY_TYPE_SUBBLOCK,
        &[],
    );
    push_lsm_scan_entry(
        &mut scan,
        LSM_ILLUM_WAVELENGTH,
        LSM_ENTRY_TYPE_RATIONAL,
        &405.0f64.to_le_bytes(),
    );
    push_lsm_scan_entry(
        &mut scan,
        LSM_ILLUM_ACQUIRE,
        LSM_ENTRY_TYPE_LONG,
        &1i32.to_le_bytes(),
    );
    push_lsm_scan_entry(&mut scan, LSM_SUBBLOCK_END, 0, &[]);
    push_lsm_scan_entry(
        &mut scan,
        LSM_SUBBLOCK_ILLUMINATION_CHANNEL,
        LSM_ENTRY_TYPE_SUBBLOCK,
        &[],
    );
    push_lsm_scan_entry(
        &mut scan,
        LSM_ILLUM_WAVELENGTH,
        LSM_ENTRY_TYPE_RATIONAL,
        &488.0f64.to_le_bytes(),
    );
    push_lsm_scan_entry(
        &mut scan,
        LSM_ILLUM_ACQUIRE,
        LSM_ENTRY_TYPE_LONG,
        &1i32.to_le_bytes(),
    );
    push_lsm_scan_entry(&mut scan, LSM_SUBBLOCK_END, 0, &[]);
    // End Recording subblock
    push_lsm_scan_entry(&mut scan, LSM_SUBBLOCK_END, 0, &[]);
    tiff.extend_from_slice(&scan);

    // Patch offsets into CZ-LSMINFO inside the TIFF buffer (OffsetChannelWavelength at byte 204)
    tiff[lsm_tag_off + 108..lsm_tag_off + 112].copy_from_slice(&colors_off.to_le_bytes());
    tiff[lsm_tag_off + 124..lsm_tag_off + 128].copy_from_slice(&scan_off.to_le_bytes());
    tiff[lsm_tag_off + 132..lsm_tag_off + 136].copy_from_slice(&ts_off.to_le_bytes());
    tiff[lsm_tag_off + 204..lsm_tag_off + 208].copy_from_slice(&wl_off.to_le_bytes());

    tiff
}

fn build_synthetic_oir(xml: &str, frames: &[(&str, u32, Vec<u8>)], with_index: bool) -> Vec<u8> {
    let mut buf = vec![0u8; 56];
    buf[0..16].copy_from_slice(OIR_MAGIC);
    buf[48..56].copy_from_slice(&56u64.to_le_bytes());

    let mut block_offsets = Vec::new();

    // XML block
    block_offsets.push(buf.len() as u64);
    buf.extend_from_slice(&OIR_BLOCK_XML.to_le_bytes());
    buf.extend_from_slice(&(xml.len() as u32).to_le_bytes());
    buf.extend_from_slice(xml.as_bytes());

    // Pixel frame blocks
    for (uid, comp, payload) in frames {
        block_offsets.push(buf.len() as u64);
        let mut body = Vec::new();
        body.extend_from_slice(&(uid.len() as u32).to_le_bytes());
        body.extend_from_slice(uid.as_bytes());
        body.extend_from_slice(&comp.to_le_bytes());
        body.extend_from_slice(&(payload.len() as u32).to_le_bytes());
        body.extend_from_slice(payload);

        buf.extend_from_slice(&OIR_BLOCK_PIXEL_FRAME.to_le_bytes());
        buf.extend_from_slice(&(body.len() as u32).to_le_bytes());
        buf.extend_from_slice(&body);
    }

    if with_index {
        let idx_off = buf.len() as u64;
        let mut idx_body = Vec::new();
        idx_body.extend_from_slice(&(block_offsets.len() as u32).to_le_bytes());
        for off in block_offsets {
            idx_body.extend_from_slice(&off.to_le_bytes());
        }
        buf.extend_from_slice(&OIR_BLOCK_INDEX.to_le_bytes());
        buf.extend_from_slice(&(idx_body.len() as u32).to_le_bytes());
        buf.extend_from_slice(&idx_body);
        buf[40..48].copy_from_slice(&idx_off.to_le_bytes());
    }

    let total_len = buf.len() as u64;
    buf[32..40].copy_from_slice(&total_len.to_le_bytes());
    buf
}

struct SyntheticEtsSpec<'a> {
    tile_w: u32,
    tile_h: u32,
    image_w: u32,
    image_h: u32,
    pixel_type_code: u32,
    size_c: u32,
    compression: u32,
    pixel_size_um: f64,
    tiles: &'a [(u32, u32, u32, Vec<u8>)], // (level, tx, ty, payload)
}

fn build_synthetic_ets(spec: &SyntheticEtsSpec<'_>) -> Vec<u8> {
    let SyntheticEtsSpec {
        tile_w,
        tile_h,
        image_w,
        image_h,
        pixel_type_code,
        size_c,
        compression,
        pixel_size_um,
        tiles,
    } = *spec;
    let mut buf = vec![0u8; 64];
    buf[0..4].copy_from_slice(ETS_SIS_MAGIC);
    buf[4..8].copy_from_slice(&64u32.to_le_bytes());
    buf[8..12].copy_from_slice(&3u32.to_le_bytes());
    buf[12..16].copy_from_slice(&2u32.to_le_bytes()); // n_dims

    let add_off = buf.len() as u64;
    let mut add = vec![0u8; 64];
    add[0..4].copy_from_slice(ETS_HEADER_MAGIC);
    add[4..8].copy_from_slice(&3u32.to_le_bytes());
    add[8..12].copy_from_slice(&pixel_type_code.to_le_bytes());
    add[12..16].copy_from_slice(&size_c.to_le_bytes());
    add[16..20].copy_from_slice(&1u32.to_le_bytes()); // grayscale
    add[20..24].copy_from_slice(&compression.to_le_bytes());
    add[28..32].copy_from_slice(&tile_w.to_le_bytes());
    add[32..36].copy_from_slice(&tile_h.to_le_bytes());
    add[36..40].copy_from_slice(&1u32.to_le_bytes());
    add[40..44].copy_from_slice(&image_w.to_le_bytes());
    add[44..48].copy_from_slice(&image_h.to_le_bytes());
    add[48..56].copy_from_slice(&pixel_size_um.to_le_bytes());
    add[56..64].copy_from_slice(&pixel_size_um.to_le_bytes());
    buf.extend_from_slice(&add);

    let mut tile_records = Vec::new();
    for (lvl, tx, ty, payload) in tiles {
        let off = buf.len() as u64;
        buf.extend_from_slice(payload);
        tile_records.push((*lvl, *tx, *ty, off, payload.len() as u32));
    }

    let chunks_off = buf.len() as u64;
    for (lvl, tx, ty, off, len) in &tile_records {
        buf.extend_from_slice(&0u32.to_le_bytes()); // reserved
        buf.extend_from_slice(&tx.to_le_bytes());
        buf.extend_from_slice(&ty.to_le_bytes());
        buf.extend_from_slice(&0u32.to_le_bytes()); // z
        buf.extend_from_slice(&0u32.to_le_bytes()); // t
        buf.extend_from_slice(&off.to_le_bytes());
        buf.extend_from_slice(&len.to_le_bytes());
        buf.extend_from_slice(&lvl.to_le_bytes());
    }

    buf[16..24].copy_from_slice(&add_off.to_le_bytes());
    buf[24..28].copy_from_slice(&(add.len() as u32).to_le_bytes());
    buf[32..40].copy_from_slice(&chunks_off.to_le_bytes());
    buf[40..44].copy_from_slice(&(tile_records.len() as u32).to_le_bytes());
    buf
}

/// Clean-room minimal OLE2 / CFBF v3 (512-byte sectors + 64-byte Mini-FAT/Mini-Stream) builder.
fn build_synthetic_ole2(streams: &[(&str, Vec<u8>)]) -> Vec<u8> {
    const SECTOR_SIZE: usize = 512;
    const MINI_SIZE: usize = 64;
    const MINI_CUTOFF: usize = 4096;
    const FREESECT: u32 = 0xFFFF_FFFF;
    const ENDOFCHAIN: u32 = 0xFFFF_FFFE;
    const FATSECT: u32 = 0xFFFF_FFFD;

    // Separate small streams (Mini-Stream) vs regular streams (FAT)
    let mut mini_stream = Vec::new();
    let mut mini_fat: Vec<u32> = Vec::new();
    let mut dir_records: Vec<(String, u8, u32, usize)> = Vec::new();

    // Reserve slot 0 for Root Entry
    dir_records.push(("Root Entry".to_string(), 5, ENDOFCHAIN, 0));

    let mut regular_streams: Vec<(usize, &[u8])> = Vec::new();
    for (name, data) in streams {
        if !data.is_empty() && data.len() < MINI_CUTOFF {
            let start_mini = mini_fat.len() as u32;
            let n_mini = data.len().div_ceil(MINI_SIZE);
            for i in 0..n_mini {
                let next = if i + 1 < n_mini {
                    start_mini + (i as u32) + 1
                } else {
                    ENDOFCHAIN
                };
                mini_fat.push(next);
            }
            mini_stream.extend_from_slice(data);
            let pad = n_mini * MINI_SIZE - data.len();
            mini_stream.resize(mini_stream.len() + pad, 0);
            dir_records.push(((*name).to_string(), 2, start_mini, data.len()));
        } else {
            let idx = dir_records.len();
            dir_records.push(((*name).to_string(), 2, ENDOFCHAIN, data.len()));
            regular_streams.push((idx, data.as_slice()));
        }
    }

    // Allocate 512-byte sectors sequentially:
    // Sector 0 = FAT (supports up to 128 sectors = 64 KB total file, plenty for synthetic fixtures)
    let mut sectors: Vec<[u8; SECTOR_SIZE]> = vec![[0u8; SECTOR_SIZE]];
    let mut fat: Vec<u32> = vec![FATSECT];

    let alloc_chain =
        |sectors: &mut Vec<[u8; SECTOR_SIZE]>, fat: &mut Vec<u32>, data: &[u8]| -> u32 {
            if data.is_empty() {
                return ENDOFCHAIN;
            }
            let start = sectors.len() as u32;
            let n_sec = data.len().div_ceil(SECTOR_SIZE);
            for i in 0..n_sec {
                let mut s = [0u8; SECTOR_SIZE];
                let off = i * SECTOR_SIZE;
                let take = (data.len() - off).min(SECTOR_SIZE);
                s[..take].copy_from_slice(&data[off..off + take]);
                sectors.push(s);
                let next = if i + 1 < n_sec {
                    start + (i as u32) + 1
                } else {
                    ENDOFCHAIN
                };
                fat.push(next);
            }
            start
        };

    // Write Mini-FAT
    let (first_minifat_sec, num_minifat_sec) = if !mini_fat.is_empty() {
        let mut mf_bytes = Vec::with_capacity(mini_fat.len() * 4);
        for &v in &mini_fat {
            mf_bytes.extend_from_slice(&v.to_le_bytes());
        }
        let start = alloc_chain(&mut sectors, &mut fat, &mf_bytes);
        let cnt = mf_bytes.len().div_ceil(SECTOR_SIZE) as u32;
        (start, cnt)
    } else {
        (ENDOFCHAIN, 0u32)
    };

    // Write Mini-Stream under Root Entry
    if !mini_stream.is_empty() {
        let start = alloc_chain(&mut sectors, &mut fat, &mini_stream);
        dir_records[0].2 = start;
        dir_records[0].3 = mini_stream.len();
    }

    // Write regular-FAT streams
    for (dir_idx, data) in regular_streams {
        let start = alloc_chain(&mut sectors, &mut fat, data);
        dir_records[dir_idx].2 = start;
    }

    // Serialize Directory entries (128 bytes each)
    let mut dir_bytes = Vec::with_capacity(dir_records.len() * 128);
    for (name, obj_type, start_sec, size) in &dir_records {
        let mut entry = [0u8; 128];
        let utf16 = encode_utf16le(name, true);
        let name_len = utf16.len().min(64);
        entry[0..name_len].copy_from_slice(&utf16[..name_len]);
        entry[0x40..0x42].copy_from_slice(&(name_len as u16).to_le_bytes());
        entry[0x42] = *obj_type;
        entry[0x43] = 1; // black node
        entry[0x44..0x48].copy_from_slice(&FREESECT.to_le_bytes());
        entry[0x48..0x4C].copy_from_slice(&FREESECT.to_le_bytes());
        entry[0x4C..0x50].copy_from_slice(&FREESECT.to_le_bytes());
        entry[0x74..0x78].copy_from_slice(&start_sec.to_le_bytes());
        entry[0x78..0x7C].copy_from_slice(&(*size as u32).to_le_bytes());
        dir_bytes.extend_from_slice(&entry);
    }
    let first_dir_sec = alloc_chain(&mut sectors, &mut fat, &dir_bytes);

    // Populate FAT sector 0
    assert!(
        fat.len() <= 128,
        "Synthetic OLE2 fixture exceeds 1 FAT sector"
    );
    for i in 0..128 {
        let val = fat.get(i).copied().unwrap_or(FREESECT);
        sectors[0][i * 4..i * 4 + 4].copy_from_slice(&val.to_le_bytes());
    }

    // Build 512-byte CFBF header
    let mut hdr = [0u8; SECTOR_SIZE];
    hdr[0..8].copy_from_slice(&OLE2_MAGIC);
    hdr[0x18..0x1A].copy_from_slice(&0x003Eu16.to_le_bytes()); // minor version
    hdr[0x1A..0x1C].copy_from_slice(&3u16.to_le_bytes()); // major version 3 (512B sectors)
    hdr[0x1C..0x1E].copy_from_slice(&0xFFFEu16.to_le_bytes()); // little-endian
    hdr[0x1E..0x20].copy_from_slice(&9u16.to_le_bytes()); // sector shift = 9 (512B)
    hdr[0x20..0x22].copy_from_slice(&6u16.to_le_bytes()); // mini sector shift = 6 (64B)
    hdr[0x2C..0x30].copy_from_slice(&1u32.to_le_bytes()); // num FAT sectors = 1
    hdr[0x30..0x34].copy_from_slice(&first_dir_sec.to_le_bytes());
    hdr[0x38..0x3C].copy_from_slice(&(MINI_CUTOFF as u32).to_le_bytes());
    hdr[0x3C..0x40].copy_from_slice(&first_minifat_sec.to_le_bytes());
    hdr[0x40..0x44].copy_from_slice(&num_minifat_sec.to_le_bytes());
    hdr[0x44..0x48].copy_from_slice(&ENDOFCHAIN.to_le_bytes()); // first DIFAT
    hdr[0x48..0x4C].copy_from_slice(&0u32.to_le_bytes()); // num DIFAT
    hdr[0x4C..0x50].copy_from_slice(&0u32.to_le_bytes()); // DIFAT[0] = FAT sector 0
    for i in 1..109 {
        hdr[0x4C + i * 4..0x4C + i * 4 + 4].copy_from_slice(&FREESECT.to_le_bytes());
    }

    let mut out = Vec::with_capacity((1 + sectors.len()) * SECTOR_SIZE);
    out.extend_from_slice(&hdr);
    for s in &sectors {
        out.extend_from_slice(s);
    }
    out
}

// ============================================================================
// 1. Nikon `.nd2` Round-Trip & Fallback Tests
// ============================================================================

#[test]
fn test_nd2_clx_xml_json_uncompressed_zlib_zstd_and_lossy_fallback() {
    // 1A: ND2 v3 with CLX LiteVariant binary metadata (including zlib-compressed CLX level),
    //     2 channels x 2 Z-slices, 12-bit stored in u16, uncompressed + trailing chunk map.
    let mut attrs_clx = Vec::new();
    push_clx_u32(&mut attrs_clx, "uiWidth", 3);
    push_clx_u32(&mut attrs_clx, "uiHeight", 2);
    push_clx_u32(&mut attrs_clx, "uiComp", 2);
    push_clx_u32(&mut attrs_clx, "uiBpcInMemory", 16);
    push_clx_u32(&mut attrs_clx, "uiBpcSignificant", 12);
    push_clx_u32(&mut attrs_clx, "uiSequenceCount", 2);
    push_clx_u32(&mut attrs_clx, "eCompression", ND2_COMPRESSION_NONE);

    let mut inner_meta = Vec::new();
    push_clx_f64(&mut inner_meta, "dCalibration", 0.325);
    push_clx_f64(&mut inner_meta, "dZStep", 1.5);
    let mut z_loop = Vec::new();
    push_clx_u32(&mut z_loop, "uiCount", 2);
    push_clx_level(&mut inner_meta, "ZStackLoop", 1, &z_loop);

    let mut ch0 = Vec::new();
    push_clx_string(&mut ch0, "sName", "GFP");
    push_clx_u32(&mut ch0, "uiColor", 0x0000_FF00); // #00FF00
    push_clx_f64(&mut ch0, "dEmissionWavelength", 510.0);
    let mut ch1 = Vec::new();
    push_clx_string(&mut ch1, "sName", "mCherry");
    push_clx_u32(&mut ch1, "uiColor", 0x00FF_00FF); // #FF00FF
    push_clx_f64(&mut ch1, "dEmissionWavelength", 610.0);
    push_clx_level(&mut inner_meta, "Plane0", 3, &ch0);
    push_clx_level(&mut inner_meta, "Plane1", 3, &ch1);

    let mut meta_clx = Vec::new();
    push_clx_compress(&mut meta_clx, "SLxExperiment", &inner_meta);

    // Frame 0 (Z=0): 6 pixels x 2 channels interleaved
    let z0_c0: Vec<u16> = vec![100, 200, 300, 400, 500, 4095];
    let z0_c1: Vec<u16> = vec![11, 22, 33, 44, 55, 66];
    let z1_c0: Vec<u16> = vec![1000, 1100, 1200, 1300, 1400, 1500];
    let z1_c1: Vec<u16> = vec![700, 800, 900, 1000, 1100, 1200];

    let pack_frame = |ts_ms: f64, c0: &[u16], c1: &[u16]| -> Vec<u8> {
        let mut out = ts_ms.to_le_bytes().to_vec();
        for (&a, &b) in c0.iter().zip(c1.iter()) {
            out.extend_from_slice(&a.to_le_bytes());
            out.extend_from_slice(&b.to_le_bytes());
        }
        out
    };

    let nd2_clx = build_synthetic_nd2(
        &[
            ("ImageAttributesLV!", attrs_clx),
            ("ImageMetadataLV!", meta_clx),
            ("ImageDataSeq|0!", pack_frame(100.0, &z0_c0, &z0_c1)),
            ("ImageDataSeq|1!", pack_frame(350.0, &z1_c0, &z1_c1)),
        ],
        true,
    );

    let sniff = sniff_format(&nd2_clx, Some("organoid.nd2"));
    assert_eq!(sniff.format, DetectedFormat::NikonNd2);
    assert!(!sniff.requires_external_bridge);

    let dec = decode_bytes(&nd2_clx, Some("organoid.nd2")).unwrap();
    assert_eq!(dec.format, DetectedFormat::NikonNd2);
    assert_eq!(
        (dec.size_x, dec.size_y, dec.size_c, dec.size_z, dec.size_t),
        (3, 2, 2, 2, 1)
    );
    assert_eq!(dec.source_pixel_type, PixelType::U12);
    assert_eq!(dec.effective_bit_depth, 12);
    assert!((dec.calibration.size_x.unwrap() - 0.325).abs() < 1e-9);
    assert!((dec.calibration.size_z.unwrap() - 1.5).abs() < 1e-9);
    assert_eq!(dec.calibration.unit, "µm");
    // Single-timepoint Z-stack (size_t == 1) must not report adjacent Z-slice delay as time_increment_s.
    assert_eq!(dec.calibration.time_increment_s, None);
    assert_eq!(dec.channels[0].name, "GFP");
    assert_eq!(dec.channels[0].color_hex.as_deref(), Some("#00FF00"));
    assert_eq!(dec.channels[1].name, "mCherry");
    assert_eq!(dec.channels[1].emission_nm, Some(610.0));
    assert_eq!(dec.planes.len(), 4);
    assert_eq!(dec.planes[0].pixels, PixelBuffer::U16(z0_c0));
    assert_eq!(dec.planes[1].pixels, PixelBuffer::U16(z0_c1));
    assert_eq!(dec.planes[2].pixels, PixelBuffer::U16(z1_c0));
    assert_eq!(dec.planes[3].pixels, PixelBuffer::U16(z1_c1));

    // 1B: ND2 v2 XML metadata + zlib-compressed 16-bit frame (no chunk map -> sequential scan)
    let xml_meta = r#"<variant>
        <uiWidth value="2"/>
        <uiHeight value="2"/>
        <uiComp value="1"/>
        <uiBpcInMemory value="16"/>
        <uiBpcSignificant value="16"/>
        <eCompression value="1"/>
        <dCalibration value="0.5"/>
    </variant>"#;
    let px_zlib: Vec<u16> = vec![1024, 2048, 32768, 65535];
    let mut raw_u16 = Vec::new();
    for &p in &px_zlib {
        raw_u16.extend_from_slice(&p.to_le_bytes());
    }
    let mut frame_zlib = 0.0f64.to_le_bytes().to_vec();
    frame_zlib.extend_from_slice(&miniz_oxide::deflate::compress_to_vec_zlib(&raw_u16, 6));
    let nd2_zlib = build_synthetic_nd2(
        &[
            ("ImageAttributes!", xml_meta.as_bytes().to_vec()),
            ("ImageDataSeq|0!", frame_zlib),
        ],
        false,
    );
    let dec_zlib = decode_bytes(&nd2_zlib, Some("zlib_v2.nd2")).unwrap();
    assert_eq!(dec_zlib.source_pixel_type, PixelType::U16);
    assert_eq!(dec_zlib.planes[0].pixels, PixelBuffer::U16(px_zlib));
    assert!((dec_zlib.calibration.size_x.unwrap() - 0.5).abs() < 1e-9);

    // 1C: ND2 JSON metadata + Zstd-compressed float32 frame
    let json_meta = r##"{
        "uiWidth": 2,
        "uiHeight": 2,
        "uiComp": 1,
        "uiBpcInMemory": 32,
        "pixelType": "float32",
        "compression": "zstd",
        "dCalibration": 0.16,
        "channels": [{"name": "Ratio340_380", "colorHex": "#00FFFF"}]
    }"##;
    let px_f32 = vec![0.25f32, 1.5, 42.75, 1024.125];
    let mut raw_f32 = Vec::new();
    for &v in &px_f32 {
        raw_f32.extend_from_slice(&v.to_le_bytes());
    }
    let mut frame_zstd = 0.0f64.to_le_bytes().to_vec();
    frame_zstd.extend_from_slice(&ruzstd::encoding::compress_to_vec(
        Cursor::new(&raw_f32),
        ruzstd::encoding::CompressionLevel::Fastest,
    ));
    let nd2_zstd = build_synthetic_nd2(
        &[
            ("ImageAttributes!", json_meta.as_bytes().to_vec()),
            ("ImageDataSeq|0!", frame_zstd),
        ],
        true,
    );
    let dec_zstd = decode_bytes(&nd2_zstd, Some("zstd_float.nd2")).unwrap();
    assert_eq!(dec_zstd.source_pixel_type, PixelType::F32);
    assert_eq!(dec_zstd.planes[0].pixels, PixelBuffer::F32(px_f32));
    assert_eq!(dec_zstd.channels[0].name, "Ratio340_380");

    // 1D: Lossy compression -> graceful ExternalBridgeRequired fallback
    let lossy_json = r#"{"uiWidth":2,"uiHeight":2,"uiComp":1,"uiBpcInMemory":8,"eCompression":2}"#;
    let nd2_lossy = build_synthetic_nd2(
        &[
            ("ImageAttributes!", lossy_json.as_bytes().to_vec()),
            ("ImageDataSeq|0!", vec![0u8; 16]),
        ],
        true,
    );
    let _ = ND2_COMPRESSION_LOSSY;
    let _ = (ND2_COMPRESSION_ZLIB, ND2_COMPRESSION_ZSTD);
    match decode_bytes(&nd2_lossy, Some("lossy.nd2")).unwrap_err() {
        CodecError::ExternalBridgeRequired { format, .. } => {
            assert_eq!(format, DetectedFormat::NikonNd2);
        }
        other => panic!("Expected ExternalBridgeRequired for lossy ND2, got {other:?}"),
    }
}

// ============================================================================
// 2. Leica `.lif` Round-Trip & Multi-Series Tests
// ============================================================================

#[test]
fn test_lif_v2_and_v1_utf16le_xml_multiseries_and_strides() {
    // Series 0: 3x2, 2 channels (12-bit stored in u16), 2 Z slices, pixel-interleaved via BytesInc!
    // Series 1: 2x2, 1 channel float32 in MemBlock_1
    let xml = r#"<?xml version="1.0" encoding="ISO-8859-1"?>
    <LMSDataContainerHeader Version="2">
      <Element Name="Experiment">
        <Children>
          <Element Name="Neurons_ZStack">
            <Data>
              <Image>
                <ImageDescription>
                  <Channels>
                    <ChannelDescription DataType="0" ChannelTag="3" Resolution="12" NameOfMeasuredQuantity="Nuclei" LUTName="Blue" BytesInc="0" Min="0" Max="4095"/>
                    <ChannelDescription DataType="0" ChannelTag="2" Resolution="12" NameOfMeasuredQuantity="MAP2" LUTName="Green" BytesInc="2" Min="0" Max="4095"/>
                  </Channels>
                  <Dimensions>
                    <DimensionDescription DimID="1" NumberOfElements="3" Origin="0" Length="4.0e-7" Unit="m" BytesInc="4"/>
                    <DimensionDescription DimID="2" NumberOfElements="2" Origin="0" Length="2.0e-7" Unit="m" BytesInc="12"/>
                    <DimensionDescription DimID="3" NumberOfElements="2" Origin="0" Length="1.2e-6" Unit="m" BytesInc="24"/>
                    <DimensionDescription DimID="4" NumberOfElements="1" Origin="0" Length="0" Unit="s" BytesInc="48"/>
                  </Dimensions>
                </ImageDescription>
              </Image>
            </Data>
            <Memory Size="48" MemoryBlockID="MemBlock_0"/>
          </Element>
          <Element Name="RatioMap_F32">
            <Memory Size="16" MemoryBlockID="MemBlock_1"/>
            <Data>
              <Image>
                <ImageDescription>
                  <Channels>
                    <ChannelDescription DataType="1" ChannelTag="0" Resolution="32" NameOfMeasuredQuantity="FRET" LUTName="Gray" BytesInc="0"/>
                  </Channels>
                  <Dimensions>
                    <DimensionDescription DimID="1" NumberOfElements="2" Origin="0" Length="0.5" Unit="um" BytesInc="4"/>
                    <DimensionDescription DimID="2" NumberOfElements="2" Origin="0" Length="0.5" Unit="um" BytesInc="8"/>
                  </Dimensions>
                </ImageDescription>
              </Image>
            </Data>
          </Element>
        </Children>
      </Element>
    </LMSDataContainerHeader>"#;

    let z0_c0: Vec<u16> = vec![10, 20, 30, 40, 50, 60];
    let z0_c1: Vec<u16> = vec![1000, 1100, 1200, 1300, 1400, 4095];
    let z1_c0: Vec<u16> = vec![70, 80, 90, 100, 110, 120];
    let z1_c1: Vec<u16> = vec![2000, 2100, 2200, 2300, 2400, 2500];
    let mut mem0 = Vec::new();
    for (&a, &b) in z0_c0.iter().zip(z0_c1.iter()) {
        mem0.extend_from_slice(&a.to_le_bytes());
        mem0.extend_from_slice(&b.to_le_bytes());
    }
    for (&a, &b) in z1_c0.iter().zip(z1_c1.iter()) {
        mem0.extend_from_slice(&a.to_le_bytes());
        mem0.extend_from_slice(&b.to_le_bytes());
    }

    let f32_vals = vec![1.25f32, 2.5, 3.75, 5.0];
    let mut mem1 = Vec::new();
    for &v in &f32_vals {
        mem1.extend_from_slice(&v.to_le_bytes());
    }

    let lif_bytes = build_synthetic_lif(xml, &[("MemBlock_0", mem0), ("MemBlock_1", mem1)], true);

    let sniff = sniff_format(&lif_bytes, Some("confocal.lif"));
    assert_eq!(sniff.format, DetectedFormat::LeicaLif);
    assert!(!sniff.requires_external_bridge);

    let s0 = decode_bytes(&lif_bytes, Some("confocal.lif")).unwrap();
    assert_eq!(s0.format, DetectedFormat::LeicaLif);
    assert_eq!(
        (s0.size_x, s0.size_y, s0.size_c, s0.size_z, s0.size_t),
        (3, 2, 2, 2, 1)
    );
    assert_eq!(s0.source_pixel_type, PixelType::U12);
    assert_eq!(s0.effective_bit_depth, 12);
    // 4.0e-7 m / (3 - 1) = 2.0e-7 m = 0.2 µm
    assert!((s0.calibration.size_x.unwrap() - 0.2).abs() < 1e-9);
    assert!((s0.calibration.size_y.unwrap() - 0.2).abs() < 1e-9);
    assert!((s0.calibration.size_z.unwrap() - 1.2).abs() < 1e-9);
    assert_eq!(s0.calibration.unit, "µm");
    assert_eq!(s0.channels[0].name, "Nuclei");
    assert_eq!(s0.channels[0].color_hex.as_deref(), Some("#0000FF"));
    assert_eq!(s0.channels[1].name, "MAP2");
    assert_eq!(s0.channels[1].color_hex.as_deref(), Some("#00FF00"));
    assert_eq!(
        s0.metadata.get("lif.series_count").map(String::as_str),
        Some("2")
    );
    assert_eq!(s0.planes[0].pixels, PixelBuffer::U16(z0_c0));
    assert_eq!(s0.planes[1].pixels, PixelBuffer::U16(z0_c1));
    assert_eq!(s0.planes[2].pixels, PixelBuffer::U16(z1_c0));
    assert_eq!(s0.planes[3].pixels, PixelBuffer::U16(z1_c1));

    // Decode Series 1 (float32) where <Memory> preceded <Data><Image>
    let s1 = decode_lif_series(&lif_bytes, "confocal.lif", 1).unwrap();
    assert_eq!(s1.source_pixel_type, PixelType::F32);
    assert_eq!(s1.planes[0].pixels, PixelBuffer::F32(f32_vals));
    assert!((s1.calibration.size_x.unwrap() - 0.5).abs() < 1e-9);

    // LIF v1 (u32 memory size) 8-bit grayscale
    let xml_v1 = r#"<LMSDataContainerHeader Version="1">
      <Element Name="LegacyV1">
        <Data><Image><ImageDescription>
          <Channels><ChannelDescription DataType="0" Resolution="8" LUTName="Gray"/></Channels>
          <Dimensions>
            <DimensionDescription DimID="1" NumberOfElements="2" Length="1.0" Unit="um"/>
            <DimensionDescription DimID="2" NumberOfElements="2" Length="1.0" Unit="um"/>
          </Dimensions>
        </ImageDescription></Image></Data>
        <Memory Size="4" MemoryBlockID="M0"/>
      </Element>
    </LMSDataContainerHeader>"#;
    let lif_v1 = build_synthetic_lif(xml_v1, &[("M0", vec![10, 20, 30, 40])], false);
    let dec_v1 = decode_bytes(&lif_v1, Some("legacy_v1.lif")).unwrap();
    assert_eq!(
        dec_v1.planes[0].pixels,
        PixelBuffer::U8(vec![10, 20, 30, 40])
    );
}

// ============================================================================
// 3. Bio-Rad `.scn` & Leica `.scn` Disambiguation Tests
// ============================================================================

#[test]
fn test_biorad_scn_hybrid_raw_detector_embedded_tiff_and_leica_disambiguation() {
    // 3A: Bio-Rad ChemiDoc TIFF/XML hybrid `.scn` (16-bit lossless blot)
    let blot_px: Vec<u16> = vec![120, 450, 12800, 65000, 300, 900];
    let biorad_xml = r#"<?xml version="1.0"?>
    <BioRadScn>
      <Imager>ChemiDoc MP</Imager>
      <Application>Chemiluminescence</Application>
      <ExposureSec>12.5</ExposureSec>
      <PixelSizeUm>64.0</PixelSizeUm>
      <GelType>PVDF Membrane</GelType>
      <SignificantBits>16</SignificantBits>
    </BioRadScn>"#;
    let hybrid_scn = encode_tiff_u16(3, 2, 1, &blot_px, Some(biorad_xml)).unwrap();
    let s_hybrid = sniff_format(&hybrid_scn, Some("western_blot.scn"));
    assert_eq!(s_hybrid.format, DetectedFormat::BioRadScn);
    assert!(!s_hybrid.requires_external_bridge);

    let dec_hybrid = decode_bytes(&hybrid_scn, Some("western_blot.scn")).unwrap();
    assert_eq!(dec_hybrid.format, DetectedFormat::BioRadScn);
    assert_eq!(dec_hybrid.source_pixel_type, PixelType::U16);
    assert_eq!(
        dec_hybrid.planes[0].pixels,
        PixelBuffer::U16(blot_px.clone())
    );
    assert!((dec_hybrid.calibration.size_x.unwrap() - 64.0).abs() < 1e-9);
    assert_eq!(
        dec_hybrid.metadata.get("scn.imager").map(String::as_str),
        Some("ChemiDoc MP")
    );
    assert_eq!(
        dec_hybrid
            .metadata
            .get("scn.application")
            .map(String::as_str),
        Some("Chemiluminescence")
    );

    // 3B: Bio-Rad Image Lab binary header + SCND 16-bit raw detector buffer (zlib compressed, 2 channels)
    let ch0: Vec<u16> = vec![500, 1000, 2000, 4000];
    let ch1: Vec<u16> = vec![100, 200, 300, 60000];
    let mut raw_2ch = Vec::new();
    for &p in ch0.iter().chain(ch1.iter()) {
        raw_2ch.extend_from_slice(&p.to_le_bytes());
    }
    let scnd_xml = r#"<ImageLab>
      <Imager>ChemiDoc Touch</Imager>
      <Application>Stain-Free Blot</Application>
      <ExposureMs>450</ExposureMs>
      <Channel Name="Stain-Free" ExposureMs="450"/>
      <Channel Name="Chemi" ExposureMs="15000"/>
    </ImageLab>"#;
    let bin_scn = build_synthetic_biorad_scnd(&SyntheticScndSpec {
        width: 2,
        height: 2,
        channels: 2,
        bits_per_sample: 16,
        compression: BIORAD_COMP_ZLIB,
        pixel_size_um: 50.0,
        xml: scnd_xml,
        raw_pixels: &raw_2ch,
    });
    let _ = BIORAD_COMP_NONE;
    let s_bin = sniff_format(&bin_scn, Some("multiplex.scn"));
    assert_eq!(s_bin.format, DetectedFormat::BioRadScn);
    let dec_bin = decode_bytes(&bin_scn, Some("multiplex.scn")).unwrap();
    assert_eq!(dec_bin.size_c, 2);
    assert_eq!(dec_bin.planes[0].pixels, PixelBuffer::U16(ch0));
    assert_eq!(dec_bin.planes[1].pixels, PixelBuffer::U16(ch1));
    assert!((dec_bin.calibration.size_x.unwrap() - 50.0).abs() < 1e-9);
    assert_eq!(dec_bin.channels[0].name, "Stain-Free");
    assert_eq!(dec_bin.channels[1].name, "Chemi");

    // 3C: Bio-Rad Image Lab wrapper embedding a raw TIFF + XML
    let mut wrapped = b"\x00\x00Generated by Image Lab 6.1.0\x00".to_vec();
    wrapped.extend_from_slice(b"<GelImage><Imager>Gel Doc EZ</Imager></GelImage>\x00");
    wrapped.extend_from_slice(&encode_tiff_u16(3, 2, 1, &blot_px, None).unwrap());
    let dec_wrapped = decode_bytes(&wrapped, Some("wrapped.scn")).unwrap();
    assert_eq!(dec_wrapped.format, DetectedFormat::BioRadScn);
    assert_eq!(
        dec_wrapped.planes[0].pixels,
        PixelBuffer::U16(blot_px.clone())
    );
    assert_eq!(
        dec_wrapped.metadata.get("scn.imager").map(String::as_str),
        Some("Gel Doc EZ")
    );

    // 3D: Standard Bio-Rad-exported `.tif` MUST stay DetectedFormat::Tiff
    let exported_tif =
        encode_tiff_u16(3, 2, 1, &blot_px, Some("Generated by Image Lab 6.1")).unwrap();
    assert_eq!(
        sniff_format(&exported_tif, Some("export.tif")).format,
        DetectedFormat::Tiff
    );

    // 3E: Leica `.scn` MUST stay DetectedFormat::LeicaScn with ExternalBridgeRequired
    let leica_desc = r#"<scn xmlns="http://www.leica-microsystems.com/scn/2010/10/01"/>"#;
    let leica_page = TiffWritePage::from_u8(2, 2, 3, &[0u8; 12], Some(leica_desc)).unwrap();
    let leica_scn = encode_tiff_pages(&[leica_page], true).unwrap();
    let s_leica = sniff_format(&leica_scn, Some("slide.scn"));
    assert_eq!(s_leica.format, DetectedFormat::LeicaScn);
    assert!(s_leica.requires_external_bridge);
    match decode_bytes(&leica_scn, Some("slide.scn")).unwrap_err() {
        CodecError::ExternalBridgeRequired { format, .. } => {
            assert_eq!(format, DetectedFormat::LeicaScn);
        }
        other => panic!("Expected ExternalBridgeRequired for Leica .scn, got {other:?}"),
    }
}

// ============================================================================
// 4. Zeiss `.lsm` (`CZ-LSMINFO` Tag 34412) Round-Trip Tests
// ============================================================================

#[test]
fn test_zeiss_lsm_cz_lsminfo_tag_34412_multichannel_zstack_and_thumbnails() {
    let z0_c0: Vec<u16> = vec![100, 200, 300, 400, 500, 4095];
    let z0_c1: Vec<u16> = vec![15, 25, 35, 45, 55, 65];
    let z1_c0: Vec<u16> = vec![600, 700, 800, 900, 1000, 1100];
    let z1_c1: Vec<u16> = vec![115, 125, 135, 145, 155, 165];

    let mut z0_interleaved = Vec::new();
    for (&a, &b) in z0_c0.iter().zip(z0_c1.iter()) {
        z0_interleaved.push(a);
        z0_interleaved.push(b);
    }
    let mut z1_interleaved = Vec::new();
    for (&a, &b) in z1_c0.iter().zip(z1_c1.iter()) {
        z1_interleaved.push(a);
        z1_interleaved.push(b);
    }

    let lsm_bytes = build_synthetic_zeiss_lsm(3, 2, &z0_interleaved, &z1_interleaved);

    // Must classify as ZeissLsm purely via tag 34412 EVEN when filename ends in `.tif`!
    assert_eq!(
        sniff_format(&lsm_bytes, Some("renamed.tif")).format,
        DetectedFormat::ZeissLsm
    );
    let s_lsm = sniff_format(&lsm_bytes, Some("confocal.lsm"));
    assert_eq!(s_lsm.format, DetectedFormat::ZeissLsm);
    assert!(!s_lsm.requires_external_bridge);

    let dec = decode_bytes(&lsm_bytes, Some("confocal.lsm")).unwrap();
    assert_eq!(dec.format, DetectedFormat::ZeissLsm);
    assert_eq!(
        (dec.size_x, dec.size_y, dec.size_c, dec.size_z, dec.size_t),
        (3, 2, 2, 2, 1)
    );
    assert_eq!(dec.source_pixel_type, PixelType::U12);
    assert_eq!(dec.effective_bit_depth, 12);
    assert!((dec.calibration.size_x.unwrap() - 0.25).abs() < 1e-9);
    assert!((dec.calibration.size_y.unwrap() - 0.25).abs() < 1e-9);
    assert!((dec.calibration.size_z.unwrap() - 0.80).abs() < 1e-9);
    assert!((dec.calibration.time_increment_s.unwrap() - 2.5).abs() < 1e-9);
    assert_eq!(dec.calibration.unit, "µm");

    assert_eq!(dec.channels[0].name, "DAPI");
    assert_eq!(dec.channels[0].color_hex.as_deref(), Some("#0000FF"));
    assert_eq!(dec.channels[0].fluorophore.as_deref(), Some("DAPI"));
    assert_eq!(dec.channels[0].excitation_nm, Some(405.0));
    assert!((dec.channels[0].emission_nm.unwrap() - 450.0).abs() < 1e-6);

    assert_eq!(dec.channels[1].name, "GFP");
    assert_eq!(dec.channels[1].color_hex.as_deref(), Some("#00FF00"));
    assert_eq!(
        dec.channels[1].fluorophore.as_deref(),
        Some("Alexa Fluor 488")
    );
    assert_eq!(dec.channels[1].excitation_nm, Some(488.0));
    assert!((dec.channels[1].emission_nm.unwrap() - 525.0).abs() < 1e-6);

    assert_eq!(
        dec.metadata.get("lsm.objective").map(String::as_str),
        Some("Plan-Apochromat 63x/1.4 Oil")
    );
    assert_eq!(
        dec.metadata.get("lsm.thumbnail_ifds").map(String::as_str),
        Some("2")
    );

    assert_eq!(dec.planes.len(), 4);
    assert_eq!(dec.planes[0].pixels, PixelBuffer::U16(z0_c0));
    assert_eq!(dec.planes[1].pixels, PixelBuffer::U16(z0_c1));
    assert_eq!(dec.planes[2].pixels, PixelBuffer::U16(z1_c0));
    assert_eq!(dec.planes[3].pixels, PixelBuffer::U16(z1_c1));
}

// ============================================================================
// 5. Olympus / Evident `.oir`, `.vsi` (TIFF + ETS), and `.oib` (OLE2) Tests
// ============================================================================

#[test]
fn test_olympus_oir_vsi_ets_and_oib_ole2_roundtrip() {
    // 5A: Olympus `.oir` (XML metadata + raw, zlib, and zstd 12-bit/u16 frames + block index)
    let oir_xml = r##"<?xml version="1.0"?>
    <lsmimage:imageProperties>
      <width>2</width>
      <height>2</height>
      <bitCounts>12</bitCounts>
      <depth>2</depth>
      <axis paramName="X" step="0.21"/>
      <axis paramName="Y" step="0.21"/>
      <axis paramName="Z" step="0.60"/>
      <channel name="Alexa488" dyeName="AF488" excitationWavelength="488" emissionWavelength="520" color="#00FF00"/>
      <channel name="Alexa568" dyeName="AF568" excitationWavelength="561" emissionWavelength="603" color="#FF4400"/>
      <channel name="Alexa647" dyeName="AF647" excitationWavelength="640" emissionWavelength="670" color="#FF00FF"/>
      <microscope>FV3000</microscope>
    </lsmimage:imageProperties>"##;

    let c0: Vec<u16> = vec![10, 20, 30, 4095];
    let c1: Vec<u16> = vec![100, 200, 300, 400];
    let c2: Vec<u16> = vec![500, 600, 700, 800];
    let to_le = |v: &[u16]| -> Vec<u8> {
        let mut out = Vec::with_capacity(v.len() * 2);
        for &x in v {
            out.extend_from_slice(&x.to_le_bytes());
        }
        out
    };
    let c0_raw = to_le(&c0);
    let c1_zlib = miniz_oxide::deflate::compress_to_vec_zlib(&to_le(&c1), 6);
    let c2_zstd = ruzstd::encoding::compress_to_vec(
        Cursor::new(&to_le(&c2)),
        ruzstd::encoding::CompressionLevel::Fastest,
    );
    let oir_bytes = build_synthetic_oir(
        oir_xml,
        &[
            ("l0_c0_z0_t0", OIR_COMP_NONE, c0_raw),
            ("l0_c1_z0_t0", OIR_COMP_ZLIB, c1_zlib),
            ("l0_c2_z0_t0", OIR_COMP_ZSTD, c2_zstd),
        ],
        true,
    );

    let s_oir = sniff_format(&oir_bytes, Some("fv3000.oir"));
    assert_eq!(s_oir.format, DetectedFormat::OlympusOir);
    assert!(!s_oir.requires_external_bridge);
    let dec_oir = decode_bytes(&oir_bytes, Some("fv3000.oir")).unwrap();
    assert_eq!(dec_oir.format, DetectedFormat::OlympusOir);
    assert_eq!((dec_oir.size_x, dec_oir.size_y, dec_oir.size_c), (2, 2, 3));
    assert_eq!(dec_oir.source_pixel_type, PixelType::U12);
    assert_eq!(dec_oir.effective_bit_depth, 12);
    assert!((dec_oir.calibration.size_x.unwrap() - 0.21).abs() < 1e-9);
    assert!((dec_oir.calibration.size_z.unwrap() - 0.60).abs() < 1e-9);
    assert_eq!(dec_oir.channels[0].excitation_nm, Some(488.0));
    assert_eq!(dec_oir.planes[0].pixels, PixelBuffer::U16(c0));
    assert_eq!(dec_oir.planes[1].pixels, PixelBuffer::U16(c1));
    assert_eq!(dec_oir.planes[2].pixels, PixelBuffer::U16(c2));

    // OIR unsupported compression -> ExternalBridgeRequired
    let oir_bad_comp =
        build_synthetic_oir(oir_xml, &[("l0_c0_z0_t0", 99, vec![1, 2, 3, 4])], false);
    match decode_bytes(&oir_bad_comp, Some("unsupported.oir")).unwrap_err() {
        CodecError::ExternalBridgeRequired { format, .. } => {
            assert_eq!(format, DetectedFormat::OlympusOir);
        }
        other => panic!("Expected ExternalBridgeRequired for unsupported OIR, got {other:?}"),
    }

    // 5B: Olympus `.vsi` — Standalone & Embedded ETS (`SIS\0`/`ETS\0`) tile pyramid
    // 4x2 Level-0 image tiled into two 2x2 tiles (tx=0, tx=1) + 2x2 Level-1 tile
    let t00: Vec<u16> = vec![10, 20, 30, 40];
    let t10: Vec<u16> = vec![50, 60, 70, 80];
    let lvl1: Vec<u16> = vec![25, 45, 65, 85];
    let ets_deflate = build_synthetic_ets(&SyntheticEtsSpec {
        tile_w: 2,
        tile_h: 2,
        image_w: 4,
        image_h: 2,
        pixel_type_code: ETS_PIXEL_U16,
        size_c: 1,
        compression: ETS_COMP_DEFLATE,
        pixel_size_um: 0.345,
        tiles: &[
            (
                0,
                0,
                0,
                miniz_oxide::deflate::compress_to_vec_zlib(&to_le(&t00), 6),
            ),
            (
                0,
                1,
                0,
                miniz_oxide::deflate::compress_to_vec_zlib(&to_le(&t10), 6),
            ),
            (
                1,
                0,
                0,
                miniz_oxide::deflate::compress_to_vec_zlib(&to_le(&lvl1), 6),
            ),
        ],
    });
    let _ = ETS_COMP_RAW;
    let s_ets = sniff_format(&ets_deflate, Some("slide.vsi"));
    assert_eq!(s_ets.format, DetectedFormat::OlympusVsi);
    let dec_ets = decode_bytes(&ets_deflate, Some("slide.vsi")).unwrap();
    assert_eq!(dec_ets.format, DetectedFormat::OlympusVsi);
    assert_eq!((dec_ets.size_x, dec_ets.size_y), (4, 2));
    assert_eq!(dec_ets.pyramid_levels.len(), 2);
    assert!((dec_ets.calibration.size_x.unwrap() - 0.345).abs() < 1e-9);
    // Stitched rows: row0=[10,20, 50,60], row1=[30,40, 70,80]
    assert_eq!(
        dec_ets.planes[0].pixels,
        PixelBuffer::U16(vec![10, 20, 50, 60, 30, 40, 70, 80])
    );
    let single_tile = decode_ets_tile(&ets_deflate, 1, 0, 0).unwrap();
    assert_eq!(single_tile.pixels, PixelBuffer::U16(lvl1));

    // Embedded ETS inside VSI TIFF via TAG_VSI_ETS_DATA
    let mut vsi_embed_page = TiffWritePage::from_u8(
        2,
        2,
        1,
        &[0, 0, 0, 0],
        Some("<cellSens><Objective>40x</Objective></cellSens>"),
    )
    .unwrap();
    vsi_embed_page
        .extra_tags
        .insert(TAG_VSI_ETS_DATA, TiffExtraTagValue::Bytes(ets_deflate));
    let vsi_embed = encode_tiff_pages(&[vsi_embed_page], false).unwrap();
    let dec_vsi_embed = decode_bytes(&vsi_embed, Some("embedded.vsi")).unwrap();
    assert_eq!(dec_vsi_embed.format, DetectedFormat::OlympusVsi);
    assert_eq!(
        dec_vsi_embed
            .metadata
            .get("vsi.objective")
            .map(String::as_str),
        Some("40x")
    );
    assert_eq!(
        dec_vsi_embed.planes[0].pixels,
        PixelBuffer::U16(vec![10, 20, 50, 60, 30, 40, 70, 80])
    );

    // TIFF-pyramid `.vsi` with tiled IFD0 + Level 1 + overview + decode_vsi_tile
    let mut vsi_l0 = TiffWritePage::from_u8(
        4,
        4,
        1,
        &[0u8; 16],
        Some(
            "<cellSens><PixelSizeX>0.275</PixelSizeX><Magnification>40</Magnification></cellSens>",
        ),
    )
    .unwrap();
    vsi_l0.tile_size = Some((2, 2));
    vsi_l0.tiles = Some(vec![
        vec![1, 2, 5, 6],
        vec![3, 4, 7, 8],
        vec![9, 10, 13, 14],
        vec![11, 12, 15, 16],
    ]);
    let vsi_l1 = TiffWritePage::from_u8(2, 2, 1, &[1, 2, 3, 4], None).unwrap();
    let vsi_ov = TiffWritePage::from_u8(2, 2, 1, &[9, 9, 9, 9], Some("overview macro")).unwrap();
    let vsi_tiff = encode_tiff_pages(&[vsi_l0, vsi_l1, vsi_ov], false).unwrap();
    let dec_vsi_tiff = decode_bytes(&vsi_tiff, Some("histology.vsi")).unwrap();
    assert_eq!(dec_vsi_tiff.format, DetectedFormat::OlympusVsi);
    assert_eq!(dec_vsi_tiff.pyramid_levels.len(), 2);
    assert!((dec_vsi_tiff.calibration.size_x.unwrap() - 0.275).abs() < 1e-9);
    assert_eq!(
        dec_vsi_tiff.planes[0].pixels,
        PixelBuffer::U8((1u8..=16).collect())
    );
    let tile_tr = decode_vsi_tile(&vsi_tiff, 0, 1).unwrap();
    assert_eq!(tile_tr.pixels, PixelBuffer::U8(vec![3, 4, 7, 8]));

    // 5B-2: 16-bit PNG-compressed ETS tile (verifies big-endian PNG -> little-endian u16 swap)
    let png_u16_vals: Vec<u16> = vec![0x1234, 0xABCD, 0x00FF, 0x8001];
    let mut png_bytes = Vec::new();
    {
        let mut enc = png::Encoder::new(&mut png_bytes, 2, 2);
        enc.set_color(png::ColorType::Grayscale);
        enc.set_depth(png::BitDepth::Sixteen);
        let mut writer = enc.write_header().unwrap();
        let mut be_data = Vec::with_capacity(png_u16_vals.len() * 2);
        for &v in &png_u16_vals {
            be_data.extend_from_slice(&v.to_be_bytes());
        }
        writer.write_image_data(&be_data).unwrap();
    }
    let ets_png16 = build_synthetic_ets(&SyntheticEtsSpec {
        tile_w: 2,
        tile_h: 2,
        image_w: 2,
        image_h: 2,
        pixel_type_code: ETS_PIXEL_U16,
        size_c: 1,
        compression: ETS_COMP_PNG,
        pixel_size_um: 0.25,
        tiles: &[(0, 0, 0, png_bytes)],
    });
    let dec_ets_png16 = decode_bytes(&ets_png16, Some("fluo16_png.vsi")).unwrap();
    assert_eq!(dec_ets_png16.source_pixel_type, PixelType::U16);
    assert_eq!(
        dec_ets_png16.planes[0].pixels,
        PixelBuffer::U16(png_u16_vals)
    );

    // 5B-3: 16-bit lossless JPEG 2000 ETS tile (Ssiz = 15 -> 16-bit unsigned, DC shift = 32768)
    let mut j2k_16 = Vec::new();
    j2k_16.extend_from_slice(&[0xFF, 0x4F]); // SOC
    j2k_16.extend_from_slice(&[0xFF, 0x51]); // SIZ
    j2k_16.extend_from_slice(&41u16.to_be_bytes()); // Lsiz = 38 + 3 (1 component)
    j2k_16.extend_from_slice(&0u16.to_be_bytes()); // Rsiz
    j2k_16.extend_from_slice(&2u32.to_be_bytes()); // Xsiz = 2
    j2k_16.extend_from_slice(&2u32.to_be_bytes()); // Ysiz = 2
    j2k_16.extend_from_slice(&0u32.to_be_bytes()); // XOsiz
    j2k_16.extend_from_slice(&0u32.to_be_bytes()); // YOsiz
    j2k_16.extend_from_slice(&2u32.to_be_bytes()); // XTsiz = 2
    j2k_16.extend_from_slice(&2u32.to_be_bytes()); // YTsiz = 2
    j2k_16.extend_from_slice(&0u32.to_be_bytes()); // XTOsiz
    j2k_16.extend_from_slice(&0u32.to_be_bytes()); // YTOsiz
    j2k_16.extend_from_slice(&1u16.to_be_bytes()); // Csiz = 1
    j2k_16.extend_from_slice(&[0x0F, 0x01, 0x01]); // 16-bit unsigned (15 + 1), 1x1 subsampling
    j2k_16.extend_from_slice(&[0xFF, 0x52]); // COD
    j2k_16.extend_from_slice(&12u16.to_be_bytes());
    j2k_16.push(0x00); // Scod
    j2k_16.push(0x00); // LRCP
    j2k_16.extend_from_slice(&1u16.to_be_bytes()); // 1 layer
    j2k_16.push(0x00); // no MCT
    j2k_16.push(0x00); // 0 decomp levels
    j2k_16.push(0x02); // cb width exp
    j2k_16.push(0x02); // cb height exp
    j2k_16.push(0x00); // cb style
    j2k_16.push(0x01); // 5-3 reversible wavelet
    j2k_16.extend_from_slice(&[0xFF, 0x5C]); // QCD
    j2k_16.extend_from_slice(&4u16.to_be_bytes());
    j2k_16.push(0x40); // reversible, 2 guard bits
    j2k_16.push(0x80); // LL0 exponent = 16 (16 << 3)
    j2k_16.extend_from_slice(&[0xFF, 0x90]); // SOT
    j2k_16.extend_from_slice(&10u16.to_be_bytes());
    j2k_16.extend_from_slice(&0u16.to_be_bytes()); // Isot
    j2k_16.extend_from_slice(&15u32.to_be_bytes()); // Psot = 12 (SOT) + 2 (SOD) + 1 (empty packet)
    j2k_16.push(0x00); // TPsot
    j2k_16.push(0x01); // TNsot
    j2k_16.extend_from_slice(&[0xFF, 0x93, 0x00]); // SOD + empty packet (all 0 coeffs -> +32768 DC)
    j2k_16.extend_from_slice(&[0xFF, 0xD9]); // EOC

    let ets_j2k16 = build_synthetic_ets(&SyntheticEtsSpec {
        tile_w: 2,
        tile_h: 2,
        image_w: 2,
        image_h: 2,
        pixel_type_code: ETS_PIXEL_U16,
        size_c: 1,
        compression: ETS_COMP_JPEG2000,
        pixel_size_um: 0.25,
        tiles: &[(0, 0, 0, j2k_16)],
    });
    let dec_ets_j2k16 = decode_bytes(&ets_j2k16, Some("fluo16_j2k.vsi")).unwrap();
    assert_eq!(dec_ets_j2k16.source_pixel_type, PixelType::U16);
    assert_eq!(
        dec_ets_j2k16.planes[0].pixels,
        PixelBuffer::U16(vec![32768, 32768, 32768, 32768])
    );

    // Unsupported ETS compression (JPEG-Lossless = 5) -> ExternalBridgeRequired
    let ets_jll = build_synthetic_ets(&SyntheticEtsSpec {
        tile_w: 2,
        tile_h: 2,
        image_w: 2,
        image_h: 2,
        pixel_type_code: ETS_PIXEL_U16,
        size_c: 1,
        compression: ETS_COMP_JPEG_LOSSLESS,
        pixel_size_um: 0.5,
        tiles: &[(0, 0, 0, vec![0xFF, 0xD8, 0xFF, 0xD9])],
    });
    match decode_bytes(&ets_jll, Some("jll.vsi")).unwrap_err() {
        CodecError::ExternalBridgeRequired { format, .. } => {
            assert_eq!(format, DetectedFormat::OlympusVsi);
        }
        other => panic!("Expected ExternalBridgeRequired for ETS JLL, got {other:?}"),
    }

    // 5C: Olympus `.oib` (clean-room OLE2/CFBF with Mini-Stream INI + Regular-FAT TIFF planes)
    // Make TIFF planes > 4096 bytes (64x36 u16 = 4608 bytes) so they exercise regular FAT chains,
    // while `OibInfo.txt` and `Main.oif` (< 4096 bytes) exercise the 64-byte Mini-FAT / Mini-Stream!
    let oib_w = 64u32;
    let oib_h = 36u32;
    let ch0_px: Vec<u16> = (0..(oib_w * oib_h) as usize)
        .map(|i| ((i * 3) % 4096) as u16)
        .collect();
    let ch1_px: Vec<u16> = (0..(oib_w * oib_h) as usize)
        .map(|i| ((i * 5 + 100) % 4096) as u16)
        .collect();
    let tif_c0 = encode_tiff_u16(oib_w, oib_h, 1, &ch0_px, None).unwrap();
    let tif_c1 = encode_tiff_u16(oib_w, oib_h, 1, &ch1_px, None).unwrap();
    assert!(tif_c0.len() >= 4096);

    let oib_info = "[OibSaveInfo]\r\nStream00001=Main.oif\r\nStream00002=s_C001Z001.tif\r\nStream00003=s_C002Z001.tif\r\n";
    let main_oif = "\
[Reference Image Parameter]\r\n\
ImageDepth=12\r\n\
[Axis 0 Parameters Common]\r\n\
AxisCode=\"X\"\r\n\
MaxSize=64\r\n\
StartPosition=0.0\r\n\
EndPosition=12.6\r\n\
UnitName=\"um\"\r\n\
[Axis 1 Parameters Common]\r\n\
AxisCode=\"Y\"\r\n\
MaxSize=36\r\n\
StartPosition=0.0\r\n\
EndPosition=7.0\r\n\
UnitName=\"um\"\r\n\
[Channel 1 Parameters]\r\n\
ChannelName=\"DAPI\"\r\n\
DyeName=\"DAPI\"\r\n\
ExcitationWavelength=405\r\n\
EmissionWavelength=461\r\n\
[Channel 2 Parameters]\r\n\
ChannelName=\"FITC\"\r\n\
DyeName=\"Alexa 488\"\r\n\
ExcitationWavelength=488\r\n\
EmissionWavelength=520\r\n\
[Acquisition Parameters Common]\r\n\
Microscope=\"FV1000\"\r\n";

    let mut oib_info_u16 = vec![0xFFu8, 0xFE];
    oib_info_u16.extend_from_slice(&encode_utf16le(oib_info, false));
    let mut main_oif_u16 = vec![0xFFu8, 0xFE];
    main_oif_u16.extend_from_slice(&encode_utf16le(main_oif, false));

    let oib_bytes = build_synthetic_ole2(&[
        ("OibInfo.txt", oib_info_u16),
        ("Stream00001", main_oif_u16),
        ("Stream00002", tif_c0),
        ("Stream00003", tif_c1),
    ]);

    let s_oib = sniff_format(&oib_bytes, Some("fv1000.oib"));
    assert_eq!(s_oib.format, DetectedFormat::OlympusOib);
    assert!(!s_oib.requires_external_bridge);

    let dec_oib = decode_bytes(&oib_bytes, Some("fv1000.oib")).unwrap();
    assert_eq!(dec_oib.format, DetectedFormat::OlympusOib);
    assert_eq!(
        (dec_oib.size_x, dec_oib.size_y, dec_oib.size_c),
        (oib_w, oib_h, 2)
    );
    assert_eq!(dec_oib.source_pixel_type, PixelType::U12);
    assert_eq!(dec_oib.effective_bit_depth, 12);
    assert!((dec_oib.calibration.size_x.unwrap() - 0.2).abs() < 1e-9); // 12.6 / 63 = 0.2 µm
    assert!((dec_oib.calibration.size_y.unwrap() - 0.2).abs() < 1e-9); // 7.0 / 35 = 0.2 µm
    assert_eq!(dec_oib.channels[0].name, "DAPI");
    assert_eq!(dec_oib.channels[0].excitation_nm, Some(405.0));
    assert_eq!(dec_oib.channels[1].name, "FITC");
    assert_eq!(dec_oib.channels[1].emission_nm, Some(520.0));
    assert_eq!(dec_oib.planes[0].pixels, PixelBuffer::U16(ch0_px));
    assert_eq!(dec_oib.planes[1].pixels, PixelBuffer::U16(ch1_px));

    // Empty OLE2 .oib (no TIFF streams) -> ExternalBridgeRequired
    let empty_oib = build_synthetic_ole2(&[("OibInfo.txt", b"[Empty]\r\n".to_vec())]);
    match decode_bytes(&empty_oib, Some("empty.oib")).unwrap_err() {
        CodecError::ExternalBridgeRequired { format, .. } => {
            assert_eq!(format, DetectedFormat::OlympusOib);
        }
        other => panic!("Expected ExternalBridgeRequired for empty OIB, got {other:?}"),
    }
}

// ============================================================================
// 6. Malformed, Truncated & Adversarial Header Panic-Free Fuzz Tests
// ============================================================================

#[test]
fn test_v2_vendor_codecs_malformed_and_truncated_never_panic() {
    // Build a representative valid fixture for every single V2 vendor format
    let nd2 = build_synthetic_nd2(
        &[
            (
                "ImageAttributes!",
                br#"{"uiWidth":2,"uiHeight":2,"uiComp":1,"uiBpcInMemory":8}"#.to_vec(),
            ),
            ("ImageDataSeq|0!", vec![0u8; 12]),
        ],
        true,
    );
    let lif = build_synthetic_lif(
        r#"<LMSDataContainerHeader Version="2"><Element Name="A"><Data><Image><ImageDescription><Channels><ChannelDescription DataType="0" Resolution="8"/></Channels><Dimensions><DimensionDescription DimID="1" NumberOfElements="2"/><DimensionDescription DimID="2" NumberOfElements="2"/></Dimensions></ImageDescription></Image></Data><Memory Size="4" MemoryBlockID="M0"/></Element></LMSDataContainerHeader>"#,
        &[("M0", vec![1, 2, 3, 4])],
        true,
    );
    let scn = build_synthetic_biorad_scnd(&SyntheticScndSpec {
        width: 2,
        height: 2,
        channels: 1,
        bits_per_sample: 16,
        compression: BIORAD_COMP_NONE,
        pixel_size_um: 50.0,
        xml: "<BioRadScn><Imager>ChemiDoc</Imager></BioRadScn>",
        raw_pixels: &[0u8; 8],
    });
    let lsm = build_synthetic_zeiss_lsm(2, 2, &[1, 2, 3, 4, 5, 6, 7, 8], &[1, 2, 3, 4, 5, 6, 7, 8]);
    let oir = build_synthetic_oir(
        r#"<imageProperties><width>2</width><height>2</height><bitCounts>8</bitCounts></imageProperties>"#,
        &[("c0_z0_t0", OIR_COMP_NONE, vec![1, 2, 3, 4])],
        true,
    );
    let ets = build_synthetic_ets(&SyntheticEtsSpec {
        tile_w: 2,
        tile_h: 2,
        image_w: 2,
        image_h: 2,
        pixel_type_code: ETS_PIXEL_U16,
        size_c: 1,
        compression: ETS_COMP_RAW,
        pixel_size_um: 0.5,
        tiles: &[(0, 0, 0, vec![0u8; 8])],
    });
    let oib = build_synthetic_ole2(&[
        ("OibInfo.txt", b"[Info]\r\nS1=s_C001.tif\r\n".to_vec()),
        ("S1", encode_tiff_u16(2, 2, 1, &[1, 2, 3, 4], None).unwrap()),
    ]);

    let corpus: Vec<(&str, &[u8])> = vec![
        ("fuzz.nd2", &nd2),
        ("fuzz.lif", &lif),
        ("fuzz.scn", &scn),
        ("fuzz.lsm", &lsm),
        ("fuzz.oir", &oir),
        ("fuzz.vsi", &ets),
        ("fuzz.oib", &oib),
    ];

    // 1. Progressive truncations on every single fixture
    for (hint, data) in &corpus {
        let mut cut_points: Vec<usize> = (0..=64.min(data.len())).collect();
        for frac in [2usize, 3, 4, 5, 8] {
            cut_points.push(data.len() / frac);
            cut_points.push(data.len().saturating_sub(frac));
        }
        cut_points.sort_unstable();
        cut_points.dedup();

        for &len in &cut_points {
            let truncated = &data[..len.min(data.len())];
            let _ = sniff_format(truncated, Some(hint));
            let _ = decode_bytes(truncated, Some(hint));
        }
    }

    // 2. Deterministic adversarial byte mutations (overflow sizes, cyclic FATs, garbage payloads)
    let mut seed: u64 = 0x5EED_C0DE_CAFE_BABEu64;
    let mut next_u64 = || -> u64 {
        seed ^= seed << 13;
        seed ^= seed >> 7;
        seed ^= seed << 17;
        seed
    };

    for (hint, data) in &corpus {
        for _iter in 0..48 {
            let mut mutated = data.to_vec();
            if mutated.is_empty() {
                continue;
            }
            let flips = 1 + (next_u64() as usize % 6);
            for _ in 0..flips {
                let idx = next_u64() as usize % mutated.len();
                mutated[idx] = match next_u64() % 4 {
                    0 => 0xFF,
                    1 => 0x00,
                    2 => mutated[idx].wrapping_add(1),
                    _ => (next_u64() & 0xFF) as u8,
                };
            }
            let _ = sniff_format(&mutated, Some(hint));
            let _ = decode_bytes(&mutated, Some(hint));
        }
    }

    // 3. Explicit targeted attacks:
    // 3a. Cyclic OLE2 FAT chain must return Err without hanging or panicking
    let mut cyclic_ole2 = oib.clone();
    // Sector 0 in file is at byte offset 512; point FAT[1] -> 1 (self-loop!)
    cyclic_ole2[512 + 4..512 + 8].copy_from_slice(&1u32.to_le_bytes());
    assert!(decode_bytes(&cyclic_ole2, Some("cyclic.oib")).is_err());

    // 3b. Huge ND2 declared dimensions (OOM bomb protection)
    let oom_nd2 = build_synthetic_nd2(
        &[
            (
                "ImageAttributes!",
                br#"{"uiWidth":1000000,"uiHeight":1000000,"uiComp":4,"uiBpcInMemory":16}"#.to_vec(),
            ),
            ("ImageDataSeq|0!", vec![0u8; 32]),
        ],
        true,
    );
    assert!(decode_bytes(&oom_nd2, Some("oom.nd2")).is_err());

    // 3c. Huge LIF XML char count (integer overflow / OOM protection)
    let mut bad_lif = vec![0u8; 32];
    bad_lif[0..4].copy_from_slice(&LIF_TEST_CODE.to_le_bytes());
    bad_lif[4..8].copy_from_slice(&u32::MAX.to_le_bytes());
    bad_lif[8] = LIF_MARKER;
    bad_lif[9..13].copy_from_slice(&u32::MAX.to_le_bytes());
    assert!(decode_bytes(&bad_lif, Some("bad.lif")).is_err());

    // 3d. Bio-Rad SCND declared OOM dimensions
    let oom_scn = build_synthetic_biorad_scnd(&SyntheticScndSpec {
        width: u32::MAX,
        height: u32::MAX,
        channels: 1,
        bits_per_sample: 16,
        compression: BIORAD_COMP_NONE,
        pixel_size_um: 50.0,
        xml: "",
        raw_pixels: &[0u8; 8],
    });
    assert!(decode_bytes(&oom_scn, Some("oom.scn")).is_err());

    // 3e. ETS with bogus huge tile count
    let mut bad_ets = ets.clone();
    bad_ets[40..44].copy_from_slice(&u32::MAX.to_le_bytes());
    assert!(decode_bytes(&bad_ets, Some("bad.vsi")).is_err());

    // 3f. Hostile OIR UID coordinates out of MAX_CHANNELS/MAX_PLANES bounds
    let huge_uid_oir = build_synthetic_oir(
        r#"<imageProperties><width>2</width><height>2</height><bitCounts>8</bitCounts></imageProperties>"#,
        &[("c99999999_z0_t0", OIR_COMP_NONE, vec![1, 2, 3, 4])],
        false,
    );
    assert!(decode_bytes(&huge_uid_oir, Some("bad_uid.oir")).is_err());

    // 3g. Hostile OIB coordinate name exceeding MAX_CHANNELS
    let huge_ch_oib = build_synthetic_ole2(&[
        ("OibInfo.txt", b"[Info]\r\nS1=s_C99999999.tif\r\n".to_vec()),
        ("S1", encode_tiff_u16(2, 2, 1, &[1, 2, 3, 4], None).unwrap()),
    ]);
    assert!(decode_bytes(&huge_ch_oib, Some("bad_ch.oib")).is_err());

    // 3h. Random pure garbage with every vendor extension
    for ext in ["nd2", "lif", "scn", "lsm", "oir", "vsi", "oib"] {
        let hint = format!("garbage.{ext}");
        assert!(decode_bytes(b"not a valid microscopy container at all!", Some(&hint)).is_err());
        assert!(decode_bytes(&[], Some(&hint)).is_err());
    }
}
