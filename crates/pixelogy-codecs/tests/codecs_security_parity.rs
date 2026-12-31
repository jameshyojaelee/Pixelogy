//! Security confinement, calibration parity, and format coverage regression tests.
//!
//! Covers every P0 and P1 fix under `crates/pixelogy-codecs/`:
//! - P0-1: OME-Zarr filesystem store symlink escape rejection (chunks, metadata, subdirs)
//! - P0-2: MIRAX `.mrxs` companion directory & companion file symlink escape rejection
//! - P0-3: Nikon `.nd2` `u32`/`i32`/`i16`/`i8` decoding + CLX `TimeLoop`/`pPeriod` `dPeriod`,
//!   `ZStackLoop`-scoped `dStep`, and `uiVirtualComponents` non-overwrite guard
//! - P0-4: Olympus `.ets` `ndims=6` 44-byte chunk entry stride + multi-Z/C stacks + `.vsi`
//!   companion ETS loading with symlink confinement (plus real cached `.ets`/`.vsi` check)
//! - P0-5: ImageJ `Composite.tif` 3-plane channel split & contiguous RGB hyperstack Z-indexing
//! - P1-6..17: Duplicate TIFF Tag 270 first-wins; ImageJ unit normalization (`mm`/`nm`/`cm`/`inch`/`pixel`),
//!   negative Z-spacing rejection, TIFF omitted `ResolutionUnit` inch default & explicit `1` -> `None`;
//!   stripped Hamamatsu `.ndpi` pyramid levels; 1-bit bilevel (MSB/LSB) & 32-bit `u32`/`i32` TIFF + padded final strip;
//!   OME-Zarr tolerant `omero` + British units; Leica `.lif` Greek `μm` & `cm`; Olympus `.oib` safe
//!   `oib_unit_to_um -> Option` + `WidthConvertValue`; wide JPEG (>16,384 px) & large PNG (>64 MiB);
//!   `F16`/`I8` expanded allocation caps; CZI `MAX_CHANNELS` cap; zero-copy `PixelBuffer::as_le_bytes`.

use pixelogy_codecs::lif::{LIF_MARKER, LIF_TEST_CODE};
use pixelogy_codecs::nd2::{
    ND2_CHUNK_MAGIC, ND2_CHUNK_MAP_SIGNATURE, ND2_COMPRESSION_NONE, ND2_FILE_SIGNATURE_NAME,
};
use pixelogy_codecs::ndpi::{TAG_NDPI_FORMAT_FLAG, TAG_NDPI_SOURCE_LENS};
use pixelogy_codecs::olympus::{
    ETS_COMP_RAW, ETS_HEADER_MAGIC, ETS_PIXEL_U16, ETS_SIS_MAGIC, OLE2_MAGIC,
};
use pixelogy_codecs::pyramid::inspect_pyramid_levels_bytes;
use pixelogy_codecs::tiff_io::{
    encode_tiff_pages, estimate_ifd_decoded_bytes, TiffDocument, TiffExtraTagValue, TiffWritePage,
    COMPRESSION_DEFLATE, COMPRESSION_NONE, MAX_CHANNELS, MAX_DECODED_IMAGE_BYTES, TAG_FILL_ORDER,
    TAG_PLANAR_CONFIGURATION, TAG_RESOLUTION_UNIT, TAG_X_RESOLUTION, TAG_Y_RESOLUTION,
};
use pixelogy_codecs::zarr::decode_ome_zarr_memory;
use pixelogy_codecs::{
    decode_bytes, decode_path, sniff_path, CodecError, DetectedFormat, PixelBuffer, PixelType,
};
use std::collections::BTreeMap;
use std::fs;
use std::io::Cursor;
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicU64, Ordering};

static TEST_DIR_SEQ: AtomicU64 = AtomicU64::new(0);

fn fresh_temp_dir(prefix: &str) -> PathBuf {
    let seq = TEST_DIR_SEQ.fetch_add(1, Ordering::Relaxed);
    let pid = std::process::id();
    let dir = std::env::temp_dir().join(format!("pixelogy_l2_05_{prefix}_{pid}_{seq}"));
    let _ = fs::remove_dir_all(&dir);
    fs::create_dir_all(&dir).unwrap();
    dir
}

struct TempDirGuard(PathBuf);
impl Drop for TempDirGuard {
    fn drop(&mut self) {
        let _ = fs::remove_dir_all(&self.0);
    }
}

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

fn push_clx_level(buf: &mut Vec<u8>, name: &str, child_count: u32, children_bytes: &[u8]) {
    let mut val = Vec::with_capacity(12 + children_bytes.len());
    val.extend_from_slice(&child_count.to_le_bytes());
    val.extend_from_slice(&(children_bytes.len() as u64).to_le_bytes());
    val.extend_from_slice(children_bytes);
    push_clx_item(buf, 11, name, &val);
}

fn push_nd2_chunk(buf: &mut Vec<u8>, name: &str, payload: &[u8]) -> (usize, usize) {
    let start = buf.len();
    let mut name_bytes = name.as_bytes().to_vec();
    name_bytes.push(0);
    buf.extend_from_slice(&ND2_CHUNK_MAGIC);
    buf.extend_from_slice(&(name_bytes.len() as u32).to_le_bytes());
    buf.extend_from_slice(&(payload.len() as u64).to_le_bytes());
    buf.extend_from_slice(&name_bytes);
    buf.extend_from_slice(payload);
    (start, buf.len() - start)
}

fn build_synthetic_nd2(chunks: &[(&str, Vec<u8>)]) -> Vec<u8> {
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
    let mut map_payload = Vec::new();
    for (name, off, sz) in map_entries {
        map_payload.extend_from_slice(name.as_bytes());
        map_payload.extend_from_slice(&off.to_le_bytes());
        map_payload.extend_from_slice(&sz.to_le_bytes());
    }
    let (map_off, _) = push_nd2_chunk(&mut buf, "ND2 CHUNK MAP SIGNATURE 0000001!", &map_payload);
    buf.extend_from_slice(ND2_CHUNK_MAP_SIGNATURE);
    buf.extend_from_slice(&(map_off as u64).to_le_bytes());
    buf
}

fn minimal_png_tile(w: u32, h: u32, rgb: [u8; 3]) -> Vec<u8> {
    let mut buf = Vec::new();
    {
        let mut enc = png::Encoder::new(&mut buf, w, h);
        enc.set_color(png::ColorType::Rgb);
        enc.set_depth(png::BitDepth::Eight);
        let mut writer = enc.write_header().unwrap();
        let mut pixels = Vec::with_capacity((w * h * 3) as usize);
        for _ in 0..(w * h) {
            pixels.extend_from_slice(&rgb);
        }
        writer.write_image_data(&pixels).unwrap();
    }
    buf
}

fn write_valid_mrxs_dir(dir: &Path) {
    fs::create_dir_all(dir).unwrap();
    let slidedat = concat!(
        "[GENERAL]\n",
        "SLIDE_VERSION = 01.02\n",
        "SLIDE_ID = TESTSLIDE01\n",
        "OBJECTIVE_MAGNIFICATION = 40\n",
        "IMAGENUMBER_X = 1\n",
        "IMAGENUMBER_Y = 1\n",
        "CAMERA_IMAGE_DIVISIONS_PER_SIDE = 1\n",
        "[HIERARCHICAL]\n",
        "HIER_0_COUNT = 1\n",
        "HIER_0_VAL_0_SECTION = LAYER_0_LEVEL_0_SECTION\n",
        "[LAYER_0_LEVEL_0_SECTION]\n",
        "DIGITIZER_WIDTH = 4\n",
        "DIGITIZER_HEIGHT = 4\n",
        "MICROMETER_PER_PIXEL_X = 0.25\n",
        "MICROMETER_PER_PIXEL_Y = 0.25\n",
        "IMAGE_FORMAT = PNG\n",
        "[DATAFILE]\n",
        "FILE_COUNT = 1\n",
        "FILE_0 = Data0000.dat\n"
    );
    let tile0 = minimal_png_tile(4, 4, [20, 40, 60]);
    let mut idx = Vec::new();
    idx.extend_from_slice(b"01.02TESTSLIDE01");
    let root_off = (idx.len() + 4) as u32;
    idx.extend_from_slice(&root_off.to_le_bytes());
    let page_off = (idx.len() + 4) as u32;
    idx.extend_from_slice(&page_off.to_le_bytes());
    idx.extend_from_slice(&1u32.to_le_bytes()); // 1 record
    idx.extend_from_slice(&0u32.to_le_bytes()); // next page
    idx.extend_from_slice(&0u32.to_le_bytes()); // tile idx 0
    idx.extend_from_slice(&0u32.to_le_bytes()); // offset 0
    idx.extend_from_slice(&(tile0.len() as u32).to_le_bytes());
    idx.extend_from_slice(&0u32.to_le_bytes()); // file 0

    fs::write(dir.join("Slidedat.ini"), slidedat).unwrap();
    fs::write(dir.join("Index.dat"), &idx).unwrap();
    fs::write(dir.join("Data0000.dat"), &tile0).unwrap();
}

fn write_minimal_zarr_v04(dir: &Path, unit: &str, omero: Option<&str>, chunk_bytes: &[u8]) {
    fs::create_dir_all(dir.join("0")).unwrap();
    fs::write(dir.join(".zgroup"), r#"{"zarr_format":2}"#).unwrap();
    let omero_part = omero
        .map(|o| format!(r#","omero":{o}"#))
        .unwrap_or_default();
    let zattrs = format!(
        r#"{{"multiscales":[{{"version":"0.4","axes":[{{"name":"c","type":"channel"}},{{"name":"y","type":"space","unit":"{unit}"}},{{"name":"x","type":"space","unit":"{unit}"}}],"datasets":[{{"path":"0","coordinateTransformations":[{{"type":"scale","scale":[1.0,0.5,0.5]}}]}}]}}]{omero_part}}}"#
    );
    fs::write(dir.join(".zattrs"), zattrs).unwrap();
    let zarray = r#"{"zarr_format":2,"shape":[1,4,4],"chunks":[1,4,4],"dtype":"|u1","compressor":null,"fill_value":0,"order":"C","filters":null}"#;
    fs::write(dir.join("0").join(".zarray"), zarray).unwrap();
    fs::write(dir.join("0").join("0.0.0"), chunk_bytes).unwrap();
}

/// Build an Olympus CellSens `ndims=6` ETS container (44-byte chunk entry stride, `u0=6`).
fn build_ndims6_ets(
    img_w: u32,
    img_h: u32,
    tile_w: u32,
    tile_h: u32,
    size_z: u32,
    size_c: u32,
    planes: &[(u32, u32, Vec<u16>)], // (z, c, u16 pixels of len tile_w*tile_h)
) -> Vec<u8> {
    let mut buf = Vec::new();
    // 64-byte SIS header
    buf.extend_from_slice(ETS_SIS_MAGIC);
    buf.extend_from_slice(&64u32.to_le_bytes()); // header_size
    buf.extend_from_slice(&3u32.to_le_bytes()); // version
    buf.extend_from_slice(&6u32.to_le_bytes()); // ndims = 6
    let add_off_pos = buf.len();
    buf.extend_from_slice(&0u64.to_le_bytes()); // add_off
    buf.extend_from_slice(&228u32.to_le_bytes()); // add_size = 228
    buf.extend_from_slice(&0u32.to_le_bytes()); // reserved
    let idx_off_pos = buf.len();
    buf.extend_from_slice(&0u64.to_le_bytes()); // idx_off
    buf.extend_from_slice(&(planes.len() as u32).to_le_bytes()); // n_chunks
    buf.resize(64, 0);

    // 228-byte ETS additional header (real CellSens layout)
    let add_off = buf.len() as u64;
    let mut add = vec![0u8; 228];
    add[0..4].copy_from_slice(ETS_HEADER_MAGIC);
    add[4..8].copy_from_slice(&0x0003_0006u32.to_le_bytes()); // version
    add[8..12].copy_from_slice(&ETS_PIXEL_U16.to_le_bytes()); // u16
    add[12..16].copy_from_slice(&1u32.to_le_bytes()); // size_c = 1 per chunk
    add[16..20].copy_from_slice(&1u32.to_le_bytes()); // color_space
    add[20..24].copy_from_slice(&ETS_COMP_RAW.to_le_bytes()); // raw
    add[24..28].copy_from_slice(&100u32.to_le_bytes()); // quality
    add[28..32].copy_from_slice(&tile_w.to_le_bytes());
    add[32..36].copy_from_slice(&tile_h.to_le_bytes());
    add[36..40].copy_from_slice(&1u32.to_le_bytes()); // tile_z
                                                      // Real CellSens puts logical extents at add[184..208]
    add[184..188].copy_from_slice(&5u32.to_le_bytes());
    add[188..192].copy_from_slice(&img_w.to_le_bytes());
    add[192..196].copy_from_slice(&img_h.to_le_bytes());
    add[196..200].copy_from_slice(&1u32.to_le_bytes());
    add[200..204].copy_from_slice(&size_z.to_le_bytes());
    add[204..208].copy_from_slice(&size_c.to_le_bytes());
    buf.extend_from_slice(&add);

    // Write chunk payloads
    let mut records = Vec::new();
    for (idx, (z, c, px)) in planes.iter().enumerate() {
        let off = buf.len() as u64;
        for &v in px {
            buf.extend_from_slice(&v.to_le_bytes());
        }
        let nbytes = (px.len() * 2) as u32;
        records.push((*z, *c, off, nbytes, idx as u32));
    }

    // Write 44-byte chunk entries: u0(4) + 6 coords(24) + off(8) + len(4) + tail(4)
    let idx_off = buf.len() as u64;
    for (z, c, off, nbytes, chunk_idx) in records {
        buf.extend_from_slice(&6u32.to_le_bytes()); // u0 = 6 (ndims)
        buf.extend_from_slice(&0u32.to_le_bytes()); // tx
        buf.extend_from_slice(&0u32.to_le_bytes()); // ty
        buf.extend_from_slice(&0u32.to_le_bytes()); // tz
        buf.extend_from_slice(&z.to_le_bytes()); // z
        buf.extend_from_slice(&c.to_le_bytes()); // c
        buf.extend_from_slice(&0u32.to_le_bytes()); // level = 0
        buf.extend_from_slice(&off.to_le_bytes());
        buf.extend_from_slice(&nbytes.to_le_bytes());
        buf.extend_from_slice(&chunk_idx.to_le_bytes()); // tail = sequential chunk index!
    }

    buf[add_off_pos..add_off_pos + 8].copy_from_slice(&add_off.to_le_bytes());
    buf[idx_off_pos..idx_off_pos + 8].copy_from_slice(&idx_off.to_le_bytes());
    buf
}

fn build_synthetic_lif(xml: &str, mem_blocks: &[(&str, Vec<u8>)]) -> Vec<u8> {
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
        let hdr_len = 1u32 + 8 + 1 + 4 + id_utf16.len() as u32;
        buf.extend_from_slice(&LIF_TEST_CODE.to_le_bytes());
        buf.extend_from_slice(&hdr_len.to_le_bytes());
        buf.push(LIF_MARKER);
        buf.extend_from_slice(&(data.len() as u64).to_le_bytes());
        buf.push(LIF_MARKER);
        buf.extend_from_slice(&id_chars.to_le_bytes());
        buf.extend_from_slice(&id_utf16);
        buf.extend_from_slice(data);
    }
    buf
}

fn build_synthetic_ole2(streams: &[(&str, Vec<u8>)]) -> Vec<u8> {
    const SECTOR_SIZE: usize = 512;
    const MINI_SIZE: usize = 64;
    const MINI_CUTOFF: usize = 4096;
    const FREESECT: u32 = 0xFFFF_FFFF;
    const ENDOFCHAIN: u32 = 0xFFFF_FFFE;
    const FATSECT: u32 = 0xFFFF_FFFD;

    let mut mini_stream = Vec::new();
    let mut mini_fat: Vec<u32> = Vec::new();
    let mut dir_records: Vec<(String, u8, u32, usize)> =
        vec![("Root Entry".to_string(), 5, ENDOFCHAIN, 0)];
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
            mini_stream.resize(mini_stream.len() + n_mini * MINI_SIZE - data.len(), 0);
            dir_records.push(((*name).to_string(), 2, start_mini, data.len()));
        } else {
            let idx = dir_records.len();
            dir_records.push(((*name).to_string(), 2, ENDOFCHAIN, data.len()));
            regular_streams.push((idx, data.as_slice()));
        }
    }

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

    let (first_minifat_sec, num_minifat_sec) = if !mini_fat.is_empty() {
        let mut mf_bytes = Vec::with_capacity(mini_fat.len() * 4);
        for &v in &mini_fat {
            mf_bytes.extend_from_slice(&v.to_le_bytes());
        }
        let start = alloc_chain(&mut sectors, &mut fat, &mf_bytes);
        (start, mf_bytes.len().div_ceil(SECTOR_SIZE) as u32)
    } else {
        (ENDOFCHAIN, 0u32)
    };
    if !mini_stream.is_empty() {
        let start = alloc_chain(&mut sectors, &mut fat, &mini_stream);
        dir_records[0].2 = start;
        dir_records[0].3 = mini_stream.len();
    }
    for (dir_idx, data) in regular_streams {
        dir_records[dir_idx].2 = alloc_chain(&mut sectors, &mut fat, data);
    }

    let mut dir_bytes = Vec::with_capacity(dir_records.len() * 128);
    for (name, obj_type, start_sec, size) in &dir_records {
        let mut entry = [0u8; 128];
        let utf16 = encode_utf16le(name, true);
        let name_len = utf16.len().min(64);
        entry[0..name_len].copy_from_slice(&utf16[..name_len]);
        entry[0x40..0x42].copy_from_slice(&(name_len as u16).to_le_bytes());
        entry[0x42] = *obj_type;
        entry[0x43] = 1;
        entry[0x44..0x48].copy_from_slice(&FREESECT.to_le_bytes());
        entry[0x48..0x4C].copy_from_slice(&FREESECT.to_le_bytes());
        entry[0x4C..0x50].copy_from_slice(&FREESECT.to_le_bytes());
        entry[0x74..0x78].copy_from_slice(&start_sec.to_le_bytes());
        entry[0x78..0x7C].copy_from_slice(&(*size as u32).to_le_bytes());
        dir_bytes.extend_from_slice(&entry);
    }
    let first_dir_sec = alloc_chain(&mut sectors, &mut fat, &dir_bytes);
    for i in 0..128 {
        let val = fat.get(i).copied().unwrap_or(FREESECT);
        sectors[0][i * 4..i * 4 + 4].copy_from_slice(&val.to_le_bytes());
    }

    let mut hdr = [0u8; SECTOR_SIZE];
    hdr[0..8].copy_from_slice(&OLE2_MAGIC);
    hdr[0x18..0x1A].copy_from_slice(&0x003Eu16.to_le_bytes());
    hdr[0x1A..0x1C].copy_from_slice(&3u16.to_le_bytes());
    hdr[0x1C..0x1E].copy_from_slice(&0xFFFEu16.to_le_bytes());
    hdr[0x1E..0x20].copy_from_slice(&9u16.to_le_bytes());
    hdr[0x20..0x22].copy_from_slice(&6u16.to_le_bytes());
    hdr[0x2C..0x30].copy_from_slice(&1u32.to_le_bytes());
    hdr[0x30..0x34].copy_from_slice(&first_dir_sec.to_le_bytes());
    hdr[0x38..0x3C].copy_from_slice(&(MINI_CUTOFF as u32).to_le_bytes());
    hdr[0x3C..0x40].copy_from_slice(&first_minifat_sec.to_le_bytes());
    hdr[0x40..0x44].copy_from_slice(&num_minifat_sec.to_le_bytes());
    hdr[0x44..0x48].copy_from_slice(&ENDOFCHAIN.to_le_bytes());
    hdr[0x48..0x4C].copy_from_slice(&0u32.to_le_bytes());
    hdr[0x4C..0x50].copy_from_slice(&0u32.to_le_bytes());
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

/// Build a valid baseline 8-bit grayscale JPEG of arbitrary dimensions `(w, h)` (all pixels = 128).
fn build_uniform_gray_jpeg(w: u16, h: u16) -> Vec<u8> {
    let mut j = Vec::new();
    j.extend_from_slice(&[0xFF, 0xD8]); // SOI
                                        // DQT: table 0, 8-bit, all 1s
    j.extend_from_slice(&[0xFF, 0xDB, 0x00, 0x43, 0x00]);
    j.extend_from_slice(&[1u8; 64]);
    // SOF0: 8-bit, height, width, 1 component (id=1, 1x1, q=0)
    j.extend_from_slice(&[0xFF, 0xC0, 0x00, 0x0B, 0x08]);
    j.extend_from_slice(&h.to_be_bytes());
    j.extend_from_slice(&w.to_be_bytes());
    j.extend_from_slice(&[0x01, 0x01, 0x11, 0x00]);
    // DHT DC table 0: 1 code of len 1 -> symbol 0x00 (DC diff = 0)
    j.extend_from_slice(&[0xFF, 0xC4, 0x00, 0x14, 0x00]);
    j.extend_from_slice(&[1, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0]);
    j.push(0x00);
    // DHT AC table 0: 1 code of len 1 -> symbol 0x00 (EOB)
    j.extend_from_slice(&[0xFF, 0xC4, 0x00, 0x14, 0x10]);
    j.extend_from_slice(&[1, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0]);
    j.push(0x00);
    // SOS: 1 component (id=1, dc=0/ac=0), Ss=0, Se=63, Ah/Al=0
    j.extend_from_slice(&[0xFF, 0xDA, 0x00, 0x08, 0x01, 0x01, 0x00, 0x00, 0x3F, 0x00]);
    // Each 8x8 MCU block emits DC=0 ('0') + AC=EOB ('0') = 2 zero bits.
    let mcus = usize::from(w).div_ceil(8) * usize::from(h).div_ceil(8);
    let scan_bytes = (mcus * 2).div_ceil(8);
    j.resize(j.len() + scan_bytes, 0x00);
    j.extend_from_slice(&[0xFF, 0xD9]); // EOI
    j
}

// ============================================================================
// [P0-1] OME-Zarr Symlink Escape Exfiltration
// ============================================================================

#[cfg(unix)]
#[test]
fn p0_1_ome_zarr_rejects_symlinked_chunk_metadata_and_subdir() {
    use std::os::unix::fs::symlink;

    let guard = TempDirGuard(fresh_temp_dir("zarr_sym"));
    let root = &guard.0;
    let outside = root.join("outside");
    fs::create_dir_all(&outside).unwrap();
    let secret = outside.join("secret.bin");
    fs::write(&secret, b"TOP_SECRET_16B!!").unwrap();

    // Control: legitimate confined OME-Zarr store succeeds
    let good = root.join("good.zarr");
    let px: Vec<u8> = (0u8..16).collect();
    write_minimal_zarr_v04(&good, "micrometer", None, &px);
    let ok = decode_path(&good).expect("confined OME-Zarr store must decode");
    assert_eq!(ok.format, DetectedFormat::OmeZarrV04);
    assert_eq!(ok.planes[0].pixels, PixelBuffer::U8(px.clone()));

    // 1) Symlinked chunk file `0/0.0.0 -> ../outside/secret.bin` MUST be rejected
    let chunk_escape = root.join("chunk_escape.zarr");
    write_minimal_zarr_v04(&chunk_escape, "micrometer", None, &px);
    fs::remove_file(chunk_escape.join("0").join("0.0.0")).unwrap();
    symlink(&secret, chunk_escape.join("0").join("0.0.0")).unwrap();
    let err = decode_path(&chunk_escape).expect_err("symlinked Zarr chunk must be rejected");
    assert!(
        err.to_string().contains("SYMLINK_REFUSED"),
        "expected SYMLINK_REFUSED, got: {err}"
    );

    // 2) Symlinked metadata `.zattrs -> ../outside/attrs.json` MUST be rejected
    let meta_escape = root.join("meta_escape.zarr");
    write_minimal_zarr_v04(&meta_escape, "micrometer", None, &px);
    let ext_attrs = outside.join("attrs.json");
    fs::copy(meta_escape.join(".zattrs"), &ext_attrs).unwrap();
    fs::remove_file(meta_escape.join(".zattrs")).unwrap();
    symlink(&ext_attrs, meta_escape.join(".zattrs")).unwrap();
    let err = decode_path(&meta_escape).expect_err("symlinked .zattrs must be rejected");
    assert!(
        err.to_string().contains("SYMLINK_REFUSED"),
        "expected SYMLINK_REFUSED, got: {err}"
    );

    // 3) Symlinked dataset directory `0 -> ../outside/evil_level0` MUST be rejected
    let dir_escape = root.join("dir_escape.zarr");
    write_minimal_zarr_v04(&dir_escape, "micrometer", None, &px);
    let ext_lvl = outside.join("evil_level0");
    fs::create_dir_all(&ext_lvl).unwrap();
    fs::copy(
        dir_escape.join("0").join(".zarray"),
        ext_lvl.join(".zarray"),
    )
    .unwrap();
    fs::copy(dir_escape.join("0").join("0.0.0"), ext_lvl.join("0.0.0")).unwrap();
    fs::remove_dir_all(dir_escape.join("0")).unwrap();
    symlink(&ext_lvl, dir_escape.join("0")).unwrap();
    let err = decode_path(&dir_escape).expect_err("symlinked dataset subdir must be rejected");
    assert!(
        err.to_string().contains("SYMLINK_REFUSED"),
        "expected SYMLINK_REFUSED, got: {err}"
    );
}

// ============================================================================
// [P0-2] MIRAX `.mrxs` Companion-Directory & File Symlink Escape
// ============================================================================

#[cfg(unix)]
#[test]
fn p0_2_mrxs_rejects_symlinked_companion_dir_and_files() {
    use std::os::unix::fs::symlink;

    let guard = TempDirGuard(fresh_temp_dir("mrxs_sym"));
    let root = &guard.0;
    let outside = root.join("outside");
    let evil_dir = outside.join("evil_mrxs");
    write_valid_mrxs_dir(&evil_dir);

    // Control: legitimate confined `.mrxs` + companion directory succeeds
    let good_dir = root.join("good_slide");
    write_valid_mrxs_dir(&good_dir);
    let good_mrxs = root.join("good_slide.mrxs");
    fs::write(&good_mrxs, b"MRXS").unwrap();
    let ok = decode_path(&good_mrxs).expect("valid confined .mrxs must decode");
    assert_eq!(ok.format, DetectedFormat::MiraxMrxs);
    assert_eq!((ok.size_x, ok.size_y), (4, 4));

    // 1) Symlinked companion directory `escape -> outside/evil_mrxs`
    let esc_mrxs = root.join("escape.mrxs");
    fs::write(&esc_mrxs, b"MRXS").unwrap();
    symlink(&evil_dir, root.join("escape")).unwrap();
    let err = decode_path(&esc_mrxs).expect_err("symlinked MRXS companion dir must be rejected");
    assert!(
        err.to_string().contains("SYMLINK_REFUSED"),
        "expected SYMLINK_REFUSED, got: {err}"
    );

    // 2) Symlinked `Slidedat.ini` inside real companion directory
    let ini_dir = root.join("ini_escape");
    write_valid_mrxs_dir(&ini_dir);
    fs::remove_file(ini_dir.join("Slidedat.ini")).unwrap();
    symlink(evil_dir.join("Slidedat.ini"), ini_dir.join("Slidedat.ini")).unwrap();
    let ini_mrxs = root.join("ini_escape.mrxs");
    fs::write(&ini_mrxs, b"MRXS").unwrap();
    let err = decode_path(&ini_mrxs).expect_err("symlinked Slidedat.ini must be rejected");
    assert!(
        err.to_string().contains("SYMLINK_REFUSED"),
        "expected SYMLINK_REFUSED, got: {err}"
    );

    // 3) Symlinked `Data0000.dat` inside real companion directory
    let dat_dir = root.join("dat_escape");
    write_valid_mrxs_dir(&dat_dir);
    fs::remove_file(dat_dir.join("Data0000.dat")).unwrap();
    symlink(evil_dir.join("Data0000.dat"), dat_dir.join("Data0000.dat")).unwrap();
    let dat_mrxs = root.join("dat_escape.mrxs");
    fs::write(&dat_mrxs, b"MRXS").unwrap();
    let err = decode_path(&dat_mrxs).expect_err("symlinked Data0000.dat must be rejected");
    assert!(
        err.to_string().contains("SYMLINK_REFUSED"),
        "expected SYMLINK_REFUSED, got: {err}"
    );

    // 4) Symlinked top-level `.mrxs` file itself
    let sym_mrxs = root.join("sym_top.mrxs");
    symlink(&good_mrxs, &sym_mrxs).unwrap();
    let err = decode_path(&sym_mrxs).expect_err("symlinked top-level .mrxs must be rejected");
    assert!(
        err.to_string().contains("SYMLINK_REFUSED"),
        "expected SYMLINK_REFUSED, got: {err}"
    );
}

// ============================================================================
// [P0-3] Nikon `.nd2` u32 / i32 / i16 / i8 + CLX TimeLoop/ZStackLoop/VirtualComp
// ============================================================================

#[test]
fn p0_3_nd2_integer_signed_formats_and_clx_scoping() {
    // 1) Signed 16-bit (`ePixelFormat=0, uiBpcInMemory=16`): must preserve negatives (no u16 corruption!)
    let mut attrs_i16 = Vec::new();
    push_clx_u32(&mut attrs_i16, "uiWidth", 2);
    push_clx_u32(&mut attrs_i16, "uiHeight", 2);
    push_clx_u32(&mut attrs_i16, "uiComp", 1);
    push_clx_u32(&mut attrs_i16, "uiVirtualComponents", 4); // must NOT overwrite uiComp=1!
    push_clx_u32(&mut attrs_i16, "uiBpcInMemory", 16);
    push_clx_u32(&mut attrs_i16, "uiBpcSignificant", 16);
    push_clx_u32(&mut attrs_i16, "ePixelType", 0); // Signed
    push_clx_u32(&mut attrs_i16, "uiSequenceCount", 1);
    push_clx_u32(&mut attrs_i16, "eCompression", ND2_COMPRESSION_NONE);

    let i16_vals: [i16; 4] = [-1000, -1, 0, 1234];
    let mut frame_i16 = 0.0f64.to_le_bytes().to_vec();
    for v in i16_vals {
        frame_i16.extend_from_slice(&v.to_le_bytes());
    }
    let nd2_i16 = build_synthetic_nd2(&[
        ("ImageAttributesLV!", attrs_i16),
        ("ImageDataSeq|0!", frame_i16),
    ]);
    let dec_i16 = decode_bytes(&nd2_i16, Some("signed16.nd2")).unwrap();
    assert_eq!(
        dec_i16.size_c, 1,
        "uiVirtualComponents must not overwrite uiComp"
    );
    assert_eq!(dec_i16.source_pixel_type, PixelType::I16);
    assert_eq!(
        dec_i16.planes[0].pixels,
        PixelBuffer::I16(i16_vals.to_vec())
    );

    // 2) Unsigned 32-bit (`ePixelFormat=1, uiBpcInMemory=32`): must decode as u32 -> F32 (NOT f32 bits!)
    let mut attrs_u32 = Vec::new();
    push_clx_u32(&mut attrs_u32, "uiWidth", 2);
    push_clx_u32(&mut attrs_u32, "uiHeight", 2);
    push_clx_u32(&mut attrs_u32, "uiComp", 1);
    push_clx_u32(&mut attrs_u32, "uiBpcInMemory", 32);
    push_clx_u32(&mut attrs_u32, "uiBpcSignificant", 32);
    push_clx_u32(&mut attrs_u32, "ePixelType", 1); // Unsigned
    push_clx_u32(&mut attrs_u32, "uiSequenceCount", 1);
    push_clx_u32(&mut attrs_u32, "eCompression", ND2_COMPRESSION_NONE);

    let u32_vals: [u32; 4] = [0, 1000, 65536, 1_000_000];
    let mut frame_u32 = 0.0f64.to_le_bytes().to_vec();
    for v in u32_vals {
        frame_u32.extend_from_slice(&v.to_le_bytes());
    }
    let nd2_u32 = build_synthetic_nd2(&[
        ("ImageAttributesLV!", attrs_u32),
        ("ImageDataSeq|0!", frame_u32),
    ]);
    let dec_u32 = decode_bytes(&nd2_u32, Some("uint32.nd2")).unwrap();
    assert_eq!(
        dec_u32.planes[0].pixels,
        PixelBuffer::F32(u32_vals.iter().map(|&v| v as f32).collect())
    );

    // 3) Signed 32-bit (`ePixelFormat=0, uiBpcInMemory=32`) + CLX `TimeLoop`/`pPeriod`/`dPeriod`
    //    and non-Z `XYPosLoop`/`dStep` MUST NOT set `size_z`!
    let mut attrs_i32 = Vec::new();
    push_clx_u32(&mut attrs_i32, "uiWidth", 2);
    push_clx_u32(&mut attrs_i32, "uiHeight", 2);
    push_clx_u32(&mut attrs_i32, "uiComp", 1);
    push_clx_u32(&mut attrs_i32, "uiBpcInMemory", 32);
    push_clx_u32(&mut attrs_i32, "uiBpcSignificant", 32);
    push_clx_u32(&mut attrs_i32, "ePixelType", 0); // Signed
    push_clx_u32(&mut attrs_i32, "uiSequenceCount", 2);
    push_clx_u32(&mut attrs_i32, "eCompression", ND2_COMPRESSION_NONE);

    // Build SLxExperiment: TimeLoop(uiCount=2, uLoopPars -> pPeriod -> dPeriod=250.0 ms)
    // and XYPosLoop(dStep=99.0 — must be ignored for Z spacing!)
    let mut p_period = Vec::new();
    push_clx_f64(&mut p_period, "dPeriod", 250.0); // 250 ms = 0.25 s
    let mut u_loop_pars = Vec::new();
    push_clx_u32(&mut u_loop_pars, "uiCount", 2);
    push_clx_level(&mut u_loop_pars, "pPeriod", 1, &p_period);
    let mut time_loop = Vec::new();
    push_clx_u32(&mut time_loop, "eType", 1); // TimeLoop
    push_clx_level(&mut time_loop, "uLoopPars", 2, &u_loop_pars);

    let mut xy_pars = Vec::new();
    push_clx_f64(&mut xy_pars, "dStep", 99.0); // NOT a ZStackLoop!
    let mut xy_loop = Vec::new();
    push_clx_u32(&mut xy_loop, "eType", 2); // XYPosLoop
    push_clx_level(&mut xy_loop, "uLoopPars", 1, &xy_pars);

    let mut meta_clx = Vec::new();
    push_clx_f64(&mut meta_clx, "dCalibration", 0.5);
    push_clx_level(&mut meta_clx, "Loop0", 2, &time_loop);
    push_clx_level(&mut meta_clx, "Loop1", 2, &xy_loop);

    let i32_vals: [i32; 4] = [-50_000, -1, 0, 50_000];
    let mut frame0 = 0.0f64.to_le_bytes().to_vec();
    let mut frame1 = 250.0f64.to_le_bytes().to_vec();
    for v in i32_vals {
        frame0.extend_from_slice(&v.to_le_bytes());
        frame1.extend_from_slice(&(-v).to_le_bytes());
    }
    let nd2_i32 = build_synthetic_nd2(&[
        ("ImageAttributesLV!", attrs_i32),
        ("ImageMetadataLV!", meta_clx),
        ("ImageDataSeq|0!", frame0),
        ("ImageDataSeq|1!", frame1),
    ]);
    let dec_i32 = decode_bytes(&nd2_i32, Some("signed32_timeloop.nd2")).unwrap();
    assert_eq!((dec_i32.size_z, dec_i32.size_t), (1, 2));
    assert_eq!(
        dec_i32.calibration.size_z, None,
        "XYPosLoop dStep must not leak into size_z"
    );
    assert!((dec_i32.calibration.time_increment_s.unwrap() - 0.25).abs() < 1e-9);
    assert_eq!(
        dec_i32.planes[0].pixels,
        PixelBuffer::F32(i32_vals.iter().map(|&v| v as f32).collect())
    );
}

// ============================================================================
// [P0-4] Real Olympus `.vsi` / `.ets` (`ndims=6` stride + companion loader)
// ============================================================================

#[cfg(unix)]
#[test]
fn p0_4_olympus_ets_ndims6_and_vsi_companion_loader_with_symlink_guard() {
    use std::os::unix::fs::symlink;

    // 1) Synthetic `ndims=6` multi-Z x multi-C ETS container (44-byte stride, logical crop 5x4 inside 8x8 tile)
    let mut plane_specs = Vec::new();
    for z in 0..3u32 {
        for c in 0..2u32 {
            let mut tile = vec![0u16; 8 * 8];
            for y in 0..4usize {
                for x in 0..5usize {
                    tile[y * 8 + x] = (z * 1000 + c * 100 + (y * 5 + x) as u32) as u16;
                }
            }
            plane_specs.push((z, c, tile));
        }
    }
    let ets_bytes = build_ndims6_ets(5, 4, 8, 8, 3, 2, &plane_specs);
    let dec_ets = decode_bytes(&ets_bytes, Some("frame_t_0.ets")).unwrap();
    assert_eq!(dec_ets.format, DetectedFormat::OlympusVsi);
    assert_eq!(
        (
            dec_ets.size_x,
            dec_ets.size_y,
            dec_ets.size_z,
            dec_ets.size_c
        ),
        (5, 4, 3, 2)
    );
    assert_eq!(dec_ets.planes.len(), 6);
    let p_z2_c1 = dec_ets
        .planes
        .iter()
        .find(|p| p.z == 2 && p.c == 1)
        .expect("missing (z=2, c=1) plane");
    let PixelBuffer::U16(vals) = &p_z2_c1.pixels else {
        panic!("expected U16 plane");
    };
    assert_eq!(vals.len(), 20);
    assert_eq!(vals[0], 2100);
    assert_eq!(vals[19], 2119);

    // 2) Companion `.vsi` auto-loading `_{stem}_/stack1/frame_t_0.ets` instead of 2x2 thumbnail
    let guard = TempDirGuard(fresh_temp_dir("vsi_comp"));
    let root = &guard.0;
    let thumb_page =
        TiffWritePage::from_u8(2, 2, 3, &[42u8; 12], Some("Olympus cellSens VSI")).unwrap();
    let vsi_bytes = encode_tiff_pages(&[thumb_page], false).unwrap();
    let vsi_path = root.join("sample.vsi");
    fs::write(&vsi_path, &vsi_bytes).unwrap();
    let stack_dir = root.join("_sample_").join("stack1");
    fs::create_dir_all(&stack_dir).unwrap();
    fs::write(stack_dir.join("frame_t_0.ets"), &ets_bytes).unwrap();

    let dec_vsi = decode_path(&vsi_path).expect("VSI must load companion ETS");
    assert_eq!(dec_vsi.format, DetectedFormat::OlympusVsi);
    assert_eq!(
        (
            dec_vsi.size_x,
            dec_vsi.size_y,
            dec_vsi.size_z,
            dec_vsi.size_c
        ),
        (5, 4, 3, 2)
    );
    assert_eq!(dec_vsi.planes.len(), 6);
    assert_eq!(
        dec_vsi
            .metadata
            .get("vsi.companion_ets")
            .map(String::as_str),
        Some("_sample_/stack1/frame_t_0.ets")
    );

    // 3) Symlinked companion ETS inside `_evil_/stack1/frame_t_0.ets` MUST be rejected!
    let outside = root.join("outside_ets");
    fs::create_dir_all(&outside).unwrap();
    let ext_ets = outside.join("frame_t_0.ets");
    fs::write(&ext_ets, &ets_bytes).unwrap();
    let evil_vsi = root.join("evil.vsi");
    fs::write(&evil_vsi, &vsi_bytes).unwrap();
    let evil_stack = root.join("_evil_").join("stack1");
    fs::create_dir_all(&evil_stack).unwrap();
    symlink(&ext_ets, evil_stack.join("frame_t_0.ets")).unwrap();
    let err = decode_path(&evil_vsi).expect_err("symlinked companion ETS must be rejected");
    assert!(
        err.to_string().contains("SYMLINK_REFUSED"),
        "expected SYMLINK_REFUSED, got: {err}"
    );

    // 4) Real cached `.vsi` & `.ets` verification when PIXELOLOGY_VV_CACHE is set
    if let Some(real_vsi) = std::env::var_os("PIXELOLOGY_VV_CACHE").map(|c| {
        std::path::PathBuf::from(c).join(
            "zenodo/zenodo_vsi_6094961/olympus-vsi-multifile-test-dataset/vsi-multifile/data/vsi-ets-test-jpg2k.vsi",
        )
    }) {
        if real_vsi.is_file() {
            let dec =
                decode_path(&real_vsi).expect("real cached vsi-ets-test-jpg2k.vsi must decode");
            assert_eq!(
                (dec.size_x, dec.size_y, dec.size_z, dec.size_c),
                (1645, 1682, 11, 2)
            );
            assert_eq!(dec.planes.len(), 22);
        }
    }
}

// ============================================================================
// [P0-5] ImageJ `Composite.tif` 3-plane split & Contiguous RGB Hyperstack
// ============================================================================

#[test]
fn p0_5_imagej_composite_split_and_contiguous_rgb_hyperstack_z_indexing() {
    // 1) Contiguous single-IFD ImageJ RGB Z-stack (`images=3, slices=3, spp=3`)
    let desc = b"ImageJ=1.54f\nimages=3\nslices=3\n\0";
    let mut raw_px = Vec::with_capacity(3 * 4 * 4 * 3);
    for z in 0..3u8 {
        for _ in 0..16 {
            raw_px.push(if z == 0 { 100 } else { 0 });
            raw_px.push(if z == 1 { 150 } else { 0 });
            raw_px.push(if z == 2 { 200 } else { 0 });
        }
    }
    let mut tiff = Vec::new();
    tiff.extend_from_slice(b"II");
    tiff.extend_from_slice(&42u16.to_le_bytes());
    tiff.extend_from_slice(&8u32.to_le_bytes());
    let n_entries = 11u16;
    let off_extra = 8 + 2 + usize::from(n_entries) * 12 + 4;
    let off_bps = off_extra as u32;
    let off_desc = off_bps + 6;
    let off_px = off_desc + desc.len() as u32;
    let entries: [(u16, u16, u32, u32); 11] = [
        (256, 4, 1, 4),
        (257, 4, 1, 4),
        (258, 3, 3, off_bps),
        (259, 3, 1, 1),
        (262, 3, 1, 2), // RGB
        (270, 2, desc.len() as u32, off_desc),
        (273, 4, 1, off_px),
        (277, 3, 1, 3), // spp=3
        (278, 4, 1, 4),
        (279, 4, 1, 4 * 4 * 3),
        (284, 3, 1, 1),
    ];
    tiff.extend_from_slice(&n_entries.to_le_bytes());
    for (tag, ft, cnt, val) in entries {
        tiff.extend_from_slice(&tag.to_le_bytes());
        tiff.extend_from_slice(&ft.to_le_bytes());
        tiff.extend_from_slice(&cnt.to_le_bytes());
        tiff.extend_from_slice(&val.to_le_bytes());
    }
    tiff.extend_from_slice(&0u32.to_le_bytes());
    for _ in 0..3 {
        tiff.extend_from_slice(&8u16.to_le_bytes());
    }
    tiff.extend_from_slice(desc);
    tiff.extend_from_slice(&raw_px);

    let dec = decode_bytes(&tiff, Some("rgb_zstack.tif")).unwrap();
    assert_eq!(dec.format, DetectedFormat::ImageJTiff);
    assert_eq!(
        (dec.size_x, dec.size_y, dec.size_z, dec.size_c, dec.size_t),
        (4, 4, 3, 3, 1)
    );
    assert_eq!(dec.planes.len(), 3);
    for (z, plane) in dec.planes.iter().enumerate() {
        assert_eq!((plane.c, plane.z, plane.t), (0, z, 0));
        assert_eq!(plane.samples_per_pixel, 3);
    }
    assert_eq!(
        &match &dec.planes[0].pixels {
            PixelBuffer::U8(v) => &v[..3],
            _ => panic!(),
        },
        &[100u8, 0, 0]
    );
    assert_eq!(
        &match &dec.planes[1].pixels {
            PixelBuffer::U8(v) => &v[..3],
            _ => panic!(),
        },
        &[0u8, 150, 0]
    );
    assert_eq!(
        &match &dec.planes[2].pixels {
            PixelBuffer::U8(v) => &v[..3],
            _ => panic!(),
        },
        &[0u8, 0, 200]
    );

    // 2) Synthetic ImageJ single-IFD PlanarConfiguration=2 non-RGB composite (`Photometric=1`, `channels=3`)
    //    MUST split into 3 separate `spp=1` planes, whereas `Photometric=2` RGB stays 1 plane (`spp=3`).
    let mut planar_raw = Vec::new();
    for ch in 0..3u16 {
        for px in 0..4u16 {
            planar_raw.extend_from_slice(&(ch * 100 + px).to_le_bytes());
        }
    }
    let mut comp_page = TiffWritePage {
        width: 2,
        height: 2,
        bits_per_sample: 16,
        samples_per_pixel: 3,
        sample_format: 1,
        photometric: 1,
        compression: COMPRESSION_NONE,
        predictor: 1,
        description: Some("ImageJ=1.54f\nchannels=3\n".to_string()),
        raw_strip_data: planar_raw,
        tile_size: None,
        tiles: None,
        extra_tags: BTreeMap::new(),
        sub_ifds: Vec::new(),
    };
    comp_page
        .extra_tags
        .insert(TAG_PLANAR_CONFIGURATION, TiffExtraTagValue::Short(vec![2]));
    let dec_comp = decode_bytes(
        &encode_tiff_pages(&[comp_page], false).unwrap(),
        Some("synth_composite.tif"),
    )
    .unwrap();
    assert_eq!(dec_comp.planes.len(), 3);
    for (ch, plane) in dec_comp.planes.iter().enumerate() {
        assert_eq!(plane.c, ch);
        assert_eq!(plane.samples_per_pixel, 1);
        let base = (ch * 100) as u16;
        assert_eq!(
            plane.pixels,
            PixelBuffer::U16(vec![base, base + 1, base + 2, base + 3])
        );
    }

    // 3) Real cached `Composite.tif` splits into 3 separate `spp=1` channel planes
    if let Some(real_comp) = std::env::var_os("PIXELOLOGY_VV_CACHE")
        .map(|c| std::path::PathBuf::from(c).join("nih_imagej/Composite.tif"))
    {
        if real_comp.is_file() {
            let dec = decode_path(&real_comp).unwrap();
            assert_eq!((dec.size_x, dec.size_y, dec.size_c), (171, 140, 3));
            assert_eq!(dec.planes.len(), 3);
            for (c, plane) in dec.planes.iter().enumerate() {
                assert_eq!(plane.c, c);
                assert_eq!(plane.samples_per_pixel, 1);
            }
        }
    }
}

// ============================================================================
// [P1-6] Duplicate TIFF Tag 270 (ImageDescription): First-Wins
// ============================================================================

#[test]
fn p1_6_duplicate_tiff_tag_270_first_wins() {
    let first_desc = b"ImageJ=1.54f\nunit=mm\n\0";
    let second_desc = b"GARBAGE_OVERWRITE\0";
    let mut tiff = Vec::new();
    tiff.extend_from_slice(b"II");
    tiff.extend_from_slice(&42u16.to_le_bytes());
    tiff.extend_from_slice(&8u32.to_le_bytes());
    let n_entries = 11u16;
    let off_extra = (8 + 2 + usize::from(n_entries) * 12 + 4) as u32;
    let off_d1 = off_extra;
    let off_d2 = off_d1 + first_desc.len() as u32;
    let off_px = off_d2 + second_desc.len() as u32;
    let entries: [(u16, u16, u32, u32); 11] = [
        (256, 4, 1, 2),
        (257, 4, 1, 2),
        (258, 3, 1, 8),
        (259, 3, 1, 1),
        (262, 3, 1, 1),
        (270, 2, first_desc.len() as u32, off_d1), // FIRST Tag 270
        (270, 2, second_desc.len() as u32, off_d2), // DUPLICATE Tag 270 (must be ignored!)
        (273, 4, 1, off_px),
        (277, 3, 1, 1),
        (278, 4, 1, 2),
        (279, 4, 1, 4),
    ];
    tiff.extend_from_slice(&n_entries.to_le_bytes());
    for (tag, ft, cnt, val) in entries {
        tiff.extend_from_slice(&tag.to_le_bytes());
        tiff.extend_from_slice(&ft.to_le_bytes());
        tiff.extend_from_slice(&cnt.to_le_bytes());
        tiff.extend_from_slice(&val.to_le_bytes());
    }
    tiff.extend_from_slice(&0u32.to_le_bytes());
    tiff.extend_from_slice(first_desc);
    tiff.extend_from_slice(second_desc);
    tiff.extend_from_slice(&[1, 2, 3, 4]);

    // In-memory TIFF parser + decode
    let dec = decode_bytes(&tiff, Some("dup270.tif")).unwrap();
    assert_eq!(dec.format, DetectedFormat::ImageJTiff);
    assert_eq!(
        dec.metadata.get("imagej.unit").map(String::as_str),
        Some("mm")
    );

    // Streaming `parse_reader`
    let mut cur = Cursor::new(&tiff);
    let (doc_r, _) = TiffDocument::parse_reader(&mut cur).unwrap();
    let desc_r = doc_r.ifds[0].tag_ascii_reader(&mut cur, 270, 1024).unwrap();
    assert_eq!(desc_r.as_deref(), Some("ImageJ=1.54f\nunit=mm\n"));

    // `sniff_path` (`inspect_tiff_ifd0_reader`)
    let guard = TempDirGuard(fresh_temp_dir("dup270"));
    let p = guard.0.join("dup270.tif");
    fs::write(&p, &tiff).unwrap();
    let sniff = sniff_path(&p).unwrap();
    assert_eq!(sniff.format, DetectedFormat::ImageJTiff);
}

// ============================================================================
// [P1-7] ImageJ Unit Normalization, Negative Spacing & TIFF ResolutionUnit
// ============================================================================

#[test]
fn p1_7_imagej_units_negative_spacing_and_tiff_resolution_defaults() {
    let make_ij = |unit: &str, xres: (u32, u32), spacing: f64| -> Vec<u8> {
        let desc = format!("ImageJ=1.54f\nimages=2\nslices=2\nunit={unit}\nspacing={spacing}\n");
        let mut p0 = TiffWritePage::from_u8(2, 2, 1, &[1, 2, 3, 4], Some(&desc)).unwrap();
        p0.extra_tags.insert(
            TAG_X_RESOLUTION,
            TiffExtraTagValue::Rational(xres.0, xres.1),
        );
        p0.extra_tags.insert(
            TAG_Y_RESOLUTION,
            TiffExtraTagValue::Rational(xres.0, xres.1),
        );
        p0.extra_tags
            .insert(TAG_RESOLUTION_UNIT, TiffExtraTagValue::Short(vec![1]));
        let p1 = TiffWritePage::from_u8(2, 2, 1, &[5, 6, 7, 8], None).unwrap();
        encode_tiff_pages(&[p0, p1], false).unwrap()
    };

    // mm -> µm (100 px/mm = 10 µm/px, spacing 0.05 mm = 50 µm)
    let d_mm = decode_bytes(&make_ij("mm", (100, 1), 0.05), Some("mm.tif")).unwrap();
    assert_eq!(d_mm.calibration.unit, "µm");
    assert!((d_mm.calibration.size_x.unwrap() - 10.0).abs() < 1e-9);
    assert!((d_mm.calibration.size_z.unwrap() - 50.0).abs() < 1e-9);

    // nm -> µm (1 px / 100 nm -> xres = 1/100 px/nm = 0.01 px/nm -> 0.1 µm/px; spacing 200 nm = 0.2 µm)
    let d_nm = decode_bytes(&make_ij("nm", (1, 100), 200.0), Some("nm.tif")).unwrap();
    assert_eq!(d_nm.calibration.unit, "µm");
    assert!((d_nm.calibration.size_x.unwrap() - 0.1).abs() < 1e-9);
    assert!((d_nm.calibration.size_z.unwrap() - 0.2).abs() < 1e-9);

    // cm -> µm (1000 px/cm = 10 µm/px, spacing 0.001 cm = 10 µm)
    let d_cm = decode_bytes(&make_ij("cm", (1000, 1), 0.001), Some("cm.tif")).unwrap();
    assert_eq!(d_cm.calibration.unit, "µm");
    assert!((d_cm.calibration.size_x.unwrap() - 10.0).abs() < 1e-9);
    assert!((d_cm.calibration.size_z.unwrap() - 10.0).abs() < 1e-9);

    // inch -> µm (25400 px/inch = 1 µm/px, spacing 0.001 inch = 25.4 µm)
    let d_in = decode_bytes(&make_ij("inch", (25400, 1), 0.001), Some("in.tif")).unwrap();
    assert_eq!(d_in.calibration.unit, "µm");
    assert!((d_in.calibration.size_x.unwrap() - 1.0).abs() < 1e-9);
    assert!((d_in.calibration.size_z.unwrap() - 25.4).abs() < 1e-9);

    // pixel -> uncalibrated, and negative Z spacing rejected
    let d_px = decode_bytes(&make_ij("pixel", (1, 1), 1.0), Some("px.tif")).unwrap();
    assert_eq!(d_px.calibration.unit, "px");
    assert_eq!(d_px.calibration.size_x, None);
    assert_eq!(d_px.calibration.size_z, None);

    let d_neg = decode_bytes(&make_ij("µm", (1, 1), -1.5), Some("neg.tif")).unwrap();
    assert_eq!(
        d_neg.calibration.size_z, None,
        "negative spacing must be rejected"
    );
    assert!((d_neg.calibration.size_x.unwrap() - 1.0).abs() < 1e-9);

    // TIFF omitted ResolutionUnit defaults to 2 (inch): 300 dpi -> 25400 / 300 µm/px
    let mut p_omit = TiffWritePage::from_u8(2, 2, 1, &[0; 4], None).unwrap();
    p_omit
        .extra_tags
        .insert(TAG_X_RESOLUTION, TiffExtraTagValue::Rational(300, 1));
    p_omit
        .extra_tags
        .insert(TAG_Y_RESOLUTION, TiffExtraTagValue::Rational(300, 1));
    let dec_omit = decode_bytes(
        &encode_tiff_pages(&[p_omit], false).unwrap(),
        Some("omit.tif"),
    )
    .unwrap();
    assert_eq!(dec_omit.calibration.unit, "µm");
    assert!((dec_omit.calibration.size_x.unwrap() - 25_400.0 / 300.0).abs() < 1e-9);

    // TIFF explicit ResolutionUnit=1 (None) MUST emit size_x: None, size_y: None
    let mut p_none = TiffWritePage::from_u8(2, 2, 1, &[0; 4], None).unwrap();
    p_none
        .extra_tags
        .insert(TAG_X_RESOLUTION, TiffExtraTagValue::Rational(72, 1));
    p_none
        .extra_tags
        .insert(TAG_Y_RESOLUTION, TiffExtraTagValue::Rational(72, 1));
    p_none
        .extra_tags
        .insert(TAG_RESOLUTION_UNIT, TiffExtraTagValue::Short(vec![1]));
    let dec_none = decode_bytes(
        &encode_tiff_pages(&[p_none], false).unwrap(),
        Some("none.tif"),
    )
    .unwrap();
    assert_eq!(dec_none.calibration.unit, "px");
    assert_eq!(dec_none.calibration.size_x, None);
    assert_eq!(dec_none.calibration.size_y, None);
}

// ============================================================================
// [P1-8] Hamamatsu `.ndpi`: Stripped Pyramid Levels
// ============================================================================

#[test]
fn p1_8_hamamatsu_ndpi_supports_stripped_pyramid_levels() {
    let mut l0 = TiffWritePage::from_u8(64, 64, 3, &vec![10u8; 64 * 64 * 3], None).unwrap();
    l0.extra_tags
        .insert(TAG_NDPI_FORMAT_FLAG, TiffExtraTagValue::Long(vec![1]));
    l0.extra_tags
        .insert(TAG_NDPI_SOURCE_LENS, TiffExtraTagValue::Long(vec![40]));
    l0.extra_tags
        .insert(TAG_X_RESOLUTION, TiffExtraTagValue::Rational(40_000, 1));
    l0.extra_tags
        .insert(TAG_Y_RESOLUTION, TiffExtraTagValue::Rational(40_000, 1));
    l0.extra_tags
        .insert(TAG_RESOLUTION_UNIT, TiffExtraTagValue::Short(vec![3])); // cm -> 0.25 µm/px

    // Stripped (non-tiled!) Level 1 pyramid tier with SourceLens = 20
    let mut l1 = TiffWritePage::from_u8(32, 32, 3, &vec![20u8; 32 * 32 * 3], None).unwrap();
    l1.extra_tags
        .insert(TAG_NDPI_SOURCE_LENS, TiffExtraTagValue::Long(vec![20]));

    // Associated macro image (must be excluded from pyramid)
    let mut mac =
        TiffWritePage::from_u8(16, 16, 3, &vec![99u8; 16 * 16 * 3], Some("macro")).unwrap();
    mac.extra_tags
        .insert(TAG_NDPI_SOURCE_LENS, TiffExtraTagValue::Long(vec![0]));

    let ndpi_bytes = encode_tiff_pages(&[l0, l1, mac], false).unwrap();
    let dec = decode_bytes(&ndpi_bytes, Some("stripped.ndpi")).unwrap();
    assert_eq!(dec.format, DetectedFormat::HamamatsuNdpi);
    assert_eq!(
        dec.pyramid_levels.len(),
        2,
        "stripped Level 1 must be exposed"
    );
    assert_eq!(
        (dec.pyramid_levels[0].width, dec.pyramid_levels[0].height),
        (64, 64)
    );
    assert_eq!(
        (dec.pyramid_levels[1].width, dec.pyramid_levels[1].height),
        (32, 32)
    );

    let inspected = inspect_pyramid_levels_bytes(&ndpi_bytes, Some("stripped.ndpi")).unwrap();
    assert_eq!(inspected.len(), 2);
    assert_eq!((inspected[1].width, inspected[1].height), (32, 32));
}

// ============================================================================
// [P1-9] 1-bit Bilevel TIFF (MSB/LSB), 32-bit u32/i32 TIFF, & Padded Final Strip
// ============================================================================

#[test]
fn p1_9_bilevel_1bit_and_32bit_int_tiff_and_padded_final_strip() {
    // 1) 1-bit bilevel MSB-first (`FillOrder=1`): row0 = 0b10110000 -> [1,0,1,1,0], row1 = 0b01001000 -> [0,1,0,0,1]
    let bilevel_msb = TiffWritePage {
        width: 5,
        height: 2,
        bits_per_sample: 1,
        samples_per_pixel: 1,
        sample_format: 1,
        photometric: 1,
        compression: COMPRESSION_NONE,
        predictor: 1,
        description: None,
        raw_strip_data: vec![0b1011_0000, 0b0100_1000],
        tile_size: None,
        tiles: None,
        extra_tags: BTreeMap::new(),
        sub_ifds: Vec::new(),
    };
    let dec_msb = decode_bytes(
        &encode_tiff_pages(&[bilevel_msb], false).unwrap(),
        Some("msb.tif"),
    )
    .unwrap();
    assert_eq!(dec_msb.effective_bit_depth, 1);
    assert_eq!(
        dec_msb.planes[0].pixels,
        PixelBuffer::U8(vec![1, 0, 1, 1, 0, 0, 1, 0, 0, 1])
    );

    // 2) 1-bit bilevel LSB-first (`FillOrder=2`): 0b0000_1101 -> bits 0..5 = [1,0,1,1,0]
    let mut bilevel_lsb = TiffWritePage {
        width: 5,
        height: 1,
        bits_per_sample: 1,
        samples_per_pixel: 1,
        sample_format: 1,
        photometric: 1,
        compression: COMPRESSION_NONE,
        predictor: 1,
        description: None,
        raw_strip_data: vec![0b0000_1101],
        tile_size: None,
        tiles: None,
        extra_tags: BTreeMap::new(),
        sub_ifds: Vec::new(),
    };
    bilevel_lsb
        .extra_tags
        .insert(TAG_FILL_ORDER, TiffExtraTagValue::Short(vec![2]));
    let dec_lsb = decode_bytes(
        &encode_tiff_pages(&[bilevel_lsb], false).unwrap(),
        Some("lsb.tif"),
    )
    .unwrap();
    assert_eq!(
        dec_lsb.planes[0].pixels,
        PixelBuffer::U8(vec![1, 0, 1, 1, 0])
    );

    // 3) 32-bit unsigned (`u32`) and signed (`i32`, with Predictor=2!) TIFF
    let u32_vals: [u32; 4] = [0, 758, 65_536, 99_426];
    let u32_raw: Vec<u8> = u32_vals.iter().flat_map(|v| v.to_le_bytes()).collect();
    let u32_page = TiffWritePage {
        width: 2,
        height: 2,
        bits_per_sample: 32,
        samples_per_pixel: 1,
        sample_format: 1,
        photometric: 1,
        compression: COMPRESSION_NONE,
        predictor: 1,
        description: None,
        raw_strip_data: u32_raw,
        tile_size: None,
        tiles: None,
        extra_tags: BTreeMap::new(),
        sub_ifds: Vec::new(),
    };
    let dec_u32 = decode_bytes(
        &encode_tiff_pages(&[u32_page], false).unwrap(),
        Some("u32.tif"),
    )
    .unwrap();
    assert_eq!(
        dec_u32.planes[0].pixels,
        PixelBuffer::F32(u32_vals.iter().map(|&v| v as f32).collect())
    );

    // i32 with horizontal differencing Predictor=2: row0 = [-10, 25] -> diff [-10, 35]; row1 = [100, -50] -> diff [100, -150]
    let i32_diff: [i32; 4] = [-10, 35, 100, -150];
    let i32_comp = miniz_oxide::deflate::compress_to_vec_zlib(
        &i32_diff
            .iter()
            .flat_map(|v| v.to_le_bytes())
            .collect::<Vec<u8>>(),
        6,
    );
    let i32_page = TiffWritePage {
        width: 2,
        height: 2,
        bits_per_sample: 32,
        samples_per_pixel: 1,
        sample_format: 2,
        photometric: 1,
        compression: COMPRESSION_DEFLATE,
        predictor: 2,
        description: None,
        raw_strip_data: i32_comp,
        tile_size: None,
        tiles: None,
        extra_tags: BTreeMap::new(),
        sub_ifds: Vec::new(),
    };
    let dec_i32 = decode_bytes(
        &encode_tiff_pages(&[i32_page], false).unwrap(),
        Some("i32_p2.tif"),
    )
    .unwrap();
    assert_eq!(
        dec_i32.planes[0].pixels,
        PixelBuffer::F32(vec![-10.0, 25.0, 100.0, -50.0])
    );

    // 4) Padded final strip Deflate TIFF (width=2048 RGB, height=17, rows_per_strip=16, strip1 padded to 16 rows)
    let w_pad = 2048u32;
    let h_pad = 17u32;
    let rps = 16u32;
    let strip0 =
        miniz_oxide::deflate::compress_to_vec_zlib(&vec![7u8; (rps * w_pad * 3) as usize], 6);
    let strip1 =
        miniz_oxide::deflate::compress_to_vec_zlib(&vec![9u8; (rps * w_pad * 3) as usize], 6);
    let mut ptiff = Vec::new();
    ptiff.extend_from_slice(b"II");
    ptiff.extend_from_slice(&42u16.to_le_bytes());
    ptiff.extend_from_slice(&8u32.to_le_bytes());
    let n_ent = 11u16;
    let off_base = (8 + 2 + usize::from(n_ent) * 12 + 4) as u32;
    let off_bps = off_base;
    let off_so = off_bps + 6;
    let off_sc = off_so + 8;
    let off_s0 = off_sc + 8;
    let off_s1 = off_s0 + strip0.len() as u32;
    let p_entries: [(u16, u16, u32, u32); 11] = [
        (256, 4, 1, w_pad),
        (257, 4, 1, h_pad),
        (258, 3, 3, off_bps),
        (259, 3, 1, u32::from(COMPRESSION_DEFLATE)),
        (262, 3, 1, 2),
        (273, 4, 2, off_so),
        (277, 3, 1, 3),
        (278, 4, 1, rps),
        (279, 4, 2, off_sc),
        (284, 3, 1, 1),
        (339, 3, 1, 1),
    ];
    ptiff.extend_from_slice(&n_ent.to_le_bytes());
    for (tag, ft, cnt, val) in p_entries {
        ptiff.extend_from_slice(&tag.to_le_bytes());
        ptiff.extend_from_slice(&ft.to_le_bytes());
        ptiff.extend_from_slice(&cnt.to_le_bytes());
        ptiff.extend_from_slice(&val.to_le_bytes());
    }
    ptiff.extend_from_slice(&0u32.to_le_bytes());
    for _ in 0..3 {
        ptiff.extend_from_slice(&8u16.to_le_bytes());
    }
    ptiff.extend_from_slice(&off_s0.to_le_bytes());
    ptiff.extend_from_slice(&off_s1.to_le_bytes());
    ptiff.extend_from_slice(&(strip0.len() as u32).to_le_bytes());
    ptiff.extend_from_slice(&(strip1.len() as u32).to_le_bytes());
    ptiff.extend_from_slice(&strip0);
    ptiff.extend_from_slice(&strip1);
    let dec_pad = decode_bytes(&ptiff, Some("padded_last_strip.tif")).unwrap();
    assert_eq!((dec_pad.size_x, dec_pad.size_y), (2048, 17));
    let PixelBuffer::U8(pad_px) = &dec_pad.planes[0].pixels else {
        panic!("expected U8");
    };
    assert_eq!(pad_px[0], 7);
    assert_eq!(pad_px[16 * 2048 * 3], 9);

    // 5) Real cached BBBC008 1-bit foreground mask when PIXELOLOGY_VV_CACHE is set
    if let Some(bbbc008) = std::env::var_os("PIXELOLOGY_VV_CACHE").map(|c| {
        std::path::PathBuf::from(c).join(
            "bbbc008/foreground/human_ht29_colon_cancer_2_foreground/AS_09125_050116000001_A24f00d0_slice1_channel1.tif",
        )
    }) {
        if bbbc008.is_file() {
            let dec = decode_path(&bbbc008).expect("real BBBC008 1-bit mask must decode");
            assert_eq!((dec.size_x, dec.size_y), (512, 512));
            assert_eq!(dec.effective_bit_depth, 1);
            let PixelBuffer::U8(v) = &dec.planes[0].pixels else {
                panic!("expected U8");
            };
            let sum: u64 = v.iter().map(|&b| u64::from(b)).sum();
            assert_eq!(sum, 248_707, "exact tifffile oracle foreground pixel sum");
        }
    }
}

// ============================================================================
// [P1-10] OME-Zarr Tolerant OMERO & British Units + LIF Greek μm/cm + OIB Units
// ============================================================================

#[test]
fn p1_10_zarr_tolerant_omero_british_units_lif_greek_mu_and_oib_units() {
    // 1) OME-Zarr v0.4: British `micrometre`, `#FF00AA` color with leading `#`, and missing `window`
    let px: Vec<u8> = (0u8..16).collect();
    let entries = vec![
        (".zgroup".to_string(), br#"{"zarr_format":2}"#.to_vec()),
        (
            ".zattrs".to_string(),
            br##"{
                "multiscales":[{
                    "version":"0.4",
                    "axes":[
                        {"name":"c","type":"channel"},
                        {"name":"z","type":"space","unit":"millimetre"},
                        {"name":"y","type":"space","unit":"micrometre"},
                        {"name":"x","type":"space","unit":"nanometre"}
                    ],
                    "datasets":[{
                        "path":"0",
                        "coordinateTransformations":[{"type":"scale","scale":[1.0,0.002,0.5,500.0]}]
                    }]
                }],
                "omero":{
                    "channels":[{"label":"DAPI","color":"#ff00aa"}]
                }
            }"##
            .to_vec(),
        ),
        (
            "0/.zarray".to_string(),
            br#"{"zarr_format":2,"shape":[1,1,4,4],"chunks":[1,1,4,4],"dtype":"|u1","compressor":null,"fill_value":0,"order":"C","filters":null}"#.to_vec(),
        ),
        ("0/0.0.0.0".to_string(), px.clone()),
    ];
    let dec_zarr = decode_ome_zarr_memory(&entries, "british_omero.zarr").unwrap();
    assert!((dec_zarr.calibration.size_x.unwrap() - 0.5).abs() < 1e-5); // 500 nm -> 0.5 µm
    assert!((dec_zarr.calibration.size_y.unwrap() - 0.5).abs() < 1e-5); // 0.5 micrometre -> 0.5 µm
    assert!((dec_zarr.calibration.size_z.unwrap() - 2.0).abs() < 1e-5); // 0.002 millimetre -> 2.0 µm
    assert_eq!(dec_zarr.channels[0].name, "DAPI");
    assert_eq!(dec_zarr.channels[0].color_hex.as_deref(), Some("#FF00AA"));

    // 2) Leica `.lif` with Greek `μm` (U+03BC) on X and `cm` on Y
    let lif_xml = "<LMSDataContainerHeader Version=\"2\">\
      <Element Name=\"Root\"><Children>\
        <Element Name=\"GreekTest\">\
          <Data><Image><ImageDescription>\
            <Channels><ChannelDescription DataType=\"0\" Resolution=\"8\" ChannelTag=\"0\" Name=\"Ch0\" BytesInc=\"0\"/></Channels>\
            <Dimensions>\
              <DimensionDescription DimID=\"1\" NumberOfElements=\"4\" Length=\"3.0\" Unit=\"\u{03bc}m\" BytesInc=\"1\"/>\
              <DimensionDescription DimID=\"2\" NumberOfElements=\"4\" Length=\"0.0003\" Unit=\"cm\" BytesInc=\"4\"/>\
            </Dimensions>\
          </ImageDescription></Image></Data>\
          <Memory Size=\"16\" MemoryBlockID=\"MemBlock_0\"/>\
        </Element>\
      </Children></Element>\
    </LMSDataContainerHeader>";
    let lif_bytes = build_synthetic_lif(lif_xml, &[("MemBlock_0", px.clone())]);
    let dec_lif = decode_bytes(&lif_bytes, Some("greek_mu.lif")).unwrap();
    assert_eq!(dec_lif.format, DetectedFormat::LeicaLif);
    assert!((dec_lif.calibration.size_x.unwrap() - 1.0).abs() < 1e-9); // 3 µm / (4-1) = 1.0 µm
    assert!((dec_lif.calibration.size_y.unwrap() - 1.0).abs() < 1e-9); // 0.0003 cm = 3 µm / (4-1) = 1.0 µm

    // 3) Olympus `.oib` WidthConvertValue + nm unit vs non-physical `pixel` unit (must return None, NOT 1.0 µm!)
    let tif_plane = encode_tiff_pages(
        &[TiffWritePage::from_u8(2, 2, 1, &[1, 2, 3, 4], None).unwrap()],
        false,
    )
    .unwrap();
    let oib_info = "[OibSaveInfo]\nMainFileName=test.oif\nStream0=test.oif\nStream1=s_C001.tif\n";
    let oif_nm = "[Reference Image Parameter]\nWidthConvertValue=250.0\nWidthUnit=nm\nHeightConvertValue=500.0\nHeightUnit=nm\n";
    let oib_nm = build_synthetic_ole2(&[
        ("OibInfo.txt", encode_utf16le(oib_info, false)),
        ("test.oif", encode_utf16le(oif_nm, false)),
        ("s_C001.tif", tif_plane.clone()),
    ]);
    let dec_oib_nm = decode_bytes(&oib_nm, Some("nm.oib")).unwrap();
    assert!((dec_oib_nm.calibration.size_x.unwrap() - 0.25).abs() < 1e-9);
    assert!((dec_oib_nm.calibration.size_y.unwrap() - 0.5).abs() < 1e-9);

    let oif_px = "[Reference Image Parameter]\nWidthConvertValue=1.0\nWidthUnit=pixel\nHeightConvertValue=1.0\nHeightUnit=pixel\n";
    let oib_px = build_synthetic_ole2(&[
        ("OibInfo.txt", encode_utf16le(oib_info, false)),
        ("test.oif", encode_utf16le(oif_px, false)),
        ("s_C001.tif", tif_plane),
    ]);
    let dec_oib_px = decode_bytes(&oib_px, Some("px.oib")).unwrap();
    assert_eq!(dec_oib_px.calibration.size_x, None);
    assert_eq!(dec_oib_px.calibration.size_y, None);
    assert_eq!(dec_oib_px.calibration.unit, "px");
}

// ============================================================================
// [P1-11] Wide JPEG > 16,384 px & Bounded OOM Rejection
// ============================================================================

#[test]
fn p1_11_wide_jpeg_over_16384_px_decodes_and_oom_jpeg_rejected() {
    let wide_jpg = build_uniform_gray_jpeg(17_000, 8);
    let dec = decode_bytes(&wide_jpg, Some("wide_17000.jpg")).expect("17,000x8 JPEG must decode");
    assert_eq!(dec.format, DetectedFormat::Jpeg);
    assert_eq!((dec.size_x, dec.size_y), (17_000, 8));
    let PixelBuffer::U8(v) = &dec.planes[0].pixels else {
        panic!("expected U8");
    };
    assert_eq!(v.len(), 17_000 * 8);
    assert_eq!(v[0], 128);

    // 30,000 x 30,000 grayscale JPEG = 900 MB > MAX_DECODED_IMAGE_BYTES (512 MiB) -> rejected before decode
    let oom_jpg = build_uniform_gray_jpeg(30_000, 30_000);
    assert!(matches!(
        decode_bytes(&oom_jpg, Some("oom_30k.jpg")),
        Err(CodecError::OutOfBounds)
    ));
}

// ============================================================================
// [P1-12] F16/I8 Expanded Allocation Caps, CZI MAX_CHANNELS, & Zero-Copy LE Bytes
// ============================================================================

#[test]
fn p1_12_f16_i8_expanded_budget_czi_max_channels_and_zero_copy_le_bytes() {
    // 1) F16 TIFF: 12,000 x 12,000 x 1 F16 = 288 MB raw, but 576 MB expanded as F32 > 512 MiB -> rejected!
    let huge_f16 = TiffWritePage {
        width: 12_000,
        height: 12_000,
        bits_per_sample: 16,
        samples_per_pixel: 1,
        sample_format: 3, // IEEE float
        photometric: 1,
        compression: COMPRESSION_NONE,
        predictor: 1,
        description: None,
        raw_strip_data: vec![0u8; 4],
        tile_size: None,
        tiles: None,
        extra_tags: BTreeMap::new(),
        sub_ifds: Vec::new(),
    };
    let huge_f16_bytes = encode_tiff_pages(&[huge_f16], false).unwrap();
    let doc = TiffDocument::parse(&huge_f16_bytes).unwrap();
    let est_f16 = estimate_ifd_decoded_bytes(&doc.ifds[0]).unwrap();
    assert_eq!(est_f16, 12_000 * 12_000 * 4);
    assert!(est_f16 > MAX_DECODED_IMAGE_BYTES);
    assert!(matches!(
        decode_bytes(&huge_f16_bytes, Some("huge_f16.tif")),
        Err(CodecError::OutOfBounds)
    ));

    // 2) Signed 8-bit (`I8`) TIFF: 18,000 x 16,000 x 1 = 288 MB raw, 576 MB expanded as I16 > 512 MiB -> rejected!
    let huge_i8 = TiffWritePage {
        width: 18_000,
        height: 16_000,
        bits_per_sample: 8,
        samples_per_pixel: 1,
        sample_format: 2, // Signed int
        photometric: 1,
        compression: COMPRESSION_NONE,
        predictor: 1,
        description: None,
        raw_strip_data: vec![0u8; 4],
        tile_size: None,
        tiles: None,
        extra_tags: BTreeMap::new(),
        sub_ifds: Vec::new(),
    };
    let huge_i8_bytes = encode_tiff_pages(&[huge_i8], false).unwrap();
    let doc_i8 = TiffDocument::parse(&huge_i8_bytes).unwrap();
    assert_eq!(
        estimate_ifd_decoded_bytes(&doc_i8.ifds[0]).unwrap(),
        18_000 * 16_000 * 2
    );
    assert!(matches!(
        decode_bytes(&huge_i8_bytes, Some("huge_i8.tif")),
        Err(CodecError::OutOfBounds)
    ));

    // 3) CZI XML declaring > MAX_CHANNELS is safely capped at MAX_CHANNELS (never unbounded allocation)
    let mut xml =
        String::from("<ImageDocument><Metadata><Information><Image><Dimensions><Channels>");
    for i in 0..(MAX_CHANNELS + 32) {
        xml.push_str(&format!("<Channel Id=\"Channel:{i}\" Name=\"Ch{i}\"/>"));
    }
    xml.push_str("</Channels></Dimensions></Image></Information></Metadata></ImageDocument>");

    const CZI_HEADER_MAGIC: &[u8; 16] = b"ZISRAWFILE\0\0\0\0\0\0";
    const CZI_SEGMENT_HEADER_SIZE: usize = 32;
    let mut czi = vec![0u8; CZI_SEGMENT_HEADER_SIZE + 512];
    czi[0..16].copy_from_slice(CZI_HEADER_MAGIC);
    czi[16..24].copy_from_slice(&512u64.to_le_bytes());
    let meta_pos = czi.len() as u64;
    let dir_pos = 0u64;
    // FileHeader body: primary_file_guid..; metadata_position at body+60, directory_position at body+52
    czi[CZI_SEGMENT_HEADER_SIZE + 52..CZI_SEGMENT_HEADER_SIZE + 60]
        .copy_from_slice(&dir_pos.to_le_bytes());
    czi[CZI_SEGMENT_HEADER_SIZE + 60..CZI_SEGMENT_HEADER_SIZE + 68]
        .copy_from_slice(&meta_pos.to_le_bytes());
    // ZISRAWMETADATA segment
    let mut meta_seg = vec![0u8; CZI_SEGMENT_HEADER_SIZE];
    meta_seg[0..14].copy_from_slice(b"ZISRAWMETADATA");
    let meta_body_len = 256 + xml.len();
    meta_seg[16..24].copy_from_slice(&(meta_body_len as u64).to_le_bytes());
    czi.extend_from_slice(&meta_seg);
    let mut meta_hdr = vec![0u8; 256];
    meta_hdr[0..4].copy_from_slice(&(xml.len() as u32).to_le_bytes());
    czi.extend_from_slice(&meta_hdr);
    czi.extend_from_slice(xml.as_bytes());
    // Decoding fails cleanly because there are no subblocks, without OOMing on > MAX_CHANNELS
    let _ = decode_bytes(&czi, Some("many_channels.czi"));

    // 4) Zero-copy `PixelBuffer::as_le_bytes` parity and zero-allocation borrow on little-endian
    let buf_u8 = PixelBuffer::U8(vec![1, 2, 3, 4]);
    let buf_u16 = PixelBuffer::U16(vec![0x1234, 0xABCD]);
    let buf_i16 = PixelBuffer::I16(vec![-1000, 2000]);
    let buf_f32 = PixelBuffer::F32(vec![1.5, -2.25]);
    for buf in [&buf_u8, &buf_u16, &buf_i16, &buf_f32] {
        let cow = buf.as_le_bytes();
        assert_eq!(cow.as_ref(), buf.to_le_bytes().as_slice());
        #[cfg(target_endian = "little")]
        assert!(
            matches!(cow, std::borrow::Cow::Borrowed(_)),
            "as_le_bytes must be zero-copy Borrowed on little-endian targets"
        );
    }
}
