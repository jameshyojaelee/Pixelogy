use flate2::write::ZlibEncoder;
use flate2::Compression;
use pixelogy_codecs::bridge::{build_bioformats2raw_args, build_bioformats2raw_args_for_binary};
use pixelogy_codecs::czi::{decode_czi, CZI_COMPRESSION_JPEG, CZI_PIXEL_BGR24};
use pixelogy_codecs::gel::{decode_gel, MD_FILE_TAG_SQRT};
use pixelogy_codecs::licor::decode_licor_zip;
use pixelogy_codecs::medical::{decode_dicom, TS_EXPLICIT_VR_LE, TS_RLE_LOSSLESS};
use pixelogy_codecs::nd2::{decode_nd2, ND2_CHUNK_MAGIC, ND2_FILE_SIGNATURE_NAME};
use pixelogy_codecs::olympus::{decode_ets_container, decode_oib, ETS_COMP_DEFLATE};
use pixelogy_codecs::ome::decode_ome_tiff_path;
use pixelogy_codecs::pyramid::{
    inspect_pyramid_levels_bytes, inspect_pyramid_levels_path, read_pyramid_tile_bytes,
    read_pyramid_tile_path,
};
use pixelogy_codecs::qptiff::decode_qptiff;
use pixelogy_codecs::tiff_io::{
    decode_jpeg2000_chunk_bounded, decode_jpeg_chunk_bounded, decode_tiff, encode_tiff_pages,
    TiffDocument, TiffWritePage, COMPRESSION_NONE, MAX_CHANNELS, TAG_BITS_PER_SAMPLE,
    TAG_IMAGE_DESCRIPTION, TAG_IMAGE_LENGTH, TAG_IMAGE_WIDTH, TAG_MD_FILE_TAG,
    TAG_NEW_SUBFILE_TYPE, TAG_SAMPLES_PER_PIXEL, TAG_SUB_IFDS, TAG_TILE_BYTE_COUNTS,
    TAG_TILE_LENGTH, TAG_TILE_OFFSETS, TAG_TILE_WIDTH, TYPE_BYTE, TYPE_LONG, TYPE_SHORT,
};
use pixelogy_codecs::video::decode_avi;
use pixelogy_codecs::zarr::decode_ome_zarr_memory;
use pixelogy_codecs::{CodecError, PixelBuffer};
use std::collections::BTreeMap;
use std::io::Write;
use std::path::Path;

// ============================================================================
// Helpers for minimal synthetic adversarial files
// ============================================================================

fn push_ifd_entry_le(buf: &mut Vec<u8>, tag: u16, field_type: u16, count: u32, val_or_off: u32) {
    buf.extend_from_slice(&tag.to_le_bytes());
    buf.extend_from_slice(&field_type.to_le_bytes());
    buf.extend_from_slice(&count.to_le_bytes());
    buf.extend_from_slice(&val_or_off.to_le_bytes());
}

/// Build a tiny Classic TIFF with `num_ifds` sparse tiled IFDs (`TileByteCounts = [0]`),
/// optionally attaching `ImageDescription` and `MD_FileTag`.
fn build_sparse_tiled_tiff(
    num_ifds: usize,
    width: u32,
    height: u32,
    tile_w: u32,
    tile_h: u32,
    description: Option<&str>,
    md_file_tag: Option<u32>,
) -> Vec<u8> {
    let tiles_across = width.div_ceil(tile_w) as usize;
    let tiles_down = height.div_ceil(tile_h) as usize;
    let total_tiles = tiles_across * tiles_down;

    let mut out = Vec::new();
    out.extend_from_slice(b"II");
    out.extend_from_slice(&42u16.to_le_bytes());
    out.extend_from_slice(&0u32.to_le_bytes()); // patched to first IFD

    // Shared zero arrays for TileOffsets and TileByteCounts
    let tile_zeros_off = out.len() as u32;
    out.resize(out.len() + total_tiles * 4, 0u8);

    let desc_loc = description.map(|d| {
        let off = out.len() as u32;
        out.extend_from_slice(d.as_bytes());
        out.push(0);
        (off, (d.len() + 1) as u32)
    });

    let first_ifd_off = out.len() as u32;
    out[4..8].copy_from_slice(&first_ifd_off.to_le_bytes());

    let mut base_entries = 9u16;
    if desc_loc.is_some() {
        base_entries += 1;
    }
    if md_file_tag.is_some() {
        base_entries += 1;
    }

    for i in 0..num_ifds {
        let ifd_start = out.len();
        out.extend_from_slice(&base_entries.to_le_bytes());
        push_ifd_entry_le(&mut out, TAG_NEW_SUBFILE_TYPE, TYPE_LONG, 1, 0);
        push_ifd_entry_le(&mut out, TAG_IMAGE_WIDTH, TYPE_LONG, 1, width);
        push_ifd_entry_le(&mut out, TAG_IMAGE_LENGTH, TYPE_LONG, 1, height);
        push_ifd_entry_le(&mut out, TAG_BITS_PER_SAMPLE, TYPE_SHORT, 1, 8);
        if let Some((off, len)) = desc_loc {
            let val = if len <= 4 {
                let mut b = [0u8; 4];
                b[..len as usize].copy_from_slice(&out[off as usize..(off + len) as usize]);
                u32::from_le_bytes(b)
            } else {
                off
            };
            push_ifd_entry_le(&mut out, TAG_IMAGE_DESCRIPTION, 2, len, val);
        }
        push_ifd_entry_le(&mut out, TAG_SAMPLES_PER_PIXEL, TYPE_SHORT, 1, 1);
        push_ifd_entry_le(&mut out, TAG_TILE_WIDTH, TYPE_LONG, 1, tile_w);
        push_ifd_entry_le(&mut out, TAG_TILE_LENGTH, TYPE_LONG, 1, tile_h);
        push_ifd_entry_le(
            &mut out,
            TAG_TILE_OFFSETS,
            TYPE_LONG,
            total_tiles as u32,
            if total_tiles <= 1 { 0 } else { tile_zeros_off },
        );
        push_ifd_entry_le(
            &mut out,
            TAG_TILE_BYTE_COUNTS,
            TYPE_LONG,
            total_tiles as u32,
            if total_tiles <= 1 { 0 } else { tile_zeros_off },
        );
        if let Some(md) = md_file_tag {
            push_ifd_entry_le(&mut out, TAG_MD_FILE_TAG, TYPE_LONG, 1, md);
        }
        let next_off = if i + 1 < num_ifds {
            (ifd_start + 2 + usize::from(base_entries) * 12 + 4) as u32
        } else {
            0u32
        };
        out.extend_from_slice(&next_off.to_le_bytes());
    }

    out
}

// ============================================================================
// 1. OME-Zarr path traversal rejection (Windows & Unix)
// ============================================================================

#[test]
fn test_adv1_ome_zarr_rejects_traversal_dataset_paths() {
    let malicious_paths = [
        r"..\..\target\0",
        r"C:\target\0",
        "../escape",
        "./0",
        "0//1",
        "0/",
        "a\0b",
        "",
        "/",
    ];

    for bad in malicious_paths {
        let zgroup = br#"{"zarr_format":2}"#.to_vec();
        let zattrs = serde_json::json!({
            "multiscales": [{
                "version": "0.4",
                "name": "evil",
                "axes": [
                    {"name": "y", "type": "space", "unit": "micrometer"},
                    {"name": "x", "type": "space", "unit": "micrometer"}
                ],
                "datasets": [{
                    "path": bad,
                    "coordinateTransformations": [{"type": "scale", "scale": [1.0, 1.0]}]
                }]
            }]
        })
        .to_string()
        .into_bytes();

        let err = decode_ome_zarr_memory(
            &[
                (".zgroup".to_string(), zgroup),
                (".zattrs".to_string(), zattrs),
            ],
            "evil.zarr",
        )
        .expect_err(&format!("expected traversal path {bad:?} to be rejected"));
        assert!(
            matches!(err, CodecError::Zarr(_)),
            "expected CodecError::Zarr for {bad:?}, got {err:?}"
        );
    }
}

// ============================================================================
// 2. OME-Zarr chunk_shape OOM bomb rejection
// ============================================================================

#[test]
fn test_adv2_ome_zarr_rejects_oversized_chunk_shape_oom_bomb() {
    let zgroup = br#"{"zarr_format":2}"#.to_vec();
    let zattrs = serde_json::json!({
        "multiscales": [{
            "version": "0.4",
            "name": "bomb",
            "axes": [
                {"name": "t", "type": "time", "unit": "second"},
                {"name": "c", "type": "channel"},
                {"name": "z", "type": "space", "unit": "micrometer"},
                {"name": "y", "type": "space", "unit": "micrometer"},
                {"name": "x", "type": "space", "unit": "micrometer"}
            ],
            "datasets": [{
                "path": "0",
                "coordinateTransformations": [{"type": "scale", "scale": [1.0, 1.0, 1.0, 1.0, 1.0]}]
            }]
        }]
    })
    .to_string()
    .into_bytes();
    let zarray = serde_json::json!({
        "zarr_format": 2,
        "shape": [1, 1, 1, 1, 1],
        "chunks": [1, 1, 1, 65536, 65536],
        "dtype": "<f4",
        "compressor": null,
        "fill_value": 0.0,
        "order": "C",
        "filters": null
    })
    .to_string()
    .into_bytes();

    let err = decode_ome_zarr_memory(
        &[
            (".zgroup".to_string(), zgroup),
            (".zattrs".to_string(), zattrs),
            ("0/.zarray".to_string(), zarray),
        ],
        "bomb.zarr",
    )
    .expect_err("16 GiB chunk_shape must be rejected before retrieve_array_subset");
    assert!(matches!(err, CodecError::OutOfBounds));
}

// ============================================================================
// 3. Cumulative MAX_DECODED_IMAGE_BYTES across TIFF, QPTIFF, .gel, LI-COR .zip, .oib
// ============================================================================

#[test]
fn test_adv3_cumulative_oom_bombs_rejected_across_tiff_qptiff_gel_licor_oib() {
    // 3a. Multi-IFD sparse tiled TIFF: 40 IFDs * (4096*4096 u8 = 16 MiB) = 640 MiB > 512 MiB
    let tiff_bomb = build_sparse_tiled_tiff(40, 4096, 4096, 4096, 4096, None, None);
    assert!(matches!(
        decode_tiff(&tiff_bomb, "bomb.tif"),
        Err(CodecError::OutOfBounds)
    ));

    // 3b. Multi-IFD sparse tiled QPTIFF: 40 IFDs * 16 MiB = 640 MiB > 512 MiB
    let qpi_desc = "<PerkinElmer-QPI-ImageDescription><ImageType>FullResolution</ImageType><Name>DAPI</Name></PerkinElmer-QPI-ImageDescription>";
    let qptiff_bomb = build_sparse_tiled_tiff(40, 4096, 4096, 4096, 4096, Some(qpi_desc), None);
    assert!(matches!(
        decode_qptiff(&qptiff_bomb, "bomb.qptiff"),
        Err(CodecError::OutOfBounds)
    ));

    // 3c. Cytiva .gel u8 -> f32 4x amplification: 16384x16384 u8 = 256 MiB raw, 1 GiB after sqrt f32!
    let gel_bomb = build_sparse_tiled_tiff(
        1,
        16384,
        16384,
        4096,
        4096,
        None,
        Some(MD_FILE_TAG_SQRT as u32),
    );
    assert!(matches!(
        decode_gel(&gel_bomb, "bomb.gel"),
        Err(CodecError::OutOfBounds)
    ));

    // 3d. LI-COR .zip with 40 tiny sparse tiled TIFF entries (16 MiB decoded each = 640 MiB > 512 MiB)
    let single_16m_tif = build_sparse_tiled_tiff(1, 4096, 4096, 4096, 4096, None, None);
    let mut zip_buf = std::io::Cursor::new(Vec::new());
    {
        let mut zw = zip::ZipWriter::new(&mut zip_buf);
        let opts = zip::write::SimpleFileOptions::default()
            .compression_method(zip::CompressionMethod::Deflated);
        for i in 0..40 {
            zw.start_file(format!("ch_{i:02}.tif"), opts).unwrap();
            zw.write_all(&single_16m_tif).unwrap();
        }
        zw.finish().unwrap();
    }
    assert!(matches!(
        decode_licor_zip(zip_buf.get_ref(), "bomb.zip"),
        Err(CodecError::OutOfBounds)
    ));

    // 3e. Olympus .oib OLE2 FAT-chain aliasing bomb: 600 directory entries pointing to same 1 MiB chain
    let oib_bomb = build_ole2_aliasing_bomb(600, 1024 * 1024);
    assert!(matches!(
        decode_oib(&oib_bomb, "bomb.oib"),
        Err(CodecError::OutOfBounds)
    ));
}

fn build_ole2_aliasing_bomb(num_entries: usize, stream_size: usize) -> Vec<u8> {
    const SEC: usize = 512;
    let payload_sectors = stream_size.div_ceil(SEC); // 2048 sectors for 1 MiB
    let dir_entries_total = num_entries + 1; // + Root Entry
    let dir_sectors = dir_entries_total.div_ceil(4); // 4 * 128B entries per 512B sector
                                                     // Layout of sectors (0-based after 512B header):
                                                     //   0..fat_sectors: FAT sectors
                                                     //   fat_sectors .. fat_sectors + dir_sectors: directory chain
                                                     //   data_start .. data_start + payload_sectors: single 1 MiB TIFF payload chain
    let mut fat_sectors = 1usize;
    loop {
        let total = fat_sectors + dir_sectors + payload_sectors;
        let needed = total.div_ceil(128);
        if needed <= fat_sectors {
            break;
        }
        fat_sectors = needed;
    }
    assert!(fat_sectors <= 109, "fits in header DIFAT");

    let dir_start = fat_sectors;
    let data_start = dir_start + dir_sectors;
    let total_sectors = data_start + payload_sectors;

    let mut out = vec![0u8; SEC * (1 + total_sectors)];
    // OLE2 header
    out[0..8].copy_from_slice(&[0xD0, 0xCF, 0x11, 0xE0, 0xA1, 0xB1, 0x1A, 0xE1]);
    out[24..26].copy_from_slice(&0x003Eu16.to_le_bytes());
    out[26..28].copy_from_slice(&0x0003u16.to_le_bytes());
    out[28..30].copy_from_slice(&0xFFFEu16.to_le_bytes());
    out[30..32].copy_from_slice(&9u16.to_le_bytes()); // sector_shift = 9 (512B)
    out[32..34].copy_from_slice(&6u16.to_le_bytes()); // mini_sector_shift = 6
    out[44..48].copy_from_slice(&(fat_sectors as u32).to_le_bytes());
    out[48..52].copy_from_slice(&(dir_start as u32).to_le_bytes());
    out[56..60].copy_from_slice(&4096u32.to_le_bytes()); // mini stream cutoff
    out[60..64].copy_from_slice(&0xFFFF_FFFEu32.to_le_bytes()); // no mini FAT
    out[68..72].copy_from_slice(&0xFFFF_FFFEu32.to_le_bytes()); // no DIFAT
    for i in 0..109 {
        let val = if i < fat_sectors {
            i as u32
        } else {
            0xFFFF_FFFFu32
        };
        out[76 + i * 4..76 + (i + 1) * 4].copy_from_slice(&val.to_le_bytes());
    }

    // Populate FAT
    let mut set_fat = |sec: usize, val: u32| {
        let pos = SEC + sec * 4;
        out[pos..pos + 4].copy_from_slice(&val.to_le_bytes());
    };
    for s in 0..fat_sectors {
        set_fat(s, 0xFFFF_FFFD); // FATSECT
    }
    for i in 0..dir_sectors {
        let s = dir_start + i;
        let next = if i + 1 < dir_sectors {
            (s + 1) as u32
        } else {
            0xFFFF_FFFE
        };
        set_fat(s, next);
    }
    for i in 0..payload_sectors {
        let s = data_start + i;
        let next = if i + 1 < payload_sectors {
            (s + 1) as u32
        } else {
            0xFFFF_FFFE
        };
        set_fat(s, next);
    }

    // Write valid TIFF magic at start of data_start
    let data_off = SEC * (1 + data_start);
    out[data_off..data_off + 4].copy_from_slice(&[b'I', b'I', 42, 0]);

    // Write directory entries
    let write_dir_entry =
        |buf: &mut [u8], idx: usize, name: &str, obj_type: u8, start_sec: u32, size: u32| {
            let base = SEC * (1 + dir_start) + idx * 128;
            let utf16: Vec<u16> = name.encode_utf16().chain(std::iter::once(0)).collect();
            for (j, &u) in utf16.iter().take(32).enumerate() {
                buf[base + j * 2..base + j * 2 + 2].copy_from_slice(&u.to_le_bytes());
            }
            buf[base + 64..base + 66].copy_from_slice(&((utf16.len() * 2) as u16).to_le_bytes());
            buf[base + 66] = obj_type;
            buf[base + 116..base + 120].copy_from_slice(&start_sec.to_le_bytes());
            buf[base + 120..base + 124].copy_from_slice(&size.to_le_bytes());
        };
    write_dir_entry(&mut out, 0, "Root Entry", 5, 0xFFFF_FFFE, 0);
    for i in 0..num_entries {
        write_dir_entry(
            &mut out,
            i + 1,
            &format!("s{i:04}.tif"),
            2,
            data_start as u32,
            stream_size as u32,
        );
    }
    out
}

// ============================================================================
// 4. TIFF metadata tag amplification caps & overlapping IFD rejection
// ============================================================================

#[test]
fn test_adv4_tiff_tag_caps_and_overlapping_ifd_blocked() {
    // 4a. Tag count caps: TAG_SUB_IFDS count=10_000 (TYPE_BYTE) and TAG_BITS_PER_SAMPLE count=10_000
    let mut buf = vec![0u8; 16_384];
    buf[0..2].copy_from_slice(b"II");
    buf[2..4].copy_from_slice(&42u16.to_le_bytes());
    buf[4..8].copy_from_slice(&8u32.to_le_bytes());
    let mut ifd = Vec::new();
    ifd.extend_from_slice(&4u16.to_le_bytes());
    push_ifd_entry_le(&mut ifd, TAG_IMAGE_WIDTH, TYPE_LONG, 1, 1);
    push_ifd_entry_le(&mut ifd, TAG_IMAGE_LENGTH, TYPE_LONG, 1, 1);
    push_ifd_entry_le(&mut ifd, TAG_BITS_PER_SAMPLE, TYPE_BYTE, 10_000, 1024);
    push_ifd_entry_le(&mut ifd, TAG_SUB_IFDS, TYPE_BYTE, 10_000, 1024);
    ifd.extend_from_slice(&0u32.to_le_bytes());
    buf[8..8 + ifd.len()].copy_from_slice(&ifd);

    let doc = TiffDocument::parse(&buf).expect("parse should succeed with capped vectors");
    assert!(doc.ifds[0].sub_ifd_offsets.len() <= 64);
    assert!(doc.ifds[0].bits_per_sample.len() <= MAX_CHANNELS);

    // 4b. Overlapping IFD offset loop: IFD0 at 8..38, next_ifd = 12 (overlaps IFD0!)
    let mut overlap = vec![0u8; 128];
    overlap[0..2].copy_from_slice(b"II");
    overlap[2..4].copy_from_slice(&42u16.to_le_bytes());
    overlap[4..8].copy_from_slice(&8u32.to_le_bytes());
    let mut ifd0 = Vec::new();
    ifd0.extend_from_slice(&2u16.to_le_bytes());
    push_ifd_entry_le(&mut ifd0, TAG_IMAGE_WIDTH, TYPE_LONG, 1, 1);
    push_ifd_entry_le(&mut ifd0, TAG_IMAGE_LENGTH, TYPE_LONG, 1, 1);
    ifd0.extend_from_slice(&12u32.to_le_bytes()); // points inside IFD0!
    overlap[8..8 + ifd0.len()].copy_from_slice(&ifd0);

    let err = TiffDocument::parse(&overlap).expect_err("overlapping IFD must be rejected");
    assert!(matches!(
        err,
        CodecError::MalformedHeader(_) | CodecError::OutOfBounds
    ));
}

// ============================================================================
// 5. Pre-decode JPEG and JPEG 2000 OOM dimension guards
// ============================================================================

#[test]
fn test_adv5_jpeg_and_j2k_predecode_dimension_bounds() {
    // Minimal JPEG with SOI + DQT + SOF0 (30000 x 30000 x 3 = 2.7 GiB) + DHT + SOS + EOI
    let mut jpeg_header_bomb = Vec::new();
    jpeg_header_bomb.extend_from_slice(&[0xFF, 0xD8]); // SOI
    jpeg_header_bomb.extend_from_slice(&[0xFF, 0xDB, 0x00, 0x43, 0x00]); // DQT id=0
    jpeg_header_bomb.extend_from_slice(&[8u8; 64]);
    jpeg_header_bomb.extend_from_slice(&[
        0xFF, 0xC0, 0x00, 0x11, // SOF0, length=17
        0x08, // 8-bit precision
        0x75, 0x30, // height = 30000
        0x75, 0x30, // width = 30000
        0x03, // 3 components
        0x01, 0x11, 0x00, // comp 1
        0x02, 0x11, 0x00, // comp 2
        0x03, 0x11, 0x00, // comp 3
    ]);
    jpeg_header_bomb.extend_from_slice(&[
        0xFF, 0xC4, 0x00, 0x14, 0x00, 1, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0,
    ]);
    jpeg_header_bomb.extend_from_slice(&[
        0xFF, 0xC4, 0x00, 0x14, 0x10, 1, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0,
    ]);
    jpeg_header_bomb.extend_from_slice(&[
        0xFF, 0xDA, 0x00, 0x0C, 0x03, 0x01, 0x00, 0x02, 0x00, 0x03, 0x00, 0x00, 0x3F, 0x00,
    ]);
    jpeg_header_bomb.extend_from_slice(&[0xFF, 0xD9]); // EOI
    assert!(matches!(
        decode_jpeg_chunk_bounded(&jpeg_header_bomb, None, 1024 * 1024),
        Err(CodecError::OutOfBounds)
    ));

    // Minimal J2K codestream with SOC + SIZ declaring 30000 x 30000 x 3 = 2.7 GiB + COD + QCD + SOT
    let mut j2k = Vec::new();
    j2k.extend_from_slice(&[0xFF, 0x4F]); // SOC
    j2k.extend_from_slice(&[0xFF, 0x51]); // SIZ
    let lsiz: u16 = 38 + 3 * 3;
    j2k.extend_from_slice(&lsiz.to_be_bytes());
    j2k.extend_from_slice(&0u16.to_be_bytes()); // Rsiz
    j2k.extend_from_slice(&30000u32.to_be_bytes()); // Xsiz
    j2k.extend_from_slice(&30000u32.to_be_bytes()); // Ysiz
    j2k.extend_from_slice(&0u32.to_be_bytes()); // XOsiz
    j2k.extend_from_slice(&0u32.to_be_bytes()); // YOsiz
    j2k.extend_from_slice(&30000u32.to_be_bytes()); // XTsiz
    j2k.extend_from_slice(&30000u32.to_be_bytes()); // YTsiz
    j2k.extend_from_slice(&0u32.to_be_bytes()); // XTOsiz
    j2k.extend_from_slice(&0u32.to_be_bytes()); // YTOsiz
    j2k.extend_from_slice(&3u16.to_be_bytes()); // Csiz = 3
    for _ in 0..3 {
        j2k.extend_from_slice(&[7, 1, 1]); // 8-bit unsigned, 1x1 subsampling
    }
    // Minimal COD marker
    j2k.extend_from_slice(&[
        0xFF, 0x52, 0x00, 0x0C, 0x00, 0x00, 0x00, 0x01, 0x00, 0x00, 0x04, 0x04, 0x00, 0x01,
    ]);
    // Minimal QCD marker (no quantization, 0 decomp levels -> 1 subband)
    j2k.extend_from_slice(&[0xFF, 0x5C, 0x00, 0x04, 0x40, 0x40]);
    j2k.extend_from_slice(&[0xFF, 0xD9]); // EOC

    let j2k_res = decode_jpeg2000_chunk_bounded(&j2k, false, 1024 * 1024);
    assert!(
        matches!(
            j2k_res,
            Err(CodecError::OutOfBounds) | Err(CodecError::MalformedHeader(_))
        ),
        "oversized J2K must be rejected before pixel decode, got {j2k_res:?}"
    );
}

// ============================================================================
// 6. Nikon .nd2 nested CLX_COMPRESS & width_bytes stride amplification
// ============================================================================

fn push_nd2_chunk(buf: &mut Vec<u8>, name: &str, data: &[u8]) {
    buf.extend_from_slice(&ND2_CHUNK_MAGIC);
    let name_bytes = name.as_bytes();
    buf.extend_from_slice(&(name_bytes.len() as u32).to_le_bytes());
    buf.extend_from_slice(&(data.len() as u64).to_le_bytes());
    buf.extend_from_slice(name_bytes);
    buf.extend_from_slice(data);
}

#[test]
fn test_adv6_nd2_stride_amplification_and_nested_clx_compress_bounded() {
    // 6a. width_bytes stride amplification: 1x1 u16 image with uiWidthBytes = 10_000_000
    let mut nd2 = Vec::new();
    push_nd2_chunk(&mut nd2, ND2_FILE_SIGNATURE_NAME, b"ND2 FILE SIGNATURE");
    let attrs_json = serde_json::json!({
        "uiWidth": 1,
        "uiHeight": 1,
        "uiComp": 1,
        "uiBpcInMemory": 16,
        "uiBpcSignificant": 16,
        "uiWidthBytes": 10_000_000,
        "eCompression": 1
    })
    .to_string();
    push_nd2_chunk(&mut nd2, "ImageAttributesLV!", attrs_json.as_bytes());
    let mut frame = Vec::new();
    frame.extend_from_slice(&0.0f64.to_le_bytes());
    frame.extend_from_slice(&[0x78, 0x9C, 0x03, 0x00, 0x00, 0x00, 0x00, 0x01]);
    push_nd2_chunk(&mut nd2, "ImageDataSeq|0!", &frame);

    assert!(matches!(
        decode_nd2(&nd2, "stride_bomb.nd2"),
        Err(CodecError::OutOfBounds)
    ));

    // 6b. Deeply nested CLX_COMPRESS (16 levels deep) must terminate cleanly without OOM/panic
    let mut clx_inner = Vec::new();
    // Leaf CLX_UINT32 "uiWidth" = 2
    let push_clx_u32 = |v: &mut Vec<u8>, k: &str, val: u32| {
        let u16s: Vec<u16> = k.encode_utf16().chain(std::iter::once(0)).collect();
        v.push(3u8); // CLX_UINT32
        v.push(u16s.len() as u8);
        for u in u16s {
            v.extend_from_slice(&u.to_le_bytes());
        }
        v.extend_from_slice(&val.to_le_bytes());
    };
    push_clx_u32(&mut clx_inner, "uiWidth", 2);
    let mut wrapped = clx_inner;
    for _ in 0..16 {
        let mut enc = ZlibEncoder::new(Vec::new(), Compression::fast());
        enc.write_all(&wrapped).unwrap();
        let comp = enc.finish().unwrap();
        let mut next = Vec::new();
        let u16s: Vec<u16> = "z".encode_utf16().chain(std::iter::once(0)).collect();
        next.push(12u8); // CLX_COMPRESS
        next.push(u16s.len() as u8);
        for u in u16s {
            next.extend_from_slice(&u.to_le_bytes());
        }
        next.extend_from_slice(&(comp.len() as u64).to_le_bytes());
        next.extend_from_slice(&comp);
        wrapped = next;
    }
    let mut nd2_nested = Vec::new();
    push_nd2_chunk(
        &mut nd2_nested,
        ND2_FILE_SIGNATURE_NAME,
        b"ND2 FILE SIGNATURE",
    );
    push_nd2_chunk(&mut nd2_nested, "ImageAttributesLV!", &wrapped);
    push_nd2_chunk(&mut nd2_nested, "ImageDataSeq|0!", &[0u8; 16]);
    // Because depth is capped at 8, uiWidth at depth 16 is never reached -> MalformedHeader (missing width), no OOM!
    assert!(matches!(
        decode_nd2(&nd2_nested, "nested.nd2"),
        Err(CodecError::MalformedHeader(_))
    ));
}

// ============================================================================
// 7. Olympus ETS out-of-canvas tile skip & cumulative decompressed cap
// ============================================================================

fn build_ets_container(
    image_w: u32,
    image_h: u32,
    tile_x: u32,
    tile_y: u32,
    compression: u32,
    tiles: &[(u32, u32, u32, &[u8])],
) -> Vec<u8> {
    // SIS header (64B) + ETS header (228B) + tile payloads + tile index table
    let mut out = vec![0u8; 64 + 228];
    // SIS\0 header
    out[0..4].copy_from_slice(b"SIS\0");
    out[4..8].copy_from_slice(&64u32.to_le_bytes());
    out[8..12].copy_from_slice(&2u32.to_le_bytes());
    out[12..16].copy_from_slice(&4u32.to_le_bytes()); // ndim
    out[16..24].copy_from_slice(&64u64.to_le_bytes()); // ets_offset
    out[24..28].copy_from_slice(&228u32.to_le_bytes()); // ets_nbytes

    // Write tile payloads and record offsets
    let mut tile_locs = Vec::with_capacity(tiles.len());
    for &(lvl, cx, cy, payload) in tiles {
        let off = out.len() as u64;
        out.extend_from_slice(payload);
        tile_locs.push((lvl, cx, cy, off, payload.len() as u32));
    }

    let table_offset = out.len() as u64;
    for &(lvl, cx, cy, off, len) in &tile_locs {
        let mut entry = [0u8; 36];
        entry[4..8].copy_from_slice(&cx.to_le_bytes());
        entry[8..12].copy_from_slice(&cy.to_le_bytes());
        entry[20..28].copy_from_slice(&off.to_le_bytes());
        entry[28..32].copy_from_slice(&len.to_le_bytes());
        entry[32..36].copy_from_slice(&lvl.to_le_bytes());
        out.extend_from_slice(&entry);
    }

    // Patch SIS used_chunks_offset / count
    out[32..40].copy_from_slice(&table_offset.to_le_bytes());
    out[40..44].copy_from_slice(&(tile_locs.len() as u32).to_le_bytes());

    // ETS\0 header at offset 64
    let e = 64;
    out[e..e + 4].copy_from_slice(b"ETS\0");
    out[e + 4..e + 8].copy_from_slice(&1u32.to_le_bytes()); // version
    out[e + 8..e + 12].copy_from_slice(&2u32.to_le_bytes()); // pixel_type = U8 (2)
    out[e + 12..e + 16].copy_from_slice(&1u32.to_le_bytes()); // size_c = 1
    out[e + 16..e + 20].copy_from_slice(&1u32.to_le_bytes()); // colorspace = gray
    out[e + 20..e + 24].copy_from_slice(&compression.to_le_bytes());
    out[e + 28..e + 32].copy_from_slice(&tile_x.to_le_bytes());
    out[e + 32..e + 36].copy_from_slice(&tile_y.to_le_bytes());
    out[e + 36..e + 40].copy_from_slice(&1u32.to_le_bytes()); // tile_z
    out[e + 40..e + 44].copy_from_slice(&image_w.to_le_bytes());
    out[e + 44..e + 48].copy_from_slice(&image_h.to_le_bytes());
    out
}

#[test]
fn test_adv7_ets_skips_out_of_canvas_tiles_and_caps_cumulative_decompression() {
    // 7a. Out-of-canvas tile has invalid deflate payload; must be skipped BEFORE decode_ets_tile_bytes
    let mut enc = ZlibEncoder::new(Vec::new(), Compression::fast());
    enc.write_all(&[11, 22, 33, 44]).unwrap();
    let valid_tile = enc.finish().unwrap();
    let corrupt_tile = [0xFFu8, 0x00, 0xDE, 0xAD];
    let ets = build_ets_container(
        2,
        2,
        2,
        2,
        ETS_COMP_DEFLATE,
        &[(0, 0, 0, &valid_tile), (0, 5, 5, &corrupt_tile)],
    );
    let img = decode_ets_container(&ets, "skip.ets")
        .expect("out-of-canvas corrupt tile must be skipped before decoding");
    assert_eq!(img.planes[0].pixels, PixelBuffer::U8(vec![11, 22, 33, 44]));

    // 7b. Cumulative decompression bomb: 1x1 canvas, 2048x2048 u8 tile (4 MiB), 130 duplicate (0,0) tiles = 520 MiB > 512 MiB
    let tiny_zlib = {
        let mut enc = ZlibEncoder::new(Vec::new(), Compression::best());
        enc.write_all(&[0u8; 64]).unwrap();
        enc.finish().unwrap()
    };
    let dup_tiles: Vec<(u32, u32, u32, &[u8])> =
        (0..130).map(|_| (0, 0, 0, tiny_zlib.as_slice())).collect();
    let ets_bomb = build_ets_container(1, 1, 2048, 2048, ETS_COMP_DEFLATE, &dup_tiles);
    assert!(matches!(
        decode_ets_container(&ets_bomb, "ets_bomb.ets"),
        Err(CodecError::OutOfBounds)
    ));
}

// ============================================================================
// 8. bioformats2raw CLI arg injection & Windows .bat/.cmd metacharacter guards
// ============================================================================

#[test]
fn test_adv8_bioformats2raw_args_injection_and_batch_guards() {
    let args =
        build_bioformats2raw_args(Path::new("--overwrite"), Path::new("-out.zarr"), true).unwrap();
    let strs: Vec<String> = args
        .iter()
        .map(|s| s.to_string_lossy().into_owned())
        .collect();
    assert_eq!(strs[0], "--file_type=zarr");
    assert_eq!(strs[1], "--target-nested");
    assert_eq!(strs[2], "--");
    assert!(
        !strs[3].starts_with('-'),
        "leading-dash input must be prefixed or canonicalized: {:?}",
        strs[3]
    );
    assert!(
        !strs[4].starts_with('-'),
        "leading-dash output must be prefixed or canonicalized: {:?}",
        strs[4]
    );

    // Reject control characters (\r, \n)
    assert!(
        build_bioformats2raw_args(Path::new("a\nb.scn"), Path::new("out.zarr"), false).is_err()
    );
    assert!(build_bioformats2raw_args(Path::new("a.scn"), Path::new("out\r.zarr"), false).is_err());

    // Reject Windows .bat / .cmd metacharacters (%, &, |, ^, ")
    for bin in ["bioformats2raw.bat", "bioformats2raw.CMD"] {
        for bad in [
            "a%TEMP%b.scn",
            "a&calc.scn",
            "a|dir.scn",
            "a^b.scn",
            "a\"b.scn",
        ] {
            assert!(
                build_bioformats2raw_args_for_binary(
                    Some(Path::new(bin)),
                    Path::new(bad),
                    Path::new("out.zarr"),
                    false,
                )
                .is_err(),
                "expected {bin} to reject {bad:?}"
            );
        }
        assert!(build_bioformats2raw_args_for_binary(
            Some(Path::new(bin)),
            Path::new("clean_slide.scn"),
            Path::new("clean_out.zarr"),
            false,
        )
        .is_ok());
    }
}

// ============================================================================
// 9. DICOM HighBit (0028,0102) MSB-aligned pixel unpacking (Native & RLE)
// ============================================================================

fn push_dicom_elem(buf: &mut Vec<u8>, group: u16, elem: u16, vr: &[u8; 2], val: &[u8]) {
    let mut padded = val.to_vec();
    if padded.len() % 2 == 1 {
        padded.push(if matches!(vr, b"UI" | b"OB" | b"OW" | b"UN") {
            0
        } else {
            b' '
        });
    }
    buf.extend_from_slice(&group.to_le_bytes());
    buf.extend_from_slice(&elem.to_le_bytes());
    buf.extend_from_slice(vr);
    if matches!(vr, b"OB" | b"OW" | b"UN" | b"SQ") {
        buf.extend_from_slice(&[0, 0]);
        buf.extend_from_slice(&(padded.len() as u32).to_le_bytes());
    } else {
        buf.extend_from_slice(&(padded.len() as u16).to_le_bytes());
    }
    buf.extend_from_slice(&padded);
}

fn build_test_dicom_16bit(
    ts_uid: &str,
    bits_stored: u16,
    high_bit: u16,
    pixel_rep: u16,
    raw_pixels: &[u16],
    rle: bool,
) -> Vec<u8> {
    let mut meta = Vec::new();
    push_dicom_elem(&mut meta, 0x0002, 0x0001, b"OB", &[0x00, 0x01]);
    push_dicom_elem(&mut meta, 0x0002, 0x0010, b"UI", ts_uid.as_bytes());

    let mut dcm = vec![0u8; 128];
    dcm.extend_from_slice(b"DICM");
    push_dicom_elem(
        &mut dcm,
        0x0002,
        0x0000,
        b"UL",
        &(meta.len() as u32).to_le_bytes(),
    );
    dcm.extend_from_slice(&meta);

    push_dicom_elem(&mut dcm, 0x0028, 0x0002, b"US", &1u16.to_le_bytes()); // SamplesPerPixel
    push_dicom_elem(&mut dcm, 0x0028, 0x0004, b"CS", b"MONOCHROME2");
    push_dicom_elem(&mut dcm, 0x0028, 0x0010, b"US", &1u16.to_le_bytes()); // Rows
    push_dicom_elem(
        &mut dcm,
        0x0028,
        0x0011,
        b"US",
        &(raw_pixels.len() as u16).to_le_bytes(),
    ); // Cols
    push_dicom_elem(&mut dcm, 0x0028, 0x0100, b"US", &16u16.to_le_bytes()); // BitsAllocated
    push_dicom_elem(&mut dcm, 0x0028, 0x0101, b"US", &bits_stored.to_le_bytes());
    push_dicom_elem(&mut dcm, 0x0028, 0x0102, b"US", &high_bit.to_le_bytes());
    push_dicom_elem(&mut dcm, 0x0028, 0x0103, b"US", &pixel_rep.to_le_bytes());

    if rle {
        // Encapsulated PixelData (7FE0,0010) with undefined length + empty BOT + 1 RLE fragment
        let mut hi_seg = vec![(raw_pixels.len() - 1) as u8];
        let mut lo_seg = vec![(raw_pixels.len() - 1) as u8];
        for &px in raw_pixels {
            let be = px.to_be_bytes();
            hi_seg.push(be[0]);
            lo_seg.push(be[1]);
        }
        let mut frame = vec![0u8; 64];
        frame[0..4].copy_from_slice(&2u32.to_le_bytes());
        frame[4..8].copy_from_slice(&64u32.to_le_bytes());
        let lo_off = 64 + hi_seg.len();
        frame[8..12].copy_from_slice(&(lo_off as u32).to_le_bytes());
        frame.extend_from_slice(&hi_seg);
        frame.extend_from_slice(&lo_seg);
        if frame.len() % 2 == 1 {
            frame.push(0);
        }

        dcm.extend_from_slice(&0x7FE0u16.to_le_bytes());
        dcm.extend_from_slice(&0x0010u16.to_le_bytes());
        dcm.extend_from_slice(b"OB");
        dcm.extend_from_slice(&[0, 0]);
        dcm.extend_from_slice(&0xFFFF_FFFFu32.to_le_bytes());
        // Empty BOT item
        dcm.extend_from_slice(&0xFFFEu16.to_le_bytes());
        dcm.extend_from_slice(&0xE000u16.to_le_bytes());
        dcm.extend_from_slice(&0u32.to_le_bytes());
        // Fragment item
        dcm.extend_from_slice(&0xFFFEu16.to_le_bytes());
        dcm.extend_from_slice(&0xE000u16.to_le_bytes());
        dcm.extend_from_slice(&(frame.len() as u32).to_le_bytes());
        dcm.extend_from_slice(&frame);
        // Sequence Delimitation Item
        dcm.extend_from_slice(&0xFFFEu16.to_le_bytes());
        dcm.extend_from_slice(&0xE0DDu16.to_le_bytes());
        dcm.extend_from_slice(&0u32.to_le_bytes());
    } else {
        let mut raw = Vec::with_capacity(raw_pixels.len() * 2);
        for &px in raw_pixels {
            raw.extend_from_slice(&px.to_le_bytes());
        }
        push_dicom_elem(&mut dcm, 0x7FE0, 0x0010, b"OW", &raw);
    }
    dcm
}

#[test]
fn test_adv9_dicom_high_bit_msb_aligned_native_and_rle() {
    // Unsigned 12-bit stored in bits 15..4 (HighBit=15), with low 4 overlay/padding bits set
    let raw_unsigned = [(0x0ABCu16 << 4) | 0x000F, (0x0FFF << 4) | 0x0005, 0x000F];
    for (ts, rle) in [(TS_EXPLICIT_VR_LE, false), (TS_RLE_LOSSLESS, true)] {
        let dcm = build_test_dicom_16bit(ts, 12, 15, 0, &raw_unsigned, rle);
        let decoded = decode_dicom(&dcm, "msb12_u.dcm").unwrap();
        assert_eq!(
            decoded.planes[0].pixels,
            PixelBuffer::U16(vec![0x0ABC, 0x0FFF, 0])
        );
    }

    // Signed 12-bit stored in bits 15..4 (HighBit=15): -1 (0xFFF<<4), -2048 (0x800<<4), +2047 (0x7FF<<4)
    let raw_signed = [0xFFF0u16 | 0x000A, 0x8000u16 | 0x0003, 0x7FF0u16 | 0x0001];
    for (ts, rle) in [(TS_EXPLICIT_VR_LE, false), (TS_RLE_LOSSLESS, true)] {
        let dcm = build_test_dicom_16bit(ts, 12, 15, 1, &raw_signed, rle);
        let decoded = decode_dicom(&dcm, "msb12_s.dcm").unwrap();
        assert_eq!(
            decoded.planes[0].pixels,
            PixelBuffer::I16(vec![-1, -2048, 2047])
        );
    }

    // Invalid HighBit (>= BitsAllocated or HighBit + 1 < BitsStored) must error
    let bad_hi = build_test_dicom_16bit(TS_EXPLICIT_VR_LE, 12, 16, 0, &[0], false);
    assert!(matches!(
        decode_dicom(&bad_hi, "bad_hi.dcm"),
        Err(CodecError::MalformedHeader(_))
    ));
    let bad_lo = build_test_dicom_16bit(TS_EXPLICIT_VR_LE, 12, 10, 0, &[0], false);
    assert!(matches!(
        decode_dicom(&bad_lo, "bad_lo.dcm"),
        Err(CodecError::MalformedHeader(_))
    ));
}

// ============================================================================
// 10. OME-TIFF sibling symlink escape blocked
// ============================================================================

#[cfg(unix)]
#[test]
fn test_adv10_ome_tiff_blocks_sibling_symlink_escape() {
    let base = std::env::temp_dir().join(format!(
        "pixelogy_adv10_ome_{}_{}",
        std::process::id(),
        std::time::SystemTime::now()
            .duration_since(std::time::UNIX_EPOCH)
            .unwrap()
            .as_nanos()
    ));
    let inner = base.join("inner");
    let outside = base.join("outside");
    std::fs::create_dir_all(&inner).unwrap();
    std::fs::create_dir_all(&outside).unwrap();

    // Outside secret TIFF
    let secret_page = TiffWritePage::from_u8(2, 2, 1, &[99, 99, 99, 99], None).unwrap();
    let secret_bytes = encode_tiff_pages(&[secret_page], false).unwrap();
    let secret_path = outside.join("secret.ome.tif");
    std::fs::write(&secret_path, &secret_bytes).unwrap();

    // Symlink inside `inner/` pointing outside to `outside/secret.ome.tif`
    let link_path = inner.join("escaped.ome.tif");
    std::os::unix::fs::symlink(&secret_path, &link_path).unwrap();

    let ome_xml = r#"<?xml version="1.0" encoding="UTF-8"?>
<OME xmlns="http://www.openmicroscopy.org/Schemas/OME/2016-06">
  <Image ID="Image:0" Name="SymlinkTest">
    <Pixels ID="Pixels:0" DimensionOrder="XYCZT" Type="uint8" SizeX="2" SizeY="2" SizeZ="1" SizeC="2" SizeT="1">
      <Channel ID="Channel:0" SamplesPerPixel="1"/>
      <Channel ID="Channel:1" SamplesPerPixel="1"/>
      <TiffData IFD="0" FirstC="0" FirstZ="0" FirstT="0" PlaneCount="1"/>
      <TiffData IFD="0" FirstC="1" FirstZ="0" FirstT="0" PlaneCount="1">
        <UUID FileName="escaped.ome.tif">urn:uuid:11111111-1111-1111-1111-111111111111</UUID>
      </TiffData>
    </Pixels>
  </Image>
</OME>"#;
    let main_page = TiffWritePage::from_u8(2, 2, 1, &[1, 2, 3, 4], Some(ome_xml)).unwrap();
    let main_bytes = encode_tiff_pages(&[main_page], false).unwrap();
    let main_path = inner.join("main.ome.tif");
    std::fs::write(&main_path, &main_bytes).unwrap();

    let decoded = decode_ome_tiff_path(&main_path).unwrap();
    // Only the local plane must be loaded; the escaped symlink companion must be refused!
    assert_eq!(decoded.planes.len(), 1);
    assert_eq!(decoded.planes[0].pixels, PixelBuffer::U8(vec![1, 2, 3, 4]));
    assert!(decoded
        .metadata
        .get("ome.external_companions")
        .is_some_and(|s| s.contains("escaped.ome.tif")));

    let _ = std::fs::remove_dir_all(&base);
}

// ============================================================================
// 11. Seek-based pyramid random I/O & intersecting-tile cap
// ============================================================================

#[test]
fn test_adv11_pyramid_seek_io_and_intersecting_tile_cap() {
    // 11a. Intersecting-tile cap (> 65_536 tiles for a 512x512 crop over 1x1 native tiles)
    let tiny_tile_tiff = build_sparse_tiled_tiff(1, 512, 512, 1, 1, None, None);
    let err = read_pyramid_tile_bytes(&tiny_tile_tiff, Some("tiny.tif"), 0, 0, 0, 512)
        .expect_err("262,144 intersecting tiles must exceed 65,536 cap");
    assert!(matches!(err, CodecError::OutOfBounds));

    // 11b. Seek-based File random I/O parity with in-memory bytes on a multi-level tiled SVS
    let make_tile = |v: u8| vec![v; 4 * 4 * 3];
    let l0 = TiffWritePage {
        width: 8,
        height: 8,
        bits_per_sample: 8,
        samples_per_pixel: 3,
        sample_format: 1,
        photometric: 2,
        compression: COMPRESSION_NONE,
        predictor: 1,
        description: Some("Aperio Image Library v12.0|MPP = 0.25".to_string()),
        raw_strip_data: Vec::new(),
        tile_size: Some((4, 4)),
        tiles: Some(vec![
            make_tile(10),
            make_tile(20),
            make_tile(30),
            make_tile(40),
        ]),
        extra_tags: BTreeMap::new(),
        sub_ifds: Vec::new(),
    };
    let l1 = TiffWritePage {
        width: 4,
        height: 4,
        bits_per_sample: 8,
        samples_per_pixel: 3,
        sample_format: 1,
        photometric: 2,
        compression: COMPRESSION_NONE,
        predictor: 1,
        description: Some("Aperio Image Library v12.0".to_string()),
        raw_strip_data: Vec::new(),
        tile_size: Some((4, 4)),
        tiles: Some(vec![make_tile(99)]),
        extra_tags: BTreeMap::new(),
        sub_ifds: Vec::new(),
    };
    let svs_bytes = encode_tiff_pages(&[l0, l1], true).unwrap(); // BigTIFF!
    let tmp = std::env::temp_dir().join(format!(
        "pixelogy_adv11_seek_{}_{}.svs",
        std::process::id(),
        std::time::SystemTime::now()
            .duration_since(std::time::UNIX_EPOCH)
            .unwrap()
            .as_nanos()
    ));
    std::fs::write(&tmp, &svs_bytes).unwrap();

    let lvls_mem = inspect_pyramid_levels_bytes(&svs_bytes, Some("test.svs")).unwrap();
    let lvls_disk = inspect_pyramid_levels_path(&tmp).unwrap();
    assert_eq!(lvls_mem, lvls_disk);

    let tile_mem = read_pyramid_tile_bytes(&svs_bytes, Some("test.svs"), 0, 1, 1, 4).unwrap();
    let tile_disk = read_pyramid_tile_path(&tmp, 0, 1, 1, 4).unwrap();
    assert_eq!(tile_mem.pixels, tile_disk.pixels);
    assert_eq!(tile_disk.pixels, PixelBuffer::U8(make_tile(40)));

    let _ = std::fs::remove_file(&tmp);
}

// ============================================================================
// 12. Zeiss CZI JPEG-compressed BGR24 preserves RGB order (no B<->R swap)
// ============================================================================

/// Minimal valid 1x1 pure-red (R~254, G~0, B~0) baseline JFIF JPEG.
fn minimal_1x1_red_jpeg() -> Vec<u8> {
    // 1x1 baseline YCbCr JPEG encoded with Y=76 (DC=76-128=-52), Cb=85 (DC=-43), Cr=255 (DC=+127)
    // All quant tables = 1, standard Huffman DC table (code 00=0, 010=1, ..., 1110=7, 11110=8).
    // Let's use a 1x1 4:4:4 JPEG with uniform quant=1 and trivial DC-only Huffman table:
    //   DC code: symbol 0 (len 1: bit 0), symbol 7 (len 2: bits 10), symbol 8 (len 3: bits 110)
    //   AC code: symbol 0x00 EOB (len 1: bit 0)
    // Y  diff = -52 -> cat 6? Better: symbol 6 (len 2: 10), symbol 7 (len 3: 110), symbol 8 (len 4: 1110)
    // Actually: let's encode Y=76 => val = 76-128 = -52 (6 bits: !52 & 63 = 11 = 001011, cat 6)
    //           Cb=85 => val = 85-128 = -43 (6 bits: !43 & 63 = 20 = 010100, cat 6)
    //           Cr=255 => val = 255-128 = +127 (7 bits: 1111111, cat 7)
    // Remember DCT scaling for 8x8 DC coeff is 8x! So DC_coeff = (level - 128) * 8:
    //   Y:  -52 * 8 = -416 (cat 9: 9 bits: !416 & 511 = 95 = 001011111)
    //   Cb: -43 * 8 = -344 (cat 9: 9 bits: !344 & 511 = 167 = 010100111)
    //   Cr: +127 * 8 = +1016 (cat 10: 10 bits: 1111111000)
    // Use quant=8 so DC_quantized = level - 128 directly!
    //   Y:  -52 (cat 6: 001011)
    //   Cb: -43 (cat 6: 010100)
    //   Cr: +127 (cat 7: 1111111)
    // DC Huffman table (class 0, id 0):
    //   len 1: 1 code -> sym 6 (bit: 0)
    //   len 2: 1 code -> sym 7 (bits: 10)
    // AC Huffman table (class 1, id 0):
    //   len 1: 1 code -> sym 0x00 EOB (bit: 0)
    // Bitstream:
    //   Y:  sym6(0) + 001011 + EOB(0)      = 0 001011 0   (8 bits: 0x16)
    //   Cb: sym6(0) + 010100 + EOB(0)      = 0 010100 0   (8 bits: 0x28)
    //   Cr: sym7(10) + 1111111 + EOB(0)    = 10 1111111 0 (10 bits -> pad 6 ones: 10111111 10111111 = 0xBF, 0xBF)
    let mut jpg = Vec::new();
    jpg.extend_from_slice(&[0xFF, 0xD8]); // SOI
                                          // APP0 JFIF
    jpg.extend_from_slice(&[
        0xFF, 0xE0, 0x00, 0x10, b'J', b'F', b'I', b'F', 0x00, 0x01, 0x01, 0x00, 0x00, 0x01, 0x00,
        0x01, 0x00, 0x00,
    ]);
    // DQT id=0, all entries = 8
    jpg.extend_from_slice(&[0xFF, 0xDB, 0x00, 0x43, 0x00]);
    jpg.extend_from_slice(&[8u8; 64]);
    // SOF0: 1x1, 3 components (Y, Cb, Cr), 1x1 sampling, quant table 0
    jpg.extend_from_slice(&[
        0xFF, 0xC0, 0x00, 0x11, 0x08, 0x00, 0x01, 0x00, 0x01, 0x03, 0x01, 0x11, 0x00, 0x02, 0x11,
        0x00, 0x03, 0x11, 0x00,
    ]);
    // DHT DC table 0: len1->sym6, len2->sym7
    jpg.extend_from_slice(&[
        0xFF, 0xC4, 0x00, 0x15, 0x00, 1, 1, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 6, 7,
    ]);
    // DHT AC table 0: len1->sym0
    jpg.extend_from_slice(&[
        0xFF, 0xC4, 0x00, 0x14, 0x10, 1, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0,
    ]);
    // SOS: 3 components all using DC0/AC0
    jpg.extend_from_slice(&[
        0xFF, 0xDA, 0x00, 0x0C, 0x03, 0x01, 0x00, 0x02, 0x00, 0x03, 0x00, 0x00, 0x3F, 0x00,
    ]);
    // Entropy-coded scan data
    jpg.extend_from_slice(&[0x16, 0x28, 0xBF, 0xBF]);
    jpg.extend_from_slice(&[0xFF, 0xD9]); // EOI
    jpg
}

fn build_czi_jpeg_bgr24(jpeg_bytes: &[u8]) -> Vec<u8> {
    let write_seg_hdr = |buf: &mut Vec<u8>, id: &str, alloc_size: u64, used_size: u64| {
        let mut id_bytes = [0u8; 16];
        id_bytes[..id.len()].copy_from_slice(id.as_bytes());
        buf.extend_from_slice(&id_bytes);
        buf.extend_from_slice(&alloc_size.to_le_bytes());
        buf.extend_from_slice(&used_size.to_le_bytes());
    };
    let build_dv = |file_pos: u64| -> Vec<u8> {
        let mut dv = Vec::new();
        dv.extend_from_slice(b"DV");
        dv.extend_from_slice(&CZI_PIXEL_BGR24.to_le_bytes());
        dv.extend_from_slice(&file_pos.to_le_bytes());
        dv.extend_from_slice(&0i32.to_le_bytes()); // file_part
        dv.extend_from_slice(&CZI_COMPRESSION_JPEG.to_le_bytes());
        dv.push(0); // pyramid_type
        dv.extend_from_slice(&[0u8; 5]); // spare
        dv.extend_from_slice(&2i32.to_le_bytes()); // dimension_count = 2 (X, Y)
        for dim_name in [b"X\0\0\0", b"Y\0\0\0"] {
            dv.extend_from_slice(dim_name);
            dv.extend_from_slice(&0i32.to_le_bytes()); // start
            dv.extend_from_slice(&1i32.to_le_bytes()); // size
            dv.extend_from_slice(&0.0f32.to_le_bytes()); // start_coord
            dv.extend_from_slice(&1i32.to_le_bytes()); // stored_size
        }
        dv
    };

    let mut out = Vec::new();
    // 1. ZISRAWFILE header (32B seg hdr + 80B body = 112B)
    write_seg_hdr(&mut out, "ZISRAWFILE", 80, 80);
    let file_hdr_start = out.len();
    out.resize(file_hdr_start + 80, 0);
    out[file_hdr_start..file_hdr_start + 4].copy_from_slice(&1i32.to_le_bytes()); // major

    // 2. ZISRAWSUBBLOCK at offset 112
    let sb_pos = out.len() as u64;
    let sb_dv = build_dv(sb_pos);
    let header_padded = (16 + sb_dv.len()).max(256);
    let sb_body_len = (header_padded + jpeg_bytes.len()) as u64;
    write_seg_hdr(&mut out, "ZISRAWSUBBLOCK", sb_body_len, sb_body_len);
    let sb_payload_start = out.len();
    out.extend_from_slice(&0u32.to_le_bytes()); // meta_size
    out.extend_from_slice(&0u32.to_le_bytes()); // attach_size
    out.extend_from_slice(&(jpeg_bytes.len() as u64).to_le_bytes()); // data_size
    out.extend_from_slice(&sb_dv);
    out.resize(sb_payload_start + header_padded, 0);
    out.extend_from_slice(jpeg_bytes);

    // 3. ZISRAWDIR
    let dir_pos = out.len() as u64;
    let dir_dv = build_dv(sb_pos);
    let dir_body_len = (128 + dir_dv.len()) as u64;
    write_seg_hdr(&mut out, "ZISRAWDIR", dir_body_len, dir_body_len);
    let dir_start = out.len();
    out.extend_from_slice(&1i32.to_le_bytes()); // entry_count = 1
    out.resize(dir_start + 128, 0);
    out.extend_from_slice(&dir_dv);

    // Patch dir_pos in ZISRAWFILE body (offset +52)
    out[file_hdr_start + 52..file_hdr_start + 60].copy_from_slice(&dir_pos.to_le_bytes());
    out
}

#[test]
fn test_adv12_czi_jpeg_bgr24_does_not_swap_red_and_blue() {
    let red_jpeg = minimal_1x1_red_jpeg();
    let czi = build_czi_jpeg_bgr24(&red_jpeg);
    let decoded = decode_czi(&czi, "red_jpeg.czi").unwrap();
    let PixelBuffer::U8(rgb) = &decoded.planes[0].pixels else {
        panic!("expected U8 RGB buffer");
    };
    assert_eq!(rgb.len(), 3);
    assert!(
        rgb[0] > 200 && rgb[1] < 50 && rgb[2] < 50,
        "CZI JPEG BGR24 must preserve red (R>200, G<50, B<50), got RGB={rgb:?}"
    );
}

// ============================================================================
// 13. 8-bit BI_RGB AVI grayscale LUT palette lookup
// ============================================================================

fn build_avi_8bit_grayscale_palette(width: u32, height: u32, pixels: &[u8]) -> Vec<u8> {
    let push_chunk = |dst: &mut Vec<u8>, tag: &[u8; 4], payload: &[u8]| {
        dst.extend_from_slice(tag);
        dst.extend_from_slice(&(payload.len() as u32).to_le_bytes());
        dst.extend_from_slice(payload);
        if payload.len() % 2 == 1 {
            dst.push(0);
        }
    };
    let wrap_list = |list_type: &[u8; 4], body: &[u8]| -> Vec<u8> {
        let mut out = Vec::new();
        out.extend_from_slice(b"LIST");
        out.extend_from_slice(&((4 + body.len()) as u32).to_le_bytes());
        out.extend_from_slice(list_type);
        out.extend_from_slice(body);
        if out.len() % 2 == 1 {
            out.push(0);
        }
        out
    };

    // avih (56B)
    let mut avih = vec![0u8; 56];
    avih[0..4].copy_from_slice(&33_333u32.to_le_bytes()); // us/frame
    avih[16..20].copy_from_slice(&1u32.to_le_bytes()); // total frames
    avih[24..28].copy_from_slice(&1u32.to_le_bytes()); // streams
    avih[32..36].copy_from_slice(&width.to_le_bytes());
    avih[36..40].copy_from_slice(&height.to_le_bytes());

    // strh (56B)
    let mut strh = vec![0u8; 56];
    strh[0..4].copy_from_slice(b"vids");
    strh[4..8].copy_from_slice(b"DIB ");
    strh[20..24].copy_from_slice(&1u32.to_le_bytes()); // scale
    strh[24..28].copy_from_slice(&30u32.to_le_bytes()); // rate

    // strf: BITMAPINFOHEADER (40B) + 256-entry inverted grayscale palette (1024B)
    let mut strf = vec![0u8; 40 + 256 * 4];
    strf[0..4].copy_from_slice(&40u32.to_le_bytes());
    strf[4..8].copy_from_slice(&(width as i32).to_le_bytes());
    strf[8..12].copy_from_slice(&(-(height as i32)).to_le_bytes()); // top-down
    strf[12..14].copy_from_slice(&1u16.to_le_bytes()); // planes
    strf[14..16].copy_from_slice(&8u16.to_le_bytes()); // bitCount = 8
    strf[16..20].copy_from_slice(&0u32.to_le_bytes()); // BI_RGB
    strf[32..36].copy_from_slice(&256u32.to_le_bytes()); // biClrUsed = 256
    for i in 0..256usize {
        let inv = (255 - i) as u8;
        let off = 40 + i * 4;
        strf[off] = inv; // B
        strf[off + 1] = inv; // G
        strf[off + 2] = inv; // R
        strf[off + 3] = 0;
    }

    let mut strl_body = Vec::new();
    push_chunk(&mut strl_body, b"strh", &strh);
    push_chunk(&mut strl_body, b"strf", &strf);
    let strl = wrap_list(b"strl", &strl_body);

    let mut hdrl_body = Vec::new();
    push_chunk(&mut hdrl_body, b"avih", &avih);
    hdrl_body.extend_from_slice(&strl);
    let hdrl = wrap_list(b"hdrl", &hdrl_body);

    let mut movi_body = Vec::new();
    push_chunk(&mut movi_body, b"00db", pixels);
    let movi = wrap_list(b"movi", &movi_body);

    let mut riff_body = Vec::new();
    riff_body.extend_from_slice(b"AVI ");
    riff_body.extend_from_slice(&hdrl);
    riff_body.extend_from_slice(&movi);

    let mut out = Vec::new();
    out.extend_from_slice(b"RIFF");
    out.extend_from_slice(&(riff_body.len() as u32).to_le_bytes());
    out.extend_from_slice(&riff_body);
    out
}

#[test]
fn test_adv13_avi_8bit_bi_rgb_applies_grayscale_palette_lut() {
    // 4x1 top-down 8-bit BI_RGB AVI with inverted grayscale LUT (palette[idx] = [255-idx; 3])
    let avi = build_avi_8bit_grayscale_palette(4, 1, &[0, 10, 200, 255]);
    let decoded = decode_avi(&avi, "inverted_gray.avi").unwrap();
    assert_eq!(decoded.planes[0].samples_per_pixel, 1);
    assert_eq!(
        decoded.planes[0].pixels,
        PixelBuffer::U8(vec![255, 245, 55, 0])
    );
}
