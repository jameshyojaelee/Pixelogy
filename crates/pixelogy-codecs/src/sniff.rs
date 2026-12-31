use crate::bridge::bridge_recommendation_for;
use crate::tiff_io::{inspect_tiff_ifd0, TiffIfd0Info};
use crate::types::{DetectedFormat, SniffResult};
use std::io::Cursor;

fn extract_extension(filename_hint: Option<&str>) -> String {
    filename_hint
        .and_then(|name| name.rsplit(['/', '\\']).next())
        .and_then(|base| base.rsplit_once('.'))
        .map(|(_, ext)| ext.to_ascii_lowercase())
        .unwrap_or_default()
}

fn has_tiff_magic(bytes: &[u8]) -> bool {
    bytes.len() >= 4
        && matches!(
            &bytes[0..4],
            [b'I', b'I', 42, 0] | [b'M', b'M', 0, 42] | [b'I', b'I', 43, 0] | [b'M', b'M', 0, 43]
        )
}

fn has_ome_xml_root(desc: &str) -> bool {
    if desc.contains("openmicroscopy.org/Schemas/OME") {
        return true;
    }
    let bytes = desc.as_bytes();
    for tag in [b"<OME".as_slice(), b"<ome:OME".as_slice()] {
        let mut start = 0usize;
        while let Some(rel) = desc[start..].find(std::str::from_utf8(tag).unwrap_or("<OME")) {
            let after = start + rel + tag.len();
            if let Some(&next) = bytes.get(after) {
                if next.is_ascii_whitespace() || next == b'>' || next == b':' {
                    return true;
                }
            }
            start = after;
        }
    }
    false
}

fn classify_tiff_info(info: &TiffIfd0Info, ext: &str) -> SniffResult {
    let desc = info.image_description.as_deref().unwrap_or("");
    let desc_lower = desc.to_ascii_lowercase();

    if info.has_md_file_tag || ext == "gel" {
        return make_result(
            DetectedFormat::CytivaGel,
            "Cytiva / Molecular Dynamics .gel TIFF",
            false,
        );
    }
    if desc.contains("PerkinElmer-QPI-ImageDescription") || ext == "qptiff" {
        return make_result(
            DetectedFormat::AkoyaQpTiff,
            "Akoya / PerkinElmer .qptiff multiplex BigTIFF",
            false,
        );
    }
    if desc.contains("Aperio Image Library") || ext == "svs" {
        return make_result(
            DetectedFormat::AperioSvs,
            "Aperio .svs whole-slide pathology TIFF",
            false,
        );
    }
    if info.has_ndpi_tags || ext == "ndpi" {
        return make_result(
            DetectedFormat::HamamatsuNdpi,
            "Hamamatsu NanoZoomer .ndpi whole-slide pathology TIFF",
            false,
        );
    }
    if info.has_cz_lsminfo || ext == "lsm" {
        return make_result(
            DetectedFormat::ZeissLsm,
            "Zeiss Confocal .lsm TIFF (CZ-LSMINFO)",
            false,
        );
    }
    if ext == "scn"
        && !desc.contains("http://www.leica-microsystems.com/scn")
        && (desc_lower.contains("image lab")
            || desc_lower.contains("bio-rad")
            || desc_lower.contains("biorad")
            || desc_lower.contains("chemidoc")
            || desc_lower.contains("geldoc"))
    {
        return make_result(
            DetectedFormat::BioRadScn,
            "Bio-Rad ChemiDoc .scn TIFF/XML hybrid container",
            false,
        );
    }
    if ext == "scn" || desc.contains("http://www.leica-microsystems.com/scn") {
        return make_result(
            DetectedFormat::LeicaScn,
            "Leica .scn BigTIFF whole-slide pyramid",
            true,
        );
    }
    if has_ome_xml_root(desc) {
        return make_result(
            DetectedFormat::OmeTiff,
            "OME-TIFF (2016-06 XML hyperstack)",
            false,
        );
    }
    if desc.starts_with("ImageJ=") || info.has_ij_metadata {
        return make_result(
            DetectedFormat::ImageJTiff,
            "ImageJ/Fiji TIFF hyperstack",
            false,
        );
    }
    if info.sample_format == 3 && info.bits_per_sample == 16
        || desc_lower.contains("li-cor")
        || desc_lower.contains("odyssey")
    {
        return make_result(
            DetectedFormat::LicorTiff,
            "LI-COR Odyssey TIFF (float16/uint16)",
            false,
        );
    }
    if ext == "vsi" || desc_lower.contains("cellsens") {
        return make_result(
            DetectedFormat::OlympusVsi,
            "Olympus/Evident .vsi virtual slide",
            false,
        );
    }
    if info.is_bigtiff {
        return make_result(DetectedFormat::BigTiff, "BigTIFF (v43) container", false);
    }
    make_result(DetectedFormat::Tiff, "Classic TIFF (v42) container", false)
}

fn classify_zip_reader<R: std::io::Read + std::io::Seek>(
    reader: R,
    ext: &str,
) -> Option<SniffResult> {
    let mut archive = zip::ZipArchive::new(reader).ok()?;
    let mut has_roi = false;
    let mut has_tif = false;
    let mut has_xml = false;
    let limit = archive.len().min(4096);
    for i in 0..limit {
        if let Ok(entry) = archive.by_index_raw(i) {
            if let Ok(raw_name) = entry.name() {
                let name = raw_name.to_ascii_lowercase();
                if name.ends_with(".roi") {
                    has_roi = true;
                } else if name.ends_with(".tif") || name.ends_with(".tiff") {
                    has_tif = true;
                } else if name.ends_with(".xml") || name.contains("licor") {
                    has_xml = true;
                }
            }
        }
    }
    if has_roi && !has_tif {
        return Some(make_result(
            DetectedFormat::ImageJRoiZip,
            "ImageJ/Fiji .zip ROI set",
            false,
        ));
    }
    if has_tif && (has_xml || ext == "zip") {
        return Some(make_result(
            DetectedFormat::LicorZip,
            "LI-COR Image Studio .zip archive",
            false,
        ));
    }
    None
}

pub fn sniff_format(bytes: &[u8], filename_hint: Option<&str>) -> SniffResult {
    let ext = extract_extension(filename_hint);
    let head_len = bytes.len().min(512);
    let head = &bytes[..head_len];

    // 1. Bio-Rad Image Lab `.scn` (proprietary non-TIFF, NOT OLE2; signature within first 64 bytes).
    // Never classify standard Bio-Rad-exported 16-bit TIFFs (`II*`/`MM*`) as proprietary `.scn`.
    let biorad_head = &bytes[..bytes.len().min(64)];
    if !has_tiff_magic(bytes) && contains_subslice(biorad_head, b"Generated by Image Lab") {
        return make_result(
            DetectedFormat::BioRadScn,
            "Bio-Rad Image Lab .scn container",
            false,
        );
    }

    // 2. Zeiss `.czi` (ZISRAW)
    if bytes.len() >= 10 && &bytes[0..10] == b"ZISRAWFILE" {
        return make_result(
            DetectedFormat::ZeissCzi,
            "Zeiss CZI (ZISRAW) microscopy container",
            false,
        );
    }

    // 3. ImageJ binary `.roi` (`Iout`, big-endian)
    if bytes.len() >= 4 && &bytes[0..4] == b"Iout" {
        return make_result(DetectedFormat::ImageJRoi, "ImageJ/Fiji binary ROI", false);
    }

    // 4. Nikon `.nd2` signature
    if bytes.len() >= 4 && bytes[0..4] == [0xDA, 0xCE, 0xBE, 0x0A] {
        return make_result(
            DetectedFormat::NikonNd2,
            "Nikon NIS-Elements .nd2 container",
            false,
        );
    }

    // 5. Leica `.lif` signature (`0x70` + `0x000000` + length + `0x2A`)
    if bytes.len() >= 10 && bytes[0] == 0x70 && bytes[1..4] == [0, 0, 0] && bytes[8] == 0x2A {
        return make_result(
            DetectedFormat::LeicaLif,
            "Leica LAS X .lif container",
            false,
        );
    }

    // 6. Olympus `.oir`
    if bytes.len() >= 16 && contains_subslice(head, b"OLYMPUSRAWFORMAT") {
        return make_result(
            DetectedFormat::OlympusOir,
            "Olympus/Evident FluoView .oir container",
            false,
        );
    }

    // 6b. Olympus `.vsi` ETS tile container (`SIS\0`)
    if bytes.len() >= 4 && &bytes[0..4] == b"SIS\0" {
        return make_result(
            DetectedFormat::OlympusVsi,
            "Olympus/Evident .vsi ETS tile pyramid container",
            false,
        );
    }

    // 7. OLE2/CFBF (Olympus `.oib` vs unknown)
    if bytes.len() >= 8
        && bytes[0..8] == [0xD0, 0xCF, 0x11, 0xE0, 0xA1, 0xB1, 0x1A, 0xE1]
        && ext == "oib"
    {
        return make_result(
            DetectedFormat::OlympusOib,
            "Olympus/Evident .oib OLE2 container",
            false,
        );
    }

    // 8. ZIP archive: ImageJ `.zip` ROI set vs LI-COR `.zip`
    if bytes.len() >= 4 && &bytes[0..4] == b"PK\x03\x04" {
        if let Some(res) = classify_zip_reader(Cursor::new(bytes), &ext) {
            return res;
        }
    }

    // 9. Classic TIFF / BigTIFF family disambiguation
    if let Ok(info) = inspect_tiff_ifd0(bytes) {
        return classify_tiff_info(&info, &ext);
    }

    // 9b. Common wet-lab raster images (PNG, JPEG, GIF)
    if bytes.len() >= 8 && bytes[0..8] == [0x89, b'P', b'N', b'G', 0x0D, 0x0A, 0x1A, 0x0A] {
        return make_result(
            DetectedFormat::Png,
            "PNG lossless raster image (8/16-bit)",
            false,
        );
    }
    if bytes.len() >= 3 && bytes[0..3] == [0xFF, 0xD8, 0xFF] {
        return make_result(
            DetectedFormat::Jpeg,
            "JPEG raster image (lossy — verify provenance)",
            false,
        );
    }
    if bytes.len() >= 6 && (&bytes[0..6] == b"GIF87a" || &bytes[0..6] == b"GIF89a") {
        return make_result(
            DetectedFormat::Gif,
            "GIF raster/indexed image (8-bit)",
            false,
        );
    }
    if crate::raster::is_bmp_magic(bytes) {
        return make_result(
            DetectedFormat::Bmp,
            "Windows BMP raster image (8/24/32-bit uncompressed)",
            false,
        );
    }

    // 9c. Medical & Video containers (DICOM PS3.10, NIfTI-1/2 / .nii.gz, RIFF/AVI)
    if crate::medical::is_dicom_magic(bytes) {
        return make_result(
            DetectedFormat::Dicom,
            "DICOM PS3.10 medical image (Research Use Only)",
            false,
        );
    }
    if crate::video::is_avi_magic(bytes) {
        return make_result(
            DetectedFormat::Avi,
            "RIFF/AVI video frame stack (uncompressed / MJPEG)",
            false,
        );
    }
    if crate::medical::is_nifti_magic(bytes) {
        return make_result(
            DetectedFormat::Nifti,
            "NIfTI-1/2 neuroimaging volume (.nii / .nii.gz, Research Use Only)",
            false,
        );
    }
    if crate::nrrd::is_nrrd_magic(bytes) {
        return make_result(
            DetectedFormat::Nrrd,
            "NRRD (Nearly Raw Raster Data) n-dimensional scientific volume",
            false,
        );
    }

    // 9d. HDF5 containers: Imaris `.ims`, AnnData `.h5ad`, 10x Visium `.h5`
    if crate::hdf5::is_hdf5_magic(bytes) {
        if crate::ims::is_ims_hdf5(bytes) {
            return make_result(
                DetectedFormat::ImarisIms,
                "Bitplane / Imaris .ims HDF5 multi-resolution 3D pyramid",
                false,
            );
        }
        if crate::spatial_omics::is_h5ad_hdf5(bytes) {
            return make_result(
                DetectedFormat::AnnDataH5ad,
                "AnnData .h5ad spatial/single-cell expression container (HDF5)",
                false,
            );
        }
        if crate::spatial_omics::is_10x_feature_h5(bytes) {
            return make_result(
                DetectedFormat::VisiumCytAssist,
                "10x Genomics Visium feature-barcode HDF5 count matrix",
                false,
            );
        }
        if ext == "ims" {
            return make_result(
                DetectedFormat::ImarisIms,
                "Bitplane / Imaris .ims HDF5 container",
                false,
            );
        }
        if ext == "h5ad" {
            return make_result(
                DetectedFormat::AnnDataH5ad,
                "AnnData .h5ad HDF5 container",
                false,
            );
        }
    }

    // 10. Extension-only fallback hints for unreadable/truncated vendor headers
    let fallback = match ext.as_str() {
        "lsm" => Some((DetectedFormat::ZeissLsm, "Zeiss .lsm file", false)),
        "ndpi" => Some((
            DetectedFormat::HamamatsuNdpi,
            "Hamamatsu NanoZoomer .ndpi whole-slide image",
            false,
        )),
        "mrxs" => Some((
            DetectedFormat::MiraxMrxs,
            "3DHISTECH MIRAX .mrxs whole-slide image",
            false,
        )),
        "scn" => Some((
            DetectedFormat::BioRadScn,
            "Possible Bio-Rad .scn file (magic not matched)",
            false,
        )),
        "nd2" => Some((DetectedFormat::NikonNd2, "Nikon .nd2 file", false)),
        "lif" => Some((DetectedFormat::LeicaLif, "Leica .lif file", false)),
        "vsi" => Some((
            DetectedFormat::OlympusVsi,
            "Olympus/Evident .vsi file",
            false,
        )),
        "oib" => Some((
            DetectedFormat::OlympusOib,
            "Olympus/Evident .oib file",
            false,
        )),
        "oir" => Some((
            DetectedFormat::OlympusOir,
            "Olympus/Evident .oir file",
            false,
        )),
        "ims" => Some((
            DetectedFormat::ImarisIms,
            "Bitplane / Imaris .ims HDF5 container",
            false,
        )),
        "nrrd" | "nhdr" => Some((
            DetectedFormat::Nrrd,
            "NRRD scientific volume container",
            false,
        )),
        "h5ad" => Some((
            DetectedFormat::AnnDataH5ad,
            "AnnData .h5ad spatial/single-cell container",
            false,
        )),
        _ => None,
    };

    if let Some((fmt, desc, req)) = fallback {
        return make_result(fmt, desc, req);
    }

    make_result(DetectedFormat::Unknown, "Unrecognized binary format", false)
}

#[cfg(not(target_arch = "wasm32"))]
pub fn sniff_path(path: &std::path::Path) -> Result<SniffResult, crate::CodecError> {
    if path.is_dir() {
        if crate::spatial_omics::is_spatialdata_zarr_dir(path) {
            return Ok(make_result(
                DetectedFormat::SpatialDataZarr,
                "SpatialData .zarr multimodal spatial omics store",
                false,
            ));
        }
        if crate::spatial_omics::is_visium_cytassist_dir(path) {
            return Ok(make_result(
                DetectedFormat::VisiumCytAssist,
                "10x Visium CytAssist (Space Ranger) spatial omics directory",
                false,
            ));
        }
        if path.join("zarr.json").is_file() {
            return Ok(make_result(
                DetectedFormat::OmeZarrV05,
                "OME-Zarr v0.5 (Zarr v3) directory store",
                false,
            ));
        }
        if path.join(".zattrs").is_file() || path.join(".zgroup").is_file() {
            return Ok(make_result(
                DetectedFormat::OmeZarrV04,
                "OME-Zarr v0.4 (Zarr v2) directory store",
                false,
            ));
        }
        if path.join("Slidedat.ini").is_file() && path.join("Index.dat").is_file() {
            return Ok(make_result(
                DetectedFormat::MiraxMrxs,
                "3DHISTECH MIRAX .mrxs whole-slide directory",
                false,
            ));
        }
        return Ok(make_result(
            DetectedFormat::Unknown,
            "Directory without Zarr metadata",
            false,
        ));
    }

    use std::io::{Read, Seek, SeekFrom};
    let mut file = std::fs::File::open(path)?;
    let mut buf = vec![0u8; 64 * 1024];
    let n = file.read(&mut buf)?;
    buf.truncate(n);
    let hint = path.file_name().and_then(|s| s.to_str());
    let ext = extract_extension(hint);

    // Seekable ZIP central-directory inspection for archives > 64 KB
    if buf.len() >= 4 && &buf[0..4] == b"PK\x03\x04" {
        let _ = file.seek(SeekFrom::Start(0));
        if let Some(res) = classify_zip_reader(&mut file, &ext) {
            return Ok(res);
        }
    }

    // Seekable TIFF/BigTIFF IFD0 inspection so IFD0 at EOF (e.g. Leica .scn, large OME-TIFF)
    // is classified accurately without loading multi-GB slides into RAM.
    if has_tiff_magic(&buf) {
        if let Ok(info) = crate::tiff_io::inspect_tiff_ifd0_reader(&mut file) {
            return Ok(classify_tiff_info(&info, &ext));
        }
    }

    Ok(sniff_format(&buf, hint))
}

fn contains_subslice(haystack: &[u8], needle: &[u8]) -> bool {
    if needle.is_empty() || haystack.len() < needle.len() {
        return false;
    }
    haystack.windows(needle.len()).any(|w| w == needle)
}

fn make_result(format: DetectedFormat, description: &str, requires_bridge: bool) -> SniffResult {
    SniffResult {
        format,
        tier: format.tier().to_string(),
        description: description.to_string(),
        requires_external_bridge: requires_bridge,
        bridge_recommendation: if requires_bridge {
            Some(bridge_recommendation_for(format))
        } else {
            None
        },
    }
}
