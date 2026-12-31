#![forbid(unsafe_code)]

pub mod bridge;
pub mod czi;
pub mod error;
pub mod gel;
pub mod hdf5;
pub mod imagej;
pub mod ims;
pub mod licor;
pub mod lif;
pub mod lsm;
pub mod medical;
pub mod mrxs;
pub mod nd2;
pub mod ndpi;
pub mod nrrd;
pub mod olympus;
pub mod ome;
pub mod pyramid;
pub mod qptiff;
pub mod raster;
pub mod scn;
pub mod sniff;
pub mod spatial_omics;
pub mod svs;
pub mod tiff_io;
pub mod types;
pub mod video;
pub mod zarr;

pub use bridge::*;
pub use error::CodecError;
pub use imagej::*;
pub use pyramid::{
    inspect_pyramid_levels_bytes, read_pyramid_tile_bytes, PyramidLevelInfo, PyramidTileData,
    MAX_PYRAMID_TILE_SIZE,
};
#[cfg(not(target_arch = "wasm32"))]
pub use pyramid::{inspect_pyramid_levels_path, read_pyramid_tile_path};
pub use sniff::sniff_format;
#[cfg(not(target_arch = "wasm32"))]
pub use sniff::sniff_path;
pub use tiff_io::{encode_tiff_f32, encode_tiff_u16, encode_tiff_u8};
pub use types::*;

/// Decode raw bytes from any supported bio-imaging format into a normalized `DecodedImage`.
///
/// Supports pure-Rust Tier-1/Tier-2 decoders (TIFF/BigTIFF, OME-TIFF, ImageJ, Cytiva `.gel`,
/// LI-COR, Akoya `.qptiff`, Aperio `.svs`, Zeiss `.czi`/`.lsm`, Nikon `.nd2`, Leica `.lif`,
/// Bio-Rad `.scn`, Olympus `.oir`/`.vsi`/`.oib`, PNG/JPEG/GIF/BMP) with graceful
/// `CodecError::ExternalBridgeRequired` fallback for Leica `.scn` and unsupported sub-variants.
pub fn decode_bytes(bytes: &[u8], filename_hint: Option<&str>) -> Result<DecodedImage, CodecError> {
    decode_bytes_impl(bytes, filename_hint, None)
}

/// Decode the same raw pixels as `decode_bytes` and return a separate 8-bit PNG opacity mask
/// for display. The mask is empty for opaque PNGs and other formats.
pub fn decode_bytes_with_png_alpha(
    bytes: &[u8],
    filename_hint: Option<&str>,
) -> Result<(DecodedImage, Vec<u8>), CodecError> {
    let mut alpha = Vec::new();
    let image = decode_bytes_impl(bytes, filename_hint, Some(&mut alpha))?;
    Ok((image, alpha))
}

fn decode_bytes_impl(
    bytes: &[u8],
    filename_hint: Option<&str>,
    png_alpha: Option<&mut Vec<u8>>,
) -> Result<DecodedImage, CodecError> {
    let sniff = sniff_format(bytes, filename_hint);
    let name = filename_hint.unwrap_or("untitled");

    match sniff.format {
        DetectedFormat::Tiff | DetectedFormat::BigTiff => tiff_io::decode_tiff(bytes, name),
        DetectedFormat::OmeTiff => ome::decode_ome_tiff(bytes, name),
        DetectedFormat::ImageJTiff => imagej::decode_imagej_tiff(bytes, name),
        DetectedFormat::ImageJRoi => imagej::decode_roi_as_image(bytes, name),
        DetectedFormat::ImageJRoiZip => imagej::decode_roi_zip_as_image(bytes, name),
        DetectedFormat::CytivaGel => gel::decode_gel(bytes, name),
        DetectedFormat::LicorTiff => licor::decode_licor_tiff(bytes, name),
        DetectedFormat::LicorZip => licor::decode_licor_zip(bytes, name),
        DetectedFormat::AkoyaQpTiff => qptiff::decode_qptiff(bytes, name),
        DetectedFormat::AperioSvs => svs::decode_svs(bytes, name),
        DetectedFormat::HamamatsuNdpi => ndpi::decode_ndpi(bytes, name),
        DetectedFormat::MiraxMrxs => mrxs::decode_mrxs_bytes(bytes, name),
        DetectedFormat::ZeissCzi => czi::decode_czi(bytes, name),
        DetectedFormat::ZeissLsm => lsm::decode_lsm(bytes, name),
        DetectedFormat::NikonNd2 => nd2::decode_nd2(bytes, name),
        DetectedFormat::LeicaLif => lif::decode_lif(bytes, name),
        DetectedFormat::BioRadScn => scn::decode_biorad_scn(bytes, name),
        DetectedFormat::OlympusVsi => olympus::decode_vsi(bytes, name),
        DetectedFormat::OlympusOib => olympus::decode_oib(bytes, name),
        DetectedFormat::OlympusOir => olympus::decode_oir(bytes, name),
        DetectedFormat::Png => match png_alpha {
            Some(alpha) => raster::decode_png_with_alpha(bytes, name, Some(alpha)),
            None => raster::decode_png(bytes, name),
        },
        DetectedFormat::Jpeg => raster::decode_jpeg(bytes, name),
        DetectedFormat::Gif => raster::decode_gif(bytes, name),
        DetectedFormat::Bmp => raster::decode_bmp(bytes, name),
        DetectedFormat::Dicom => medical::decode_dicom(bytes, name),
        DetectedFormat::Nifti => medical::decode_nifti(bytes, name),
        DetectedFormat::Nrrd => nrrd::decode_nrrd(bytes, name),
        DetectedFormat::Avi => video::decode_avi(bytes, name),
        DetectedFormat::ImarisIms => ims::decode_ims(bytes, name),
        DetectedFormat::AnnDataH5ad => spatial_omics::decode_h5ad_embedded_image(bytes, name),
        DetectedFormat::SpatialDataZarr => Err(CodecError::UnsupportedFormat(
            "SpatialData .zarr is a directory/store format; use `spatial_omics::load_spatialdata_zarr_path` or `load_spatialdata_zarr_store`"
                .to_string(),
        )),
        DetectedFormat::VisiumCytAssist => Err(CodecError::UnsupportedFormat(
            "10x Visium CytAssist is a spatial omics format; use `spatial_omics::load_visium_cytassist_path` or `load_10x_h5_bytes`"
                .to_string(),
        )),
        DetectedFormat::OmeZarrV04 | DetectedFormat::OmeZarrV05 => {
            Err(CodecError::UnsupportedFormat(
                "OME-Zarr is a directory/store format; use `decode_path` or `zarr::decode_ome_zarr_store`"
                    .to_string(),
            ))
        }
        DetectedFormat::LeicaScn => Err(CodecError::ExternalBridgeRequired {
            format: sniff.format,
            recommendation: bridge::bridge_recommendation_for(sniff.format),
        }),
        DetectedFormat::Unknown => Err(CodecError::InvalidMagic),
    }
}

/// Most bytes `decode_path` loads for formats whose decoder reads one series or pyramid level out
/// of a larger container (2 GiB). All other formats are limited to `MAX_DECODED_IMAGE_BYTES`.
#[cfg(not(target_arch = "wasm32"))]
const MAX_MULTI_SERIES_FILE_BYTES: usize = 2 * 1024 * 1024 * 1024 - 1;

#[cfg(not(target_arch = "wasm32"))]
fn max_in_memory_file_bytes(format: DetectedFormat) -> usize {
    match format {
        DetectedFormat::LeicaLif | DetectedFormat::OlympusVsi => MAX_MULTI_SERIES_FILE_BYTES,
        _ => tiff_io::MAX_DECODED_IMAGE_BYTES,
    }
}

/// Decode a TIFF-family file by seeking to the headers and pixel chunks it needs.
/// Returns `None` for formats without a seek-based decoder.
#[cfg(not(target_arch = "wasm32"))]
fn decode_tiff_family_reader<R: std::io::Read + std::io::Seek>(
    reader: &mut R,
    format: DetectedFormat,
    name: &str,
) -> Option<Result<DecodedImage, CodecError>> {
    use tiff_io::{TiffDocument, TiffReaderSource};
    if !matches!(
        format,
        DetectedFormat::Tiff
            | DetectedFormat::BigTiff
            | DetectedFormat::AperioSvs
            | DetectedFormat::HamamatsuNdpi
    ) {
        return None;
    }
    Some(
        TiffDocument::parse_reader(reader).and_then(|(doc, file_len)| {
            let mut source = TiffReaderSource { reader, file_len };
            match format {
                DetectedFormat::AperioSvs => svs::decode_svs_source(&mut source, &doc, name),
                DetectedFormat::HamamatsuNdpi => ndpi::decode_ndpi_source(&mut source, &doc, name),
                _ => tiff_io::decode_tiff_source(&mut source, &doc, name),
            }
        }),
    )
}

/// Decode a local file or OME-Zarr v0.4/v0.5 directory store on native platforms.
///
/// Only regular files are read, and never more than a fixed limit into memory. TIFF, BigTIFF, SVS
/// and NDPI files above the limit are decoded by seeking instead.
#[cfg(not(target_arch = "wasm32"))]
pub fn decode_path(path: &std::path::Path) -> Result<DecodedImage, CodecError> {
    if path.is_dir() {
        return match sniff_path(path)?.format {
            DetectedFormat::OmeZarrV04 | DetectedFormat::OmeZarrV05 => {
                zarr::decode_ome_zarr_path(path)
            }
            DetectedFormat::MiraxMrxs => mrxs::decode_mrxs_path(path),
            _ => Err(CodecError::InvalidMagic),
        };
    }

    // Open before sniffing so a FIFO or device is refused instead of blocking. Symlinks are
    // resolved first because workflow engines routinely stage inputs as links.
    let resolved = std::fs::canonicalize(path)?;
    let (mut file, file_len) = ome::open_regular_file_no_follow(&resolved)?;
    let sniff = sniff_path(path)?;

    if sniff.requires_external_bridge {
        return Err(CodecError::ExternalBridgeRequired {
            format: sniff.format,
            recommendation: sniff
                .bridge_recommendation
                .unwrap_or_else(|| bridge::bridge_recommendation_for(sniff.format)),
        });
    }

    if sniff.format == DetectedFormat::OmeTiff {
        return ome::decode_ome_tiff_path(path);
    }
    if sniff.format == DetectedFormat::MiraxMrxs {
        return mrxs::decode_mrxs_path(path);
    }
    if sniff.format == DetectedFormat::OlympusVsi {
        return olympus::decode_vsi_path(path);
    }
    if sniff.format == DetectedFormat::Nrrd {
        return nrrd::decode_nrrd_path(path);
    }

    let hint = path.file_name().and_then(|s| s.to_str());
    let limit = max_in_memory_file_bytes(sniff.format);
    if file_len > limit as u64 {
        return decode_tiff_family_reader(&mut file, sniff.format, hint.unwrap_or("untitled"))
            .unwrap_or_else(|| {
                Err(CodecError::UnsupportedFormat(format!(
                    "{:?} file of {file_len} bytes exceeds the {limit}-byte in-memory decode limit",
                    sniff.format
                )))
            });
    }
    let bytes = ome::read_bounded_open_file(file, file_len, limit)?;
    decode_bytes(&bytes, hint)
}
