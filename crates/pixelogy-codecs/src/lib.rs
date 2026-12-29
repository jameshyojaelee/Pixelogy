#![forbid(unsafe_code)]

pub mod bridge;
pub mod czi;
pub mod error;
pub mod gel;
pub mod imagej;
pub mod licor;
pub mod lif;
pub mod lsm;
pub mod medical;
pub mod mrxs;
pub mod nd2;
pub mod ndpi;
pub mod olympus;
pub mod ome;
pub mod pyramid;
pub mod qptiff;
pub mod raster;
pub mod scn;
pub mod sniff;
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
/// Bio-Rad `.scn`, Olympus `.oir`/`.vsi`/`.oib`, PNG/JPEG/GIF) with graceful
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
        DetectedFormat::Dicom => medical::decode_dicom(bytes, name),
        DetectedFormat::Nifti => medical::decode_nifti(bytes, name),
        DetectedFormat::Avi => video::decode_avi(bytes, name),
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

/// Decode a local file or OME-Zarr v0.4/v0.5 directory store on native platforms.
#[cfg(not(target_arch = "wasm32"))]
pub fn decode_path(path: &std::path::Path) -> Result<DecodedImage, CodecError> {
    let sniff = sniff_path(path)?;
    if path.is_dir() {
        return match sniff.format {
            DetectedFormat::OmeZarrV04 | DetectedFormat::OmeZarrV05 => {
                zarr::decode_ome_zarr_path(path)
            }
            DetectedFormat::MiraxMrxs => mrxs::decode_mrxs_path(path),
            _ => Err(CodecError::InvalidMagic),
        };
    }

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

    let bytes = std::fs::read(path)?;
    let hint = path.file_name().and_then(|s| s.to_str());
    decode_bytes(&bytes, hint)
}
