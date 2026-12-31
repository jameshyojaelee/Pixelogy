use serde::{Deserialize, Serialize};
use std::collections::BTreeMap;

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum DetectedFormat {
    Tiff,
    BigTiff,
    OmeTiff,
    OmeZarrV04,
    OmeZarrV05,
    ImageJTiff,
    ImageJRoi,
    ImageJRoiZip,
    CytivaGel,
    LicorTiff,
    LicorZip,
    AkoyaQpTiff,
    AperioSvs,
    HamamatsuNdpi,
    MiraxMrxs,
    ZeissCzi,
    ZeissLsm,
    Png,
    Jpeg,
    Gif,
    Bmp,
    Dicom,
    Nifti,
    Avi,
    BioRadScn,
    LeicaScn,
    NikonNd2,
    LeicaLif,
    OlympusVsi,
    OlympusOib,
    OlympusOir,
    ImarisIms,
    Nrrd,
    AnnDataH5ad,
    SpatialDataZarr,
    VisiumCytAssist,
    Unknown,
}

impl DetectedFormat {
    pub fn tier(&self) -> &'static str {
        match self {
            Self::Tiff
            | Self::BigTiff
            | Self::OmeTiff
            | Self::OmeZarrV04
            | Self::OmeZarrV05
            | Self::ImageJTiff
            | Self::ImageJRoi
            | Self::ImageJRoiZip
            | Self::CytivaGel
            | Self::LicorTiff
            | Self::LicorZip
            | Self::AkoyaQpTiff
            | Self::AperioSvs
            | Self::ZeissCzi
            | Self::ZeissLsm
            | Self::Png
            | Self::Jpeg
            | Self::Gif
            | Self::Bmp
            | Self::Dicom
            | Self::Nifti
            | Self::Nrrd
            | Self::Avi
            | Self::ImarisIms
            | Self::AnnDataH5ad
            | Self::SpatialDataZarr
            | Self::VisiumCytAssist => "tier1_native",
            Self::NikonNd2
            | Self::LeicaLif
            | Self::BioRadScn
            | Self::HamamatsuNdpi
            | Self::MiraxMrxs
            | Self::OlympusVsi
            | Self::OlympusOib
            | Self::OlympusOir => "tier2_native",
            Self::LeicaScn => "tier3_external_bridge",
            Self::Unknown => "unknown",
        }
    }
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct SniffResult {
    pub format: DetectedFormat,
    pub tier: String,
    pub description: String,
    pub requires_external_bridge: bool,
    pub bridge_recommendation: Option<String>,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum PixelType {
    U8,
    U12,
    U16,
    I16,
    F16,
    F32,
    F64,
}

impl PixelType {
    pub fn default_effective_bit_depth(&self) -> u8 {
        match self {
            Self::U8 => 8,
            Self::U12 => 12,
            Self::U16 | Self::I16 | Self::F16 => 16,
            Self::F32 => 32,
            Self::F64 => 64,
        }
    }
}

#[derive(Debug, Clone, PartialEq)]
pub enum PixelBuffer {
    U8(Vec<u8>),
    U16(Vec<u16>),
    I16(Vec<i16>),
    F32(Vec<f32>),
}

impl PixelBuffer {
    pub fn len(&self) -> usize {
        match self {
            Self::U8(v) => v.len(),
            Self::U16(v) => v.len(),
            Self::I16(v) => v.len(),
            Self::F32(v) => v.len(),
        }
    }

    pub fn is_empty(&self) -> bool {
        self.len() == 0
    }

    pub fn dtype_name(&self) -> &'static str {
        match self {
            Self::U8(_) => "uint8",
            Self::U16(_) => "uint16",
            Self::I16(_) => "int16",
            Self::F32(_) => "float32",
        }
    }

    pub fn byte_len(&self) -> usize {
        match self {
            Self::U8(v) => v.len(),
            Self::U16(v) => v.len() * 2,
            Self::I16(v) => v.len() * 2,
            Self::F32(v) => v.len() * 4,
        }
    }

    /// Zero-copy canonical little-endian raw byte view on little-endian targets
    /// (falls back to owned little-endian conversion on big-endian targets).
    pub fn as_le_bytes(&self) -> std::borrow::Cow<'_, [u8]> {
        #[cfg(target_endian = "little")]
        {
            match self {
                Self::U8(v) => std::borrow::Cow::Borrowed(v.as_slice()),
                Self::U16(v) => std::borrow::Cow::Borrowed(bytemuck::cast_slice(v)),
                Self::I16(v) => std::borrow::Cow::Borrowed(bytemuck::cast_slice(v)),
                Self::F32(v) => std::borrow::Cow::Borrowed(bytemuck::cast_slice(v)),
            }
        }
        #[cfg(not(target_endian = "little"))]
        {
            std::borrow::Cow::Owned(self.to_le_bytes())
        }
    }

    /// Canonical little-endian raw byte representation (identical across native & WASM).
    pub fn to_le_bytes(&self) -> Vec<u8> {
        #[cfg(target_endian = "little")]
        {
            match self {
                Self::U8(v) => v.clone(),
                Self::U16(v) => bytemuck::cast_slice(v).to_vec(),
                Self::I16(v) => bytemuck::cast_slice(v).to_vec(),
                Self::F32(v) => bytemuck::cast_slice(v).to_vec(),
            }
        }
        #[cfg(not(target_endian = "little"))]
        {
            match self {
                Self::U8(v) => v.clone(),
                Self::U16(v) => {
                    let mut out = Vec::with_capacity(v.len() * 2);
                    for &x in v {
                        out.extend_from_slice(&x.to_le_bytes());
                    }
                    out
                }
                Self::I16(v) => {
                    let mut out = Vec::with_capacity(v.len() * 2);
                    for &x in v {
                        out.extend_from_slice(&x.to_le_bytes());
                    }
                    out
                }
                Self::F32(v) => {
                    let mut out = Vec::with_capacity(v.len() * 4);
                    for &x in v {
                        out.extend_from_slice(&x.to_le_bytes());
                    }
                    out
                }
            }
        }
    }
}

#[derive(Debug, Clone, Default, Serialize, Deserialize, PartialEq)]
pub struct PhysicalCalibration {
    pub size_x: Option<f64>,
    pub size_y: Option<f64>,
    pub size_z: Option<f64>,
    pub unit: String,
    pub time_increment_s: Option<f64>,
    pub source: String,
}

#[derive(Debug, Clone, Serialize, Deserialize, PartialEq)]
pub struct ChannelMeta {
    pub index: usize,
    pub id: String,
    pub name: String,
    pub color_hex: Option<String>,
    pub excitation_nm: Option<f64>,
    pub emission_nm: Option<f64>,
    pub fluorophore: Option<String>,
    pub exposure_ms: Option<f64>,
    pub display_min: Option<f64>,
    pub display_max: Option<f64>,
}

#[derive(Debug, Clone, Serialize, Deserialize, PartialEq)]
pub struct PyramidLevelMeta {
    pub level: usize,
    pub width: u32,
    pub height: u32,
    pub tile_width: Option<u32>,
    pub tile_height: Option<u32>,
    pub ifd_index: Option<usize>,
}

#[derive(Debug, Clone)]
pub struct ImagePlane {
    pub c: usize,
    pub z: usize,
    pub t: usize,
    pub width: u32,
    pub height: u32,
    pub samples_per_pixel: u16,
    pub source_pixel_type: PixelType,
    pub effective_bit_depth: u8,
    pub pixels: PixelBuffer,
    pub label: Option<String>,
}

#[derive(Debug, Clone)]
pub struct DecodedImage {
    pub format: DetectedFormat,
    pub name: String,
    pub size_x: u32,
    pub size_y: u32,
    pub size_z: usize,
    pub size_c: usize,
    pub size_t: usize,
    pub dimension_order: String,
    pub source_pixel_type: PixelType,
    pub effective_bit_depth: u8,
    pub calibration: PhysicalCalibration,
    pub channels: Vec<ChannelMeta>,
    pub pyramid_levels: Vec<PyramidLevelMeta>,
    pub planes: Vec<ImagePlane>,
    pub linearization_applied: Option<String>,
    pub metadata: BTreeMap<String, String>,
    pub embedded_rois: Vec<crate::imagej::ImageJRoi>,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct DecodedImageSummary {
    pub format: DetectedFormat,
    pub name: String,
    pub size_x: u32,
    pub size_y: u32,
    pub size_z: usize,
    pub size_c: usize,
    pub size_t: usize,
    pub dimension_order: String,
    pub source_pixel_type: PixelType,
    pub effective_bit_depth: u8,
    pub buffer_dtype: String,
    pub plane_count: usize,
    pub calibration: PhysicalCalibration,
    pub channels: Vec<ChannelMeta>,
    pub pyramid_levels: Vec<PyramidLevelMeta>,
    pub linearization_applied: Option<String>,
    pub metadata: BTreeMap<String, String>,
    pub embedded_roi_count: usize,
}

impl DecodedImage {
    pub fn summary(&self) -> DecodedImageSummary {
        let buffer_dtype = self
            .planes
            .first()
            .map(|p| p.pixels.dtype_name().to_string())
            .unwrap_or_else(|| "unknown".to_string());
        DecodedImageSummary {
            format: self.format,
            name: self.name.clone(),
            size_x: self.size_x,
            size_y: self.size_y,
            size_z: self.size_z,
            size_c: self.size_c,
            size_t: self.size_t,
            dimension_order: self.dimension_order.clone(),
            source_pixel_type: self.source_pixel_type,
            effective_bit_depth: self.effective_bit_depth,
            buffer_dtype,
            plane_count: self.planes.len(),
            calibration: self.calibration.clone(),
            channels: self.channels.clone(),
            pyramid_levels: self.pyramid_levels.clone(),
            linearization_applied: self.linearization_applied.clone(),
            metadata: self.metadata.clone(),
            embedded_roi_count: self.embedded_rois.len(),
        }
    }
}
