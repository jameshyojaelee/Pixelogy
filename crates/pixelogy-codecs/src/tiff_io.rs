use crate::error::CodecError;
use crate::types::{
    ChannelMeta, DecodedImage, DetectedFormat, ImagePlane, PhysicalCalibration, PixelBuffer,
    PixelType, PyramidLevelMeta,
};
use half::f16;
use std::collections::{BTreeMap, HashSet};
use std::io::{Cursor, Read, Seek, SeekFrom};

// Standard TIFF tags
pub const TAG_NEW_SUBFILE_TYPE: u16 = 254;
pub const TAG_IMAGE_WIDTH: u16 = 256;
pub const TAG_IMAGE_LENGTH: u16 = 257;
pub const TAG_BITS_PER_SAMPLE: u16 = 258;
pub const TAG_COMPRESSION: u16 = 259;
pub const TAG_PHOTOMETRIC: u16 = 262;
pub const TAG_FILL_ORDER: u16 = 266;
pub const TAG_IMAGE_DESCRIPTION: u16 = 270;
pub const TAG_STRIP_OFFSETS: u16 = 273;
pub const TAG_SAMPLES_PER_PIXEL: u16 = 277;
pub const TAG_ROWS_PER_STRIP: u16 = 278;
pub const TAG_STRIP_BYTE_COUNTS: u16 = 279;
pub const TAG_X_RESOLUTION: u16 = 282;
pub const TAG_Y_RESOLUTION: u16 = 283;
pub const TAG_PLANAR_CONFIGURATION: u16 = 284;
pub const TAG_RESOLUTION_UNIT: u16 = 296;
pub const TAG_SOFTWARE: u16 = 305;
pub const TAG_PREDICTOR: u16 = 317;
pub const TAG_TILE_WIDTH: u16 = 322;
pub const TAG_TILE_LENGTH: u16 = 323;
pub const TAG_TILE_OFFSETS: u16 = 324;
pub const TAG_TILE_BYTE_COUNTS: u16 = 325;
pub const TAG_SUB_IFDS: u16 = 330;
pub const TAG_SAMPLE_FORMAT: u16 = 339;
pub const TAG_JPEG_TABLES: u16 = 347;

// Vendor / Bio-imaging private tags
pub const TAG_MD_FILE_TAG: u16 = 33445;
pub const TAG_MD_SCALE_PIXEL: u16 = 33446;
pub const TAG_MD_COLOR_TABLE: u16 = 33447;
pub const TAG_MD_LAB_NAME: u16 = 33448;
pub const TAG_MD_SAMPLE_INFO: u16 = 33449;
pub const TAG_MD_PREP_DATE: u16 = 33450;
pub const TAG_MD_PREP_TIME: u16 = 33451;
pub const TAG_MD_FILE_UNITS: u16 = 33452;
pub const TAG_CZ_LSMINFO: u16 = 34412;
pub const TAG_IJ_METADATA_BYTE_COUNTS: u16 = 50838;
pub const TAG_IJ_METADATA: u16 = 50839;
pub const TAG_NDPI_FORMAT_FLAG: u16 = 65420;
pub const TAG_NDPI_SOURCE_LENS: u16 = 65421;

// TIFF field types
pub const TYPE_BYTE: u16 = 1;
pub const TYPE_ASCII: u16 = 2;
pub const TYPE_SHORT: u16 = 3;
pub const TYPE_LONG: u16 = 4;
pub const TYPE_RATIONAL: u16 = 5;
pub const TYPE_SBYTE: u16 = 6;
pub const TYPE_UNDEFINED: u16 = 7;
pub const TYPE_SSHORT: u16 = 8;
pub const TYPE_SLONG: u16 = 9;
pub const TYPE_SRATIONAL: u16 = 10;
pub const TYPE_FLOAT: u16 = 11;
pub const TYPE_DOUBLE: u16 = 12;
pub const TYPE_IFD: u16 = 13;
pub const TYPE_LONG8: u16 = 16;
pub const TYPE_SLONG8: u16 = 17;
pub const TYPE_IFD8: u16 = 18;

// Compression schemes
pub const COMPRESSION_NONE: u16 = 1;
pub const COMPRESSION_LZW: u16 = 5;
pub const COMPRESSION_JPEG: u16 = 7;
pub const COMPRESSION_DEFLATE: u16 = 8;
pub const COMPRESSION_PACKBITS: u16 = 32773;
pub const COMPRESSION_ADOBE_DEFLATE: u16 = 32946;
pub const COMPRESSION_APERIO_J2K_YCBCR: u16 = 33003;
pub const COMPRESSION_APERIO_J2K_RGB: u16 = 33005;
pub const COMPRESSION_ZSTD: u16 = 50000;

const MAX_IFDS: usize = 65_536;
const MAX_SUB_IFDS: usize = 64;
const MAX_TOTAL_TAG_ENTRIES: usize = 262_144;
/// Maximum decoded byte size allowed for a single TIFF plane/tile or compressed chunk (512 MiB).
pub const MAX_DECODED_IMAGE_BYTES: usize = 512 * 1024 * 1024;
/// Maximum number of channels materialized in metadata vectors for untrusted files.
pub const MAX_CHANNELS: usize = 4_096;
/// Maximum number of planes materialized for untrusted hyperstacks.
pub const MAX_PLANES: usize = 65_536;
/// Maximum strips or tiles addressed by a single TIFF IFD.
const MAX_CHUNKS_PER_IFD: usize = 262_144;
/// Maximum TIFF `ImageDescription` bytes read during seek-based file sniffing (2 MiB).
pub const MAX_SNIFF_DESC_BYTES: usize = 2 * 1024 * 1024;

/// Summary of IFD0 extracted during format sniffing.
#[derive(Debug, Clone)]
pub struct TiffIfd0Info {
    pub is_bigtiff: bool,
    pub is_little_endian: bool,
    pub width: u32,
    pub height: u32,
    pub bits_per_sample: u16,
    pub samples_per_pixel: u16,
    pub sample_format: u16,
    pub compression: u16,
    pub image_description: Option<String>,
    pub has_md_file_tag: bool,
    pub has_ij_metadata: bool,
    pub has_cz_lsminfo: bool,
    pub has_ndpi_tags: bool,
}

#[derive(Debug, Clone)]
pub enum TagStorage {
    Inline([u8; 8], usize),
    Slice(u64, u64),
}

#[derive(Debug, Clone)]
pub struct TiffTagEntry {
    pub tag: u16,
    pub field_type: u16,
    pub count: u64,
    pub storage: TagStorage,
}

#[derive(Debug, Clone)]
pub struct TiffIfd {
    pub offset: u64,
    pub little_endian: bool,
    pub is_bigtiff: bool,
    pub tags: BTreeMap<u16, TiffTagEntry>,
    pub width: u32,
    pub height: u32,
    pub bits_per_sample: Vec<u16>,
    pub compression: u16,
    pub photometric: u16,
    pub fill_order: u16,
    pub samples_per_pixel: u16,
    pub planar_config: u16,
    pub predictor: u16,
    pub sample_format: Vec<u16>,
    pub new_subfile_type: u32,
    pub tile_width: Option<u32>,
    pub tile_height: Option<u32>,
    pub sub_ifd_offsets: Vec<u64>,
}

#[derive(Debug, Clone)]
pub struct TiffDocument {
    pub little_endian: bool,
    pub is_bigtiff: bool,
    pub ifds: Vec<TiffIfd>,
    pub sub_ifds: BTreeMap<usize, Vec<TiffIfd>>,
}

#[derive(Debug, Clone, Copy)]
struct EndianReader<'a> {
    bytes: &'a [u8],
    little_endian: bool,
}

impl<'a> EndianReader<'a> {
    fn new(bytes: &'a [u8], little_endian: bool) -> Self {
        Self {
            bytes,
            little_endian,
        }
    }

    fn slice(&self, offset: usize, len: usize) -> Result<&'a [u8], CodecError> {
        let end = offset.checked_add(len).ok_or(CodecError::OutOfBounds)?;
        self.bytes.get(offset..end).ok_or(CodecError::OutOfBounds)
    }

    fn read_u16(&self, offset: usize) -> Result<u16, CodecError> {
        let b = self.slice(offset, 2)?;
        Ok(if self.little_endian {
            u16::from_le_bytes([b[0], b[1]])
        } else {
            u16::from_be_bytes([b[0], b[1]])
        })
    }

    fn read_u32(&self, offset: usize) -> Result<u32, CodecError> {
        let b = self.slice(offset, 4)?;
        Ok(if self.little_endian {
            u32::from_le_bytes([b[0], b[1], b[2], b[3]])
        } else {
            u32::from_be_bytes([b[0], b[1], b[2], b[3]])
        })
    }

    fn read_u64(&self, offset: usize) -> Result<u64, CodecError> {
        let b = self.slice(offset, 8)?;
        Ok(if self.little_endian {
            u64::from_le_bytes([b[0], b[1], b[2], b[3], b[4], b[5], b[6], b[7]])
        } else {
            u64::from_be_bytes([b[0], b[1], b[2], b[3], b[4], b[5], b[6], b[7]])
        })
    }
}

fn field_type_size(field_type: u16) -> Option<usize> {
    match field_type {
        TYPE_BYTE | TYPE_ASCII | TYPE_SBYTE | TYPE_UNDEFINED => Some(1),
        TYPE_SHORT | TYPE_SSHORT => Some(2),
        TYPE_LONG | TYPE_SLONG | TYPE_FLOAT | TYPE_IFD => Some(4),
        TYPE_RATIONAL | TYPE_SRATIONAL | TYPE_DOUBLE | TYPE_LONG8 | TYPE_SLONG8 | TYPE_IFD8 => {
            Some(8)
        }
        _ => None,
    }
}

fn parse_header(bytes: &[u8]) -> Result<(bool, bool, u64), CodecError> {
    if bytes.len() < 8 {
        return Err(CodecError::InvalidMagic);
    }
    let little_endian = match &bytes[0..2] {
        b"II" => true,
        b"MM" => false,
        _ => return Err(CodecError::InvalidMagic),
    };
    let reader = EndianReader::new(bytes, little_endian);
    let version = reader.read_u16(2)?;
    match version {
        42 => {
            let first_ifd = u64::from(reader.read_u32(4)?);
            Ok((little_endian, false, first_ifd))
        }
        43 => {
            if bytes.len() < 16 {
                return Err(CodecError::MalformedHeader(
                    "Truncated BigTIFF header".to_string(),
                ));
            }
            let offset_size = reader.read_u16(4)?;
            let reserved = reader.read_u16(6)?;
            if offset_size != 8 || reserved != 0 {
                return Err(CodecError::MalformedHeader(format!(
                    "Invalid BigTIFF header (offset_size={offset_size}, reserved={reserved})"
                )));
            }
            let first_ifd = reader.read_u64(8)?;
            Ok((little_endian, true, first_ifd))
        }
        _ => Err(CodecError::InvalidMagic),
    }
}

#[derive(Default)]
struct IfdParseBudget {
    total_entries: usize,
    visited_offsets: HashSet<u64>,
    visited_ranges: BTreeMap<u64, u64>,
}

impl IfdParseBudget {
    fn reserve(&mut self, start: u64, end: u64, entry_count: usize) -> Result<(), CodecError> {
        let new_total = self
            .total_entries
            .checked_add(entry_count)
            .ok_or(CodecError::OutOfBounds)?;
        if new_total > MAX_TOTAL_TAG_ENTRIES {
            return Err(CodecError::OutOfBounds);
        }
        if let Some((&_prev_start, &prev_end)) = self.visited_ranges.range(..=start).next_back() {
            if prev_end > start {
                return Err(CodecError::MalformedHeader(
                    "Overlapping TIFF IFD offsets".to_string(),
                ));
            }
        }
        if let Some((&next_start, &_next_end)) = self.visited_ranges.range(start..).next() {
            if next_start < end {
                return Err(CodecError::MalformedHeader(
                    "Overlapping TIFF IFD offsets".to_string(),
                ));
            }
        }
        self.visited_offsets.insert(start);
        self.visited_ranges.insert(start, end);
        self.total_entries = new_total;
        Ok(())
    }
}

fn parse_single_ifd_budgeted(
    bytes: &[u8],
    little_endian: bool,
    is_bigtiff: bool,
    offset: u64,
    budget: &mut IfdParseBudget,
) -> Result<(TiffIfd, u64), CodecError> {
    let reader = EndianReader::new(bytes, little_endian);
    let off = usize::try_from(offset).map_err(|_| CodecError::OutOfBounds)?;
    let (entry_count, mut pos, entry_size, inline_limit, header_bytes, next_ptr_bytes) =
        if is_bigtiff {
            let cnt = reader.read_u64(off)?;
            (
                usize::try_from(cnt).map_err(|_| CodecError::OutOfBounds)?,
                off.checked_add(8).ok_or(CodecError::OutOfBounds)?,
                20usize,
                8usize,
                8u64,
                8u64,
            )
        } else {
            let cnt = usize::from(reader.read_u16(off)?);
            (
                cnt,
                off.checked_add(2).ok_or(CodecError::OutOfBounds)?,
                12usize,
                4usize,
                2u64,
                4u64,
            )
        };

    let entries_span = (entry_count as u64)
        .checked_mul(entry_size as u64)
        .ok_or(CodecError::OutOfBounds)?;
    let ifd_end = offset
        .checked_add(header_bytes)
        .and_then(|v| v.checked_add(entries_span))
        .and_then(|v| v.checked_add(next_ptr_bytes))
        .ok_or(CodecError::OutOfBounds)?;
    if ifd_end > bytes.len() as u64 {
        return Err(CodecError::OutOfBounds);
    }
    budget.reserve(offset, ifd_end, entry_count)?;

    let mut tags = BTreeMap::new();
    for _ in 0..entry_count {
        let tag = reader.read_u16(pos)?;
        let field_type = reader.read_u16(pos + 2)?;
        let (count, val_off_pos) = if is_bigtiff {
            (reader.read_u64(pos + 4)?, pos + 12)
        } else {
            (u64::from(reader.read_u32(pos + 4)?), pos + 8)
        };

        if let Some(elem_size) = field_type_size(field_type) {
            let total_bytes_u64 = count
                .checked_mul(elem_size as u64)
                .ok_or(CodecError::OutOfBounds)?;
            let storage = if total_bytes_u64 <= inline_limit as u64 {
                let mut inline = [0u8; 8];
                let src = reader.slice(val_off_pos, inline_limit)?;
                inline[..inline_limit].copy_from_slice(src);
                TagStorage::Inline(inline, total_bytes_u64 as usize)
            } else {
                let data_off = if is_bigtiff {
                    reader.read_u64(val_off_pos)?
                } else {
                    u64::from(reader.read_u32(val_off_pos)?)
                };
                // Only record slice if in bounds; allow truncated sniff buffers to skip large out-of-window tags.
                if data_off
                    .checked_add(total_bytes_u64)
                    .is_some_and(|end| end <= bytes.len() as u64)
                {
                    TagStorage::Slice(data_off, total_bytes_u64)
                } else {
                    TagStorage::Slice(data_off, 0)
                }
            };
            // First-wins for duplicate tags (e.g. duplicate Tag 270 ImageDescription).
            tags.entry(tag).or_insert(TiffTagEntry {
                tag,
                field_type,
                count,
                storage,
            });
        }
        pos = pos.checked_add(entry_size).ok_or(CodecError::OutOfBounds)?;
    }

    let next_ifd = if is_bigtiff {
        reader.read_u64(pos)?
    } else {
        u64::from(reader.read_u32(pos)?)
    };

    let mut ifd = TiffIfd {
        offset,
        little_endian,
        is_bigtiff,
        tags,
        width: 0,
        height: 0,
        bits_per_sample: vec![1],
        compression: COMPRESSION_NONE,
        photometric: 1,
        fill_order: 1,
        samples_per_pixel: 1,
        planar_config: 1,
        predictor: 1,
        sample_format: vec![1],
        new_subfile_type: 0,
        tile_width: None,
        tile_height: None,
        sub_ifd_offsets: Vec::new(),
    };

    ifd.width = ifd.tag_u64(bytes, TAG_IMAGE_WIDTH).unwrap_or(0) as u32;
    ifd.height = ifd.tag_u64(bytes, TAG_IMAGE_LENGTH).unwrap_or(0) as u32;
    let bps = ifd.tag_u16_vec_bounded(bytes, TAG_BITS_PER_SAMPLE, MAX_CHANNELS);
    if !bps.is_empty() {
        ifd.bits_per_sample = bps;
    }
    ifd.compression = ifd
        .tag_u64(bytes, TAG_COMPRESSION)
        .unwrap_or(u64::from(COMPRESSION_NONE)) as u16;
    ifd.photometric = ifd.tag_u64(bytes, TAG_PHOTOMETRIC).unwrap_or(1) as u16;
    ifd.fill_order = ifd.tag_u64(bytes, TAG_FILL_ORDER).unwrap_or(1) as u16;
    ifd.samples_per_pixel = ifd.tag_u64(bytes, TAG_SAMPLES_PER_PIXEL).unwrap_or(1) as u16;
    ifd.planar_config = ifd.tag_u64(bytes, TAG_PLANAR_CONFIGURATION).unwrap_or(1) as u16;
    ifd.predictor = ifd.tag_u64(bytes, TAG_PREDICTOR).unwrap_or(1) as u16;
    let sf = ifd.tag_u16_vec_bounded(bytes, TAG_SAMPLE_FORMAT, MAX_CHANNELS);
    if !sf.is_empty() {
        ifd.sample_format = sf;
    }
    ifd.new_subfile_type = ifd.tag_u64(bytes, TAG_NEW_SUBFILE_TYPE).unwrap_or(0) as u32;
    ifd.tile_width = ifd.tag_u64(bytes, TAG_TILE_WIDTH).map(|v| v as u32);
    ifd.tile_height = ifd.tag_u64(bytes, TAG_TILE_LENGTH).map(|v| v as u32);
    ifd.sub_ifd_offsets = ifd.tag_u64_vec_bounded(bytes, TAG_SUB_IFDS, MAX_SUB_IFDS);

    Ok((ifd, next_ifd))
}

fn parse_single_ifd_reader<R: Read + Seek>(
    reader: &mut R,
    file_len: u64,
    little_endian: bool,
    is_bigtiff: bool,
    offset: u64,
    budget: &mut IfdParseBudget,
) -> Result<(TiffIfd, u64), CodecError> {
    if offset >= file_len {
        return Err(CodecError::OutOfBounds);
    }
    reader.seek(SeekFrom::Start(offset))?;
    let (entry_count, entry_size, inline_limit, header_bytes, next_ptr_bytes) = if is_bigtiff {
        let mut cnt_buf = [0u8; 8];
        reader.read_exact(&mut cnt_buf)?;
        let cnt = if little_endian {
            u64::from_le_bytes(cnt_buf)
        } else {
            u64::from_be_bytes(cnt_buf)
        };
        (
            usize::try_from(cnt).map_err(|_| CodecError::OutOfBounds)?,
            20usize,
            8usize,
            8u64,
            8u64,
        )
    } else {
        let mut cnt_buf = [0u8; 2];
        reader.read_exact(&mut cnt_buf)?;
        let cnt = if little_endian {
            u16::from_le_bytes(cnt_buf)
        } else {
            u16::from_be_bytes(cnt_buf)
        };
        (usize::from(cnt), 12usize, 4usize, 2u64, 4u64)
    };

    let entries_span = (entry_count as u64)
        .checked_mul(entry_size as u64)
        .ok_or(CodecError::OutOfBounds)?;
    let ifd_end = offset
        .checked_add(header_bytes)
        .and_then(|v| v.checked_add(entries_span))
        .and_then(|v| v.checked_add(next_ptr_bytes))
        .ok_or(CodecError::OutOfBounds)?;
    if ifd_end > file_len {
        return Err(CodecError::OutOfBounds);
    }
    budget.reserve(offset, ifd_end, entry_count)?;

    let body_len = usize::try_from(
        entries_span
            .checked_add(next_ptr_bytes)
            .ok_or(CodecError::OutOfBounds)?,
    )
    .map_err(|_| CodecError::OutOfBounds)?;
    let mut body = vec![0u8; body_len];
    reader.read_exact(&mut body)?;
    let er = EndianReader::new(&body, little_endian);

    let mut tags = BTreeMap::new();
    let mut pos = 0usize;
    for _ in 0..entry_count {
        let tag = er.read_u16(pos)?;
        let field_type = er.read_u16(pos + 2)?;
        let (count, val_off_pos) = if is_bigtiff {
            (er.read_u64(pos + 4)?, pos + 12)
        } else {
            (u64::from(er.read_u32(pos + 4)?), pos + 8)
        };
        if let Some(elem_size) = field_type_size(field_type) {
            let total_bytes_u64 = count
                .checked_mul(elem_size as u64)
                .ok_or(CodecError::OutOfBounds)?;
            let storage = if total_bytes_u64 <= inline_limit as u64 {
                let mut inline = [0u8; 8];
                let src = er.slice(val_off_pos, inline_limit)?;
                inline[..inline_limit].copy_from_slice(src);
                TagStorage::Inline(inline, total_bytes_u64 as usize)
            } else {
                let data_off = if is_bigtiff {
                    er.read_u64(val_off_pos)?
                } else {
                    u64::from(er.read_u32(val_off_pos)?)
                };
                if data_off
                    .checked_add(total_bytes_u64)
                    .is_some_and(|end| end <= file_len)
                {
                    TagStorage::Slice(data_off, total_bytes_u64)
                } else {
                    TagStorage::Slice(data_off, 0)
                }
            };
            // First-wins for duplicate tags (e.g. duplicate Tag 270 ImageDescription).
            tags.entry(tag).or_insert(TiffTagEntry {
                tag,
                field_type,
                count,
                storage,
            });
        }
        pos = pos.checked_add(entry_size).ok_or(CodecError::OutOfBounds)?;
    }

    let next_ifd = if is_bigtiff {
        er.read_u64(pos)?
    } else {
        u64::from(er.read_u32(pos)?)
    };

    let mut ifd = TiffIfd {
        offset,
        little_endian,
        is_bigtiff,
        tags,
        width: 0,
        height: 0,
        bits_per_sample: vec![1],
        compression: COMPRESSION_NONE,
        photometric: 1,
        fill_order: 1,
        samples_per_pixel: 1,
        planar_config: 1,
        predictor: 1,
        sample_format: vec![1],
        new_subfile_type: 0,
        tile_width: None,
        tile_height: None,
        sub_ifd_offsets: Vec::new(),
    };

    ifd.width = ifd.tag_u64_reader(reader, TAG_IMAGE_WIDTH)?.unwrap_or(0) as u32;
    ifd.height = ifd.tag_u64_reader(reader, TAG_IMAGE_LENGTH)?.unwrap_or(0) as u32;
    let bps: Vec<u16> = ifd
        .tag_u64_vec_reader(reader, TAG_BITS_PER_SAMPLE, MAX_CHANNELS)?
        .into_iter()
        .filter_map(|v| u16::try_from(v).ok())
        .collect();
    if !bps.is_empty() {
        ifd.bits_per_sample = bps;
    }
    ifd.compression = ifd
        .tag_u64_reader(reader, TAG_COMPRESSION)?
        .unwrap_or(u64::from(COMPRESSION_NONE)) as u16;
    ifd.photometric = ifd.tag_u64_reader(reader, TAG_PHOTOMETRIC)?.unwrap_or(1) as u16;
    ifd.fill_order = ifd.tag_u64_reader(reader, TAG_FILL_ORDER)?.unwrap_or(1) as u16;
    ifd.samples_per_pixel = ifd
        .tag_u64_reader(reader, TAG_SAMPLES_PER_PIXEL)?
        .unwrap_or(1) as u16;
    ifd.planar_config = ifd
        .tag_u64_reader(reader, TAG_PLANAR_CONFIGURATION)?
        .unwrap_or(1) as u16;
    ifd.predictor = ifd.tag_u64_reader(reader, TAG_PREDICTOR)?.unwrap_or(1) as u16;
    let sf: Vec<u16> = ifd
        .tag_u64_vec_reader(reader, TAG_SAMPLE_FORMAT, MAX_CHANNELS)?
        .into_iter()
        .filter_map(|v| u16::try_from(v).ok())
        .collect();
    if !sf.is_empty() {
        ifd.sample_format = sf;
    }
    ifd.new_subfile_type = ifd
        .tag_u64_reader(reader, TAG_NEW_SUBFILE_TYPE)?
        .unwrap_or(0) as u32;
    ifd.tile_width = ifd
        .tag_u64_reader(reader, TAG_TILE_WIDTH)?
        .map(|v| v as u32);
    ifd.tile_height = ifd
        .tag_u64_reader(reader, TAG_TILE_LENGTH)?
        .map(|v| v as u32);
    ifd.sub_ifd_offsets = ifd.tag_u64_vec_reader(reader, TAG_SUB_IFDS, MAX_SUB_IFDS)?;

    Ok((ifd, next_ifd))
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum TiffSampleEncoding {
    Bilevel1,
    U8,
    I8,
    U12,
    U16,
    I16,
    U32,
    I32,
    F16,
    F32,
    F64,
}

impl TiffSampleEncoding {
    fn pixel_type(self) -> PixelType {
        match self {
            Self::Bilevel1 | Self::U8 => PixelType::U8,
            Self::U12 => PixelType::U12,
            Self::U16 => PixelType::U16,
            Self::I8 | Self::I16 => PixelType::I16,
            Self::F16 => PixelType::F16,
            Self::U32 | Self::I32 | Self::F32 => PixelType::F32,
            Self::F64 => PixelType::F64,
        }
    }

    fn effective_bit_depth(self) -> u8 {
        match self {
            Self::Bilevel1 => 1,
            Self::I8 => 8,
            Self::U32 | Self::I32 => 32,
            other => other.pixel_type().default_effective_bit_depth(),
        }
    }

    fn source_dtype_label(self) -> Option<&'static str> {
        match self {
            Self::Bilevel1 => Some("bilevel_1bit"),
            Self::U32 => Some("uint32"),
            Self::I32 => Some("int32"),
            _ => None,
        }
    }
}

impl TiffIfd {
    pub fn has_tag(&self, tag: u16) -> bool {
        self.tags.contains_key(&tag)
    }

    pub fn tag_raw_bytes<'a>(&'a self, bytes: &'a [u8], tag: u16) -> Option<&'a [u8]> {
        let entry = self.tags.get(&tag)?;
        match &entry.storage {
            TagStorage::Inline(buf, len) => Some(&buf[..*len]),
            TagStorage::Slice(off, len) => {
                if *len == 0 && entry.count > 0 {
                    return None;
                }
                let off_usize = usize::try_from(*off).ok()?;
                let len_usize = usize::try_from(*len).ok()?;
                bytes.get(off_usize..off_usize.checked_add(len_usize)?)
            }
        }
    }

    pub fn tag_raw_bytes_reader<R: Read + Seek>(
        &self,
        reader: &mut R,
        tag: u16,
        max_bytes: usize,
    ) -> Result<Option<Vec<u8>>, CodecError> {
        let Some(entry) = self.tags.get(&tag) else {
            return Ok(None);
        };
        match &entry.storage {
            TagStorage::Inline(buf, len) => {
                let take = (*len).min(max_bytes);
                Ok(Some(buf[..take].to_vec()))
            }
            TagStorage::Slice(off, len) => {
                if *len == 0 && entry.count > 0 {
                    return Ok(None);
                }
                let take = (*len).min(max_bytes as u64) as usize;
                let mut out = vec![0u8; take];
                if take > 0 {
                    reader.seek(SeekFrom::Start(*off))?;
                    reader.read_exact(&mut out)?;
                }
                Ok(Some(out))
            }
        }
    }

    pub fn tag_ascii(&self, bytes: &[u8], tag: u16) -> Option<String> {
        let raw = self.tag_raw_bytes(bytes, tag)?;
        let trimmed = match raw.iter().position(|&b| b == 0) {
            Some(nul) => &raw[..nul],
            None => raw,
        };
        Some(String::from_utf8_lossy(trimmed).into_owned())
    }

    pub fn tag_ascii_reader<R: Read + Seek>(
        &self,
        reader: &mut R,
        tag: u16,
        max_bytes: usize,
    ) -> Result<Option<String>, CodecError> {
        let Some(raw) = self.tag_raw_bytes_reader(reader, tag, max_bytes)? else {
            return Ok(None);
        };
        let trimmed = match raw.iter().position(|&b| b == 0) {
            Some(nul) => &raw[..nul],
            None => raw.as_slice(),
        };
        Ok(Some(String::from_utf8_lossy(trimmed).into_owned()))
    }

    fn decode_tag_u64_slice(&self, field_type: u16, raw: &[u8], max_elems: usize) -> Vec<u64> {
        if max_elems == 0 {
            return Vec::new();
        }
        let r = EndianReader::new(raw, self.little_endian);
        let mut out = Vec::new();
        match field_type {
            TYPE_BYTE | TYPE_UNDEFINED => {
                let n = raw.len().min(max_elems);
                out.reserve(n);
                out.extend(raw[..n].iter().map(|&b| u64::from(b)));
            }
            TYPE_SHORT => {
                let n = (raw.len() / 2).min(max_elems);
                out.reserve(n);
                for i in 0..n {
                    if let Ok(v) = r.read_u16(i * 2) {
                        out.push(u64::from(v));
                    }
                }
            }
            TYPE_SSHORT => {
                let n = (raw.len() / 2).min(max_elems);
                out.reserve(n);
                for i in 0..n {
                    if let Ok(v) = r.read_u16(i * 2) {
                        let signed = v as i16;
                        if signed >= 0 {
                            out.push(signed as u64);
                        }
                    }
                }
            }
            TYPE_LONG | TYPE_IFD => {
                let n = (raw.len() / 4).min(max_elems);
                out.reserve(n);
                for i in 0..n {
                    if let Ok(v) = r.read_u32(i * 4) {
                        out.push(u64::from(v));
                    }
                }
            }
            TYPE_SLONG => {
                let n = (raw.len() / 4).min(max_elems);
                out.reserve(n);
                for i in 0..n {
                    if let Ok(v) = r.read_u32(i * 4) {
                        let signed = v as i32;
                        if signed >= 0 {
                            out.push(signed as u64);
                        }
                    }
                }
            }
            TYPE_LONG8 | TYPE_IFD8 => {
                let n = (raw.len() / 8).min(max_elems);
                out.reserve(n);
                for i in 0..n {
                    if let Ok(v) = r.read_u64(i * 8) {
                        out.push(v);
                    }
                }
            }
            _ => {}
        }
        out
    }

    pub fn tag_u64_vec_bounded(&self, bytes: &[u8], tag: u16, max_elems: usize) -> Vec<u64> {
        let Some(entry) = self.tags.get(&tag) else {
            return Vec::new();
        };
        let Some(raw) = self.tag_raw_bytes(bytes, tag) else {
            return Vec::new();
        };
        self.decode_tag_u64_slice(entry.field_type, raw, max_elems)
    }

    pub fn tag_u64_vec(&self, bytes: &[u8], tag: u16) -> Vec<u64> {
        self.tag_u64_vec_bounded(bytes, tag, usize::MAX)
    }

    pub fn tag_u64_at(&self, bytes: &[u8], tag: u16, index: usize) -> Option<u64> {
        let entry = self.tags.get(&tag)?;
        let elem_size = field_type_size(entry.field_type)?;
        let raw = self.tag_raw_bytes(bytes, tag)?;
        let start = index.checked_mul(elem_size)?;
        let end = start.checked_add(elem_size)?;
        let slice = raw.get(start..end)?;
        self.decode_tag_u64_slice(entry.field_type, slice, 1)
            .into_iter()
            .next()
    }

    pub fn tag_u64_vec_reader<R: Read + Seek>(
        &self,
        reader: &mut R,
        tag: u16,
        max_elems: usize,
    ) -> Result<Vec<u64>, CodecError> {
        let Some(entry) = self.tags.get(&tag) else {
            return Ok(Vec::new());
        };
        let Some(elem_size) = field_type_size(entry.field_type) else {
            return Ok(Vec::new());
        };
        let max_bytes = max_elems.saturating_mul(elem_size);
        let Some(raw) = self.tag_raw_bytes_reader(reader, tag, max_bytes)? else {
            return Ok(Vec::new());
        };
        Ok(self.decode_tag_u64_slice(entry.field_type, &raw, max_elems))
    }

    pub fn tag_u64_reader<R: Read + Seek>(
        &self,
        reader: &mut R,
        tag: u16,
    ) -> Result<Option<u64>, CodecError> {
        Ok(self.tag_u64_vec_reader(reader, tag, 1)?.into_iter().next())
    }

    /// Seek-read a contiguous subrange `[start_index .. start_index + count)` of an integer tag
    /// directly from disk in a single seek+read without loading the whole tag array.
    pub fn tag_u64_range_reader<R: Read + Seek>(
        &self,
        reader: &mut R,
        tag: u16,
        start_index: usize,
        count: usize,
    ) -> Result<Vec<u64>, CodecError> {
        if count == 0 {
            return Ok(Vec::new());
        }
        let Some(entry) = self.tags.get(&tag) else {
            return Ok(Vec::new());
        };
        let Some(elem_size) = field_type_size(entry.field_type) else {
            return Ok(Vec::new());
        };
        let byte_start = (start_index as u64)
            .checked_mul(elem_size as u64)
            .ok_or(CodecError::OutOfBounds)?;
        let byte_len = (count as u64)
            .checked_mul(elem_size as u64)
            .ok_or(CodecError::OutOfBounds)?;
        match &entry.storage {
            TagStorage::Inline(buf, len) => {
                let s = usize::try_from(byte_start).map_err(|_| CodecError::OutOfBounds)?;
                let l = usize::try_from(byte_len).map_err(|_| CodecError::OutOfBounds)?;
                let e = s.checked_add(l).ok_or(CodecError::OutOfBounds)?;
                if e > *len {
                    return Err(CodecError::OutOfBounds);
                }
                Ok(self.decode_tag_u64_slice(entry.field_type, &buf[s..e], count))
            }
            TagStorage::Slice(off, len) => {
                if *len == 0 && entry.count > 0 {
                    return Err(CodecError::OutOfBounds);
                }
                let end_in_tag = byte_start
                    .checked_add(byte_len)
                    .ok_or(CodecError::OutOfBounds)?;
                if end_in_tag > *len {
                    return Err(CodecError::OutOfBounds);
                }
                let seek_off = off.checked_add(byte_start).ok_or(CodecError::OutOfBounds)?;
                let read_len = usize::try_from(byte_len).map_err(|_| CodecError::OutOfBounds)?;
                if read_len > MAX_DECODED_IMAGE_BYTES {
                    return Err(CodecError::OutOfBounds);
                }
                let mut raw = vec![0u8; read_len];
                reader.seek(SeekFrom::Start(seek_off))?;
                reader.read_exact(&mut raw)?;
                Ok(self.decode_tag_u64_slice(entry.field_type, &raw, count))
            }
        }
    }

    pub fn tag_u64(&self, bytes: &[u8], tag: u16) -> Option<u64> {
        self.tag_u64_vec_bounded(bytes, tag, 1).into_iter().next()
    }

    pub fn tag_u32_vec(&self, bytes: &[u8], tag: u16) -> Vec<u32> {
        self.tag_u64_vec(bytes, tag)
            .into_iter()
            .filter_map(|v| u32::try_from(v).ok())
            .collect()
    }

    pub fn tag_u16_vec_bounded(&self, bytes: &[u8], tag: u16, max_elems: usize) -> Vec<u16> {
        self.tag_u64_vec_bounded(bytes, tag, max_elems)
            .into_iter()
            .filter_map(|v| u16::try_from(v).ok())
            .collect()
    }

    pub fn tag_u16_vec(&self, bytes: &[u8], tag: u16) -> Vec<u16> {
        self.tag_u64_vec(bytes, tag)
            .into_iter()
            .filter_map(|v| u16::try_from(v).ok())
            .collect()
    }

    pub fn tag_rational(&self, bytes: &[u8], tag: u16) -> Option<(u32, u32)> {
        self.decode_tag_rational(tag, self.tag_raw_bytes(bytes, tag)?)
    }

    fn decode_tag_rational(&self, tag: u16, raw: &[u8]) -> Option<(u32, u32)> {
        let entry = self.tags.get(&tag)?;
        if entry.field_type != TYPE_RATIONAL && entry.field_type != TYPE_SRATIONAL {
            return None;
        }
        if raw.len() < 8 {
            return None;
        }
        let r = EndianReader::new(raw, self.little_endian);
        let num = r.read_u32(0).ok()?;
        let den = r.read_u32(4).ok()?;
        Some((num, den))
    }

    /// Decode the first scalar value of a numeric TIFF tag as `f64`
    /// (supports `FLOAT`, `DOUBLE`, `RATIONAL`, `SRATIONAL`, `SHORT`, `SSHORT`, `LONG`, `SLONG`).
    pub fn tag_f64(&self, bytes: &[u8], tag: u16) -> Option<f64> {
        self.decode_tag_f64(tag, self.tag_raw_bytes(bytes, tag)?)
    }

    pub(crate) fn decode_tag_f64(&self, tag: u16, raw: &[u8]) -> Option<f64> {
        let entry = self.tags.get(&tag)?;
        let r = EndianReader::new(raw, self.little_endian);
        match entry.field_type {
            TYPE_FLOAT if raw.len() >= 4 => Some(f64::from(f32::from_bits(r.read_u32(0).ok()?))),
            TYPE_DOUBLE if raw.len() >= 8 => Some(f64::from_bits(r.read_u64(0).ok()?)),
            TYPE_RATIONAL if raw.len() >= 8 => {
                let num = r.read_u32(0).ok()?;
                let den = r.read_u32(4).ok()?;
                if den == 0 {
                    None
                } else {
                    Some(f64::from(num) / f64::from(den))
                }
            }
            TYPE_SRATIONAL if raw.len() >= 8 => {
                let num = r.read_u32(0).ok()? as i32;
                let den = r.read_u32(4).ok()? as i32;
                if den == 0 {
                    None
                } else {
                    Some(f64::from(num) / f64::from(den))
                }
            }
            TYPE_SHORT if raw.len() >= 2 => Some(f64::from(r.read_u16(0).ok()?)),
            TYPE_SSHORT if raw.len() >= 2 => Some(f64::from(r.read_u16(0).ok()? as i16)),
            TYPE_LONG if raw.len() >= 4 => Some(f64::from(r.read_u32(0).ok()?)),
            TYPE_SLONG if raw.len() >= 4 => Some(f64::from(r.read_u32(0).ok()? as i32)),
            _ => None,
        }
    }

    pub fn primary_bits_per_sample(&self) -> u16 {
        self.bits_per_sample.first().copied().unwrap_or(8)
    }

    pub fn primary_sample_format(&self) -> u16 {
        self.sample_format.first().copied().unwrap_or(1)
    }

    /// Returns `true` when the IFD encodes signed 8-bit integer samples (`SampleFormat=2, BitsPerSample=8`).
    pub fn is_signed_8bit(&self) -> bool {
        self.primary_sample_format() == 2 && self.primary_bits_per_sample() == 8
    }

    fn sample_encoding(&self) -> Result<TiffSampleEncoding, CodecError> {
        let bps = self.primary_bits_per_sample();
        let sf = self.primary_sample_format();
        match (sf, bps) {
            (1, 1) => Ok(TiffSampleEncoding::Bilevel1),
            (1, 8) => Ok(TiffSampleEncoding::U8),
            (2, 8) => Ok(TiffSampleEncoding::I8),
            (1, 12) => Ok(TiffSampleEncoding::U12),
            (1, 16) => Ok(TiffSampleEncoding::U16),
            (2, 16) => Ok(TiffSampleEncoding::I16),
            (1, 32) => Ok(TiffSampleEncoding::U32),
            (2, 32) => Ok(TiffSampleEncoding::I32),
            (3, 16) => Ok(TiffSampleEncoding::F16),
            (3, 32) => Ok(TiffSampleEncoding::F32),
            (3, 64) => Ok(TiffSampleEncoding::F64),
            _ => Err(CodecError::UnsupportedFormat(format!(
                "Unsupported TIFF pixel format (SampleFormat={sf}, BitsPerSample={bps})"
            ))),
        }
    }

    pub fn pixel_type(&self) -> Result<PixelType, CodecError> {
        Ok(self.sample_encoding()?.pixel_type())
    }

    pub(crate) fn effective_bit_depth(&self) -> Result<u8, CodecError> {
        Ok(self.sample_encoding()?.effective_bit_depth())
    }

    pub fn is_tiled(&self) -> bool {
        self.tile_width.is_some() && self.tile_height.is_some() && self.has_tag(TAG_TILE_OFFSETS)
    }

    pub fn calibration_from_resolution(&self, bytes: &[u8]) -> PhysicalCalibration {
        calibration_from_resolution_tags(
            self.tag_u64(bytes, TAG_RESOLUTION_UNIT),
            self.tag_rational(bytes, TAG_X_RESOLUTION),
            self.tag_rational(bytes, TAG_Y_RESOLUTION),
        )
    }

    /// Read a strip/tile offset or byte-count table holding at most `expected` entries.
    ///
    /// The field type is validated and the entry count capped before the table is expanded, so
    /// an inflated tag count cannot force an allocation larger than the image layout needs.
    fn chunk_table(&self, bytes: &[u8], tag: u16, expected: usize) -> Result<Vec<u64>, CodecError> {
        self.check_chunk_table(tag, expected)?;
        Ok(self.tag_u64_vec_bounded(bytes, tag, expected.max(1)))
    }

    fn chunk_table_reader<R: Read + Seek>(
        &self,
        reader: &mut R,
        tag: u16,
        expected: usize,
    ) -> Result<Vec<u64>, CodecError> {
        self.check_chunk_table(tag, expected)?;
        self.tag_u64_vec_reader(reader, tag, expected.max(1))
    }

    fn check_chunk_table(&self, tag: u16, expected: usize) -> Result<(), CodecError> {
        if expected > MAX_CHUNKS_PER_IFD {
            return Err(CodecError::OutOfBounds);
        }
        match self.tags.get(&tag).map(|entry| entry.field_type) {
            None | Some(TYPE_SHORT | TYPE_LONG | TYPE_IFD | TYPE_LONG8 | TYPE_IFD8) => Ok(()),
            Some(other) => Err(CodecError::MalformedHeader(format!(
                "TIFF tag {tag} has field type {other}, which cannot hold strip or tile addresses"
            ))),
        }
    }
}

fn calibration_from_resolution_tags(
    unit_tag: Option<u64>,
    x_resolution: Option<(u32, u32)>,
    y_resolution: Option<(u32, u32)>,
) -> PhysicalCalibration {
    let to_f64 = |(n, d): (u32, u32)| (n > 0 && d > 0).then(|| f64::from(n) / f64::from(d));
    let x_res = x_resolution.and_then(to_f64);
    let y_res = y_resolution.and_then(to_f64);

    if x_res.is_none() && y_res.is_none() {
        return PhysicalCalibration {
            size_x: None,
            size_y: None,
            size_z: None,
            unit: "px".to_string(),
            time_increment_s: None,
            source: "uncalibrated".to_string(),
        };
    }

    // Per TIFF 6.0 §8, ResolutionUnit defaults to 2 (inch) when omitted, while explicit
    // ResolutionUnit = 1 denotes "no absolute unit of measurement" (uncalibrated).
    match unit_tag.unwrap_or(2) {
        // Inch -> 25400 µm / px_per_inch
        2 => PhysicalCalibration {
            size_x: x_res.map(|r| 25_400.0 / r),
            size_y: y_res.map(|r| 25_400.0 / r),
            size_z: None,
            unit: "µm".to_string(),
            time_increment_s: None,
            source: "tiff_resolution_inch".to_string(),
        },
        // Centimeter -> 10000 µm / px_per_cm
        3 => PhysicalCalibration {
            size_x: x_res.map(|r| 10_000.0 / r),
            size_y: y_res.map(|r| 10_000.0 / r),
            size_z: None,
            unit: "µm".to_string(),
            time_increment_s: None,
            source: "tiff_resolution_cm".to_string(),
        },
        _ => PhysicalCalibration {
            size_x: None,
            size_y: None,
            size_z: None,
            unit: "px".to_string(),
            time_increment_s: None,
            source: "tiff_resolution_none".to_string(),
        },
    }
}

/// Micrometres per pixel along X, or `None` when the calibration is not in a physical unit.
///
/// `ResolutionUnit = 1` yields a bare ratio with unit `"px"`, which must never be reported as µm.
pub(crate) fn physical_um_per_px(calibration: &PhysicalCalibration) -> Option<f64> {
    calibration.size_x.filter(|_| calibration.unit == "µm")
}

/// Where a TIFF-family decoder reads tags and pixels from, so whole-slide decoders can share one
/// implementation between in-memory bytes and seek-based reads of very large files.
pub(crate) trait TiffSource {
    fn ascii(&mut self, ifd: &TiffIfd, tag: u16) -> Result<Option<String>, CodecError>;
    fn number(&mut self, ifd: &TiffIfd, tag: u16) -> Result<Option<f64>, CodecError>;
    fn calibration(&mut self, ifd: &TiffIfd) -> Result<PhysicalCalibration, CodecError>;
    fn plane(
        &mut self,
        ifd: &TiffIfd,
        z: usize,
        label: Option<String>,
    ) -> Result<ImagePlane, CodecError>;
}

pub(crate) struct TiffBytesSource<'a>(pub &'a [u8]);

impl TiffSource for TiffBytesSource<'_> {
    fn ascii(&mut self, ifd: &TiffIfd, tag: u16) -> Result<Option<String>, CodecError> {
        Ok(ifd.tag_ascii(self.0, tag))
    }

    fn number(&mut self, ifd: &TiffIfd, tag: u16) -> Result<Option<f64>, CodecError> {
        Ok(ifd.tag_f64(self.0, tag))
    }

    fn calibration(&mut self, ifd: &TiffIfd) -> Result<PhysicalCalibration, CodecError> {
        Ok(ifd.calibration_from_resolution(self.0))
    }

    fn plane(
        &mut self,
        ifd: &TiffIfd,
        z: usize,
        label: Option<String>,
    ) -> Result<ImagePlane, CodecError> {
        decode_ifd_plane(self.0, ifd, 0, z, 0, label)
    }
}

#[cfg(not(target_arch = "wasm32"))]
pub(crate) struct TiffReaderSource<'a, R> {
    pub reader: &'a mut R,
    pub file_len: u64,
}

#[cfg(not(target_arch = "wasm32"))]
impl<R: Read + Seek> TiffSource for TiffReaderSource<'_, R> {
    fn ascii(&mut self, ifd: &TiffIfd, tag: u16) -> Result<Option<String>, CodecError> {
        ifd.tag_ascii_reader(self.reader, tag, MAX_SNIFF_DESC_BYTES)
    }

    fn number(&mut self, ifd: &TiffIfd, tag: u16) -> Result<Option<f64>, CodecError> {
        let raw = ifd.tag_raw_bytes_reader(self.reader, tag, 8)?;
        Ok(raw.and_then(|raw| ifd.decode_tag_f64(tag, &raw)))
    }

    fn calibration(&mut self, ifd: &TiffIfd) -> Result<PhysicalCalibration, CodecError> {
        let unit = ifd.tag_u64_reader(self.reader, TAG_RESOLUTION_UNIT)?;
        let mut rational = |tag| -> Result<Option<(u32, u32)>, CodecError> {
            let raw = ifd.tag_raw_bytes_reader(self.reader, tag, 8)?;
            Ok(raw.and_then(|raw| ifd.decode_tag_rational(tag, &raw)))
        };
        let x = rational(TAG_X_RESOLUTION)?;
        let y = rational(TAG_Y_RESOLUTION)?;
        Ok(calibration_from_resolution_tags(unit, x, y))
    }

    fn plane(
        &mut self,
        ifd: &TiffIfd,
        z: usize,
        label: Option<String>,
    ) -> Result<ImagePlane, CodecError> {
        decode_ifd_plane_reader(self.reader, self.file_len, ifd, 0, z, 0, label)
    }
}

impl TiffDocument {
    pub fn parse(bytes: &[u8]) -> Result<Self, CodecError> {
        let (little_endian, is_bigtiff, first_ifd) = parse_header(bytes)?;
        let mut ifds = Vec::new();
        let mut sub_ifds = BTreeMap::new();
        let mut budget = IfdParseBudget::default();
        let mut next = first_ifd;

        while next != 0 {
            if budget.visited_offsets.contains(&next) || ifds.len() >= MAX_IFDS {
                break;
            }
            let (ifd, following) =
                parse_single_ifd_budgeted(bytes, little_endian, is_bigtiff, next, &mut budget)?;
            let idx = ifds.len();
            if !ifd.sub_ifd_offsets.is_empty() {
                let mut children = Vec::new();
                for &sub_off in &ifd.sub_ifd_offsets {
                    if children.len() >= MAX_SUB_IFDS {
                        break;
                    }
                    let mut sub_next = sub_off;
                    while sub_next != 0
                        && !budget.visited_offsets.contains(&sub_next)
                        && children.len() < MAX_SUB_IFDS
                    {
                        match parse_single_ifd_budgeted(
                            bytes,
                            little_endian,
                            is_bigtiff,
                            sub_next,
                            &mut budget,
                        ) {
                            Ok((sub_ifd, sn)) => {
                                children.push(sub_ifd);
                                sub_next = sn;
                            }
                            Err(_) => break,
                        }
                    }
                }
                if !children.is_empty() {
                    sub_ifds.insert(idx, children);
                }
            }
            ifds.push(ifd);
            next = following;
        }

        if ifds.is_empty() {
            return Err(CodecError::MalformedHeader(
                "TIFF contains zero IFDs".to_string(),
            ));
        }

        Ok(Self {
            little_endian,
            is_bigtiff,
            ifds,
            sub_ifds,
        })
    }

    /// Seek-based TIFF/BigTIFF document parser reading ONLY IFD headers and small metadata tags
    /// from `reader` without loading multi-GB pixel payloads into RAM.
    pub fn parse_reader<R: Read + Seek>(reader: &mut R) -> Result<(Self, u64), CodecError> {
        let file_len = reader.seek(SeekFrom::End(0))?;
        reader.seek(SeekFrom::Start(0))?;
        let mut hdr = [0u8; 16];
        let n = reader.read(&mut hdr)?;
        if n < 8 {
            return Err(CodecError::InvalidMagic);
        }
        let (little_endian, is_bigtiff, first_ifd) = parse_header(&hdr[..n])?;

        let mut ifds = Vec::new();
        let mut sub_ifds = BTreeMap::new();
        let mut budget = IfdParseBudget::default();
        let mut next = first_ifd;

        while next != 0 {
            if budget.visited_offsets.contains(&next) || ifds.len() >= MAX_IFDS {
                break;
            }
            let (ifd, following) = parse_single_ifd_reader(
                reader,
                file_len,
                little_endian,
                is_bigtiff,
                next,
                &mut budget,
            )?;
            let idx = ifds.len();
            if !ifd.sub_ifd_offsets.is_empty() {
                let mut children = Vec::new();
                for &sub_off in &ifd.sub_ifd_offsets {
                    if children.len() >= MAX_SUB_IFDS {
                        break;
                    }
                    let mut sub_next = sub_off;
                    while sub_next != 0
                        && !budget.visited_offsets.contains(&sub_next)
                        && children.len() < MAX_SUB_IFDS
                    {
                        match parse_single_ifd_reader(
                            reader,
                            file_len,
                            little_endian,
                            is_bigtiff,
                            sub_next,
                            &mut budget,
                        ) {
                            Ok((sub_ifd, sn)) => {
                                children.push(sub_ifd);
                                sub_next = sn;
                            }
                            Err(_) => break,
                        }
                    }
                }
                if !children.is_empty() {
                    sub_ifds.insert(idx, children);
                }
            }
            ifds.push(ifd);
            next = following;
        }

        if ifds.is_empty() {
            return Err(CodecError::MalformedHeader(
                "TIFF contains zero IFDs".to_string(),
            ));
        }

        Ok((
            Self {
                little_endian,
                is_bigtiff,
                ifds,
                sub_ifds,
            },
            file_len,
        ))
    }

    pub fn inspect_pyramid_levels(&self) -> Vec<PyramidLevelMeta> {
        let mut levels = Vec::new();
        if let Some(base) = self.ifds.first() {
            levels.push(PyramidLevelMeta {
                level: 0,
                width: base.width,
                height: base.height,
                tile_width: base.tile_width,
                tile_height: base.tile_height,
                ifd_index: Some(0),
            });

            // 1. Bio-Formats 6+ / OME-TIFF pyramidal SubIFDs under IFD 0
            if let Some(subs) = self.sub_ifds.get(&0) {
                for sub in subs {
                    let level = levels.len();
                    levels.push(PyramidLevelMeta {
                        level,
                        width: sub.width,
                        height: sub.height,
                        tile_width: sub.tile_width,
                        tile_height: sub.tile_height,
                        ifd_index: None,
                    });
                }
                return levels;
            }

            // 2. Legacy pyramidal TIFFs using NewSubfileType bit 0 (reduced resolution)
            for (idx, ifd) in self.ifds.iter().enumerate().skip(1) {
                if (ifd.new_subfile_type & 1) != 0 && ifd.width < base.width {
                    let level = levels.len();
                    levels.push(PyramidLevelMeta {
                        level,
                        width: ifd.width,
                        height: ifd.height,
                        tile_width: ifd.tile_width,
                        tile_height: ifd.tile_height,
                        ifd_index: Some(idx),
                    });
                }
            }
        }
        levels
    }
}

fn header_only_ifd0_info(is_bigtiff: bool, little_endian: bool) -> TiffIfd0Info {
    TiffIfd0Info {
        is_bigtiff,
        is_little_endian: little_endian,
        width: 0,
        height: 0,
        bits_per_sample: 8,
        samples_per_pixel: 1,
        sample_format: 1,
        compression: COMPRESSION_NONE,
        image_description: None,
        has_md_file_tag: false,
        has_ij_metadata: false,
        has_cz_lsminfo: false,
        has_ndpi_tags: false,
    }
}

/// Fast IFD0 inspector used by `sniff_format` to classify TIFF/BigTIFF variants.
pub fn inspect_tiff_ifd0(bytes: &[u8]) -> Result<TiffIfd0Info, CodecError> {
    let (little_endian, is_bigtiff, first_ifd) = parse_header(bytes)?;
    if first_ifd == 0 {
        return Err(CodecError::MalformedHeader(
            "Invalid IFD0 offset".to_string(),
        ));
    }
    let Ok(first_off) = usize::try_from(first_ifd) else {
        return Ok(header_only_ifd0_info(is_bigtiff, little_endian));
    };
    if first_off >= bytes.len() {
        // Header magic is valid TIFF/BigTIFF, but IFD0 lies beyond a truncated sniff prefix.
        return Ok(header_only_ifd0_info(is_bigtiff, little_endian));
    }

    let mut budget = IfdParseBudget::default();
    let Ok((ifd0, _)) =
        parse_single_ifd_budgeted(bytes, little_endian, is_bigtiff, first_ifd, &mut budget)
    else {
        // IFD0 straddles the end of a truncated sniff buffer; preserve TIFF/BigTIFF identity.
        return Ok(header_only_ifd0_info(is_bigtiff, little_endian));
    };
    Ok(TiffIfd0Info {
        is_bigtiff,
        is_little_endian: little_endian,
        width: ifd0.width,
        height: ifd0.height,
        bits_per_sample: ifd0.primary_bits_per_sample(),
        samples_per_pixel: ifd0.samples_per_pixel,
        sample_format: ifd0.primary_sample_format(),
        compression: ifd0.compression,
        image_description: ifd0.tag_ascii(bytes, TAG_IMAGE_DESCRIPTION),
        has_md_file_tag: ifd0.has_tag(TAG_MD_FILE_TAG),
        has_ij_metadata: ifd0.has_tag(TAG_IJ_METADATA) || ifd0.has_tag(TAG_IJ_METADATA_BYTE_COUNTS),
        has_cz_lsminfo: ifd0.has_tag(TAG_CZ_LSMINFO),
        has_ndpi_tags: ifd0.has_tag(TAG_NDPI_FORMAT_FLAG) || ifd0.has_tag(TAG_NDPI_SOURCE_LENS),
    })
}

/// Seek-based IFD0 inspector for local files so >64 KB TIFF/BigTIFF files (e.g. Leica `.scn`,
/// OME-TIFF, Cytiva `.gel`, Akoya `.qptiff`) inspect IFD0 and `ImageDescription` directly
/// without loading multi-GB files into RAM.
pub fn inspect_tiff_ifd0_reader<R: Read + Seek>(
    reader: &mut R,
) -> Result<TiffIfd0Info, CodecError> {
    reader.seek(SeekFrom::Start(0))?;
    let mut hdr = [0u8; 16];
    let n = reader.read(&mut hdr)?;
    if n < 8 {
        return Err(CodecError::InvalidMagic);
    }
    let (little_endian, is_bigtiff, first_ifd) = parse_header(&hdr[..n])?;
    if first_ifd == 0 {
        return Err(CodecError::MalformedHeader(
            "Invalid IFD0 offset".to_string(),
        ));
    }
    let file_len = reader.seek(SeekFrom::End(0))?;
    if first_ifd >= file_len {
        return Ok(header_only_ifd0_info(is_bigtiff, little_endian));
    }

    reader.seek(SeekFrom::Start(first_ifd))?;
    let (entry_count, entry_size, inline_limit) = if is_bigtiff {
        let mut cnt_buf = [0u8; 8];
        if reader.read_exact(&mut cnt_buf).is_err() {
            return Ok(header_only_ifd0_info(is_bigtiff, little_endian));
        }
        let cnt = if little_endian {
            u64::from_le_bytes(cnt_buf)
        } else {
            u64::from_be_bytes(cnt_buf)
        };
        (cnt.min(4096) as usize, 20usize, 8usize)
    } else {
        let mut cnt_buf = [0u8; 2];
        if reader.read_exact(&mut cnt_buf).is_err() {
            return Ok(header_only_ifd0_info(is_bigtiff, little_endian));
        }
        let cnt = if little_endian {
            u16::from_le_bytes(cnt_buf)
        } else {
            u16::from_be_bytes(cnt_buf)
        };
        (usize::from(cnt), 12usize, 4usize)
    };

    let entries_bytes_len = entry_count
        .checked_mul(entry_size)
        .ok_or(CodecError::OutOfBounds)?;
    let mut entries_buf = vec![0u8; entries_bytes_len];
    if reader.read_exact(&mut entries_buf).is_err() {
        return Ok(header_only_ifd0_info(is_bigtiff, little_endian));
    }
    let er = EndianReader::new(&entries_buf, little_endian);

    let mut info = header_only_ifd0_info(is_bigtiff, little_endian);
    let mut desc_loc: Option<(u64, usize)> = None;
    let mut bps_loc: Option<(u16, u64)> = None;
    let mut sf_loc: Option<(u16, u64)> = None;

    for i in 0..entry_count {
        let pos = i * entry_size;
        let tag = er.read_u16(pos)?;
        let field_type = er.read_u16(pos + 2)?;
        let (count, val_pos) = if is_bigtiff {
            (er.read_u64(pos + 4)?, pos + 12)
        } else {
            (u64::from(er.read_u32(pos + 4)?), pos + 8)
        };
        let Some(elem_size) = field_type_size(field_type) else {
            continue;
        };
        let total_bytes = count.saturating_mul(elem_size as u64);
        let inline = total_bytes <= inline_limit as u64;
        let inline_u64 = || -> u64 {
            match field_type {
                TYPE_BYTE | TYPE_UNDEFINED => u64::from(entries_buf[val_pos]),
                TYPE_SHORT => er.read_u16(val_pos).map(u64::from).unwrap_or(0),
                TYPE_LONG | TYPE_IFD => er.read_u32(val_pos).map(u64::from).unwrap_or(0),
                TYPE_LONG8 | TYPE_IFD8 => er.read_u64(val_pos).unwrap_or(0),
                _ => 0,
            }
        };
        let data_off = || -> u64 {
            if is_bigtiff {
                er.read_u64(val_pos).unwrap_or(0)
            } else {
                u64::from(er.read_u32(val_pos).unwrap_or(0))
            }
        };

        match tag {
            TAG_IMAGE_WIDTH if inline => info.width = inline_u64() as u32,
            TAG_IMAGE_LENGTH if inline => info.height = inline_u64() as u32,
            TAG_COMPRESSION if inline => info.compression = inline_u64() as u16,
            TAG_SAMPLES_PER_PIXEL if inline => info.samples_per_pixel = inline_u64() as u16,
            TAG_BITS_PER_SAMPLE => {
                if inline {
                    info.bits_per_sample = inline_u64() as u16;
                } else {
                    bps_loc = Some((field_type, data_off()));
                }
            }
            TAG_SAMPLE_FORMAT => {
                if inline {
                    info.sample_format = inline_u64() as u16;
                } else {
                    sf_loc = Some((field_type, data_off()));
                }
            }
            TAG_IMAGE_DESCRIPTION => {
                // First-wins for duplicate Tag 270 (ImageDescription).
                if info.image_description.is_none() && desc_loc.is_none() {
                    if inline {
                        let len = total_bytes as usize;
                        let raw = &entries_buf[val_pos..val_pos + len];
                        let trimmed = match raw.iter().position(|&b| b == 0) {
                            Some(nul) => &raw[..nul],
                            None => raw,
                        };
                        info.image_description =
                            Some(String::from_utf8_lossy(trimmed).into_owned());
                    } else {
                        let len = total_bytes.min(MAX_SNIFF_DESC_BYTES as u64) as usize;
                        desc_loc = Some((data_off(), len));
                    }
                }
            }
            TAG_MD_FILE_TAG => info.has_md_file_tag = true,
            TAG_IJ_METADATA | TAG_IJ_METADATA_BYTE_COUNTS => info.has_ij_metadata = true,
            TAG_CZ_LSMINFO => info.has_cz_lsminfo = true,
            TAG_NDPI_FORMAT_FLAG | TAG_NDPI_SOURCE_LENS => info.has_ndpi_tags = true,
            _ => {}
        }
    }

    let read_first_u16 = |r: &mut R, ft: u16, off: u64| -> Option<u16> {
        if off >= file_len || ft != TYPE_SHORT {
            return None;
        }
        r.seek(SeekFrom::Start(off)).ok()?;
        let mut b = [0u8; 2];
        r.read_exact(&mut b).ok()?;
        Some(if little_endian {
            u16::from_le_bytes(b)
        } else {
            u16::from_be_bytes(b)
        })
    };
    if let Some((ft, off)) = bps_loc {
        if let Some(v) = read_first_u16(reader, ft, off) {
            info.bits_per_sample = v;
        }
    }
    if let Some((ft, off)) = sf_loc {
        if let Some(v) = read_first_u16(reader, ft, off) {
            info.sample_format = v;
        }
    }
    if let Some((off, len)) = desc_loc {
        if off < file_len && len > 0 {
            let readable = (file_len - off).min(len as u64) as usize;
            if reader.seek(SeekFrom::Start(off)).is_ok() {
                let mut buf = vec![0u8; readable];
                if reader.read_exact(&mut buf).is_ok() {
                    let trimmed = match buf.iter().position(|&b| b == 0) {
                        Some(nul) => &buf[..nul],
                        None => &buf,
                    };
                    info.image_description = Some(String::from_utf8_lossy(trimmed).into_owned());
                }
            }
        }
    }

    Ok(info)
}

/// Scan a JPEG header up to `SOS` (`0xFF 0xDA`) to check whether an explicit Adobe APP14
/// (`0xFF 0xEE`) or JFIF APP0 (`0xFF 0xE0`) colorspace marker is already present.
fn jpeg_has_explicit_colorspace_marker(payload: &[u8]) -> bool {
    if payload.len() < 4 || payload[0..2] != [0xFF, 0xD8] {
        return false;
    }
    let mut pos = 2usize;
    while pos + 4 <= payload.len() {
        if payload[pos] != 0xFF {
            pos += 1;
            continue;
        }
        while pos < payload.len() && payload[pos] == 0xFF {
            pos += 1;
        }
        if pos >= payload.len() {
            break;
        }
        let marker = payload[pos];
        pos += 1;
        // Standalone markers without length
        if marker == 0x00 || marker == 0xD8 || marker == 0xD9 || (0xD0..=0xD7).contains(&marker) {
            continue;
        }
        // Start of Scan: headers are over
        if marker == 0xDA {
            break;
        }
        if pos + 2 > payload.len() {
            break;
        }
        let seg_len = usize::from(u16::from_be_bytes([payload[pos], payload[pos + 1]]));
        if seg_len < 2 || pos + seg_len > payload.len() {
            break;
        }
        let body = &payload[pos + 2..pos + seg_len];
        // APP14 "Adobe" or APP0 "JFIF\0"
        if (marker == 0xEE && body.len() >= 5 && &body[..5] == b"Adobe")
            || (marker == 0xE0 && body.len() >= 5 && &body[..5] == b"JFIF\0")
        {
            return true;
        }
        pos += seg_len;
    }
    false
}

/// Decode raw JPEG bytes (optionally merging TIFF JPEGTables tag 347 and honoring TIFF
/// `PhotometricInterpretation` tag 262) via pure-Rust `zune-jpeg`.
///
/// Crucially, Aperio `.svs` and RGB-photometric TIFFs (`PhotometricInterpretation = 2`) frequently
/// store raw RGB JPEG tiles with component IDs `0,1,2` and no Adobe APP14 marker; without an
/// explicit APP14 RGB transform=0 marker, JPEG decoders assume YCbCr and turn white glass into
/// neon magenta and H&E tissue into lime green.
pub fn decode_jpeg_chunk_with_photometric_bounded(
    raw: &[u8],
    jpeg_tables: Option<&[u8]>,
    photometric: Option<u16>,
    max_output_bytes: usize,
) -> Result<Vec<u8>, CodecError> {
    let limit = max_output_bytes.min(MAX_DECODED_IMAGE_BYTES);
    let merged: Vec<u8>;
    let payload: &[u8] = if let Some(tables) = jpeg_tables {
        if tables.len() >= 4
            && tables[0..2] == [0xFF, 0xD8]
            && raw.len() >= 2
            && raw[0..2] == [0xFF, 0xD8]
        {
            let tables_end = if tables.len() >= 2 && tables[tables.len() - 2..] == [0xFF, 0xD9] {
                tables.len() - 2
            } else {
                tables.len()
            };
            merged = [&tables[..tables_end], &raw[2..]].concat();
            &merged
        } else {
            raw
        }
    } else {
        raw
    };

    // Inject Adobe APP14 transform=0 (RGB) when TIFF PhotometricInterpretation == 2 (RGB)
    // and the JPEG stream lacks an explicit APP14 or JFIF marker.
    const ADOBE_APP14_RGB: [u8; 16] = [
        0xFF, 0xEE, 0x00, 0x0E, b'A', b'd', b'o', b'b', b'e', 0x00, 0x64, 0x00, 0x00, 0x00, 0x00,
        0x00,
    ];
    let with_app14: Vec<u8>;
    let final_payload: &[u8] = if photometric == Some(2)
        && payload.len() >= 4
        && payload[0..2] == [0xFF, 0xD8]
        && !jpeg_has_explicit_colorspace_marker(payload)
    {
        with_app14 = [&payload[..2], &ADOBE_APP14_RGB, &payload[2..]].concat();
        &with_app14
    } else {
        payload
    };

    let options = zune_jpeg::zune_core::options::DecoderOptions::default()
        .set_max_width(65_536)
        .set_max_height(65_536);
    let mut decoder = zune_jpeg::JpegDecoder::new_with_options(Cursor::new(final_payload), options);
    decoder
        .decode_headers()
        .map_err(|e| CodecError::MalformedHeader(format!("JPEG header failed: {e}")))?;
    let (w, h) = decoder
        .dimensions()
        .ok_or_else(|| CodecError::MalformedHeader("JPEG missing dimensions".to_string()))?;
    let comps = decoder
        .output_colorspace()
        .map(|cs| cs.num_components())
        .or_else(|| decoder.input_colorspace().map(|cs| cs.num_components()))
        .unwrap_or(3)
        .max(1);
    let expected_bytes = w
        .checked_mul(h)
        .and_then(|px| px.checked_mul(comps))
        .ok_or(CodecError::OutOfBounds)?;
    if expected_bytes > limit {
        return Err(CodecError::OutOfBounds);
    }

    let decoded = decoder
        .decode()
        .map_err(|e| CodecError::MalformedHeader(format!("JPEG decode failed: {e}")))?;
    if decoded.len() > limit {
        return Err(CodecError::OutOfBounds);
    }
    Ok(decoded)
}

pub fn decode_jpeg_chunk_with_photometric(
    raw: &[u8],
    jpeg_tables: Option<&[u8]>,
    photometric: Option<u16>,
) -> Result<Vec<u8>, CodecError> {
    decode_jpeg_chunk_with_photometric_bounded(
        raw,
        jpeg_tables,
        photometric,
        MAX_DECODED_IMAGE_BYTES,
    )
}

/// Decode raw JPEG bytes (optionally merging TIFF JPEGTables tag 347) with an explicit output cap.
pub fn decode_jpeg_chunk_bounded(
    raw: &[u8],
    jpeg_tables: Option<&[u8]>,
    max_output_bytes: usize,
) -> Result<Vec<u8>, CodecError> {
    decode_jpeg_chunk_with_photometric_bounded(raw, jpeg_tables, None, max_output_bytes)
}

/// Decode raw JPEG bytes (optionally merging TIFF JPEGTables tag 347) via pure-Rust `zune-jpeg`.
pub fn decode_jpeg_chunk(raw: &[u8], jpeg_tables: Option<&[u8]>) -> Result<Vec<u8>, CodecError> {
    decode_jpeg_chunk_with_photometric_bounded(raw, jpeg_tables, None, MAX_DECODED_IMAGE_BYTES)
}

/// Decode a JPEG 2000 codestream or JP2 chunk via pure-Rust `hayro-jpeg2000`, enforcing header
/// dimension bounds BEFORE pixel decoding.
pub fn decode_jpeg2000_chunk_bounded(
    raw: &[u8],
    convert_ycbcr_to_rgb: bool,
    max_output_bytes: usize,
) -> Result<Vec<u8>, CodecError> {
    let limit = max_output_bytes.min(MAX_DECODED_IMAGE_BYTES);
    let settings = hayro_jpeg2000::DecodeSettings::default();
    let image = hayro_jpeg2000::Image::new(raw, &settings)
        .map_err(|e| CodecError::MalformedHeader(format!("JPEG 2000 header failed: {e:?}")))?;
    let w = usize::try_from(image.width()).map_err(|_| CodecError::OutOfBounds)?;
    let h = usize::try_from(image.height()).map_err(|_| CodecError::OutOfBounds)?;
    let comps = usize::from(image.color_space().num_channels())
        .saturating_add(usize::from(image.has_alpha()))
        .max(1);
    let expected_bytes = w
        .checked_mul(h)
        .and_then(|px| px.checked_mul(comps))
        .ok_or(CodecError::OutOfBounds)?;
    if expected_bytes > limit {
        return Err(CodecError::OutOfBounds);
    }

    let mut ctx = hayro_jpeg2000::DecoderContext::default();
    let decoded = image
        .decode(&mut ctx)
        .map_err(|e| CodecError::MalformedHeader(format!("JPEG 2000 decode failed: {e:?}")))?;
    let mut pixels = decoded
        .data_u8()
        .map_err(|e| CodecError::MalformedHeader(format!("JPEG 2000 output failed: {e:?}")))?;
    if pixels.len() > limit {
        return Err(CodecError::OutOfBounds);
    }

    // Raw codestream (FF 4F FF 51) in Aperio 33003 carries YCbCr samples without a JP2 Sycc box.
    // Note: hayro-jpeg2000 already converts 3-component raw codestreams with subsampled chroma (e.g. 4:2:0)
    // as Sycc; only apply YCbCr->RGB when chroma is not already subsampled (4:4:4 raw codestream).
    let is_raw_codestream = raw.len() >= 4 && raw[0..4] == [0xFF, 0x4F, 0xFF, 0x51];
    let hayro_already_converted_sycc = if is_raw_codestream && raw.len() >= 51 {
        // SIZ marker: Csiz at offset 40..42, followed by [Ssiz, XRsiz, YRsiz] per component
        let csiz = u16::from_be_bytes([raw[40], raw[41]]);
        if csiz == 3 {
            let y_sub = (raw[43], raw[44]);
            let cb_sub = (raw[46], raw[47]);
            let cr_sub = (raw[49], raw[50]);
            cb_sub == cr_sub && cb_sub != y_sub && cb_sub.0 >= y_sub.0 && cb_sub.1 >= y_sub.1
        } else {
            false
        }
    } else {
        false
    };
    if convert_ycbcr_to_rgb
        && is_raw_codestream
        && !hayro_already_converted_sycc
        && decoded.components().len() == 3
    {
        for px in pixels.chunks_exact_mut(3) {
            let y = f32::from(px[0]);
            let cb = f32::from(px[1]) - 128.0;
            let cr = f32::from(px[2]) - 128.0;
            let r = (y + 1.402 * cr).round().clamp(0.0, 255.0) as u8;
            let g = (y - 0.344_136 * cb - 0.714_136 * cr)
                .round()
                .clamp(0.0, 255.0) as u8;
            let b = (y + 1.772 * cb).round().clamp(0.0, 255.0) as u8;
            px[0] = r;
            px[1] = g;
            px[2] = b;
        }
    }

    Ok(pixels)
}

/// Decode a JPEG 2000 codestream or JP2 chunk via pure-Rust `hayro-jpeg2000`.
pub fn decode_jpeg2000_chunk(
    raw: &[u8],
    convert_ycbcr_to_rgb: bool,
) -> Result<Vec<u8>, CodecError> {
    decode_jpeg2000_chunk_bounded(raw, convert_ycbcr_to_rgb, MAX_DECODED_IMAGE_BYTES)
}

fn decode_packbits_bounded(raw: &[u8], max_output_bytes: usize) -> Result<Vec<u8>, CodecError> {
    let mut out = Vec::with_capacity(raw.len().min(max_output_bytes));
    let mut i = 0;
    while i < raw.len() {
        let header = raw[i] as i8;
        i += 1;
        if header >= 0 {
            let count = (header as usize) + 1;
            let end = i.saturating_add(count).min(raw.len());
            let slice = &raw[i..end];
            let new_len = out
                .len()
                .checked_add(slice.len())
                .ok_or(CodecError::OutOfBounds)?;
            if new_len > max_output_bytes {
                return Err(CodecError::OutOfBounds);
            }
            out.extend_from_slice(slice);
            i = end;
        } else if header != -128 {
            let count = (1i16 - i16::from(header)) as usize;
            if i < raw.len() {
                let val = raw[i];
                i += 1;
                let new_len = out
                    .len()
                    .checked_add(count)
                    .ok_or(CodecError::OutOfBounds)?;
                if new_len > max_output_bytes {
                    return Err(CodecError::OutOfBounds);
                }
                out.resize(new_len, val);
            }
        }
    }
    Ok(out)
}

/// Pure-Rust MSB-first TIFF LZW fallback supporting encoders that emit the final EOI code (257)
/// using the previous bit width right after hitting an early-change boundary (511/1023/2047).
fn decode_tiff_lzw_msb_with_early_eoi_quirk(
    raw: &[u8],
    max_output_bytes: usize,
) -> Result<Vec<u8>, CodecError> {
    const CLEAR: usize = 256;
    const EOI: usize = 257;
    const MAX_TABLE: usize = 4096;

    let total_bits = raw.len().saturating_mul(8);
    let mut bitpos = 0usize;
    let read_code = |bitpos: &mut usize, width: usize| -> Option<usize> {
        if *bitpos + width > total_bits {
            return None;
        }
        let mut val = 0usize;
        for _ in 0..width {
            let byte = raw[*bitpos >> 3];
            let shift = 7 - (*bitpos & 7);
            val = (val << 1) | usize::from((byte >> shift) & 1);
            *bitpos += 1;
        }
        Some(val)
    };

    let mut prefix = vec![u16::MAX; MAX_TABLE];
    let mut suffix = vec![0u8; MAX_TABLE];
    let mut first_byte = vec![0u8; MAX_TABLE];
    for i in 0..256usize {
        suffix[i] = i as u8;
        first_byte[i] = i as u8;
    }

    let mut table_len = 258usize;
    let mut code_len = 9usize;
    let mut prev_code: Option<usize> = None;
    let mut out = Vec::new();
    let mut stack = Vec::with_capacity(64);

    while let Some(code) = read_code(&mut bitpos, code_len) {
        if code == CLEAR {
            table_len = 258;
            code_len = 9;
            prev_code = None;
            continue;
        }
        if code == EOI {
            return Ok(out);
        }

        if code > table_len {
            // Recognize the classic TIFF early-change writer quirk where EOI (257) is emitted
            // with (code_len - 1) bits right after reaching table_len = 2^(code_len - 1) - 1.
            // Accept:
            // - < 8 trailing bits after the (code_len - 1)-bit EOI (sub-byte padding, 0 or non-zero,
            //   since fewer than 8 bits cannot contain another 9..12-bit LZW code), or
            // - up to 32 zero trailing bits (word/dword-aligned strip padding).
            let is_boundary = code_len >= 10 && table_len == ((1usize << (code_len - 1)) - 1);
            if is_boundary && (code >> 1) == EOI {
                let eoi_end_bit = bitpos.saturating_sub(1);
                let trailing_bits = total_bits.saturating_sub(eoi_end_bit);
                if trailing_bits < 8 {
                    return Ok(out);
                }
                if (code & 1) == 0 && trailing_bits <= 32 {
                    let mut trailing_zero = true;
                    for b in bitpos..total_bits {
                        let bit = (raw[b >> 3] >> (7 - (b & 7))) & 1;
                        if bit != 0 {
                            trailing_zero = false;
                            break;
                        }
                    }
                    if trailing_zero {
                        return Ok(out);
                    }
                }
            }
            return Err(CodecError::MalformedHeader(
                "TIFF LZW decode failed: invalid code in LZW stream".to_string(),
            ));
        }

        stack.clear();
        let cur_first = if code < table_len {
            let mut cur = code;
            let mut steps = 0usize;
            while cur != usize::from(u16::MAX) {
                steps += 1;
                if steps > MAX_TABLE {
                    return Err(CodecError::MalformedHeader(
                        "TIFF LZW decode failed: corrupted dictionary chain".to_string(),
                    ));
                }
                stack.push(suffix[cur]);
                let p = prefix[cur];
                if p == u16::MAX {
                    break;
                }
                cur = usize::from(p);
            }
            first_byte[code]
        } else {
            let prev = prev_code.ok_or_else(|| {
                CodecError::MalformedHeader(
                    "TIFF LZW decode failed: invalid KwKwK code without previous entry".to_string(),
                )
            })?;
            let fb = first_byte[prev];
            stack.push(fb);
            let mut cur = prev;
            let mut steps = 0usize;
            while cur != usize::from(u16::MAX) {
                steps += 1;
                if steps > MAX_TABLE {
                    return Err(CodecError::MalformedHeader(
                        "TIFF LZW decode failed: corrupted dictionary chain".to_string(),
                    ));
                }
                stack.push(suffix[cur]);
                let p = prefix[cur];
                if p == u16::MAX {
                    break;
                }
                cur = usize::from(p);
            }
            fb
        };

        let new_len = out
            .len()
            .checked_add(stack.len())
            .ok_or(CodecError::OutOfBounds)?;
        if new_len > max_output_bytes {
            return Err(CodecError::OutOfBounds);
        }
        out.extend(stack.iter().rev().copied());

        if let Some(prev) = prev_code {
            if table_len < MAX_TABLE {
                prefix[table_len] = prev as u16;
                suffix[table_len] = cur_first;
                first_byte[table_len] = first_byte[prev];
                table_len += 1;
                if matches!(table_len, 511 | 1023 | 2047) {
                    code_len += 1;
                }
            }
        }
        prev_code = Some(code);
    }

    Ok(out)
}

fn decode_lzw_weezl_bounded(
    raw: &[u8],
    bit_order: weezl::BitOrder,
    tiff_size_switch: bool,
    max_output_bytes: usize,
) -> Result<(Vec<u8>, usize), CodecError> {
    let mut decoder = if tiff_size_switch {
        weezl::decode::Decoder::with_tiff_size_switch(bit_order, 8)
    } else {
        weezl::decode::Decoder::new(bit_order, 8)
    };
    let mut out = Vec::new();
    let mut scratch = vec![0u8; 8192];
    let mut input = raw;
    loop {
        let res = decoder.decode_bytes(input, &mut scratch);
        if res.consumed_out > 0 {
            let new_len = out
                .len()
                .checked_add(res.consumed_out)
                .ok_or(CodecError::OutOfBounds)?;
            if new_len > max_output_bytes {
                return Err(CodecError::OutOfBounds);
            }
            out.extend_from_slice(&scratch[..res.consumed_out]);
        }
        input = &input[res.consumed_in..];
        match res.status {
            Ok(weezl::LzwStatus::Done) => return Ok((out, input.len())),
            Ok(weezl::LzwStatus::NoProgress) => {
                if input.is_empty() {
                    return Ok((out, 0));
                }
                return Err(CodecError::MalformedHeader(
                    "TIFF LZW decode stalled".to_string(),
                ));
            }
            Ok(weezl::LzwStatus::Ok) => {
                if res.consumed_in == 0 && res.consumed_out == 0 {
                    return Ok((out, input.len()));
                }
            }
            Err(weezl::LzwError::InvalidCode)
                if tiff_size_switch && matches!(bit_order, weezl::BitOrder::Msb) =>
            {
                let v = decode_tiff_lzw_msb_with_early_eoi_quirk(raw, max_output_bytes)?;
                return Ok((v, 0));
            }
            Err(e) => {
                return Err(CodecError::MalformedHeader(format!(
                    "TIFF LZW decode failed: {e}"
                )));
            }
        }
    }
}

/// Bounded LZW decoder preventing OOM decompression bombs.
pub fn decode_lzw_bounded(
    raw: &[u8],
    tiff_size_switch: bool,
    max_output_bytes: usize,
) -> Result<Vec<u8>, CodecError> {
    decode_lzw_weezl_bounded(
        raw,
        weezl::BitOrder::Msb,
        tiff_size_switch,
        max_output_bytes,
    )
    .map(|(out, _)| out)
}

/// Bounded TIFF LZW decoder supporting standard TIFF 6.0 MSB early-change LZW (including the
/// early-EOI boundary quirk), legacy TIFF 5.0 LSB-first LZW (`0x00 0x01` CLEAR header), and
/// late-change MSB LZW fallback, while strictly preserving `max_output_bytes` bomb limits.
fn decode_tiff_lzw_chunk_bounded(
    raw: &[u8],
    max_output_bytes: usize,
) -> Result<Vec<u8>, CodecError> {
    // Legacy TIFF 5.0 old-style LZW (libtiff `LZWDecodeCompat`): LSB-first bit order starting
    // with 9-bit CLEAR (256) encoded as `raw[0] == 0x00 && (raw[1] & 0x01) == 0x01`.
    if raw.len() >= 2 && raw[0] == 0x00 && (raw[1] & 0x01) == 0x01 {
        match decode_lzw_weezl_bounded(raw, weezl::BitOrder::Lsb, false, max_output_bytes) {
            Ok((out, _)) => return Ok(out),
            Err(CodecError::OutOfBounds) => return Err(CodecError::OutOfBounds),
            Err(_) => {}
        }
    }

    match decode_lzw_bounded(raw, true, max_output_bytes) {
        Ok(out) => Ok(out),
        Err(CodecError::OutOfBounds) => Err(CodecError::OutOfBounds),
        Err(early_err) => {
            // Fall back to late-change MSB LZW (512/1024/2048 switches) only if the stream
            // consumes through to the end (<= 4 trailing alignment bytes), preventing a
            // mid-stream corrupt code at table_len==511 from being misread as a 9-bit EOI.
            match decode_lzw_weezl_bounded(raw, weezl::BitOrder::Msb, false, max_output_bytes) {
                Ok((out, trailing)) if trailing <= 4 => Ok(out),
                Err(CodecError::OutOfBounds) => Err(CodecError::OutOfBounds),
                _ => Err(early_err),
            }
        }
    }
}

/// Bounded Zstd decoder preventing OOM decompression bombs.
pub fn decode_zstd_bounded(raw: &[u8], max_output_bytes: usize) -> Result<Vec<u8>, CodecError> {
    let dec = ruzstd::decoding::StreamingDecoder::new(Cursor::new(raw))
        .map_err(|e| CodecError::MalformedHeader(format!("Zstd header error: {e}")))?;
    let mut out = Vec::new();
    let limit = (max_output_bytes as u64).saturating_add(1);
    dec.take(limit)
        .read_to_end(&mut out)
        .map_err(|e| CodecError::MalformedHeader(format!("Zstd decode error: {e}")))?;
    if out.len() > max_output_bytes {
        return Err(CodecError::OutOfBounds);
    }
    Ok(out)
}

pub fn decompress_chunk_bounded_with_photometric(
    compression: u16,
    raw: &[u8],
    jpeg_tables: Option<&[u8]>,
    max_output_bytes: usize,
    photometric: Option<u16>,
) -> Result<Vec<u8>, CodecError> {
    let limit = max_output_bytes.min(MAX_DECODED_IMAGE_BYTES);
    match compression {
        COMPRESSION_NONE => {
            if raw.len() > limit {
                return Err(CodecError::OutOfBounds);
            }
            Ok(raw.to_vec())
        }
        COMPRESSION_LZW => decode_tiff_lzw_chunk_bounded(raw, limit),
        COMPRESSION_DEFLATE | COMPRESSION_ADOBE_DEFLATE => {
            if let Ok(v) = miniz_oxide::inflate::decompress_to_vec_zlib_with_limit(raw, limit) {
                Ok(v)
            } else {
                // Bounded flate2 zlib fallback or raw deflate with limit
                let mut out = Vec::new();
                let z = flate2::read::ZlibDecoder::new(Cursor::new(raw));
                let cap = (limit as u64).saturating_add(1);
                if z.take(cap).read_to_end(&mut out).is_ok() {
                    if out.len() > limit {
                        return Err(CodecError::OutOfBounds);
                    }
                    Ok(out)
                } else {
                    miniz_oxide::inflate::decompress_to_vec_with_limit(raw, limit).map_err(|e| {
                        CodecError::MalformedHeader(format!("TIFF Deflate decode failed: {e:?}"))
                    })
                }
            }
        }
        COMPRESSION_PACKBITS => decode_packbits_bounded(raw, limit),
        COMPRESSION_JPEG => {
            decode_jpeg_chunk_with_photometric_bounded(raw, jpeg_tables, photometric, limit)
        }
        COMPRESSION_APERIO_J2K_YCBCR => decode_jpeg2000_chunk_bounded(raw, true, limit),
        COMPRESSION_APERIO_J2K_RGB => decode_jpeg2000_chunk_bounded(raw, false, limit),
        COMPRESSION_ZSTD => decode_zstd_bounded(raw, limit),
        other => Err(CodecError::UnsupportedCompression(other)),
    }
}

pub fn decompress_chunk_bounded(
    compression: u16,
    raw: &[u8],
    jpeg_tables: Option<&[u8]>,
    max_output_bytes: usize,
) -> Result<Vec<u8>, CodecError> {
    decompress_chunk_bounded_with_photometric(compression, raw, jpeg_tables, max_output_bytes, None)
}

pub fn decompress_chunk(
    compression: u16,
    raw: &[u8],
    jpeg_tables: Option<&[u8]>,
) -> Result<Vec<u8>, CodecError> {
    decompress_chunk_bounded(compression, raw, jpeg_tables, MAX_DECODED_IMAGE_BYTES)
}

fn is_predecoded_u8_compression(compression: u16) -> bool {
    matches!(
        compression,
        COMPRESSION_JPEG | COMPRESSION_APERIO_J2K_YCBCR | COMPRESSION_APERIO_J2K_RGB
    )
}

/// Undo TIFF Predictor=2 (horizontal differencing) or Predictor=3 (floating-point byte-plane predictor)
/// on a single row buffer in-place.
fn undo_row_predictor(
    row: &mut [u8],
    predictor: u16,
    bps: u16,
    spp_in_chunk: usize,
    little_endian: bool,
) -> Result<(), CodecError> {
    match predictor {
        1 => Ok(()),
        2 => {
            if spp_in_chunk == 0 {
                return Ok(());
            }
            match bps {
                8 => {
                    for i in spp_in_chunk..row.len() {
                        row[i] = row[i].wrapping_add(row[i - spp_in_chunk]);
                    }
                    Ok(())
                }
                16 => {
                    let count = row.len() / 2;
                    let mut samples = Vec::with_capacity(count);
                    for chunk in row.chunks_exact(2) {
                        let v = if little_endian {
                            u16::from_le_bytes([chunk[0], chunk[1]])
                        } else {
                            u16::from_be_bytes([chunk[0], chunk[1]])
                        };
                        samples.push(v);
                    }
                    for i in spp_in_chunk..samples.len() {
                        samples[i] = samples[i].wrapping_add(samples[i - spp_in_chunk]);
                    }
                    for (dst, &v) in row.chunks_exact_mut(2).zip(samples.iter()) {
                        let b = if little_endian {
                            v.to_le_bytes()
                        } else {
                            v.to_be_bytes()
                        };
                        dst[0] = b[0];
                        dst[1] = b[1];
                    }
                    Ok(())
                }
                32 => {
                    let count = row.len() / 4;
                    let mut samples = Vec::with_capacity(count);
                    for chunk in row.chunks_exact(4) {
                        let v = if little_endian {
                            u32::from_le_bytes([chunk[0], chunk[1], chunk[2], chunk[3]])
                        } else {
                            u32::from_be_bytes([chunk[0], chunk[1], chunk[2], chunk[3]])
                        };
                        samples.push(v);
                    }
                    for i in spp_in_chunk..samples.len() {
                        samples[i] = samples[i].wrapping_add(samples[i - spp_in_chunk]);
                    }
                    for (dst, &v) in row.chunks_exact_mut(4).zip(samples.iter()) {
                        let b = if little_endian {
                            v.to_le_bytes()
                        } else {
                            v.to_be_bytes()
                        };
                        dst.copy_from_slice(&b);
                    }
                    Ok(())
                }
                12 => Ok(()), // Handled after 12-bit unpacking
                _ => Err(CodecError::UnsupportedFormat(format!(
                    "Predictor=2 unsupported for BitsPerSample={bps}"
                ))),
            }
        }
        3 => {
            let bytes_per_sample = usize::from(bps / 8);
            if !matches!(bytes_per_sample, 2 | 4 | 8) || row.len() % bytes_per_sample != 0 {
                return Err(CodecError::UnsupportedFormat(format!(
                    "Predictor=3 requires 16/32/64-bit float samples (got bps={bps})"
                )));
            }
            // Step 1: horizontal byte undifferencing with stride = spp_in_chunk
            for i in spp_in_chunk..row.len() {
                row[i] = row[i].wrapping_add(row[i - spp_in_chunk]);
            }
            // Step 2: unshuffle MSB-first byte planes back into file endianness
            let n_samples = row.len() / bytes_per_sample;
            let shuffled = row.to_vec();
            for s in 0..n_samples {
                for b in 0..bytes_per_sample {
                    let be_byte = shuffled[b * n_samples + s];
                    let dst_idx = if little_endian {
                        s * bytes_per_sample + (bytes_per_sample - 1 - b)
                    } else {
                        s * bytes_per_sample + b
                    };
                    row[dst_idx] = be_byte;
                }
            }
            Ok(())
        }
        other => Err(CodecError::UnsupportedFormat(format!(
            "Unsupported TIFF Predictor={other}"
        ))),
    }
}

/// Unpack big-endian packed 12-bit unsigned samples (2 samples per 3 bytes) for one scanline.
pub fn unpack_12bit_row(raw_row: &[u8], num_samples: usize) -> Result<Vec<u16>, CodecError> {
    let needed_bytes = num_samples
        .checked_mul(12)
        .and_then(|bits| bits.checked_add(7))
        .map(|bits| bits / 8)
        .ok_or(CodecError::OutOfBounds)?;
    if raw_row.len() < needed_bytes {
        return Err(CodecError::OutOfBounds);
    }
    let mut out = Vec::with_capacity(num_samples);
    let mut i = 0usize;
    let mut s = 0usize;
    while s < num_samples {
        let b0 = u16::from(raw_row[i]);
        let b1 = u16::from(raw_row[i + 1]);
        let p0 = (b0 << 4) | (b1 >> 4);
        out.push(p0);
        s += 1;
        if s < num_samples {
            let b2 = u16::from(raw_row[i + 2]);
            let p1 = ((b1 & 0x0F) << 8) | b2;
            out.push(p1);
            s += 1;
        }
        i += 3;
    }
    Ok(out)
}

/// Pack 12-bit unsigned samples (each masked to 0..=4095) into big-endian packed 12-bit bytes.
pub fn pack_12bit_row(samples: &[u16]) -> Vec<u8> {
    let mut out = Vec::with_capacity((samples.len() * 12).div_ceil(8));
    let mut idx = 0;
    while idx < samples.len() {
        let p0 = samples[idx] & 0x0FFF;
        if idx + 1 < samples.len() {
            let p1 = samples[idx + 1] & 0x0FFF;
            out.push((p0 >> 4) as u8);
            out.push((((p0 & 0x0F) << 4) | (p1 >> 8)) as u8);
            out.push((p1 & 0xFF) as u8);
        } else {
            out.push((p0 >> 4) as u8);
            out.push(((p0 & 0x0F) << 4) as u8);
        }
        idx += 2;
    }
    out
}

#[allow(clippy::too_many_arguments)]
fn decode_row_to_typed(
    raw_row: &[u8],
    encoding: TiffSampleEncoding,
    num_samples: usize,
    spp_in_chunk: usize,
    predictor: u16,
    little_endian: bool,
    fill_order: u16,
    predecoded_u8: bool,
) -> Result<PixelBuffer, CodecError> {
    if predecoded_u8 {
        if raw_row.len() < num_samples {
            return Err(CodecError::OutOfBounds);
        }
        return Ok(PixelBuffer::U8(raw_row[..num_samples].to_vec()));
    }

    if encoding == TiffSampleEncoding::Bilevel1 {
        if predictor != 1 {
            return Err(CodecError::UnsupportedFormat(format!(
                "Unsupported TIFF Predictor={predictor} for 1-bit bilevel pixels"
            )));
        }
        let needed_bytes = num_samples
            .checked_add(7)
            .map(|b| b / 8)
            .ok_or(CodecError::OutOfBounds)?;
        if raw_row.len() < needed_bytes {
            return Err(CodecError::OutOfBounds);
        }
        let lsb_first = fill_order == 2;
        let mut out = Vec::with_capacity(num_samples);
        for s in 0..num_samples {
            let byte = raw_row[s >> 3];
            let bit = if lsb_first {
                (byte >> (s & 7)) & 1
            } else {
                (byte >> (7 - (s & 7))) & 1
            };
            out.push(bit);
        }
        return Ok(PixelBuffer::U8(out));
    }

    if encoding == TiffSampleEncoding::U12 {
        if predictor != 1 && predictor != 2 {
            return Err(CodecError::UnsupportedFormat(format!(
                "Unsupported TIFF Predictor={predictor} for 12-bit pixels"
            )));
        }
        let mut vals = unpack_12bit_row(raw_row, num_samples)?;
        if predictor == 2 && spp_in_chunk > 0 {
            for i in spp_in_chunk..vals.len() {
                vals[i] = vals[i].wrapping_add(vals[i - spp_in_chunk]) & 0x0FFF;
            }
        }
        return Ok(PixelBuffer::U16(vals));
    }

    let bps = match encoding {
        TiffSampleEncoding::U8 | TiffSampleEncoding::I8 => 8u16,
        TiffSampleEncoding::U16 | TiffSampleEncoding::I16 | TiffSampleEncoding::F16 => 16u16,
        TiffSampleEncoding::U32 | TiffSampleEncoding::I32 | TiffSampleEncoding::F32 => 32u16,
        TiffSampleEncoding::F64 => 64u16,
        TiffSampleEncoding::Bilevel1 | TiffSampleEncoding::U12 => unreachable!(),
    };
    let expected_bytes = num_samples
        .checked_mul(usize::from(bps / 8))
        .ok_or(CodecError::OutOfBounds)?;
    if raw_row.len() < expected_bytes {
        return Err(CodecError::OutOfBounds);
    }
    let mut row = raw_row[..expected_bytes].to_vec();
    undo_row_predictor(&mut row, predictor, bps, spp_in_chunk, little_endian)?;

    match encoding {
        TiffSampleEncoding::U8 => Ok(PixelBuffer::U8(row)),
        TiffSampleEncoding::I8 => {
            let mut out = Vec::with_capacity(num_samples);
            for b in row {
                out.push(i16::from(b as i8));
            }
            Ok(PixelBuffer::I16(out))
        }
        TiffSampleEncoding::U16 => {
            let mut out = Vec::with_capacity(num_samples);
            for c in row.chunks_exact(2) {
                out.push(if little_endian {
                    u16::from_le_bytes([c[0], c[1]])
                } else {
                    u16::from_be_bytes([c[0], c[1]])
                });
            }
            Ok(PixelBuffer::U16(out))
        }
        TiffSampleEncoding::I16 => {
            let mut out = Vec::with_capacity(num_samples);
            for c in row.chunks_exact(2) {
                out.push(if little_endian {
                    i16::from_le_bytes([c[0], c[1]])
                } else {
                    i16::from_be_bytes([c[0], c[1]])
                });
            }
            Ok(PixelBuffer::I16(out))
        }
        TiffSampleEncoding::U32 => {
            let mut out = Vec::with_capacity(num_samples);
            for c in row.chunks_exact(4) {
                let v = if little_endian {
                    u32::from_le_bytes([c[0], c[1], c[2], c[3]])
                } else {
                    u32::from_be_bytes([c[0], c[1], c[2], c[3]])
                };
                out.push(v as f32);
            }
            Ok(PixelBuffer::F32(out))
        }
        TiffSampleEncoding::I32 => {
            let mut out = Vec::with_capacity(num_samples);
            for c in row.chunks_exact(4) {
                let v = if little_endian {
                    i32::from_le_bytes([c[0], c[1], c[2], c[3]])
                } else {
                    i32::from_be_bytes([c[0], c[1], c[2], c[3]])
                };
                out.push(v as f32);
            }
            Ok(PixelBuffer::F32(out))
        }
        TiffSampleEncoding::F16 => {
            let mut out = Vec::with_capacity(num_samples);
            for c in row.chunks_exact(2) {
                let bits = if little_endian {
                    u16::from_le_bytes([c[0], c[1]])
                } else {
                    u16::from_be_bytes([c[0], c[1]])
                };
                out.push(f16::from_bits(bits).to_f32());
            }
            Ok(PixelBuffer::F32(out))
        }
        TiffSampleEncoding::F32 => {
            let mut out = Vec::with_capacity(num_samples);
            for c in row.chunks_exact(4) {
                out.push(if little_endian {
                    f32::from_le_bytes([c[0], c[1], c[2], c[3]])
                } else {
                    f32::from_be_bytes([c[0], c[1], c[2], c[3]])
                });
            }
            Ok(PixelBuffer::F32(out))
        }
        TiffSampleEncoding::F64 => {
            let mut out = Vec::with_capacity(num_samples);
            for c in row.chunks_exact(8) {
                let v = if little_endian {
                    f64::from_le_bytes([c[0], c[1], c[2], c[3], c[4], c[5], c[6], c[7]])
                } else {
                    f64::from_be_bytes([c[0], c[1], c[2], c[3], c[4], c[5], c[6], c[7]])
                };
                out.push(v as f32);
            }
            Ok(PixelBuffer::F32(out))
        }
        TiffSampleEncoding::Bilevel1 | TiffSampleEncoding::U12 => unreachable!(),
    }
}

fn alloc_pixel_buffer(pixel_type: PixelType, len: usize) -> PixelBuffer {
    match pixel_type {
        PixelType::U8 => PixelBuffer::U8(vec![0u8; len]),
        PixelType::U12 | PixelType::U16 => PixelBuffer::U16(vec![0u16; len]),
        PixelType::I16 => PixelBuffer::I16(vec![0i16; len]),
        PixelType::F16 | PixelType::F32 | PixelType::F64 => PixelBuffer::F32(vec![0.0f32; len]),
    }
}

#[allow(clippy::too_many_arguments)]
fn copy_row_samples(
    dst: &mut PixelBuffer,
    src: &PixelBuffer,
    dst_row_start_px: usize,
    dst_col_start_px: usize,
    width: usize,
    copy_cols: usize,
    spp: usize,
    planar_sample: Option<usize>,
) {
    match (dst, src) {
        (PixelBuffer::U8(d), PixelBuffer::U8(s)) => {
            copy_slice_generic(
                d,
                s,
                dst_row_start_px,
                dst_col_start_px,
                width,
                copy_cols,
                spp,
                planar_sample,
            );
        }
        (PixelBuffer::U16(d), PixelBuffer::U16(s)) => {
            copy_slice_generic(
                d,
                s,
                dst_row_start_px,
                dst_col_start_px,
                width,
                copy_cols,
                spp,
                planar_sample,
            );
        }
        (PixelBuffer::I16(d), PixelBuffer::I16(s)) => {
            copy_slice_generic(
                d,
                s,
                dst_row_start_px,
                dst_col_start_px,
                width,
                copy_cols,
                spp,
                planar_sample,
            );
        }
        (PixelBuffer::F32(d), PixelBuffer::F32(s)) => {
            copy_slice_generic(
                d,
                s,
                dst_row_start_px,
                dst_col_start_px,
                width,
                copy_cols,
                spp,
                planar_sample,
            );
        }
        _ => {}
    }
}

#[allow(clippy::too_many_arguments)]
fn copy_slice_generic<T: Copy>(
    dst: &mut [T],
    src: &[T],
    row_y: usize,
    col_x: usize,
    img_width: usize,
    copy_cols: usize,
    spp: usize,
    planar_sample: Option<usize>,
) {
    if let Some(plane_s) = planar_sample {
        let base = (row_y * img_width + col_x) * spp;
        for c in 0..copy_cols {
            if let Some(&v) = src.get(c) {
                let idx = base + c * spp + plane_s;
                if let Some(slot) = dst.get_mut(idx) {
                    *slot = v;
                }
            }
        }
    } else {
        let dst_off = (row_y * img_width + col_x) * spp;
        let count = copy_cols * spp;
        if let (Some(d_slice), Some(s_slice)) =
            (dst.get_mut(dst_off..dst_off + count), src.get(..count))
        {
            d_slice.copy_from_slice(s_slice);
        }
    }
}

fn row_byte_stride(
    row_pixels: usize,
    spp_in_chunk: usize,
    encoding: TiffSampleEncoding,
) -> Result<usize, CodecError> {
    let samples = row_pixels
        .checked_mul(spp_in_chunk)
        .ok_or(CodecError::OutOfBounds)?;
    match encoding {
        TiffSampleEncoding::Bilevel1 => samples
            .checked_add(7)
            .map(|b| b / 8)
            .ok_or(CodecError::OutOfBounds),
        TiffSampleEncoding::U8 | TiffSampleEncoding::I8 => Ok(samples),
        TiffSampleEncoding::U12 => samples
            .checked_mul(12)
            .and_then(|bits| bits.checked_add(7))
            .map(|bits| bits / 8)
            .ok_or(CodecError::OutOfBounds),
        TiffSampleEncoding::U16 | TiffSampleEncoding::I16 | TiffSampleEncoding::F16 => {
            samples.checked_mul(2).ok_or(CodecError::OutOfBounds)
        }
        TiffSampleEncoding::U32 | TiffSampleEncoding::I32 | TiffSampleEncoding::F32 => {
            samples.checked_mul(4).ok_or(CodecError::OutOfBounds)
        }
        TiffSampleEncoding::F64 => samples.checked_mul(8).ok_or(CodecError::OutOfBounds),
    }
}

fn buffer_element_bytes(pixel_type: PixelType) -> usize {
    match pixel_type {
        PixelType::U8 => 1,
        PixelType::U12 | PixelType::U16 | PixelType::I16 => 2,
        PixelType::F16 | PixelType::F32 | PixelType::F64 => 4,
    }
}

/// Estimate decoded output buffer size in bytes for a TIFF IFD (returns `None` on overflow or unsupported format).
pub fn estimate_ifd_decoded_bytes(ifd: &TiffIfd) -> Option<usize> {
    let width = usize::try_from(ifd.width).ok()?;
    let height = usize::try_from(ifd.height).ok()?;
    let spp = usize::from(ifd.samples_per_pixel);
    if width == 0 || height == 0 || spp == 0 {
        return None;
    }
    let elem_bytes = if is_predecoded_u8_compression(ifd.compression) {
        1usize
    } else {
        buffer_element_bytes(ifd.pixel_type().ok()?)
    };
    width
        .checked_mul(height)?
        .checked_mul(spp)?
        .checked_mul(elem_bytes)
}

/// Decode a single raw tile buffer (or sparse zero tile when `raw` is `None`) from a tiled IFD.
pub fn decode_ifd_tile_raw(
    ifd: &TiffIfd,
    tile_index: usize,
    raw: Option<&[u8]>,
    jpeg_tables: Option<&[u8]>,
) -> Result<ImagePlane, CodecError> {
    if !ifd.is_tiled() {
        return Err(CodecError::UnsupportedFormat(
            "Requested tile on non-tiled IFD".to_string(),
        ));
    }
    let tw = ifd.tile_width.ok_or(CodecError::OutOfBounds)?;
    let th = ifd.tile_height.ok_or(CodecError::OutOfBounds)?;
    let spp_in_chunk = if ifd.planar_config == 2 {
        1usize
    } else {
        usize::from(ifd.samples_per_pixel)
    };
    if tw == 0 || th == 0 || spp_in_chunk == 0 {
        return Err(CodecError::MalformedHeader(
            "Invalid TIFF tile dimensions or samples_per_pixel".to_string(),
        ));
    }
    let predecoded_u8 = is_predecoded_u8_compression(ifd.compression);
    let encoding = if predecoded_u8 {
        TiffSampleEncoding::U8
    } else {
        ifd.sample_encoding()?
    };
    let pixel_type = encoding.pixel_type();
    let effective_bit_depth = encoding.effective_bit_depth();

    let tw_usize = usize::try_from(tw).map_err(|_| CodecError::OutOfBounds)?;
    let th_usize = usize::try_from(th).map_err(|_| CodecError::OutOfBounds)?;
    let tile_samples = tw_usize
        .checked_mul(th_usize)
        .and_then(|n| n.checked_mul(spp_in_chunk))
        .ok_or(CodecError::OutOfBounds)?;
    let out_bytes = tile_samples
        .checked_mul(buffer_element_bytes(pixel_type))
        .ok_or(CodecError::OutOfBounds)?;
    if out_bytes > MAX_DECODED_IMAGE_BYTES {
        return Err(CodecError::OutOfBounds);
    }

    let Some(raw) = raw else {
        // Valid sparse background tile (`TileByteCounts[i] == 0`): return zero-filled tile immediately.
        return Ok(ImagePlane {
            c: 0,
            z: 0,
            t: 0,
            width: tw,
            height: th,
            samples_per_pixel: spp_in_chunk as u16,
            source_pixel_type: pixel_type,
            effective_bit_depth,
            pixels: alloc_pixel_buffer(pixel_type, tile_samples),
            label: Some(format!("tile_{tile_index}")),
        });
    };

    let row_bytes = row_byte_stride(tw_usize, spp_in_chunk, encoding)?;
    let expected_raw_tile_bytes = th_usize
        .checked_mul(row_bytes)
        .ok_or(CodecError::OutOfBounds)?;

    let decompressed = decompress_chunk_bounded_with_photometric(
        ifd.compression,
        raw,
        jpeg_tables,
        expected_raw_tile_bytes.saturating_add(4096),
        Some(ifd.photometric),
    )?;
    if decompressed.len() < expected_raw_tile_bytes {
        return Err(CodecError::OutOfBounds);
    }

    let mut buf = alloc_pixel_buffer(pixel_type, tile_samples);
    let row_samples = tw_usize
        .checked_mul(spp_in_chunk)
        .ok_or(CodecError::OutOfBounds)?;
    for r in 0..th_usize {
        let start = r.checked_mul(row_bytes).ok_or(CodecError::OutOfBounds)?;
        let row_end = start
            .checked_add(row_bytes)
            .ok_or(CodecError::OutOfBounds)?;
        let row_slice = decompressed
            .get(start..row_end)
            .ok_or(CodecError::OutOfBounds)?;
        let decoded_row = decode_row_to_typed(
            row_slice,
            encoding,
            row_samples,
            spp_in_chunk,
            ifd.predictor,
            ifd.little_endian,
            ifd.fill_order,
            predecoded_u8,
        )?;
        copy_row_samples(
            &mut buf,
            &decoded_row,
            r,
            0,
            tw_usize,
            tw_usize,
            spp_in_chunk,
            None,
        );
    }

    Ok(ImagePlane {
        c: 0,
        z: 0,
        t: 0,
        width: tw,
        height: th,
        samples_per_pixel: spp_in_chunk as u16,
        source_pixel_type: pixel_type,
        effective_bit_depth,
        pixels: buf,
        label: Some(format!("tile_{tile_index}")),
    })
}

/// Decode a single tile from an in-memory TIFF byte slice using pre-resolved `(off, cnt)`.
pub fn decode_ifd_tile_with_offset(
    bytes: &[u8],
    ifd: &TiffIfd,
    tile_index: usize,
    off: u64,
    cnt: u64,
    jpeg_tables: Option<&[u8]>,
) -> Result<ImagePlane, CodecError> {
    if cnt == 0 {
        return decode_ifd_tile_raw(ifd, tile_index, None, jpeg_tables);
    }
    let off_usize = usize::try_from(off).map_err(|_| CodecError::OutOfBounds)?;
    let cnt_usize = usize::try_from(cnt).map_err(|_| CodecError::OutOfBounds)?;
    let end = off_usize
        .checked_add(cnt_usize)
        .ok_or(CodecError::OutOfBounds)?;
    let raw = bytes.get(off_usize..end).ok_or(CodecError::OutOfBounds)?;
    decode_ifd_tile_raw(ifd, tile_index, Some(raw), jpeg_tables)
}

/// Seek-read and decode a single tile from a `Read + Seek` stream using pre-resolved `(off, cnt)`.
pub fn decode_ifd_tile_reader<R: Read + Seek>(
    reader: &mut R,
    file_len: u64,
    ifd: &TiffIfd,
    tile_index: usize,
    off: u64,
    cnt: u64,
    jpeg_tables: Option<&[u8]>,
) -> Result<ImagePlane, CodecError> {
    if cnt == 0 {
        return decode_ifd_tile_raw(ifd, tile_index, None, jpeg_tables);
    }
    if cnt > MAX_DECODED_IMAGE_BYTES as u64 {
        return Err(CodecError::OutOfBounds);
    }
    let end = off.checked_add(cnt).ok_or(CodecError::OutOfBounds)?;
    if end > file_len {
        return Err(CodecError::OutOfBounds);
    }
    let cnt_usize = usize::try_from(cnt).map_err(|_| CodecError::OutOfBounds)?;
    let mut raw = vec![0u8; cnt_usize];
    reader.seek(SeekFrom::Start(off))?;
    reader.read_exact(&mut raw)?;
    decode_ifd_tile_raw(ifd, tile_index, Some(&raw), jpeg_tables)
}

/// Decode a single raw tile from a tiled IFD into an `ImagePlane` (O(1) offset/count lookup).
pub fn decode_ifd_tile(
    bytes: &[u8],
    ifd: &TiffIfd,
    tile_index: usize,
) -> Result<ImagePlane, CodecError> {
    if !ifd.is_tiled() {
        return Err(CodecError::UnsupportedFormat(
            "Requested tile on non-tiled IFD".to_string(),
        ));
    }
    ifd.check_chunk_table(TAG_TILE_OFFSETS, 1)?;
    ifd.check_chunk_table(TAG_TILE_BYTE_COUNTS, 1)?;
    let off = ifd
        .tag_u64_at(bytes, TAG_TILE_OFFSETS, tile_index)
        .ok_or(CodecError::OutOfBounds)?;
    let cnt = ifd
        .tag_u64_at(bytes, TAG_TILE_BYTE_COUNTS, tile_index)
        .ok_or(CodecError::OutOfBounds)?;
    let jpeg_tables = ifd.tag_raw_bytes(bytes, TAG_JPEG_TABLES);
    decode_ifd_tile_with_offset(bytes, ifd, tile_index, off, cnt, jpeg_tables)
}

/// Seek-read and decode a complete stripped (or tiled) IFD from a `Read + Seek` stream
/// without loading the entire file into memory.
pub fn decode_ifd_plane_reader<R: Read + Seek>(
    reader: &mut R,
    file_len: u64,
    ifd: &TiffIfd,
    c: usize,
    z: usize,
    t: usize,
    label: Option<String>,
) -> Result<ImagePlane, CodecError> {
    let width = usize::try_from(ifd.width).map_err(|_| CodecError::OutOfBounds)?;
    let height = usize::try_from(ifd.height).map_err(|_| CodecError::OutOfBounds)?;
    let spp = usize::from(ifd.samples_per_pixel);
    if width == 0 || height == 0 || spp == 0 {
        return Err(CodecError::MalformedHeader(
            "TIFF IFD has zero dimension or samples_per_pixel".to_string(),
        ));
    }

    let predecoded_u8 = is_predecoded_u8_compression(ifd.compression);
    let encoding = if predecoded_u8 {
        TiffSampleEncoding::U8
    } else {
        ifd.sample_encoding()?
    };
    let pixel_type = encoding.pixel_type();
    let effective_bit_depth = encoding.effective_bit_depth();
    let total_samples = width
        .checked_mul(height)
        .and_then(|n| n.checked_mul(spp))
        .ok_or(CodecError::OutOfBounds)?;
    let total_out_bytes = total_samples
        .checked_mul(buffer_element_bytes(pixel_type))
        .ok_or(CodecError::OutOfBounds)?;
    if total_out_bytes > MAX_DECODED_IMAGE_BYTES {
        return Err(CodecError::OutOfBounds);
    }
    let jpeg_tables = ifd.tag_raw_bytes_reader(reader, TAG_JPEG_TABLES, 1024 * 1024)?;

    if ifd.is_tiled() {
        let tw = usize::try_from(ifd.tile_width.unwrap_or(ifd.width))
            .map_err(|_| CodecError::OutOfBounds)?;
        let th = usize::try_from(ifd.tile_height.unwrap_or(ifd.height))
            .map_err(|_| CodecError::OutOfBounds)?;
        if tw == 0 || th == 0 {
            return Err(CodecError::MalformedHeader(
                "Invalid TIFF tile dimensions".to_string(),
            ));
        }
        let tiles_across = width.div_ceil(tw);
        let tiles_down = height.div_ceil(th);
        let tiles_per_plane = tiles_across
            .checked_mul(tiles_down)
            .ok_or(CodecError::OutOfBounds)?;
        let planes = if ifd.planar_config == 2 { spp } else { 1 };
        let spp_in_chunk = if ifd.planar_config == 2 { 1 } else { spp };
        let row_bytes = row_byte_stride(tw, spp_in_chunk, encoding)?;
        let expected_tile_bytes = th.checked_mul(row_bytes).ok_or(CodecError::OutOfBounds)?;
        let total_tiles = planes
            .checked_mul(tiles_per_plane)
            .ok_or(CodecError::OutOfBounds)?;
        let offsets = ifd.chunk_table_reader(reader, TAG_TILE_OFFSETS, total_tiles)?;
        let counts = ifd.chunk_table_reader(reader, TAG_TILE_BYTE_COUNTS, total_tiles)?;
        if offsets.len() < total_tiles || counts.len() < total_tiles {
            return Err(CodecError::OutOfBounds);
        }
        for tile_idx in 0..total_tiles {
            let off = offsets[tile_idx];
            let cnt = counts[tile_idx];
            if cnt > MAX_DECODED_IMAGE_BYTES as u64 {
                return Err(CodecError::OutOfBounds);
            }
            if cnt > 0 && off.checked_add(cnt).is_none_or(|end| end > file_len) {
                return Err(CodecError::OutOfBounds);
            }
        }
        let mut output = alloc_pixel_buffer(pixel_type, total_samples);
        let row_samples = tw
            .checked_mul(spp_in_chunk)
            .ok_or(CodecError::OutOfBounds)?;
        let mut raw = Vec::new();
        for plane_s in 0..planes {
            let planar_opt = (ifd.planar_config == 2).then_some(plane_s);
            let plane_base = plane_s
                .checked_mul(tiles_per_plane)
                .ok_or(CodecError::OutOfBounds)?;
            for ty in 0..tiles_down {
                let row_tile_base = ty
                    .checked_mul(tiles_across)
                    .and_then(|v| plane_base.checked_add(v))
                    .ok_or(CodecError::OutOfBounds)?;
                for tx in 0..tiles_across {
                    let tile_idx = row_tile_base
                        .checked_add(tx)
                        .ok_or(CodecError::OutOfBounds)?;
                    let off = offsets[tile_idx];
                    let cnt = counts[tile_idx];
                    if cnt == 0 {
                        continue;
                    }
                    let cnt_usize = usize::try_from(cnt).map_err(|_| CodecError::OutOfBounds)?;
                    raw.resize(cnt_usize, 0);
                    reader.seek(SeekFrom::Start(off))?;
                    reader.read_exact(&mut raw)?;
                    let decompressed = decompress_chunk_bounded_with_photometric(
                        ifd.compression,
                        &raw,
                        jpeg_tables.as_deref(),
                        expected_tile_bytes.saturating_add(4096),
                        Some(ifd.photometric),
                    )?;
                    let col_start = tx.checked_mul(tw).ok_or(CodecError::OutOfBounds)?;
                    let row_start = ty.checked_mul(th).ok_or(CodecError::OutOfBounds)?;
                    let copy_cols = tw.min(width.saturating_sub(col_start));
                    let copy_rows = th.min(height.saturating_sub(row_start));
                    for r in 0..copy_rows {
                        let start = r.checked_mul(row_bytes).ok_or(CodecError::OutOfBounds)?;
                        let row_end = start
                            .checked_add(row_bytes)
                            .ok_or(CodecError::OutOfBounds)?;
                        let row_slice = decompressed
                            .get(start..row_end)
                            .ok_or(CodecError::OutOfBounds)?;
                        let decoded_row = decode_row_to_typed(
                            row_slice,
                            encoding,
                            row_samples,
                            spp_in_chunk,
                            ifd.predictor,
                            ifd.little_endian,
                            ifd.fill_order,
                            predecoded_u8,
                        )?;
                        copy_row_samples(
                            &mut output,
                            &decoded_row,
                            row_start + r,
                            col_start,
                            width,
                            copy_cols,
                            spp,
                            planar_opt,
                        );
                    }
                }
            }
        }
        return Ok(ImagePlane {
            c,
            z,
            t,
            width: ifd.width,
            height: ifd.height,
            samples_per_pixel: ifd.samples_per_pixel,
            source_pixel_type: pixel_type,
            effective_bit_depth,
            pixels: output,
            label,
        });
    }

    let rows_per_strip = match ifd.tag_u64_reader(reader, TAG_ROWS_PER_STRIP)? {
        None | Some(0) => height,
        Some(v) if v >= height as u64 => height,
        Some(v) => usize::try_from(v).unwrap_or(height).max(1),
    };
    let strips_per_plane = height.div_ceil(rows_per_strip);
    let planes = if ifd.planar_config == 2 { spp } else { 1 };
    let spp_in_chunk = if ifd.planar_config == 2 { 1 } else { spp };
    let row_bytes = row_byte_stride(width, spp_in_chunk, encoding)?;
    let total_strips = planes
        .checked_mul(strips_per_plane)
        .ok_or(CodecError::OutOfBounds)?;
    let row_samples = width
        .checked_mul(spp_in_chunk)
        .ok_or(CodecError::OutOfBounds)?;
    let offsets = ifd.chunk_table_reader(reader, TAG_STRIP_OFFSETS, total_strips)?;
    let counts = ifd.chunk_table_reader(reader, TAG_STRIP_BYTE_COUNTS, total_strips)?;

    if ifd.planar_config == 2 && planes > 1 && offsets.len() == 1 && counts.len() <= 1 {
        let plane_bytes = height
            .checked_mul(row_bytes)
            .ok_or(CodecError::OutOfBounds)?;
        let all_planes_bytes = planes
            .checked_mul(plane_bytes)
            .ok_or(CodecError::OutOfBounds)?;
        if all_planes_bytes > MAX_DECODED_IMAGE_BYTES {
            return Err(CodecError::OutOfBounds);
        }
        let single_off = offsets[0];
        let single_cnt = if counts.is_empty() {
            all_planes_bytes as u64
        } else {
            counts[0]
        };
        if (single_cnt == 0 && all_planes_bytes > 0) || single_cnt > MAX_DECODED_IMAGE_BYTES as u64
        {
            return Err(CodecError::OutOfBounds);
        }
        let single_end = single_off
            .checked_add(single_cnt)
            .ok_or(CodecError::OutOfBounds)?;
        if single_end > file_len {
            return Err(CodecError::OutOfBounds);
        }
        let cnt_usize = usize::try_from(single_cnt).map_err(|_| CodecError::OutOfBounds)?;
        let mut raw = vec![0u8; cnt_usize];
        reader.seek(SeekFrom::Start(single_off))?;
        reader.read_exact(&mut raw)?;

        let planar_buf = if ifd.compression == COMPRESSION_NONE {
            if raw.len() < all_planes_bytes {
                return Err(CodecError::OutOfBounds);
            }
            raw
        } else {
            let dec = decompress_chunk_bounded_with_photometric(
                ifd.compression,
                &raw,
                jpeg_tables.as_deref(),
                all_planes_bytes.saturating_add(4096),
                Some(ifd.photometric),
            )?;
            if dec.len() < all_planes_bytes {
                return Err(CodecError::OutOfBounds);
            }
            dec
        };

        let mut output = alloc_pixel_buffer(pixel_type, total_samples);
        for plane_s in 0..planes {
            let plane_start = plane_s
                .checked_mul(plane_bytes)
                .ok_or(CodecError::OutOfBounds)?;
            let plane_end = plane_start
                .checked_add(plane_bytes)
                .ok_or(CodecError::OutOfBounds)?;
            let plane_slice = planar_buf
                .get(plane_start..plane_end)
                .ok_or(CodecError::OutOfBounds)?;
            for r in 0..height {
                let start = r.checked_mul(row_bytes).ok_or(CodecError::OutOfBounds)?;
                let row_end = start
                    .checked_add(row_bytes)
                    .ok_or(CodecError::OutOfBounds)?;
                let row_slice = plane_slice
                    .get(start..row_end)
                    .ok_or(CodecError::OutOfBounds)?;
                let decoded_row = decode_row_to_typed(
                    row_slice,
                    encoding,
                    row_samples,
                    spp_in_chunk,
                    ifd.predictor,
                    ifd.little_endian,
                    ifd.fill_order,
                    predecoded_u8,
                )?;
                copy_row_samples(
                    &mut output,
                    &decoded_row,
                    r,
                    0,
                    width,
                    width,
                    spp,
                    Some(plane_s),
                );
            }
        }
        return Ok(ImagePlane {
            c,
            z,
            t,
            width: ifd.width,
            height: ifd.height,
            samples_per_pixel: ifd.samples_per_pixel,
            source_pixel_type: pixel_type,
            effective_bit_depth,
            pixels: output,
            label,
        });
    }

    if offsets.len() < total_strips {
        return Err(CodecError::OutOfBounds);
    }
    if !counts.is_empty() && counts.len() < total_strips {
        return Err(CodecError::OutOfBounds);
    }

    let mut strip_ranges = Vec::with_capacity(total_strips);
    for plane_s in 0..planes {
        let plane_base = plane_s
            .checked_mul(strips_per_plane)
            .ok_or(CodecError::OutOfBounds)?;
        for strip_idx_in_plane in 0..strips_per_plane {
            let strip_idx = plane_base
                .checked_add(strip_idx_in_plane)
                .ok_or(CodecError::OutOfBounds)?;
            let off = offsets[strip_idx];
            let row_start = strip_idx_in_plane
                .checked_mul(rows_per_strip)
                .ok_or(CodecError::OutOfBounds)?;
            let strip_rows = rows_per_strip.min(height.saturating_sub(row_start));
            let expected_bytes = strip_rows
                .checked_mul(row_bytes)
                .ok_or(CodecError::OutOfBounds)?;
            let cnt = if counts.is_empty() {
                expected_bytes as u64
            } else {
                counts[strip_idx]
            };
            if (cnt == 0 && expected_bytes > 0) || cnt > MAX_DECODED_IMAGE_BYTES as u64 {
                return Err(CodecError::OutOfBounds);
            }
            let end = off.checked_add(cnt).ok_or(CodecError::OutOfBounds)?;
            if end > file_len {
                return Err(CodecError::OutOfBounds);
            }
            strip_ranges.push((off, cnt, row_start, strip_rows, expected_bytes));
        }
    }

    let full_strip_bytes = rows_per_strip
        .checked_mul(row_bytes)
        .ok_or(CodecError::OutOfBounds)?;
    let mut output = alloc_pixel_buffer(pixel_type, total_samples);
    let mut raw = Vec::new();
    for plane_s in 0..planes {
        let planar_opt = (ifd.planar_config == 2).then_some(plane_s);
        let plane_base = plane_s * strips_per_plane;
        for strip_idx_in_plane in 0..strips_per_plane {
            let (off, cnt, row_start, strip_rows, expected_bytes) =
                strip_ranges[plane_base + strip_idx_in_plane];
            let cnt_usize = usize::try_from(cnt).map_err(|_| CodecError::OutOfBounds)?;
            raw.resize(cnt_usize, 0);
            reader.seek(SeekFrom::Start(off))?;
            reader.read_exact(&mut raw)?;
            let strip_limit = full_strip_bytes
                .max(expected_bytes)
                .saturating_add(4096)
                .min(MAX_DECODED_IMAGE_BYTES);
            let decompressed = decompress_chunk_bounded_with_photometric(
                ifd.compression,
                &raw,
                jpeg_tables.as_deref(),
                strip_limit,
                Some(ifd.photometric),
            )?;
            for r in 0..strip_rows {
                let start = r.checked_mul(row_bytes).ok_or(CodecError::OutOfBounds)?;
                let row_end = start
                    .checked_add(row_bytes)
                    .ok_or(CodecError::OutOfBounds)?;
                let row_slice = decompressed
                    .get(start..row_end)
                    .ok_or(CodecError::OutOfBounds)?;
                let decoded_row = decode_row_to_typed(
                    row_slice,
                    encoding,
                    row_samples,
                    spp_in_chunk,
                    ifd.predictor,
                    ifd.little_endian,
                    ifd.fill_order,
                    predecoded_u8,
                )?;
                copy_row_samples(
                    &mut output,
                    &decoded_row,
                    row_start + r,
                    0,
                    width,
                    width,
                    spp,
                    planar_opt,
                );
            }
        }
    }

    Ok(ImagePlane {
        c,
        z,
        t,
        width: ifd.width,
        height: ifd.height,
        samples_per_pixel: ifd.samples_per_pixel,
        source_pixel_type: pixel_type,
        effective_bit_depth,
        pixels: output,
        label,
    })
}

/// Decode a complete IFD (stripped or tiled, chunky or planar) into a single `ImagePlane`.
pub fn decode_ifd_plane(
    bytes: &[u8],
    ifd: &TiffIfd,
    c: usize,
    z: usize,
    t: usize,
    label: Option<String>,
) -> Result<ImagePlane, CodecError> {
    let width = usize::try_from(ifd.width).map_err(|_| CodecError::OutOfBounds)?;
    let height = usize::try_from(ifd.height).map_err(|_| CodecError::OutOfBounds)?;
    let spp = usize::from(ifd.samples_per_pixel);
    if width == 0 || height == 0 || spp == 0 {
        return Err(CodecError::MalformedHeader(
            "TIFF IFD has zero dimension or samples_per_pixel".to_string(),
        ));
    }

    let predecoded_u8 = is_predecoded_u8_compression(ifd.compression);
    let encoding = if predecoded_u8 {
        TiffSampleEncoding::U8
    } else {
        ifd.sample_encoding()?
    };
    let pixel_type = encoding.pixel_type();
    let effective_bit_depth = encoding.effective_bit_depth();
    let total_samples = width
        .checked_mul(height)
        .and_then(|n| n.checked_mul(spp))
        .ok_or(CodecError::OutOfBounds)?;
    let total_out_bytes = total_samples
        .checked_mul(buffer_element_bytes(pixel_type))
        .ok_or(CodecError::OutOfBounds)?;
    if total_out_bytes > MAX_DECODED_IMAGE_BYTES {
        return Err(CodecError::OutOfBounds);
    }
    let jpeg_tables = ifd.tag_raw_bytes(bytes, TAG_JPEG_TABLES);

    if ifd.is_tiled() {
        let tw = usize::try_from(ifd.tile_width.unwrap_or(ifd.width))
            .map_err(|_| CodecError::OutOfBounds)?;
        let th = usize::try_from(ifd.tile_height.unwrap_or(ifd.height))
            .map_err(|_| CodecError::OutOfBounds)?;
        if tw == 0 || th == 0 {
            return Err(CodecError::MalformedHeader(
                "Invalid TIFF tile dimensions".to_string(),
            ));
        }
        let tiles_across = width.div_ceil(tw);
        let tiles_down = height.div_ceil(th);
        let tiles_per_plane = tiles_across
            .checked_mul(tiles_down)
            .ok_or(CodecError::OutOfBounds)?;
        let planes = if ifd.planar_config == 2 { spp } else { 1 };
        let spp_in_chunk = if ifd.planar_config == 2 { 1 } else { spp };
        let row_bytes = row_byte_stride(tw, spp_in_chunk, encoding)?;
        let expected_tile_bytes = th.checked_mul(row_bytes).ok_or(CodecError::OutOfBounds)?;
        let total_tiles = planes
            .checked_mul(tiles_per_plane)
            .ok_or(CodecError::OutOfBounds)?;
        let offsets = ifd.chunk_table(bytes, TAG_TILE_OFFSETS, total_tiles)?;
        let counts = ifd.chunk_table(bytes, TAG_TILE_BYTE_COUNTS, total_tiles)?;
        if offsets.len() < total_tiles || counts.len() < total_tiles {
            return Err(CodecError::OutOfBounds);
        }
        // Validate every tile offset/count against `bytes` BEFORE allocating `output`.
        for tile_idx in 0..total_tiles {
            let off = usize::try_from(offsets[tile_idx]).map_err(|_| CodecError::OutOfBounds)?;
            let cnt = usize::try_from(counts[tile_idx]).map_err(|_| CodecError::OutOfBounds)?;
            if cnt > 0 {
                let end = off.checked_add(cnt).ok_or(CodecError::OutOfBounds)?;
                if end > bytes.len() {
                    return Err(CodecError::OutOfBounds);
                }
            }
        }

        let mut output = alloc_pixel_buffer(pixel_type, total_samples);
        let row_samples = tw
            .checked_mul(spp_in_chunk)
            .ok_or(CodecError::OutOfBounds)?;
        for plane_s in 0..planes {
            let planar_opt = (ifd.planar_config == 2).then_some(plane_s);
            let plane_base = plane_s
                .checked_mul(tiles_per_plane)
                .ok_or(CodecError::OutOfBounds)?;
            for ty in 0..tiles_down {
                let row_tile_base = ty
                    .checked_mul(tiles_across)
                    .and_then(|v| plane_base.checked_add(v))
                    .ok_or(CodecError::OutOfBounds)?;
                for tx in 0..tiles_across {
                    let tile_idx = row_tile_base
                        .checked_add(tx)
                        .ok_or(CodecError::OutOfBounds)?;
                    let off =
                        usize::try_from(offsets[tile_idx]).map_err(|_| CodecError::OutOfBounds)?;
                    let cnt =
                        usize::try_from(counts[tile_idx]).map_err(|_| CodecError::OutOfBounds)?;
                    if cnt == 0 {
                        continue;
                    }
                    let end = off.checked_add(cnt).ok_or(CodecError::OutOfBounds)?;
                    let raw = bytes.get(off..end).ok_or(CodecError::OutOfBounds)?;
                    let decompressed = decompress_chunk_bounded_with_photometric(
                        ifd.compression,
                        raw,
                        jpeg_tables,
                        expected_tile_bytes.saturating_add(4096),
                        Some(ifd.photometric),
                    )?;
                    let col_start = tx.checked_mul(tw).ok_or(CodecError::OutOfBounds)?;
                    let row_start = ty.checked_mul(th).ok_or(CodecError::OutOfBounds)?;
                    let copy_cols = tw.min(width.saturating_sub(col_start));
                    let copy_rows = th.min(height.saturating_sub(row_start));
                    for r in 0..copy_rows {
                        let start = r.checked_mul(row_bytes).ok_or(CodecError::OutOfBounds)?;
                        let row_end = start
                            .checked_add(row_bytes)
                            .ok_or(CodecError::OutOfBounds)?;
                        let row_slice = decompressed
                            .get(start..row_end)
                            .ok_or(CodecError::OutOfBounds)?;
                        let decoded_row = decode_row_to_typed(
                            row_slice,
                            encoding,
                            row_samples,
                            spp_in_chunk,
                            ifd.predictor,
                            ifd.little_endian,
                            ifd.fill_order,
                            predecoded_u8,
                        )?;
                        copy_row_samples(
                            &mut output,
                            &decoded_row,
                            row_start + r,
                            col_start,
                            width,
                            copy_cols,
                            spp,
                            planar_opt,
                        );
                    }
                }
            }
        }
        Ok(ImagePlane {
            c,
            z,
            t,
            width: ifd.width,
            height: ifd.height,
            samples_per_pixel: ifd.samples_per_pixel,
            source_pixel_type: pixel_type,
            effective_bit_depth,
            pixels: output,
            label,
        })
    } else {
        let rows_per_strip = match ifd.tag_u64(bytes, TAG_ROWS_PER_STRIP) {
            None | Some(0) => height,
            Some(v) if v >= height as u64 => height,
            Some(v) => usize::try_from(v).unwrap_or(height).max(1),
        };
        let strips_per_plane = height.div_ceil(rows_per_strip);
        let planes = if ifd.planar_config == 2 { spp } else { 1 };
        let spp_in_chunk = if ifd.planar_config == 2 { 1 } else { spp };
        let row_bytes = row_byte_stride(width, spp_in_chunk, encoding)?;
        let total_strips = planes
            .checked_mul(strips_per_plane)
            .ok_or(CodecError::OutOfBounds)?;
        let row_samples = width
            .checked_mul(spp_in_chunk)
            .ok_or(CodecError::OutOfBounds)?;
        let offsets = ifd.chunk_table(bytes, TAG_STRIP_OFFSETS, total_strips)?;
        let counts = ifd.chunk_table(bytes, TAG_STRIP_BYTE_COUNTS, total_strips)?;

        // ImageJ and legacy writers sometimes emit `PlanarConfiguration=2` with a single
        // contiguous strip storing all `spp` planes back-to-back (`offsets.len() == 1`).
        if ifd.planar_config == 2 && planes > 1 && offsets.len() == 1 && counts.len() <= 1 {
            let plane_bytes = height
                .checked_mul(row_bytes)
                .ok_or(CodecError::OutOfBounds)?;
            let all_planes_bytes = planes
                .checked_mul(plane_bytes)
                .ok_or(CodecError::OutOfBounds)?;
            if all_planes_bytes > MAX_DECODED_IMAGE_BYTES {
                return Err(CodecError::OutOfBounds);
            }
            let single_off = usize::try_from(offsets[0]).map_err(|_| CodecError::OutOfBounds)?;
            let single_cnt = if counts.is_empty() {
                all_planes_bytes
            } else {
                usize::try_from(counts[0]).map_err(|_| CodecError::OutOfBounds)?
            };
            if single_cnt == 0 && all_planes_bytes > 0 {
                return Err(CodecError::OutOfBounds);
            }
            let single_end = single_off
                .checked_add(single_cnt)
                .ok_or(CodecError::OutOfBounds)?;
            let raw = bytes
                .get(single_off..single_end)
                .ok_or(CodecError::OutOfBounds)?;

            let owned_decompressed: Vec<u8>;
            let planar_buf: &[u8] = if ifd.compression == COMPRESSION_NONE {
                if raw.len() < all_planes_bytes {
                    return Err(CodecError::OutOfBounds);
                }
                raw
            } else {
                owned_decompressed = decompress_chunk_bounded_with_photometric(
                    ifd.compression,
                    raw,
                    jpeg_tables,
                    all_planes_bytes.saturating_add(4096),
                    Some(ifd.photometric),
                )?;
                if owned_decompressed.len() < all_planes_bytes {
                    return Err(CodecError::OutOfBounds);
                }
                &owned_decompressed
            };

            let mut output = alloc_pixel_buffer(pixel_type, total_samples);
            for plane_s in 0..planes {
                let plane_start = plane_s
                    .checked_mul(plane_bytes)
                    .ok_or(CodecError::OutOfBounds)?;
                let plane_end = plane_start
                    .checked_add(plane_bytes)
                    .ok_or(CodecError::OutOfBounds)?;
                let plane_slice = planar_buf
                    .get(plane_start..plane_end)
                    .ok_or(CodecError::OutOfBounds)?;
                for r in 0..height {
                    let start = r.checked_mul(row_bytes).ok_or(CodecError::OutOfBounds)?;
                    let row_end = start
                        .checked_add(row_bytes)
                        .ok_or(CodecError::OutOfBounds)?;
                    let row_slice = plane_slice
                        .get(start..row_end)
                        .ok_or(CodecError::OutOfBounds)?;
                    let decoded_row = decode_row_to_typed(
                        row_slice,
                        encoding,
                        row_samples,
                        spp_in_chunk,
                        ifd.predictor,
                        ifd.little_endian,
                        ifd.fill_order,
                        predecoded_u8,
                    )?;
                    copy_row_samples(
                        &mut output,
                        &decoded_row,
                        r,
                        0,
                        width,
                        width,
                        spp,
                        Some(plane_s),
                    );
                }
            }
            return Ok(ImagePlane {
                c,
                z,
                t,
                width: ifd.width,
                height: ifd.height,
                samples_per_pixel: ifd.samples_per_pixel,
                source_pixel_type: pixel_type,
                effective_bit_depth,
                pixels: output,
                label,
            });
        }

        if offsets.len() < total_strips {
            return Err(CodecError::OutOfBounds);
        }
        if !counts.is_empty() && counts.len() < total_strips {
            return Err(CodecError::OutOfBounds);
        }

        // Pre-validate every strip offset/count against `bytes` BEFORE allocating `output`.
        let mut strip_ranges = Vec::with_capacity(total_strips);
        for plane_s in 0..planes {
            let plane_base = plane_s
                .checked_mul(strips_per_plane)
                .ok_or(CodecError::OutOfBounds)?;
            for strip_idx_in_plane in 0..strips_per_plane {
                let strip_idx = plane_base
                    .checked_add(strip_idx_in_plane)
                    .ok_or(CodecError::OutOfBounds)?;
                let off =
                    usize::try_from(offsets[strip_idx]).map_err(|_| CodecError::OutOfBounds)?;
                let row_start = strip_idx_in_plane
                    .checked_mul(rows_per_strip)
                    .ok_or(CodecError::OutOfBounds)?;
                let strip_rows = rows_per_strip.min(height.saturating_sub(row_start));
                let expected_bytes = strip_rows
                    .checked_mul(row_bytes)
                    .ok_or(CodecError::OutOfBounds)?;
                let cnt = if counts.is_empty() {
                    expected_bytes
                } else {
                    usize::try_from(counts[strip_idx]).map_err(|_| CodecError::OutOfBounds)?
                };
                if cnt == 0 && expected_bytes > 0 {
                    return Err(CodecError::OutOfBounds);
                }
                let end = off.checked_add(cnt).ok_or(CodecError::OutOfBounds)?;
                if end > bytes.len() {
                    return Err(CodecError::OutOfBounds);
                }
                strip_ranges.push((off, end, row_start, strip_rows, expected_bytes));
            }
        }

        let full_strip_bytes = rows_per_strip
            .checked_mul(row_bytes)
            .ok_or(CodecError::OutOfBounds)?;
        let mut output = alloc_pixel_buffer(pixel_type, total_samples);
        for plane_s in 0..planes {
            let planar_opt = (ifd.planar_config == 2).then_some(plane_s);
            let plane_base = plane_s * strips_per_plane;
            for strip_idx_in_plane in 0..strips_per_plane {
                let (off, end, row_start, strip_rows, expected_bytes) =
                    strip_ranges[plane_base + strip_idx_in_plane];
                let raw = bytes.get(off..end).ok_or(CodecError::OutOfBounds)?;
                let strip_limit = full_strip_bytes
                    .max(expected_bytes)
                    .saturating_add(4096)
                    .min(MAX_DECODED_IMAGE_BYTES);
                let decompressed = decompress_chunk_bounded_with_photometric(
                    ifd.compression,
                    raw,
                    jpeg_tables,
                    strip_limit,
                    Some(ifd.photometric),
                )?;
                for r in 0..strip_rows {
                    let start = r.checked_mul(row_bytes).ok_or(CodecError::OutOfBounds)?;
                    let row_end = start
                        .checked_add(row_bytes)
                        .ok_or(CodecError::OutOfBounds)?;
                    let row_slice = decompressed
                        .get(start..row_end)
                        .ok_or(CodecError::OutOfBounds)?;
                    let decoded_row = decode_row_to_typed(
                        row_slice,
                        encoding,
                        row_samples,
                        spp_in_chunk,
                        ifd.predictor,
                        ifd.little_endian,
                        ifd.fill_order,
                        predecoded_u8,
                    )?;
                    copy_row_samples(
                        &mut output,
                        &decoded_row,
                        row_start + r,
                        0,
                        width,
                        width,
                        spp,
                        planar_opt,
                    );
                }
            }
        }
        Ok(ImagePlane {
            c,
            z,
            t,
            width: ifd.width,
            height: ifd.height,
            samples_per_pixel: ifd.samples_per_pixel,
            source_pixel_type: pixel_type,
            effective_bit_depth,
            pixels: output,
            label,
        })
    }
}

/// Decode a standard Classic TIFF or BigTIFF into a `DecodedImage`.
pub fn decode_tiff(bytes: &[u8], name: &str) -> Result<DecodedImage, CodecError> {
    let doc = TiffDocument::parse(bytes)?;
    decode_tiff_source(&mut TiffBytesSource(bytes), &doc, name)
}

/// Decode a TIFF from any source, reading only the tags and pixel chunks it needs.
pub(crate) fn decode_tiff_source(
    source: &mut impl TiffSource,
    doc: &TiffDocument,
    name: &str,
) -> Result<DecodedImage, CodecError> {
    let first = &doc.ifds[0];
    let format = if doc.is_bigtiff {
        DetectedFormat::BigTiff
    } else {
        DetectedFormat::Tiff
    };

    // Only decode full-resolution main IFDs (skip reduced-resolution pyramid pages in the main chain)
    let mut full_res_indices = Vec::new();
    for (idx, ifd) in doc.ifds.iter().enumerate() {
        if idx == 0 || (ifd.new_subfile_type & 1) == 0 {
            full_res_indices.push(idx);
        }
    }
    if full_res_indices.len() > MAX_PLANES {
        return Err(CodecError::OutOfBounds);
    }

    let mut planes = Vec::with_capacity(full_res_indices.len());
    let mut cumulative_bytes = 0usize;
    for (z_idx, &ifd_idx) in full_res_indices.iter().enumerate() {
        let ifd = &doc.ifds[ifd_idx];
        let est = estimate_ifd_decoded_bytes(ifd).ok_or(CodecError::OutOfBounds)?;
        if cumulative_bytes
            .checked_add(est)
            .is_none_or(|tot| tot > MAX_DECODED_IMAGE_BYTES)
        {
            return Err(CodecError::OutOfBounds);
        }
        let plane = source.plane(ifd, z_idx, None)?;
        cumulative_bytes = cumulative_bytes
            .checked_add(plane.pixels.byte_len())
            .ok_or(CodecError::OutOfBounds)?;
        if cumulative_bytes > MAX_DECODED_IMAGE_BYTES {
            return Err(CodecError::OutOfBounds);
        }
        planes.push(plane);
    }

    let first_plane = planes
        .first()
        .ok_or_else(|| CodecError::MalformedHeader("No decodable planes in TIFF".to_string()))?;
    let source_pixel_type = first_plane.source_pixel_type;
    let effective_bit_depth = first_plane.effective_bit_depth;
    let calibration = source.calibration(first)?;
    let pyramid_levels = doc.inspect_pyramid_levels();

    let mut metadata = BTreeMap::new();
    if let Some(desc) = source.ascii(first, TAG_IMAGE_DESCRIPTION)? {
        metadata.insert("image_description".to_string(), desc);
    }
    if let Some(sw) = source.ascii(first, TAG_SOFTWARE)? {
        metadata.insert("software".to_string(), sw);
    }
    metadata.insert("compression".to_string(), first.compression.to_string());
    metadata.insert("predictor".to_string(), first.predictor.to_string());
    metadata.insert("ifd_count".to_string(), doc.ifds.len().to_string());
    if let Ok(enc) = first.sample_encoding() {
        if let Some(lbl) = enc.source_dtype_label() {
            metadata.insert("tiff.source_dtype".to_string(), lbl.to_string());
        }
    }

    let channels = (0..usize::from(first.samples_per_pixel))
        .map(|i| ChannelMeta {
            index: i,
            id: format!("Channel:{i}"),
            name: if first.samples_per_pixel == 1 {
                "Gray".to_string()
            } else {
                match i {
                    0 => "Red".to_string(),
                    1 => "Green".to_string(),
                    2 => "Blue".to_string(),
                    3 => "Alpha".to_string(),
                    _ => format!("Channel {i}"),
                }
            },
            color_hex: None,
            excitation_nm: None,
            emission_nm: None,
            fluorophore: None,
            exposure_ms: None,
            display_min: None,
            display_max: None,
        })
        .collect();

    Ok(DecodedImage {
        format,
        name: name.to_string(),
        size_x: first.width,
        size_y: first.height,
        size_z: planes.len(),
        size_c: usize::from(first.samples_per_pixel),
        size_t: 1,
        dimension_order: "XYZCT".to_string(),
        source_pixel_type,
        effective_bit_depth,
        calibration,
        channels,
        pyramid_levels,
        planes,
        linearization_applied: None,
        metadata,
        embedded_rois: Vec::new(),
    })
}

// ============================================================================
// Pure-Rust TIFF / BigTIFF Encoders (for synthetic fixtures & tests)
// ============================================================================

#[derive(Debug, Clone)]
pub enum TiffExtraTagValue {
    Ascii(String),
    Short(Vec<u16>),
    Long(Vec<u32>),
    Rational(u32, u32),
    Bytes(Vec<u8>),
}

#[derive(Debug, Clone)]
pub struct TiffWritePage {
    pub width: u32,
    pub height: u32,
    pub bits_per_sample: u16,
    pub samples_per_pixel: u16,
    pub sample_format: u16,
    pub photometric: u16,
    pub compression: u16,
    pub predictor: u16,
    pub description: Option<String>,
    pub raw_strip_data: Vec<u8>,
    pub tile_size: Option<(u32, u32)>,
    pub tiles: Option<Vec<Vec<u8>>>,
    pub extra_tags: BTreeMap<u16, TiffExtraTagValue>,
    pub sub_ifds: Vec<TiffWritePage>,
}

impl TiffWritePage {
    pub fn from_u8(
        width: u32,
        height: u32,
        samples_per_pixel: u16,
        pixels: &[u8],
        description: Option<&str>,
    ) -> Result<Self, CodecError> {
        let expected = (width as usize)
            .checked_mul(height as usize)
            .and_then(|n| n.checked_mul(usize::from(samples_per_pixel)))
            .ok_or(CodecError::OutOfBounds)?;
        if pixels.len() != expected {
            return Err(CodecError::OutOfBounds);
        }
        Ok(Self {
            width,
            height,
            bits_per_sample: 8,
            samples_per_pixel,
            sample_format: 1,
            photometric: if samples_per_pixel >= 3 { 2 } else { 1 },
            compression: COMPRESSION_NONE,
            predictor: 1,
            description: description.map(ToString::to_string),
            raw_strip_data: pixels.to_vec(),
            tile_size: None,
            tiles: None,
            extra_tags: BTreeMap::new(),
            sub_ifds: Vec::new(),
        })
    }

    pub fn from_u16(
        width: u32,
        height: u32,
        samples_per_pixel: u16,
        pixels: &[u16],
        description: Option<&str>,
    ) -> Result<Self, CodecError> {
        let expected = (width as usize)
            .checked_mul(height as usize)
            .and_then(|n| n.checked_mul(usize::from(samples_per_pixel)))
            .ok_or(CodecError::OutOfBounds)?;
        if pixels.len() != expected {
            return Err(CodecError::OutOfBounds);
        }
        let mut raw = Vec::with_capacity(pixels.len() * 2);
        for &p in pixels {
            raw.extend_from_slice(&p.to_le_bytes());
        }
        Ok(Self {
            width,
            height,
            bits_per_sample: 16,
            samples_per_pixel,
            sample_format: 1,
            photometric: if samples_per_pixel >= 3 { 2 } else { 1 },
            compression: COMPRESSION_NONE,
            predictor: 1,
            description: description.map(ToString::to_string),
            raw_strip_data: raw,
            tile_size: None,
            tiles: None,
            extra_tags: BTreeMap::new(),
            sub_ifds: Vec::new(),
        })
    }

    pub fn from_f32(
        width: u32,
        height: u32,
        samples_per_pixel: u16,
        pixels: &[f32],
        description: Option<&str>,
    ) -> Result<Self, CodecError> {
        let expected = (width as usize)
            .checked_mul(height as usize)
            .and_then(|n| n.checked_mul(usize::from(samples_per_pixel)))
            .ok_or(CodecError::OutOfBounds)?;
        if pixels.len() != expected {
            return Err(CodecError::OutOfBounds);
        }
        let mut raw = Vec::with_capacity(pixels.len() * 4);
        for &p in pixels {
            raw.extend_from_slice(&p.to_le_bytes());
        }
        Ok(Self {
            width,
            height,
            bits_per_sample: 32,
            samples_per_pixel,
            sample_format: 3,
            photometric: if samples_per_pixel >= 3 { 2 } else { 1 },
            compression: COMPRESSION_NONE,
            predictor: 1,
            description: description.map(ToString::to_string),
            raw_strip_data: raw,
            tile_size: None,
            tiles: None,
            extra_tags: BTreeMap::new(),
            sub_ifds: Vec::new(),
        })
    }

    pub fn from_f16(
        width: u32,
        height: u32,
        samples_per_pixel: u16,
        pixels: &[f32],
        description: Option<&str>,
    ) -> Result<Self, CodecError> {
        let expected = (width as usize)
            .checked_mul(height as usize)
            .and_then(|n| n.checked_mul(usize::from(samples_per_pixel)))
            .ok_or(CodecError::OutOfBounds)?;
        if pixels.len() != expected {
            return Err(CodecError::OutOfBounds);
        }
        let mut raw = Vec::with_capacity(pixels.len() * 2);
        for &p in pixels {
            raw.extend_from_slice(&f16::from_f32(p).to_bits().to_le_bytes());
        }
        Ok(Self {
            width,
            height,
            bits_per_sample: 16,
            samples_per_pixel,
            sample_format: 3,
            photometric: if samples_per_pixel >= 3 { 2 } else { 1 },
            compression: COMPRESSION_NONE,
            predictor: 1,
            description: description.map(ToString::to_string),
            raw_strip_data: raw,
            tile_size: None,
            tiles: None,
            extra_tags: BTreeMap::new(),
            sub_ifds: Vec::new(),
        })
    }
}

struct EncodedTag {
    tag: u16,
    field_type: u16,
    count: u64,
    data: Vec<u8>,
}

fn push_u16_le(v: &[u16]) -> Vec<u8> {
    let mut out = Vec::with_capacity(v.len() * 2);
    for &x in v {
        out.extend_from_slice(&x.to_le_bytes());
    }
    out
}

fn push_u32_le(v: &[u32]) -> Vec<u8> {
    let mut out = Vec::with_capacity(v.len() * 4);
    for &x in v {
        out.extend_from_slice(&x.to_le_bytes());
    }
    out
}

fn push_u64_le(v: &[u64]) -> Vec<u8> {
    let mut out = Vec::with_capacity(v.len() * 8);
    for &x in v {
        out.extend_from_slice(&x.to_le_bytes());
    }
    out
}

fn write_page_into_buf(
    buf: &mut Vec<u8>,
    page: &TiffWritePage,
    bigtiff: bool,
) -> Result<(usize, usize), CodecError> {
    // Recursively write any SubIFDs first so we have their offsets
    let mut sub_ifd_offsets = Vec::new();
    for sub in &page.sub_ifds {
        let (sub_off, _) = write_page_into_buf(buf, sub, bigtiff)?;
        sub_ifd_offsets.push(sub_off as u64);
    }

    // Write image data (either tiles or single strip)
    let mut tag_map: BTreeMap<u16, EncodedTag> = BTreeMap::new();
    let add_tag = |map: &mut BTreeMap<u16, EncodedTag>,
                   tag: u16,
                   field_type: u16,
                   count: u64,
                   data: Vec<u8>| {
        map.insert(
            tag,
            EncodedTag {
                tag,
                field_type,
                count,
                data,
            },
        );
    };

    add_tag(
        &mut tag_map,
        TAG_IMAGE_WIDTH,
        TYPE_LONG,
        1,
        page.width.to_le_bytes().to_vec(),
    );
    add_tag(
        &mut tag_map,
        TAG_IMAGE_LENGTH,
        TYPE_LONG,
        1,
        page.height.to_le_bytes().to_vec(),
    );
    let bps_vec = vec![page.bits_per_sample; usize::from(page.samples_per_pixel)];
    add_tag(
        &mut tag_map,
        TAG_BITS_PER_SAMPLE,
        TYPE_SHORT,
        bps_vec.len() as u64,
        push_u16_le(&bps_vec),
    );
    add_tag(
        &mut tag_map,
        TAG_COMPRESSION,
        TYPE_SHORT,
        1,
        page.compression.to_le_bytes().to_vec(),
    );
    add_tag(
        &mut tag_map,
        TAG_PHOTOMETRIC,
        TYPE_SHORT,
        1,
        page.photometric.to_le_bytes().to_vec(),
    );
    add_tag(
        &mut tag_map,
        TAG_SAMPLES_PER_PIXEL,
        TYPE_SHORT,
        1,
        page.samples_per_pixel.to_le_bytes().to_vec(),
    );
    add_tag(
        &mut tag_map,
        TAG_PLANAR_CONFIGURATION,
        TYPE_SHORT,
        1,
        1u16.to_le_bytes().to_vec(),
    );
    if page.predictor != 1 {
        add_tag(
            &mut tag_map,
            TAG_PREDICTOR,
            TYPE_SHORT,
            1,
            page.predictor.to_le_bytes().to_vec(),
        );
    }
    let sf_vec = vec![page.sample_format; usize::from(page.samples_per_pixel)];
    add_tag(
        &mut tag_map,
        TAG_SAMPLE_FORMAT,
        TYPE_SHORT,
        sf_vec.len() as u64,
        push_u16_le(&sf_vec),
    );

    if let Some(desc) = &page.description {
        let mut ascii = desc.as_bytes().to_vec();
        ascii.push(0);
        add_tag(
            &mut tag_map,
            TAG_IMAGE_DESCRIPTION,
            TYPE_ASCII,
            ascii.len() as u64,
            ascii,
        );
    }

    if let (Some((tw, th)), Some(tiles)) = (page.tile_size, &page.tiles) {
        let mut tile_offsets = Vec::with_capacity(tiles.len());
        let mut tile_counts = Vec::with_capacity(tiles.len());
        for tile in tiles {
            let off = buf.len() as u64;
            buf.extend_from_slice(tile);
            tile_offsets.push(off);
            tile_counts.push(tile.len() as u64);
        }
        add_tag(
            &mut tag_map,
            TAG_TILE_WIDTH,
            TYPE_LONG,
            1,
            tw.to_le_bytes().to_vec(),
        );
        add_tag(
            &mut tag_map,
            TAG_TILE_LENGTH,
            TYPE_LONG,
            1,
            th.to_le_bytes().to_vec(),
        );
        if bigtiff {
            add_tag(
                &mut tag_map,
                TAG_TILE_OFFSETS,
                TYPE_LONG8,
                tile_offsets.len() as u64,
                push_u64_le(&tile_offsets),
            );
            add_tag(
                &mut tag_map,
                TAG_TILE_BYTE_COUNTS,
                TYPE_LONG8,
                tile_counts.len() as u64,
                push_u64_le(&tile_counts),
            );
        } else {
            let offs32: Vec<u32> = tile_offsets.iter().map(|&v| v as u32).collect();
            let cnts32: Vec<u32> = tile_counts.iter().map(|&v| v as u32).collect();
            add_tag(
                &mut tag_map,
                TAG_TILE_OFFSETS,
                TYPE_LONG,
                offs32.len() as u64,
                push_u32_le(&offs32),
            );
            add_tag(
                &mut tag_map,
                TAG_TILE_BYTE_COUNTS,
                TYPE_LONG,
                cnts32.len() as u64,
                push_u32_le(&cnts32),
            );
        }
    } else {
        let strip_off = buf.len() as u64;
        buf.extend_from_slice(&page.raw_strip_data);
        let strip_len = page.raw_strip_data.len() as u64;
        if bigtiff {
            add_tag(
                &mut tag_map,
                TAG_STRIP_OFFSETS,
                TYPE_LONG8,
                1,
                strip_off.to_le_bytes().to_vec(),
            );
            add_tag(
                &mut tag_map,
                TAG_STRIP_BYTE_COUNTS,
                TYPE_LONG8,
                1,
                strip_len.to_le_bytes().to_vec(),
            );
        } else {
            add_tag(
                &mut tag_map,
                TAG_STRIP_OFFSETS,
                TYPE_LONG,
                1,
                (strip_off as u32).to_le_bytes().to_vec(),
            );
            add_tag(
                &mut tag_map,
                TAG_STRIP_BYTE_COUNTS,
                TYPE_LONG,
                1,
                (strip_len as u32).to_le_bytes().to_vec(),
            );
        }
        add_tag(
            &mut tag_map,
            TAG_ROWS_PER_STRIP,
            TYPE_LONG,
            1,
            page.height.to_le_bytes().to_vec(),
        );
    }

    if !sub_ifd_offsets.is_empty() {
        if bigtiff {
            add_tag(
                &mut tag_map,
                TAG_SUB_IFDS,
                TYPE_IFD8,
                sub_ifd_offsets.len() as u64,
                push_u64_le(&sub_ifd_offsets),
            );
        } else {
            let offs32: Vec<u32> = sub_ifd_offsets.iter().map(|&v| v as u32).collect();
            add_tag(
                &mut tag_map,
                TAG_SUB_IFDS,
                TYPE_IFD,
                offs32.len() as u64,
                push_u32_le(&offs32),
            );
        }
    }

    for (&tag_id, val) in &page.extra_tags {
        match val {
            TiffExtraTagValue::Ascii(s) => {
                let mut b = s.as_bytes().to_vec();
                b.push(0);
                add_tag(&mut tag_map, tag_id, TYPE_ASCII, b.len() as u64, b);
            }
            TiffExtraTagValue::Short(v) => {
                add_tag(
                    &mut tag_map,
                    tag_id,
                    TYPE_SHORT,
                    v.len() as u64,
                    push_u16_le(v),
                );
            }
            TiffExtraTagValue::Long(v) => {
                add_tag(
                    &mut tag_map,
                    tag_id,
                    TYPE_LONG,
                    v.len() as u64,
                    push_u32_le(v),
                );
            }
            TiffExtraTagValue::Rational(num, den) => {
                let mut b = Vec::with_capacity(8);
                b.extend_from_slice(&num.to_le_bytes());
                b.extend_from_slice(&den.to_le_bytes());
                add_tag(&mut tag_map, tag_id, TYPE_RATIONAL, 1, b);
            }
            TiffExtraTagValue::Bytes(b) => {
                add_tag(&mut tag_map, tag_id, TYPE_BYTE, b.len() as u64, b.clone());
            }
        }
    }

    // Write out-of-line tag payloads first
    let inline_limit = if bigtiff { 8usize } else { 4usize };
    let mut payload_offsets: BTreeMap<u16, u64> = BTreeMap::new();
    for (&tag_id, entry) in &tag_map {
        if entry.data.len() > inline_limit {
            if buf.len() % 2 != 0 {
                buf.push(0);
            }
            let off = buf.len() as u64;
            buf.extend_from_slice(&entry.data);
            payload_offsets.insert(tag_id, off);
        }
    }

    // Align IFD on even boundary
    if buf.len() % 2 != 0 {
        buf.push(0);
    }
    let ifd_offset = buf.len();
    if bigtiff {
        buf.extend_from_slice(&(tag_map.len() as u64).to_le_bytes());
        for entry in tag_map.values() {
            buf.extend_from_slice(&entry.tag.to_le_bytes());
            buf.extend_from_slice(&entry.field_type.to_le_bytes());
            buf.extend_from_slice(&entry.count.to_le_bytes());
            if entry.data.len() <= 8 {
                let mut inline = [0u8; 8];
                inline[..entry.data.len()].copy_from_slice(&entry.data);
                buf.extend_from_slice(&inline);
            } else {
                let off = payload_offsets[&entry.tag];
                buf.extend_from_slice(&off.to_le_bytes());
            }
        }
        let next_ptr_pos = buf.len();
        buf.extend_from_slice(&0u64.to_le_bytes());
        Ok((ifd_offset, next_ptr_pos))
    } else {
        buf.extend_from_slice(&(tag_map.len() as u16).to_le_bytes());
        for entry in tag_map.values() {
            buf.extend_from_slice(&entry.tag.to_le_bytes());
            buf.extend_from_slice(&entry.field_type.to_le_bytes());
            buf.extend_from_slice(&(entry.count as u32).to_le_bytes());
            if entry.data.len() <= 4 {
                let mut inline = [0u8; 4];
                inline[..entry.data.len()].copy_from_slice(&entry.data);
                buf.extend_from_slice(&inline);
            } else {
                let off = payload_offsets[&entry.tag] as u32;
                buf.extend_from_slice(&off.to_le_bytes());
            }
        }
        let next_ptr_pos = buf.len();
        buf.extend_from_slice(&0u32.to_le_bytes());
        Ok((ifd_offset, next_ptr_pos))
    }
}

/// Encode one or more pages into a Classic TIFF (v42) or BigTIFF (v43) byte vector.
pub fn encode_tiff_pages(pages: &[TiffWritePage], bigtiff: bool) -> Result<Vec<u8>, CodecError> {
    if pages.is_empty() {
        return Err(CodecError::MalformedHeader(
            "Cannot encode TIFF with zero pages".to_string(),
        ));
    }
    let mut buf = Vec::new();
    let mut prev_next_ptr_pos: usize;
    if bigtiff {
        buf.extend_from_slice(b"II");
        buf.extend_from_slice(&43u16.to_le_bytes());
        buf.extend_from_slice(&8u16.to_le_bytes());
        buf.extend_from_slice(&0u16.to_le_bytes());
        prev_next_ptr_pos = buf.len();
        buf.extend_from_slice(&0u64.to_le_bytes());
    } else {
        buf.extend_from_slice(b"II");
        buf.extend_from_slice(&42u16.to_le_bytes());
        prev_next_ptr_pos = buf.len();
        buf.extend_from_slice(&0u32.to_le_bytes());
    }

    for page in pages {
        let (ifd_off, next_ptr_pos) = write_page_into_buf(&mut buf, page, bigtiff)?;
        if bigtiff {
            buf[prev_next_ptr_pos..prev_next_ptr_pos + 8]
                .copy_from_slice(&(ifd_off as u64).to_le_bytes());
        } else {
            buf[prev_next_ptr_pos..prev_next_ptr_pos + 4]
                .copy_from_slice(&(ifd_off as u32).to_le_bytes());
        }
        prev_next_ptr_pos = next_ptr_pos;
    }

    Ok(buf)
}

/// Encode a single 8-bit unsigned TIFF image.
pub fn encode_tiff_u8(
    width: u32,
    height: u32,
    samples_per_pixel: u16,
    pixels: &[u8],
    description: Option<&str>,
) -> Result<Vec<u8>, CodecError> {
    let page = TiffWritePage::from_u8(width, height, samples_per_pixel, pixels, description)?;
    encode_tiff_pages(&[page], false)
}

/// Encode a single 16-bit unsigned TIFF image.
pub fn encode_tiff_u16(
    width: u32,
    height: u32,
    samples_per_pixel: u16,
    pixels: &[u16],
    description: Option<&str>,
) -> Result<Vec<u8>, CodecError> {
    let page = TiffWritePage::from_u16(width, height, samples_per_pixel, pixels, description)?;
    encode_tiff_pages(&[page], false)
}

/// Encode a single 32-bit IEEE-754 float TIFF image.
pub fn encode_tiff_f32(
    width: u32,
    height: u32,
    samples_per_pixel: u16,
    pixels: &[f32],
    description: Option<&str>,
) -> Result<Vec<u8>, CodecError> {
    let page = TiffWritePage::from_f32(width, height, samples_per_pixel, pixels, description)?;
    encode_tiff_pages(&[page], false)
}
