//! Clean-room, pure-Rust, `#![forbid(unsafe_code)]` HDF5 file reader.
//!
//! Supports:
//! - Superblocks v0, v1, v2, and v3 (`\x89HDF\r\n\x1a\n`)
//! - Object headers v1 and v2 (including continuation blocks `OCHK` and shared messages)
//! - Group storage: v1 Symbol Tables (`TREE` + `SNOD` + `HEAP`), v2 compact Link messages,
//!   and v2 dense Links (`FRHP`/`FHDB`/`FHIB` fractal heaps + `BTHD`/`BTLF`/`BTIN` v2 B-trees)
//! - Attributes: compact inline (`0x000C`) and dense (`0x0015` + fractal heap / v2 B-tree)
//! - Dataset storage layouts: compact, contiguous, and chunked (v3 v1 B-tree `TREE`,
//!   v4 single-chunk, implicit, fixed-array `FAHD`/`FADB`, extensible-array `EAHD`/`EAIB`/`EADB`/`EASB`,
//!   and v2 B-tree `BTHD`/`BTLF`/`BTIN`)
//! - Filter pipelines: `deflate` (zlib via `flate2`), `shuffle` (byte unshuffle), `fletcher32`
//! - Datatypes: signed/unsigned integers (8/16/32/64-bit), IEEE floats (`f16`, `f32`, `f64`),
//!   fixed-length & variable-length ASCII/UTF-8 strings (Global Heap `GCOL`), enums, compounds
//! - Lazy 3D slice reader `read_dataset_slice_3d` that decompresses only intersecting chunks
//! - Strict bounds checks, recursion-depth cap (`<= 32`), cycle detection, and
//!   `MAX_DECODED_IMAGE_BYTES` allocation guard.

use crate::error::CodecError;
use crate::tiff_io::MAX_DECODED_IMAGE_BYTES;
use flate2::read::ZlibDecoder;
use half::f16;
use std::collections::{BTreeMap, HashSet};
use std::io::{Cursor, Read};
use std::ops::Range;

pub const HDF5_MAGIC: &[u8; 8] = b"\x89HDF\r\n\x1a\n";

const MAX_RECURSION_DEPTH: usize = 32;
const MAX_OHDR_CONTINUATIONS: usize = 4096;
const MAX_BTREE_NODES: usize = 262_144;
const MAX_CHUNKS_PER_READ: usize = 524_288;
const MAX_LINKS_PER_GROUP: usize = 262_144;
const MAX_ATTRS_PER_OBJECT: usize = 65_536;
const MAX_GCOL_OBJECTS: usize = 1_048_576;

const FILTER_DEFLATE: u16 = 1;
const FILTER_SHUFFLE: u16 = 2;
const FILTER_FLETCHER32: u16 = 3;

const MSG_NIL: u16 = 0x0000;
const MSG_DATASPACE: u16 = 0x0001;
const MSG_LINK_INFO: u16 = 0x0002;
const MSG_DATATYPE: u16 = 0x0003;
const MSG_FILL_VALUE_OLD: u16 = 0x0004;
const MSG_FILL_VALUE: u16 = 0x0005;
const MSG_LINK: u16 = 0x0006;
const MSG_DATA_LAYOUT: u16 = 0x0008;
const MSG_FILTER_PIPELINE: u16 = 0x000B;
const MSG_ATTRIBUTE: u16 = 0x000C;
const MSG_OHDR_CONTINUATION: u16 = 0x0010;
const MSG_SYMBOL_TABLE: u16 = 0x0011;
const MSG_ATTRIBUTE_INFO: u16 = 0x0015;

// ============================================================================
// Public Types
// ============================================================================

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Hdf5ByteOrder {
    Little,
    Big,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Hdf5StringPadding {
    NullTerm,
    NullPad,
    SpacePad,
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Hdf5CompoundMember {
    pub name: String,
    pub byte_offset: usize,
    pub datatype: Hdf5Datatype,
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub enum Hdf5Datatype {
    FixedPoint {
        size: usize,
        signed: bool,
        byte_order: Hdf5ByteOrder,
        bit_precision: u16,
    },
    Float {
        size: usize,
        byte_order: Hdf5ByteOrder,
    },
    FixedString {
        size: usize,
        padding: Hdf5StringPadding,
        utf8: bool,
    },
    VarLenString {
        padding: Hdf5StringPadding,
        utf8: bool,
    },
    VarLenSequence {
        base: Box<Hdf5Datatype>,
    },
    Compound {
        size: usize,
        members: Vec<Hdf5CompoundMember>,
    },
    Opaque {
        size: usize,
    },
}

impl Hdf5Datatype {
    pub fn element_size(&self, offset_size: usize) -> usize {
        match self {
            Self::FixedPoint { size, .. }
            | Self::Float { size, .. }
            | Self::FixedString { size, .. }
            | Self::Compound { size, .. }
            | Self::Opaque { size } => *size,
            Self::VarLenString { .. } | Self::VarLenSequence { .. } => 4 + offset_size + 4,
        }
    }
}

#[derive(Debug, Clone)]
pub struct Hdf5DatasetInfo {
    pub shape: Vec<u64>,
    pub datatype: Hdf5Datatype,
    pub chunk_shape: Option<Vec<u64>>,
    pub filters: Vec<u16>,
    pub element_size: usize,
}

#[derive(Debug, Clone)]
pub struct Hdf5Attribute {
    pub name: String,
    pub shape: Vec<u64>,
    pub datatype: Hdf5Datatype,
    pub raw_data: Vec<u8>,
}

// ============================================================================
// Internal Structures
// ============================================================================

#[derive(Debug, Clone)]
struct Superblock {
    version: u8,
    offset_size: usize,
    length_size: usize,
    base_addr: u64,
    root_group_addr: u64,
    root_symbol_table: Option<(u64, u64)>,
}

#[derive(Debug, Clone)]
struct Dataspace {
    dims: Vec<u64>,
    is_null: bool,
}

impl Dataspace {
    fn num_elements(&self) -> Option<u64> {
        if self.is_null {
            return Some(0);
        }
        let mut total = 1u64;
        for &d in &self.dims {
            total = total.checked_mul(d)?;
        }
        Some(total)
    }
}

#[derive(Debug, Clone)]
struct FilterSpec {
    id: u16,
    flags: u16,
    cd_values: Vec<u32>,
}

#[derive(Debug, Clone)]
enum ChunkIndex {
    V1BTree {
        btree_addr: u64,
    },
    SingleChunk {
        addr: u64,
        filtered_size: Option<u64>,
        filter_mask: u32,
    },
    Implicit {
        addr: u64,
    },
    FixedArray {
        addr: u64,
    },
    ExtensibleArray {
        addr: u64,
    },
    V2BTree {
        addr: u64,
    },
}

#[derive(Debug, Clone)]
enum DataLayout {
    Compact {
        data: Vec<u8>,
    },
    Contiguous {
        addr: u64,
        size: u64,
    },
    Chunked {
        chunk_dims: Vec<u64>,
        index: ChunkIndex,
    },
}

#[derive(Debug, Clone)]
enum LinkTarget {
    Hard(u64),
    Soft(String),
}

#[derive(Debug, Clone)]
struct LinkEntry {
    name: String,
    target: LinkTarget,
}

#[derive(Debug, Clone)]
struct LinkInfoMsg {
    fractal_heap_addr: u64,
    name_btree_addr: u64,
}

#[derive(Debug, Clone)]
struct AttrInfoMsg {
    fractal_heap_addr: u64,
    name_btree_addr: u64,
}

#[derive(Debug, Default)]
struct ObjectHeader {
    dataspace: Option<Dataspace>,
    datatype: Option<Hdf5Datatype>,
    layout: Option<DataLayout>,
    filters: Vec<FilterSpec>,
    fill_value: Option<Vec<u8>>,
    symbol_table: Option<(u64, u64)>,
    link_info: Option<LinkInfoMsg>,
    attr_info: Option<AttrInfoMsg>,
    links: Vec<LinkEntry>,
    attributes: Vec<Hdf5Attribute>,
}

#[derive(Debug, Clone)]
struct ChunkDescriptor {
    offsets: Vec<u64>,
    addr: u64,
    size_on_disk: u64,
    filter_mask: u32,
}

#[derive(Debug, Clone)]
struct FractalHeapHeader {
    heap_id_len: usize,
    flags: u8,
    max_size_managed_obj: u32,
    huge_btree_addr: u64,
    table_width: usize,
    starting_block_size: u64,
    max_direct_block_size: u64,
    max_heap_size_bits: u16,
    root_block_addr: u64,
    cur_num_rows_root_indirect: usize,
    io_filters_encoded_len: usize,
    filtered_root_dblock_size: Option<u64>,
    filters: Vec<FilterSpec>,
}

// ============================================================================
// Reader / Bounds-Checked Primitives
// ============================================================================

#[derive(Clone, Copy)]
struct SliceReader<'a> {
    data: &'a [u8],
    pos: usize,
}

impl<'a> SliceReader<'a> {
    fn new(data: &'a [u8], pos: usize) -> Result<Self, CodecError> {
        if pos > data.len() {
            return Err(CodecError::OutOfBounds);
        }
        Ok(Self { data, pos })
    }

    fn remaining(&self) -> usize {
        self.data.len().saturating_sub(self.pos)
    }

    fn skip(&mut self, n: usize) -> Result<(), CodecError> {
        let end = self.pos.checked_add(n).ok_or(CodecError::OutOfBounds)?;
        if end > self.data.len() {
            return Err(CodecError::OutOfBounds);
        }
        self.pos = end;
        Ok(())
    }

    fn read_bytes(&mut self, n: usize) -> Result<&'a [u8], CodecError> {
        let end = self.pos.checked_add(n).ok_or(CodecError::OutOfBounds)?;
        let s = self
            .data
            .get(self.pos..end)
            .ok_or(CodecError::OutOfBounds)?;
        self.pos = end;
        Ok(s)
    }

    fn read_u8(&mut self) -> Result<u8, CodecError> {
        Ok(self.read_bytes(1)?[0])
    }

    fn read_u16_le(&mut self) -> Result<u16, CodecError> {
        let b = self.read_bytes(2)?;
        Ok(u16::from_le_bytes([b[0], b[1]]))
    }

    fn read_u32_le(&mut self) -> Result<u32, CodecError> {
        let b = self.read_bytes(4)?;
        Ok(u32::from_le_bytes([b[0], b[1], b[2], b[3]]))
    }

    fn read_u64_le(&mut self) -> Result<u64, CodecError> {
        let b = self.read_bytes(8)?;
        Ok(u64::from_le_bytes([
            b[0], b[1], b[2], b[3], b[4], b[5], b[6], b[7],
        ]))
    }

    fn read_uint_le(&mut self, size: usize) -> Result<u64, CodecError> {
        if size == 0 || size > 8 {
            return Err(CodecError::MalformedHeader(format!(
                "Invalid HDF5 integer field width: {size}"
            )));
        }
        let b = self.read_bytes(size)?;
        let mut buf = [0u8; 8];
        buf[..size].copy_from_slice(b);
        Ok(u64::from_le_bytes(buf))
    }

    fn align_from(&mut self, origin: usize, align: usize) -> Result<(), CodecError> {
        if align <= 1 {
            return Ok(());
        }
        let rel = self.pos.saturating_sub(origin);
        let rem = rel % align;
        if rem != 0 {
            self.skip(align - rem)?;
        }
        Ok(())
    }
}

fn read_uint_le_slice(b: &[u8]) -> Result<u64, CodecError> {
    if b.is_empty() || b.len() > 8 {
        return Err(CodecError::MalformedHeader(format!(
            "Invalid HDF5 uint width: {}",
            b.len()
        )));
    }
    let mut buf = [0u8; 8];
    buf[..b.len()].copy_from_slice(b);
    Ok(u64::from_le_bytes(buf))
}

fn min_bytes_for_u64(v: u64) -> usize {
    if v == 0 {
        1
    } else {
        let bits = 64 - v.leading_zeros();
        (bits as usize).div_ceil(8).max(1)
    }
}

/// Returns `true` if `bytes` begins with the 8-byte HDF5 signature (at offset 0 or a standard
/// power-of-two userblock offset up to 4096 bytes).
pub fn is_hdf5_magic(bytes: &[u8]) -> bool {
    find_superblock_offset(bytes).is_some()
}

fn find_superblock_offset(bytes: &[u8]) -> Option<usize> {
    if bytes.len() >= 8 && &bytes[0..8] == HDF5_MAGIC {
        return Some(0);
    }
    let mut off = 512usize;
    while off <= 65_536 && off.checked_add(8).is_some_and(|e| e <= bytes.len()) {
        if &bytes[off..off + 8] == HDF5_MAGIC {
            return Some(off);
        }
        off = off.saturating_mul(2);
    }
    None
}

// ============================================================================
// Hdf5File
// ============================================================================

pub struct Hdf5File<'a> {
    data: &'a [u8],
    sb: Superblock,
}

impl<'a> Hdf5File<'a> {
    /// Open an HDF5 file from an in-memory byte slice.
    pub fn open(bytes: &'a [u8]) -> Result<Self, CodecError> {
        let sb_off = find_superblock_offset(bytes).ok_or(CodecError::InvalidMagic)?;
        let sb = parse_superblock(bytes, sb_off)?;
        Ok(Self { data: bytes, sb })
    }

    pub fn superblock_version(&self) -> u8 {
        self.sb.version
    }

    fn undef_addr(&self) -> u64 {
        if self.sb.offset_size >= 8 {
            u64::MAX
        } else {
            (1u64 << (self.sb.offset_size * 8)) - 1
        }
    }

    fn is_undef_addr(&self, addr: u64) -> bool {
        addr == self.undef_addr()
    }

    fn resolve_addr(&self, addr: u64) -> Result<usize, CodecError> {
        if self.is_undef_addr(addr) {
            return Err(CodecError::OutOfBounds);
        }
        let abs = self
            .sb
            .base_addr
            .checked_add(addr)
            .ok_or(CodecError::OutOfBounds)?;
        let off = usize::try_from(abs).map_err(|_| CodecError::OutOfBounds)?;
        if off >= self.data.len() {
            return Err(CodecError::OutOfBounds);
        }
        Ok(off)
    }

    fn read_offset(&self, r: &mut SliceReader<'_>) -> Result<u64, CodecError> {
        r.read_uint_le(self.sb.offset_size)
    }

    fn read_length(&self, r: &mut SliceReader<'_>) -> Result<u64, CodecError> {
        r.read_uint_le(self.sb.length_size)
    }

    // ------------------------------------------------------------------------
    // Public Traversal & Inspection API
    // ------------------------------------------------------------------------

    /// Check whether `path` resolves to a valid group or dataset.
    pub fn exists(&self, path: &str) -> bool {
        self.resolve_path(path).is_ok()
    }

    /// Returns `true` if `path` resolves to a group.
    pub fn is_group(&self, path: &str) -> bool {
        let Ok(addr) = self.resolve_path(path) else {
            return false;
        };
        let Ok(oh) = self.parse_object_header(addr) else {
            return false;
        };
        oh.layout.is_none()
            && (addr == self.sb.root_group_addr
                || oh.symbol_table.is_some()
                || oh.link_info.is_some()
                || !oh.links.is_empty()
                || oh.dataspace.is_none())
    }

    /// Returns `true` if `path` resolves to a dataset.
    pub fn is_dataset(&self, path: &str) -> bool {
        let Ok(addr) = self.resolve_path(path) else {
            return false;
        };
        let Ok(oh) = self.parse_object_header(addr) else {
            return false;
        };
        oh.layout.is_some() && oh.dataspace.is_some() && oh.datatype.is_some()
    }

    /// List direct child link names under the group at `path` (e.g. `"/"`, `"DataSet"`).
    pub fn list_children(&self, path: &str) -> Result<Vec<String>, CodecError> {
        let addr = self.resolve_path(path)?;
        let links = self.read_group_links(addr)?;
        let mut names: Vec<String> = links.into_iter().map(|l| l.name).collect();
        names.sort();
        names.dedup();
        Ok(names)
    }

    /// Inspect shape, datatype, chunking, and filter pipeline of dataset at `path`.
    pub fn dataset_info(&self, path: &str) -> Result<Hdf5DatasetInfo, CodecError> {
        let addr = self.resolve_path(path)?;
        let oh = self.parse_object_header(addr)?;
        let ds = oh.dataspace.ok_or_else(|| {
            CodecError::MalformedHeader(format!("HDF5 object at '{path}' has no dataspace"))
        })?;
        let dt = oh.datatype.ok_or_else(|| {
            CodecError::MalformedHeader(format!("HDF5 object at '{path}' has no datatype"))
        })?;
        let layout = oh.layout.ok_or_else(|| {
            CodecError::MalformedHeader(format!("HDF5 object at '{path}' has no data layout"))
        })?;
        let chunk_shape = match &layout {
            DataLayout::Chunked { chunk_dims, .. } => Some(chunk_dims.clone()),
            _ => None,
        };
        let element_size = dt.element_size(self.sb.offset_size);
        let filters = oh.filters.iter().map(|f| f.id).collect();
        Ok(Hdf5DatasetInfo {
            shape: ds.dims,
            datatype: dt,
            chunk_shape,
            filters,
            element_size,
        })
    }

    /// Read raw decoded element bytes for dataset at `path`.
    pub fn read_dataset_raw(
        &self,
        path: &str,
    ) -> Result<(Vec<u64>, Hdf5Datatype, Vec<u8>), CodecError> {
        let addr = self.resolve_path(path)?;
        let oh = self.parse_object_header(addr)?;
        let ds = oh.dataspace.ok_or_else(|| {
            CodecError::MalformedHeader(format!("HDF5 dataset '{path}' missing dataspace"))
        })?;
        let dt = oh.datatype.ok_or_else(|| {
            CodecError::MalformedHeader(format!("HDF5 dataset '{path}' missing datatype"))
        })?;
        let layout = oh.layout.ok_or_else(|| {
            CodecError::MalformedHeader(format!("HDF5 dataset '{path}' missing data layout"))
        })?;

        let elem_size = dt.element_size(self.sb.offset_size);
        if elem_size == 0 {
            return Err(CodecError::MalformedHeader(format!(
                "HDF5 dataset '{path}' has zero element size"
            )));
        }
        let num_elems = ds.num_elements().ok_or(CodecError::OutOfBounds)?;
        if num_elems == 0 {
            return Ok((ds.dims, dt, Vec::new()));
        }
        let total_bytes_u64 = num_elems
            .checked_mul(elem_size as u64)
            .ok_or(CodecError::OutOfBounds)?;
        let total_bytes = usize::try_from(total_bytes_u64).map_err(|_| CodecError::OutOfBounds)?;
        if total_bytes > MAX_DECODED_IMAGE_BYTES {
            return Err(CodecError::OutOfBounds);
        }

        let raw = self.read_layout_full(
            &ds.dims,
            elem_size,
            total_bytes,
            &layout,
            &oh.filters,
            oh.fill_value.as_deref(),
        )?;
        Ok((ds.dims, dt, raw))
    }

    /// Read a numeric dataset and convert every element to `f64`.
    pub fn read_dataset_f64(&self, path: &str) -> Result<(Vec<u64>, Vec<f64>), CodecError> {
        let (shape, dt, raw) = self.read_dataset_raw(path)?;
        let vals = decode_numeric_to_f64(&raw, &dt, self.sb.offset_size)?;
        Ok((shape, vals))
    }

    /// Read a numeric dataset and convert every element to `u16` (saturating/clamping floats).
    pub fn read_dataset_u16(&self, path: &str) -> Result<(Vec<u64>, Vec<u16>), CodecError> {
        let (shape, dt, raw) = self.read_dataset_raw(path)?;
        let vals = decode_numeric_to_u16(&raw, &dt, self.sb.offset_size)?;
        Ok((shape, vals))
    }

    /// Read an integer dataset and convert every element to `i64`.
    pub fn read_dataset_i64(&self, path: &str) -> Result<(Vec<u64>, Vec<i64>), CodecError> {
        let (shape, dt, raw) = self.read_dataset_raw(path)?;
        let vals = decode_numeric_to_i64(&raw, &dt, self.sb.offset_size)?;
        Ok((shape, vals))
    }

    /// Read a fixed-length or variable-length string dataset into `Vec<String>`.
    pub fn read_dataset_strings(&self, path: &str) -> Result<Vec<String>, CodecError> {
        let (_shape, dt, raw) = self.read_dataset_raw(path)?;
        self.decode_strings_from_raw(&raw, &dt)
    }

    /// List all attribute names on the group or dataset at `path`.
    pub fn list_attrs(&self, path: &str) -> Result<Vec<String>, CodecError> {
        let addr = self.resolve_path(path)?;
        let attrs = self.read_object_attributes(addr)?;
        Ok(attrs.into_iter().map(|a| a.name).collect())
    }

    /// Read a named attribute as a UTF-8 string.
    ///
    /// Handles scalar fixed/variable-length strings, 1D arrays of 1-byte characters (used by
    /// Imaris `.ims` attributes), and numeric attributes converted to decimal strings.
    pub fn read_attr_string(&self, path: &str, name: &str) -> Result<Option<String>, CodecError> {
        let addr = self.resolve_path(path)?;
        let attrs = self.read_object_attributes(addr)?;
        let Some(attr) = attrs.into_iter().find(|a| a.name == name) else {
            return Ok(None);
        };
        Ok(Some(self.decode_attr_as_string(&attr)?))
    }

    /// Read a named attribute as an `f64` (either native numeric or parsed from string).
    pub fn read_attr_f64(&self, path: &str, name: &str) -> Result<Option<f64>, CodecError> {
        let addr = self.resolve_path(path)?;
        let attrs = self.read_object_attributes(addr)?;
        let Some(attr) = attrs.into_iter().find(|a| a.name == name) else {
            return Ok(None);
        };
        match &attr.datatype {
            Hdf5Datatype::FixedPoint { .. } | Hdf5Datatype::Float { .. } => {
                let vals =
                    decode_numeric_to_f64(&attr.raw_data, &attr.datatype, self.sb.offset_size)?;
                Ok(vals.into_iter().next())
            }
            Hdf5Datatype::FixedString { .. } | Hdf5Datatype::VarLenString { .. } => {
                let s = self.decode_attr_as_string(&attr)?;
                Ok(s.trim().parse::<f64>().ok().filter(|v| v.is_finite()))
            }
            _ => Ok(None),
        }
    }

    /// Read all attributes of `path` as key-value string pairs (best-effort formatting).
    pub fn read_all_attrs_string(
        &self,
        path: &str,
    ) -> Result<BTreeMap<String, String>, CodecError> {
        let addr = self.resolve_path(path)?;
        let attrs = self.read_object_attributes(addr)?;
        let mut out = BTreeMap::new();
        for attr in attrs {
            if let Ok(s) = self.decode_attr_as_string(&attr) {
                out.insert(attr.name, s);
            }
        }
        Ok(out)
    }

    /// Read a 3D sub-volume `[z_range, y_range, x_range]` from a 3D `(Z, Y, X)` dataset,
    /// decompressing ONLY the chunks intersecting the requested bounding box.
    pub fn read_dataset_slice_3d(
        &self,
        path: &str,
        z_range: Range<u64>,
        y_range: Range<u64>,
        x_range: Range<u64>,
    ) -> Result<(Hdf5Datatype, Vec<u8>), CodecError> {
        let addr = self.resolve_path(path)?;
        let oh = self.parse_object_header(addr)?;
        let ds = oh.dataspace.ok_or_else(|| {
            CodecError::MalformedHeader(format!("HDF5 dataset '{path}' missing dataspace"))
        })?;
        let dt = oh.datatype.ok_or_else(|| {
            CodecError::MalformedHeader(format!("HDF5 dataset '{path}' missing datatype"))
        })?;
        let layout = oh.layout.ok_or_else(|| {
            CodecError::MalformedHeader(format!("HDF5 dataset '{path}' missing data layout"))
        })?;

        if ds.dims.len() != 3 {
            return Err(CodecError::MalformedHeader(format!(
                "read_dataset_slice_3d expects a 3D dataset, got rank {}",
                ds.dims.len()
            )));
        }
        let (dz, dy, dx) = (ds.dims[0], ds.dims[1], ds.dims[2]);
        if z_range.start > z_range.end
            || y_range.start > y_range.end
            || x_range.start > x_range.end
            || z_range.end > dz
            || y_range.end > dy
            || x_range.end > dx
        {
            return Err(CodecError::OutOfBounds);
        }

        let elem_size = dt.element_size(self.sb.offset_size);
        if elem_size == 0 {
            return Err(CodecError::MalformedHeader(
                "Zero element size in 3D dataset".to_string(),
            ));
        }

        let out_z = z_range.end - z_range.start;
        let out_y = y_range.end - y_range.start;
        let out_x = x_range.end - x_range.start;
        let out_elems = out_z
            .checked_mul(out_y)
            .and_then(|v| v.checked_mul(out_x))
            .ok_or(CodecError::OutOfBounds)?;
        let out_bytes_u64 = out_elems
            .checked_mul(elem_size as u64)
            .ok_or(CodecError::OutOfBounds)?;
        let out_bytes = usize::try_from(out_bytes_u64).map_err(|_| CodecError::OutOfBounds)?;
        if out_bytes > MAX_DECODED_IMAGE_BYTES {
            return Err(CodecError::OutOfBounds);
        }
        if out_bytes == 0 {
            return Ok((dt, Vec::new()));
        }

        let mut out = alloc_filled_buffer(out_bytes, elem_size, oh.fill_value.as_deref());
        let out_y_usize = usize::try_from(out_y).map_err(|_| CodecError::OutOfBounds)?;
        let out_x_usize = usize::try_from(out_x).map_err(|_| CodecError::OutOfBounds)?;

        match &layout {
            DataLayout::Compact { data } => {
                copy_3d_subregion(
                    &mut out,
                    out_y_usize,
                    out_x_usize,
                    &z_range,
                    &y_range,
                    &x_range,
                    data,
                    &[0, 0, 0],
                    &[dz, dy, dx],
                    elem_size,
                )?;
            }
            DataLayout::Contiguous { addr, size } => {
                if !self.is_undef_addr(*addr) && *size > 0 {
                    let base = self.resolve_addr(*addr)?;
                    let row_bytes = usize::try_from(
                        out_x
                            .checked_mul(elem_size as u64)
                            .ok_or(CodecError::OutOfBounds)?,
                    )
                    .map_err(|_| CodecError::OutOfBounds)?;
                    for z in z_range.start..z_range.end {
                        for y in y_range.start..y_range.end {
                            let src_elem = z
                                .checked_mul(dy)
                                .and_then(|v| v.checked_add(y))
                                .and_then(|v| v.checked_mul(dx))
                                .and_then(|v| v.checked_add(x_range.start))
                                .ok_or(CodecError::OutOfBounds)?;
                            let src_byte = src_elem
                                .checked_mul(elem_size as u64)
                                .ok_or(CodecError::OutOfBounds)?;
                            let src_off = base
                                .checked_add(
                                    usize::try_from(src_byte)
                                        .map_err(|_| CodecError::OutOfBounds)?,
                                )
                                .ok_or(CodecError::OutOfBounds)?;
                            let src_end = src_off
                                .checked_add(row_bytes)
                                .ok_or(CodecError::OutOfBounds)?;
                            let src_row = self
                                .data
                                .get(src_off..src_end)
                                .ok_or(CodecError::OutOfBounds)?;
                            let dst_idx = ((z - z_range.start) as usize * out_y_usize
                                + (y - y_range.start) as usize)
                                * out_x_usize
                                * elem_size;
                            out[dst_idx..dst_idx + row_bytes].copy_from_slice(src_row);
                        }
                    }
                }
            }
            DataLayout::Chunked { chunk_dims, index } => {
                if chunk_dims.len() != 3 || chunk_dims.contains(&0) {
                    return Err(CodecError::MalformedHeader(
                        "Invalid 3D chunk dimensions".to_string(),
                    ));
                }
                let chunks =
                    self.collect_chunks(&ds.dims, chunk_dims, elem_size, index, &oh.filters)?;
                let chunk_elems = chunk_dims[0]
                    .checked_mul(chunk_dims[1])
                    .and_then(|v| v.checked_mul(chunk_dims[2]))
                    .ok_or(CodecError::OutOfBounds)?;
                let chunk_raw_bytes = usize::try_from(
                    chunk_elems
                        .checked_mul(elem_size as u64)
                        .ok_or(CodecError::OutOfBounds)?,
                )
                .map_err(|_| CodecError::OutOfBounds)?;
                if chunk_raw_bytes > MAX_DECODED_IMAGE_BYTES {
                    return Err(CodecError::OutOfBounds);
                }

                for chunk in chunks {
                    if chunk.offsets.len() < 3 || self.is_undef_addr(chunk.addr) {
                        continue;
                    }
                    let cz0 = chunk.offsets[0];
                    let cy0 = chunk.offsets[1];
                    let cx0 = chunk.offsets[2];
                    let cz1 = cz0.saturating_add(chunk_dims[0]);
                    let cy1 = cy0.saturating_add(chunk_dims[1]);
                    let cx1 = cx0.saturating_add(chunk_dims[2]);
                    if cz1 <= z_range.start
                        || cz0 >= z_range.end
                        || cy1 <= y_range.start
                        || cy0 >= y_range.end
                        || cx1 <= x_range.start
                        || cx0 >= x_range.end
                    {
                        continue;
                    }
                    let decoded = self.decode_chunk_bytes(
                        chunk.addr,
                        chunk.size_on_disk,
                        chunk.filter_mask,
                        chunk_raw_bytes,
                        &oh.filters,
                    )?;
                    copy_3d_subregion(
                        &mut out,
                        out_y_usize,
                        out_x_usize,
                        &z_range,
                        &y_range,
                        &x_range,
                        &decoded,
                        &[cz0, cy0, cx0],
                        &[chunk_dims[0], chunk_dims[1], chunk_dims[2]],
                        elem_size,
                    )?;
                }
            }
        }

        Ok((dt, out))
    }

    // ------------------------------------------------------------------------
    // Path Resolution
    // ------------------------------------------------------------------------

    fn resolve_path(&self, path: &str) -> Result<u64, CodecError> {
        let mut visited_soft = HashSet::new();
        self.resolve_path_depth(path, 0, &mut visited_soft)
    }

    fn resolve_path_depth(
        &self,
        path: &str,
        depth: usize,
        visited_soft: &mut HashSet<String>,
    ) -> Result<u64, CodecError> {
        if depth > MAX_RECURSION_DEPTH {
            return Err(CodecError::MalformedHeader(
                "HDF5 path resolution exceeded recursion depth limit".to_string(),
            ));
        }
        let trimmed = path.trim_matches('/');
        if trimmed.is_empty() {
            return Ok(self.sb.root_group_addr);
        }

        let mut cur_addr = self.sb.root_group_addr;
        let mut visited_addrs = HashSet::new();
        visited_addrs.insert(cur_addr);

        let parts: Vec<&str> = trimmed.split('/').filter(|s| !s.is_empty()).collect();
        if parts.len() > MAX_RECURSION_DEPTH {
            return Err(CodecError::MalformedHeader(
                "HDF5 path exceeds maximum depth".to_string(),
            ));
        }

        for (idx, part) in parts.iter().enumerate() {
            let links = self.read_group_links(cur_addr)?;
            let found = links.into_iter().find(|l| l.name == *part).ok_or_else(|| {
                CodecError::MalformedHeader(format!("HDF5 path not found: '{path}'"))
            })?;
            match found.target {
                LinkTarget::Hard(next_addr) => {
                    if idx + 1 < parts.len() && !visited_addrs.insert(next_addr) {
                        return Err(CodecError::MalformedHeader(
                            "Cyclic HDF5 hard link detected".to_string(),
                        ));
                    }
                    cur_addr = next_addr;
                }
                LinkTarget::Soft(target) => {
                    let resolved_target = if target.starts_with('/') {
                        target
                    } else {
                        let prefix = parts[..idx].join("/");
                        if prefix.is_empty() {
                            target
                        } else {
                            format!("/{prefix}/{target}")
                        }
                    };
                    if !visited_soft.insert(resolved_target.clone()) {
                        return Err(CodecError::MalformedHeader(
                            "Cyclic HDF5 soft link detected".to_string(),
                        ));
                    }
                    cur_addr =
                        self.resolve_path_depth(&resolved_target, depth + 1, visited_soft)?;
                }
            }
        }
        Ok(cur_addr)
    }

    // ------------------------------------------------------------------------
    // Object Header Parser (v1 & v2)
    // ------------------------------------------------------------------------

    fn parse_object_header(&self, addr: u64) -> Result<ObjectHeader, CodecError> {
        let mut visited_chunks = HashSet::new();
        self.parse_object_header_inner(addr, 0, &mut visited_chunks)
    }

    fn parse_object_header_inner(
        &self,
        addr: u64,
        depth: usize,
        visited_chunks: &mut HashSet<u64>,
    ) -> Result<ObjectHeader, CodecError> {
        if depth > MAX_RECURSION_DEPTH {
            return Err(CodecError::MalformedHeader(
                "HDF5 object header recursion depth exceeded".to_string(),
            ));
        }
        if !visited_chunks.insert(addr) {
            return Err(CodecError::MalformedHeader(
                "Cyclic HDF5 object header reference".to_string(),
            ));
        }
        let off = self.resolve_addr(addr)?;
        let mut oh = ObjectHeader::default();
        if addr == self.sb.root_group_addr {
            oh.symbol_table = self.sb.root_symbol_table;
        }

        if self.data.get(off..off + 4) == Some(b"OHDR") {
            self.parse_ohdr_v2(off, depth, visited_chunks, &mut oh)?;
        } else if self.data.get(off) == Some(&1) {
            self.parse_ohdr_v1(off, depth, visited_chunks, &mut oh)?;
        } else {
            return Err(CodecError::MalformedHeader(format!(
                "Unrecognized HDF5 object header at offset {off}"
            )));
        }
        Ok(oh)
    }

    fn parse_ohdr_v1(
        &self,
        off: usize,
        depth: usize,
        visited_chunks: &mut HashSet<u64>,
        oh: &mut ObjectHeader,
    ) -> Result<(), CodecError> {
        let mut r = SliceReader::new(self.data, off)?;
        let version = r.read_u8()?;
        if version != 1 {
            return Err(CodecError::MalformedHeader(format!(
                "Expected v1 object header, got {version}"
            )));
        }
        let _reserved = r.read_u8()?;
        let _total_msgs = r.read_u16_le()?;
        let _ref_count = r.read_u32_le()?;
        let header_size = usize::try_from(r.read_u32_le()?).map_err(|_| CodecError::OutOfBounds)?;
        let _pad = r.read_u32_le()?;

        let mut chunks_to_scan: Vec<(usize, usize)> = vec![(r.pos, header_size)];
        let mut scanned = 0usize;

        while let Some((chunk_start, chunk_len)) = chunks_to_scan.pop() {
            scanned += 1;
            if scanned > MAX_OHDR_CONTINUATIONS {
                return Err(CodecError::MalformedHeader(
                    "Excessive HDF5 v1 object header continuations".to_string(),
                ));
            }
            let chunk_end = chunk_start
                .checked_add(chunk_len)
                .ok_or(CodecError::OutOfBounds)?;
            if chunk_end > self.data.len() {
                return Err(CodecError::OutOfBounds);
            }
            let mut cr = SliceReader::new(&self.data[..chunk_end], chunk_start)?;
            while cr.remaining() >= 8 {
                let msg_type = cr.read_u16_le()?;
                let msg_size = usize::from(cr.read_u16_le()?);
                let msg_flags = cr.read_u8()?;
                let _reserved = cr.read_bytes(3)?;
                if msg_size > cr.remaining() {
                    return Err(CodecError::OutOfBounds);
                }
                let msg_bytes = cr.read_bytes(msg_size)?;
                if msg_type == MSG_OHDR_CONTINUATION {
                    let mut cont_r = SliceReader::new(msg_bytes, 0)?;
                    let cont_addr = self.read_offset(&mut cont_r)?;
                    let cont_len = usize::try_from(self.read_length(&mut cont_r)?)
                        .map_err(|_| CodecError::OutOfBounds)?;
                    if !self.is_undef_addr(cont_addr) && visited_chunks.insert(cont_addr) {
                        let cont_off = self.resolve_addr(cont_addr)?;
                        chunks_to_scan.push((cont_off, cont_len));
                    }
                } else {
                    self.apply_header_message(msg_type, msg_flags, msg_bytes, depth, oh)?;
                }
            }
        }
        Ok(())
    }

    fn parse_ohdr_v2(
        &self,
        off: usize,
        depth: usize,
        visited_chunks: &mut HashSet<u64>,
        oh: &mut ObjectHeader,
    ) -> Result<(), CodecError> {
        let mut r = SliceReader::new(self.data, off)?;
        let sig = r.read_bytes(4)?;
        if sig != b"OHDR" {
            return Err(CodecError::MalformedHeader(
                "Missing OHDR signature".to_string(),
            ));
        }
        let version = r.read_u8()?;
        if version != 2 {
            return Err(CodecError::MalformedHeader(format!(
                "Unsupported OHDR version {version}"
            )));
        }
        let flags = r.read_u8()?;
        let chunk0_len_size = 1usize << (flags & 0x03);
        let creation_order_tracked = (flags & 0x04) != 0;
        let has_attr_phase = (flags & 0x10) != 0;
        let has_times = (flags & 0x20) != 0;

        if has_times {
            r.skip(16)?;
        }
        if has_attr_phase {
            r.skip(4)?;
        }
        let chunk0_size = usize::try_from(r.read_uint_le(chunk0_len_size)?)
            .map_err(|_| CodecError::OutOfBounds)?;

        let mut chunks_to_scan: Vec<(usize, usize)> = vec![(r.pos, chunk0_size)];
        let mut scanned = 0usize;
        let min_msg_hdr = if creation_order_tracked { 6 } else { 4 };

        while let Some((chunk_start, chunk_len)) = chunks_to_scan.pop() {
            scanned += 1;
            if scanned > MAX_OHDR_CONTINUATIONS {
                return Err(CodecError::MalformedHeader(
                    "Excessive HDF5 v2 object header continuations".to_string(),
                ));
            }
            let chunk_end = chunk_start
                .checked_add(chunk_len)
                .ok_or(CodecError::OutOfBounds)?;
            if chunk_end > self.data.len() {
                return Err(CodecError::OutOfBounds);
            }
            let mut cr = SliceReader::new(&self.data[..chunk_end], chunk_start)?;
            while cr.remaining() >= min_msg_hdr {
                let msg_type = u16::from(cr.read_u8()?);
                let msg_size = usize::from(cr.read_u16_le()?);
                let msg_flags = cr.read_u8()?;
                if creation_order_tracked {
                    let _creation_order = cr.read_u16_le()?;
                }
                if msg_size > cr.remaining() {
                    return Err(CodecError::OutOfBounds);
                }
                let msg_bytes = cr.read_bytes(msg_size)?;
                if msg_type == MSG_OHDR_CONTINUATION {
                    let mut cont_r = SliceReader::new(msg_bytes, 0)?;
                    let cont_addr = self.read_offset(&mut cont_r)?;
                    let cont_len = usize::try_from(self.read_length(&mut cont_r)?)
                        .map_err(|_| CodecError::OutOfBounds)?;
                    if !self.is_undef_addr(cont_addr) && visited_chunks.insert(cont_addr) {
                        let cont_off = self.resolve_addr(cont_addr)?;
                        if cont_len < 8 {
                            return Err(CodecError::MalformedHeader(
                                "Truncated OCHK continuation block".to_string(),
                            ));
                        }
                        if self.data.get(cont_off..cont_off + 4) != Some(b"OCHK") {
                            return Err(CodecError::MalformedHeader(
                                "Invalid OCHK signature in continuation block".to_string(),
                            ));
                        }
                        // OCHK: 4-byte signature + messages + 4-byte trailing checksum
                        chunks_to_scan.push((cont_off + 4, cont_len - 8));
                    }
                } else {
                    self.apply_header_message(msg_type, msg_flags, msg_bytes, depth, oh)?;
                }
            }
        }
        Ok(())
    }

    fn apply_header_message(
        &self,
        msg_type: u16,
        msg_flags: u8,
        msg_bytes: &[u8],
        depth: usize,
        oh: &mut ObjectHeader,
    ) -> Result<(), CodecError> {
        if msg_type == MSG_NIL {
            return Ok(());
        }
        // Handle shared message flag (bit 1)
        if (msg_flags & 0x02) != 0 {
            if let Some(resolved) = self.resolve_shared_message(msg_type, msg_bytes, depth)? {
                return self.apply_header_message(msg_type, 0, &resolved, depth + 1, oh);
            }
            return Ok(());
        }

        match msg_type {
            MSG_DATASPACE => {
                oh.dataspace = Some(self.parse_dataspace_msg(msg_bytes)?);
            }
            MSG_LINK_INFO => {
                oh.link_info = Some(self.parse_link_info_msg(msg_bytes)?);
            }
            MSG_DATATYPE => {
                let mut r = SliceReader::new(msg_bytes, 0)?;
                oh.datatype = Some(parse_datatype_msg(&mut r)?);
            }
            MSG_FILL_VALUE_OLD => {
                if msg_bytes.len() >= 4 {
                    let mut r = SliceReader::new(msg_bytes, 0)?;
                    let sz =
                        usize::try_from(r.read_u32_le()?).map_err(|_| CodecError::OutOfBounds)?;
                    if sz > 0 && sz <= r.remaining() && sz <= 65_536 {
                        oh.fill_value = Some(r.read_bytes(sz)?.to_vec());
                    }
                }
            }
            MSG_FILL_VALUE => {
                if let Some(fv) = parse_fill_value_msg(msg_bytes)? {
                    oh.fill_value = Some(fv);
                }
            }
            MSG_LINK => {
                if oh.links.len() >= MAX_LINKS_PER_GROUP {
                    return Err(CodecError::OutOfBounds);
                }
                if let Some(link) = self.parse_link_msg(msg_bytes)? {
                    oh.links.push(link);
                }
            }
            MSG_DATA_LAYOUT => {
                oh.layout = Some(self.parse_data_layout_msg(msg_bytes)?);
            }
            MSG_FILTER_PIPELINE => {
                oh.filters = parse_filter_pipeline_msg(msg_bytes)?;
            }
            MSG_ATTRIBUTE => {
                if oh.attributes.len() >= MAX_ATTRS_PER_OBJECT {
                    return Err(CodecError::OutOfBounds);
                }
                if let Some(attr) = self.parse_attribute_msg(msg_bytes)? {
                    oh.attributes.push(attr);
                }
            }
            MSG_SYMBOL_TABLE => {
                let mut r = SliceReader::new(msg_bytes, 0)?;
                let btree = self.read_offset(&mut r)?;
                let heap = self.read_offset(&mut r)?;
                oh.symbol_table = Some((btree, heap));
            }
            MSG_ATTRIBUTE_INFO => {
                oh.attr_info = Some(self.parse_attr_info_msg(msg_bytes)?);
            }
            _ => {}
        }
        Ok(())
    }

    fn resolve_shared_message(
        &self,
        msg_type: u16,
        msg_bytes: &[u8],
        depth: usize,
    ) -> Result<Option<Vec<u8>>, CodecError> {
        if depth >= MAX_RECURSION_DEPTH || msg_bytes.len() < 2 {
            return Ok(None);
        }
        let mut r = SliceReader::new(msg_bytes, 0)?;
        let version = r.read_u8()?;
        let shared_type = r.read_u8()?;
        match version {
            1 => {
                r.skip(6)?;
                let target_addr = self.read_offset(&mut r)?;
                self.extract_raw_msg_from_ohdr(target_addr, msg_type, depth + 1)
            }
            2 => {
                let target_addr = self.read_offset(&mut r)?;
                self.extract_raw_msg_from_ohdr(target_addr, msg_type, depth + 1)
            }
            3 => match shared_type {
                2 => {
                    let target_addr = self.read_offset(&mut r)?;
                    self.extract_raw_msg_from_ohdr(target_addr, msg_type, depth + 1)
                }
                3 => {
                    // Shared message stored inline
                    Ok(Some(msg_bytes[2..].to_vec()))
                }
                _ => Ok(None),
            },
            _ => Ok(None),
        }
    }

    fn extract_raw_msg_from_ohdr(
        &self,
        addr: u64,
        wanted_type: u16,
        depth: usize,
    ) -> Result<Option<Vec<u8>>, CodecError> {
        if depth >= MAX_RECURSION_DEPTH || self.is_undef_addr(addr) {
            return Ok(None);
        }
        let off = self.resolve_addr(addr)?;
        if self.data.get(off..off + 4) == Some(b"OHDR") {
            let mut r = SliceReader::new(self.data, off + 4)?;
            let version = r.read_u8()?;
            if version != 2 {
                return Ok(None);
            }
            let flags = r.read_u8()?;
            let c0_len_size = 1usize << (flags & 0x03);
            let tracked = (flags & 0x04) != 0;
            if (flags & 0x20) != 0 {
                r.skip(16)?;
            }
            if (flags & 0x10) != 0 {
                r.skip(4)?;
            }
            let c0_size = usize::try_from(r.read_uint_le(c0_len_size)?)
                .map_err(|_| CodecError::OutOfBounds)?;
            let end = r.pos.checked_add(c0_size).ok_or(CodecError::OutOfBounds)?;
            if end > self.data.len() {
                return Err(CodecError::OutOfBounds);
            }
            let mut cr = SliceReader::new(&self.data[..end], r.pos)?;
            let min_hdr = if tracked { 6 } else { 4 };
            while cr.remaining() >= min_hdr {
                let mt = u16::from(cr.read_u8()?);
                let ms = usize::from(cr.read_u16_le()?);
                let mf = cr.read_u8()?;
                if tracked {
                    let _ = cr.read_u16_le()?;
                }
                if ms > cr.remaining() {
                    break;
                }
                let mb = cr.read_bytes(ms)?;
                if mt == wanted_type && (mf & 0x02) == 0 {
                    return Ok(Some(mb.to_vec()));
                }
            }
        } else if self.data.get(off) == Some(&1) {
            let mut r = SliceReader::new(self.data, off + 8)?;
            let hdr_size =
                usize::try_from(r.read_u32_le()?).map_err(|_| CodecError::OutOfBounds)?;
            r.skip(4)?;
            let end = r.pos.checked_add(hdr_size).ok_or(CodecError::OutOfBounds)?;
            if end > self.data.len() {
                return Err(CodecError::OutOfBounds);
            }
            let mut cr = SliceReader::new(&self.data[..end], r.pos)?;
            while cr.remaining() >= 8 {
                let mt = cr.read_u16_le()?;
                let ms = usize::from(cr.read_u16_le()?);
                let mf = cr.read_u8()?;
                cr.skip(3)?;
                if ms > cr.remaining() {
                    break;
                }
                let mb = cr.read_bytes(ms)?;
                if mt == wanted_type && (mf & 0x02) == 0 {
                    return Ok(Some(mb.to_vec()));
                }
            }
        }
        Ok(None)
    }

    // ------------------------------------------------------------------------
    // Message Parsers
    // ------------------------------------------------------------------------

    fn parse_dataspace_msg(&self, msg: &[u8]) -> Result<Dataspace, CodecError> {
        let mut r = SliceReader::new(msg, 0)?;
        let version = r.read_u8()?;
        let rank = usize::from(r.read_u8()?);
        let _flags = r.read_u8()?;
        let is_null = match version {
            1 => {
                r.skip(5)?;
                false
            }
            2 => {
                let ds_type = r.read_u8()?;
                ds_type == 2
            }
            _ => {
                return Err(CodecError::MalformedHeader(format!(
                    "Unsupported HDF5 dataspace version {version}"
                )));
            }
        };
        if rank > 32 {
            return Err(CodecError::MalformedHeader(format!(
                "Unsupported HDF5 dataspace rank {rank}"
            )));
        }
        let mut dims = Vec::with_capacity(rank);
        for _ in 0..rank {
            dims.push(self.read_length(&mut r)?);
        }
        Ok(Dataspace { dims, is_null })
    }

    fn parse_link_info_msg(&self, msg: &[u8]) -> Result<LinkInfoMsg, CodecError> {
        let mut r = SliceReader::new(msg, 0)?;
        let version = r.read_u8()?;
        if version != 0 {
            return Err(CodecError::MalformedHeader(format!(
                "Unsupported HDF5 LinkInfo version {version}"
            )));
        }
        let flags = r.read_u8()?;
        if (flags & 0x01) != 0 {
            let _max_creation_order = r.read_u64_le()?;
        }
        let fractal_heap_addr = self.read_offset(&mut r)?;
        let name_btree_addr = self.read_offset(&mut r)?;
        Ok(LinkInfoMsg {
            fractal_heap_addr,
            name_btree_addr,
        })
    }

    fn parse_attr_info_msg(&self, msg: &[u8]) -> Result<AttrInfoMsg, CodecError> {
        let mut r = SliceReader::new(msg, 0)?;
        let version = r.read_u8()?;
        if version != 0 {
            return Err(CodecError::MalformedHeader(format!(
                "Unsupported HDF5 AttrInfo version {version}"
            )));
        }
        let flags = r.read_u8()?;
        if (flags & 0x01) != 0 {
            let _max_creation_order = r.read_u16_le()?;
        }
        let fractal_heap_addr = self.read_offset(&mut r)?;
        let name_btree_addr = self.read_offset(&mut r)?;
        Ok(AttrInfoMsg {
            fractal_heap_addr,
            name_btree_addr,
        })
    }

    fn parse_link_msg(&self, msg: &[u8]) -> Result<Option<LinkEntry>, CodecError> {
        let mut r = SliceReader::new(msg, 0)?;
        let version = r.read_u8()?;
        if version != 1 {
            return Err(CodecError::MalformedHeader(format!(
                "Unsupported HDF5 Link message version {version}"
            )));
        }
        let flags = r.read_u8()?;
        let link_type = if (flags & 0x08) != 0 { r.read_u8()? } else { 0 };
        if (flags & 0x04) != 0 {
            let _creation_order = r.read_u64_le()?;
        }
        if (flags & 0x10) != 0 {
            let _charset = r.read_u8()?;
        }
        let name_len_size = 1usize << (flags & 0x03);
        let name_len =
            usize::try_from(r.read_uint_le(name_len_size)?).map_err(|_| CodecError::OutOfBounds)?;
        let name_bytes = r.read_bytes(name_len)?;
        let name = String::from_utf8_lossy(name_bytes)
            .trim_end_matches('\0')
            .to_string();

        match link_type {
            0 => {
                let target_addr = self.read_offset(&mut r)?;
                Ok(Some(LinkEntry {
                    name,
                    target: LinkTarget::Hard(target_addr),
                }))
            }
            1 => {
                let val_len = usize::from(r.read_u16_le()?);
                let val_bytes = r.read_bytes(val_len)?;
                let target = String::from_utf8_lossy(val_bytes)
                    .trim_end_matches('\0')
                    .to_string();
                Ok(Some(LinkEntry {
                    name,
                    target: LinkTarget::Soft(target),
                }))
            }
            _ => Ok(None),
        }
    }

    fn parse_data_layout_msg(&self, msg: &[u8]) -> Result<DataLayout, CodecError> {
        let mut r = SliceReader::new(msg, 0)?;
        let version = r.read_u8()?;
        match version {
            1 | 2 => {
                let ndims = usize::from(r.read_u8()?);
                let layout_class = r.read_u8()?;
                r.skip(5)?;
                match layout_class {
                    0 => {
                        // Compact
                        let mut dims = Vec::with_capacity(ndims);
                        for _ in 0..ndims {
                            dims.push(u64::from(r.read_u32_le()?));
                        }
                        let compact_size = usize::try_from(r.read_u32_le()?)
                            .map_err(|_| CodecError::OutOfBounds)?;
                        if compact_size > MAX_DECODED_IMAGE_BYTES {
                            return Err(CodecError::OutOfBounds);
                        }
                        let data = r.read_bytes(compact_size)?.to_vec();
                        Ok(DataLayout::Compact { data })
                    }
                    1 => {
                        // Contiguous
                        let addr = self.read_offset(&mut r)?;
                        let mut total = 1u64;
                        for _ in 0..ndims {
                            let d = u64::from(r.read_u32_le()?);
                            total = total.checked_mul(d).ok_or(CodecError::OutOfBounds)?;
                        }
                        Ok(DataLayout::Contiguous { addr, size: total })
                    }
                    2 => {
                        // Chunked (v1/v2)
                        let addr = self.read_offset(&mut r)?;
                        if ndims == 0 || ndims > 33 {
                            return Err(CodecError::MalformedHeader(
                                "Invalid v1/v2 chunk ndims".to_string(),
                            ));
                        }
                        let mut dims = Vec::with_capacity(ndims);
                        for _ in 0..ndims {
                            dims.push(u64::from(r.read_u32_le()?));
                        }
                        // Last dim in v1/v2/v3 chunked layout is element_size
                        if dims.len() > 1 {
                            dims.pop();
                        }
                        Ok(DataLayout::Chunked {
                            chunk_dims: dims,
                            index: ChunkIndex::V1BTree { btree_addr: addr },
                        })
                    }
                    _ => Err(CodecError::MalformedHeader(format!(
                        "Unsupported HDF5 layout class {layout_class}"
                    ))),
                }
            }
            3 => {
                let layout_class = r.read_u8()?;
                match layout_class {
                    0 => {
                        let size = usize::from(r.read_u16_le()?);
                        let data = r.read_bytes(size)?.to_vec();
                        Ok(DataLayout::Compact { data })
                    }
                    1 => {
                        let addr = self.read_offset(&mut r)?;
                        let size = self.read_length(&mut r)?;
                        Ok(DataLayout::Contiguous { addr, size })
                    }
                    2 => {
                        let ndims = usize::from(r.read_u8()?);
                        let addr = self.read_offset(&mut r)?;
                        if ndims == 0 || ndims > 33 {
                            return Err(CodecError::MalformedHeader(
                                "Invalid v3 chunk ndims".to_string(),
                            ));
                        }
                        let mut dims = Vec::with_capacity(ndims);
                        for _ in 0..ndims {
                            dims.push(u64::from(r.read_u32_le()?));
                        }
                        // v3 stores rank+1 dims where final dim is element size
                        if dims.len() > 1 {
                            dims.pop();
                        }
                        Ok(DataLayout::Chunked {
                            chunk_dims: dims,
                            index: ChunkIndex::V1BTree { btree_addr: addr },
                        })
                    }
                    _ => Err(CodecError::MalformedHeader(format!(
                        "Unsupported HDF5 v3 layout class {layout_class}"
                    ))),
                }
            }
            4 => {
                let layout_class = r.read_u8()?;
                match layout_class {
                    0 => {
                        let size = usize::from(r.read_u16_le()?);
                        let data = r.read_bytes(size)?.to_vec();
                        Ok(DataLayout::Compact { data })
                    }
                    1 => {
                        let addr = self.read_offset(&mut r)?;
                        let size = self.read_length(&mut r)?;
                        Ok(DataLayout::Contiguous { addr, size })
                    }
                    2 => {
                        let flags = r.read_u8()?;
                        let ndims = usize::from(r.read_u8()?);
                        let dim_enc_len = usize::from(r.read_u8()?);
                        if ndims == 0 || ndims > 33 || dim_enc_len == 0 || dim_enc_len > 8 {
                            return Err(CodecError::MalformedHeader(
                                "Invalid HDF5 v4 chunk layout parameters".to_string(),
                            ));
                        }
                        let mut chunk_dims = Vec::with_capacity(ndims);
                        for _ in 0..ndims {
                            chunk_dims.push(r.read_uint_le(dim_enc_len)?);
                        }
                        // HDF5 v4 chunked layout stores `rank + 1` dimensions where the final
                        // dimension is the element byte size.
                        if chunk_dims.len() > 1 {
                            chunk_dims.pop();
                        }
                        let idx_type = r.read_u8()?;
                        let index = match idx_type {
                            1 => {
                                // Single Chunk
                                let (filtered_size, filter_mask) = if (flags & 0x02) != 0 {
                                    let fsz = self.read_length(&mut r)?;
                                    let fmask = r.read_u32_le()?;
                                    (Some(fsz), fmask)
                                } else {
                                    (None, 0)
                                };
                                let addr = self.read_offset(&mut r)?;
                                ChunkIndex::SingleChunk {
                                    addr,
                                    filtered_size,
                                    filter_mask,
                                }
                            }
                            2 => {
                                // Implicit
                                let addr = self.read_offset(&mut r)?;
                                ChunkIndex::Implicit { addr }
                            }
                            3 => {
                                // Fixed Array
                                let _page_bits = r.read_u8()?;
                                let addr = self.read_offset(&mut r)?;
                                ChunkIndex::FixedArray { addr }
                            }
                            4 => {
                                // Extensible Array
                                let _max_bits = r.read_u8()?;
                                let _idx_elems = r.read_u8()?;
                                let _min_ptrs = r.read_u8()?;
                                let _min_elems = r.read_u8()?;
                                let _page_bits = r.read_u8()?;
                                let addr = self.read_offset(&mut r)?;
                                ChunkIndex::ExtensibleArray { addr }
                            }
                            5 => {
                                // Version 2 B-tree
                                let _node_size = r.read_u32_le()?;
                                let _split_pct = r.read_u8()?;
                                let _merge_pct = r.read_u8()?;
                                let addr = self.read_offset(&mut r)?;
                                ChunkIndex::V2BTree { addr }
                            }
                            _ => {
                                return Err(CodecError::UnsupportedFormat(format!(
                                    "Unsupported HDF5 v4 chunk indexing type {idx_type}"
                                )));
                            }
                        };
                        Ok(DataLayout::Chunked { chunk_dims, index })
                    }
                    3 => Err(CodecError::UnsupportedFormat(
                        "HDF5 virtual dataset layout is not supported".to_string(),
                    )),
                    _ => Err(CodecError::MalformedHeader(format!(
                        "Unsupported HDF5 v4 layout class {layout_class}"
                    ))),
                }
            }
            _ => Err(CodecError::MalformedHeader(format!(
                "Unsupported HDF5 data layout version {version}"
            ))),
        }
    }

    fn parse_attribute_msg(&self, msg: &[u8]) -> Result<Option<Hdf5Attribute>, CodecError> {
        let mut r = SliceReader::new(msg, 0)?;
        let version = r.read_u8()?;
        let flags = r.read_u8()?;
        let name_size = usize::from(r.read_u16_le()?);
        let dt_size = usize::from(r.read_u16_le()?);
        let ds_size = usize::from(r.read_u16_le()?);
        if version == 3 {
            let _name_charset = r.read_u8()?;
        } else if version != 1 && version != 2 {
            return Err(CodecError::MalformedHeader(format!(
                "Unsupported HDF5 attribute version {version}"
            )));
        }

        let name_start = r.pos;
        let name_bytes = r.read_bytes(name_size)?;
        let name = String::from_utf8_lossy(name_bytes)
            .trim_end_matches('\0')
            .to_string();
        if version == 1 {
            r.align_from(name_start, 8)?;
        }

        let dt_start = r.pos;
        let dt_bytes = r.read_bytes(dt_size)?;
        if version == 1 {
            r.align_from(dt_start, 8)?;
        }

        let ds_start = r.pos;
        let ds_bytes = r.read_bytes(ds_size)?;
        if version == 1 {
            r.align_from(ds_start, 8)?;
        }

        let datatype = if (flags & 0x01) != 0 {
            if let Some(resolved) = self.resolve_shared_message(MSG_DATATYPE, dt_bytes, 0)? {
                let mut dtr = SliceReader::new(&resolved, 0)?;
                parse_datatype_msg(&mut dtr)?
            } else {
                return Ok(None);
            }
        } else {
            let mut dtr = SliceReader::new(dt_bytes, 0)?;
            parse_datatype_msg(&mut dtr)?
        };

        let dataspace = if (flags & 0x02) != 0 {
            if let Some(resolved) = self.resolve_shared_message(MSG_DATASPACE, ds_bytes, 0)? {
                self.parse_dataspace_msg(&resolved)?
            } else {
                return Ok(None);
            }
        } else {
            self.parse_dataspace_msg(ds_bytes)?
        };

        let rem = r.remaining();
        if rem > MAX_DECODED_IMAGE_BYTES {
            return Err(CodecError::OutOfBounds);
        }
        let raw_data = r.read_bytes(rem)?.to_vec();
        Ok(Some(Hdf5Attribute {
            name,
            shape: dataspace.dims,
            datatype,
            raw_data,
        }))
    }

    // ------------------------------------------------------------------------
    // Group Links (Symbol Table, Compact Links, Dense Fractal Heap + v2 B-tree)
    // ------------------------------------------------------------------------

    fn read_group_links(&self, group_addr: u64) -> Result<Vec<LinkEntry>, CodecError> {
        let oh = self.parse_object_header(group_addr)?;
        let mut links = oh.links;

        if let Some((btree_addr, heap_addr)) = oh.symbol_table {
            if !self.is_undef_addr(btree_addr) && !self.is_undef_addr(heap_addr) {
                let sym_links = self.read_symbol_table_links(btree_addr, heap_addr)?;
                links.extend(sym_links);
            }
        }

        if let Some(linfo) = oh.link_info {
            if !self.is_undef_addr(linfo.fractal_heap_addr)
                && !self.is_undef_addr(linfo.name_btree_addr)
            {
                let dense_links =
                    self.read_dense_links(linfo.fractal_heap_addr, linfo.name_btree_addr)?;
                links.extend(dense_links);
            }
        }

        Ok(links)
    }

    fn read_symbol_table_links(
        &self,
        btree_addr: u64,
        heap_addr: u64,
    ) -> Result<Vec<LinkEntry>, CodecError> {
        let heap_data = self.read_local_heap_data(heap_addr)?;
        let mut out = Vec::new();
        let mut visited = HashSet::new();
        self.walk_v1_group_btree(btree_addr, heap_data, 0, &mut visited, &mut out)?;
        Ok(out)
    }

    fn read_local_heap_data(&self, heap_addr: u64) -> Result<&'a [u8], CodecError> {
        let off = self.resolve_addr(heap_addr)?;
        let mut r = SliceReader::new(self.data, off)?;
        if r.read_bytes(4)? != b"HEAP" {
            return Err(CodecError::MalformedHeader(
                "Missing HDF5 HEAP signature".to_string(),
            ));
        }
        let version = r.read_u8()?;
        if version != 0 {
            return Err(CodecError::MalformedHeader(format!(
                "Unsupported HDF5 local heap version {version}"
            )));
        }
        r.skip(3)?;
        let data_size =
            usize::try_from(self.read_length(&mut r)?).map_err(|_| CodecError::OutOfBounds)?;
        let _free_list_head = self.read_length(&mut r)?;
        let data_addr = self.read_offset(&mut r)?;
        let data_off = self.resolve_addr(data_addr)?;
        let end = data_off
            .checked_add(data_size)
            .ok_or(CodecError::OutOfBounds)?;
        self.data.get(data_off..end).ok_or(CodecError::OutOfBounds)
    }

    fn walk_v1_group_btree(
        &self,
        node_addr: u64,
        heap_data: &[u8],
        depth: usize,
        visited: &mut HashSet<u64>,
        out: &mut Vec<LinkEntry>,
    ) -> Result<(), CodecError> {
        if depth > MAX_RECURSION_DEPTH || visited.len() >= MAX_BTREE_NODES {
            return Err(CodecError::MalformedHeader(
                "HDF5 v1 group B-tree depth or node cap exceeded".to_string(),
            ));
        }
        if !visited.insert(node_addr) {
            return Err(CodecError::MalformedHeader(
                "Cyclic HDF5 v1 group B-tree node".to_string(),
            ));
        }
        let off = self.resolve_addr(node_addr)?;
        let mut r = SliceReader::new(self.data, off)?;
        if r.read_bytes(4)? != b"TREE" {
            return Err(CodecError::MalformedHeader(
                "Missing HDF5 TREE signature".to_string(),
            ));
        }
        let node_type = r.read_u8()?;
        if node_type != 0 {
            return Err(CodecError::MalformedHeader(format!(
                "Expected group TREE node_type 0, got {node_type}"
            )));
        }
        let node_level = r.read_u8()?;
        let entries_used = usize::from(r.read_u16_le()?);
        let _left = self.read_offset(&mut r)?;
        let _right = self.read_offset(&mut r)?;

        let mut children = Vec::with_capacity(entries_used);
        for _ in 0..entries_used {
            let _key = self.read_length(&mut r)?;
            let child = self.read_offset(&mut r)?;
            children.push(child);
        }
        // Final key follows last child
        let _final_key = self.read_length(&mut r)?;

        for child_addr in children {
            if self.is_undef_addr(child_addr) {
                continue;
            }
            if node_level == 0 {
                self.read_snod_entries(child_addr, heap_data, out)?;
            } else {
                self.walk_v1_group_btree(child_addr, heap_data, depth + 1, visited, out)?;
            }
        }
        Ok(())
    }

    fn read_snod_entries(
        &self,
        snod_addr: u64,
        heap_data: &[u8],
        out: &mut Vec<LinkEntry>,
    ) -> Result<(), CodecError> {
        let off = self.resolve_addr(snod_addr)?;
        let mut r = SliceReader::new(self.data, off)?;
        if r.read_bytes(4)? != b"SNOD" {
            return Err(CodecError::MalformedHeader(
                "Missing HDF5 SNOD signature".to_string(),
            ));
        }
        let version = r.read_u8()?;
        if version != 1 {
            return Err(CodecError::MalformedHeader(format!(
                "Unsupported SNOD version {version}"
            )));
        }
        let _reserved = r.read_u8()?;
        let num_symbols = usize::from(r.read_u16_le()?);

        for _ in 0..num_symbols {
            if out.len() >= MAX_LINKS_PER_GROUP {
                return Err(CodecError::OutOfBounds);
            }
            let name_off =
                usize::try_from(self.read_offset(&mut r)?).map_err(|_| CodecError::OutOfBounds)?;
            let obj_addr = self.read_offset(&mut r)?;
            let cache_type = r.read_u32_le()?;
            let _reserved = r.read_u32_le()?;
            let scratch = r.read_bytes(16)?;

            let name = read_cstr(heap_data, name_off)?;
            if cache_type == 2 {
                let target_off = usize::try_from(u32::from_le_bytes([
                    scratch[0], scratch[1], scratch[2], scratch[3],
                ]))
                .map_err(|_| CodecError::OutOfBounds)?;
                let target = read_cstr(heap_data, target_off)?;
                out.push(LinkEntry {
                    name,
                    target: LinkTarget::Soft(target),
                });
            } else if !self.is_undef_addr(obj_addr) {
                out.push(LinkEntry {
                    name,
                    target: LinkTarget::Hard(obj_addr),
                });
            }
        }
        Ok(())
    }

    fn read_dense_links(
        &self,
        heap_addr: u64,
        btree_addr: u64,
    ) -> Result<Vec<LinkEntry>, CodecError> {
        let heap = self.parse_fractal_heap_header(heap_addr)?;
        let records = self.collect_v2_btree_records(btree_addr)?;
        let mut out = Vec::new();
        for (rec_type, rec) in records {
            if out.len() >= MAX_LINKS_PER_GROUP {
                return Err(CodecError::OutOfBounds);
            }
            let heap_id = match rec_type {
                5 => {
                    // Link name index: 4-byte hash + heap_id
                    if rec.len() < 4 + heap.heap_id_len {
                        continue;
                    }
                    &rec[4..4 + heap.heap_id_len]
                }
                6 => {
                    // Link creation order index: 8-byte creation order + heap_id
                    if rec.len() < 8 + heap.heap_id_len {
                        continue;
                    }
                    &rec[8..8 + heap.heap_id_len]
                }
                _ => continue,
            };
            let msg = self.read_fractal_heap_object(&heap, heap_id)?;
            if let Some(link) = self.parse_link_msg(&msg)? {
                out.push(link);
            }
        }
        Ok(out)
    }

    // ------------------------------------------------------------------------
    // Attributes (Compact & Dense)
    // ------------------------------------------------------------------------

    fn read_object_attributes(&self, obj_addr: u64) -> Result<Vec<Hdf5Attribute>, CodecError> {
        let oh = self.parse_object_header(obj_addr)?;
        let mut attrs = oh.attributes;
        if let Some(ainfo) = oh.attr_info {
            if !self.is_undef_addr(ainfo.fractal_heap_addr)
                && !self.is_undef_addr(ainfo.name_btree_addr)
            {
                let dense =
                    self.read_dense_attributes(ainfo.fractal_heap_addr, ainfo.name_btree_addr)?;
                attrs.extend(dense);
            }
        }
        Ok(attrs)
    }

    fn read_dense_attributes(
        &self,
        heap_addr: u64,
        btree_addr: u64,
    ) -> Result<Vec<Hdf5Attribute>, CodecError> {
        let heap = self.parse_fractal_heap_header(heap_addr)?;
        let records = self.collect_v2_btree_records(btree_addr)?;
        let mut out = Vec::new();
        for (rec_type, rec) in records {
            if out.len() >= MAX_ATTRS_PER_OBJECT {
                return Err(CodecError::OutOfBounds);
            }
            let heap_id = match rec_type {
                8 | 9 => {
                    // Type 8 (attr name) and Type 9 (attr creation order): heap_id starts at byte 0
                    if rec.len() < heap.heap_id_len {
                        continue;
                    }
                    &rec[..heap.heap_id_len]
                }
                _ => continue,
            };
            let msg = self.read_fractal_heap_object(&heap, heap_id)?;
            if let Some(attr) = self.parse_attribute_msg(&msg)? {
                out.push(attr);
            }
        }
        Ok(out)
    }

    // ------------------------------------------------------------------------
    // Version 2 B-Tree (`BTHD`, `BTLF`, `BTIN`)
    // ------------------------------------------------------------------------

    fn collect_v2_btree_records(&self, bthd_addr: u64) -> Result<Vec<(u8, Vec<u8>)>, CodecError> {
        let off = self.resolve_addr(bthd_addr)?;
        let mut r = SliceReader::new(self.data, off)?;
        if r.read_bytes(4)? != b"BTHD" {
            return Err(CodecError::MalformedHeader(
                "Missing HDF5 BTHD signature".to_string(),
            ));
        }
        let version = r.read_u8()?;
        if version != 0 {
            return Err(CodecError::MalformedHeader(format!(
                "Unsupported BTHD version {version}"
            )));
        }
        let btree_type = r.read_u8()?;
        let node_size = usize::try_from(r.read_u32_le()?).map_err(|_| CodecError::OutOfBounds)?;
        let record_size = usize::from(r.read_u16_le()?);
        let depth = usize::from(r.read_u16_le()?);
        let _split_pct = r.read_u8()?;
        let _merge_pct = r.read_u8()?;
        let root_addr = self.read_offset(&mut r)?;
        let num_records_root = usize::from(r.read_u16_le()?);
        let _total_records = self.read_length(&mut r)?;

        if depth > MAX_RECURSION_DEPTH {
            return Err(CodecError::MalformedHeader(
                "HDF5 v2 B-tree depth exceeds limit".to_string(),
            ));
        }
        if record_size == 0 || node_size < 10 || self.is_undef_addr(root_addr) {
            return Ok(Vec::new());
        }

        // Precompute per-depth max records & child-pointer sizes per HDF5 H5B2 spec
        let mut max_nrec = vec![0usize; depth + 1];
        let mut max_total_nrec = vec![0u64; depth + 1];
        let mut bytes_nrec = vec![1usize; depth + 1];
        let mut bytes_total = vec![1usize; depth + 1];

        let leaf_avail = node_size.saturating_sub(10);
        max_nrec[0] = leaf_avail / record_size;
        max_total_nrec[0] = max_nrec[0] as u64;
        bytes_nrec[0] = min_bytes_for_u64(max_nrec[0] as u64);
        bytes_total[0] = min_bytes_for_u64(max_total_nrec[0]);

        for d in 1..=depth {
            let ptr_size = self.sb.offset_size
                + bytes_nrec[d - 1]
                + if d > 1 { bytes_total[d - 1] } else { 0 };
            let denom = record_size.saturating_add(ptr_size);
            if denom == 0 || node_size < 10 + ptr_size {
                return Err(CodecError::MalformedHeader(
                    "Invalid BTHD node geometry".to_string(),
                ));
            }
            let mn = (node_size - 10 - ptr_size) / denom;
            max_nrec[d] = mn;
            let total =
                (mn as u64).saturating_add((mn as u64 + 1).saturating_mul(max_total_nrec[d - 1]));
            max_total_nrec[d] = total;
            bytes_nrec[d] = min_bytes_for_u64(mn as u64);
            bytes_total[d] = min_bytes_for_u64(total);
        }

        let mut out = Vec::new();
        let mut visited = HashSet::new();
        self.walk_v2_btree_node(
            root_addr,
            btree_type,
            record_size,
            depth,
            num_records_root,
            &bytes_nrec,
            &bytes_total,
            &mut visited,
            &mut out,
        )?;
        Ok(out)
    }

    #[allow(clippy::too_many_arguments)]
    fn walk_v2_btree_node(
        &self,
        node_addr: u64,
        btree_type: u8,
        record_size: usize,
        node_depth: usize,
        num_records: usize,
        bytes_nrec: &[usize],
        bytes_total: &[usize],
        visited: &mut HashSet<u64>,
        out: &mut Vec<(u8, Vec<u8>)>,
    ) -> Result<(), CodecError> {
        if visited.len() >= MAX_BTREE_NODES || out.len() >= MAX_CHUNKS_PER_READ {
            return Err(CodecError::OutOfBounds);
        }
        if !visited.insert(node_addr) {
            return Err(CodecError::MalformedHeader(
                "Cyclic HDF5 v2 B-tree node".to_string(),
            ));
        }
        let off = self.resolve_addr(node_addr)?;
        let mut r = SliceReader::new(self.data, off)?;
        let sig = r.read_bytes(4)?;
        let expected_sig = if node_depth == 0 { b"BTLF" } else { b"BTIN" };
        if sig != expected_sig {
            return Err(CodecError::MalformedHeader(format!(
                "Expected {:?} signature in v2 B-tree node",
                expected_sig
            )));
        }
        let version = r.read_u8()?;
        let ntype = r.read_u8()?;
        if version != 0 || ntype != btree_type {
            return Err(CodecError::MalformedHeader(
                "Mismatched v2 B-tree node header".to_string(),
            ));
        }

        let mut local_records = Vec::with_capacity(num_records);
        for _ in 0..num_records {
            local_records.push(r.read_bytes(record_size)?.to_vec());
        }

        if node_depth == 0 {
            for rec in local_records {
                if out.len() >= MAX_CHUNKS_PER_READ {
                    return Err(CodecError::OutOfBounds);
                }
                out.push((btree_type, rec));
            }
            return Ok(());
        }

        let child_depth = node_depth - 1;
        let nrec_len = bytes_nrec[child_depth];
        let total_len = if node_depth > 1 {
            bytes_total[child_depth]
        } else {
            0
        };
        let mut child_ptrs = Vec::with_capacity(num_records + 1);
        for _ in 0..=num_records {
            let child_addr = self.read_offset(&mut r)?;
            let child_nrec =
                usize::try_from(r.read_uint_le(nrec_len)?).map_err(|_| CodecError::OutOfBounds)?;
            if total_len > 0 {
                let _child_total = r.read_uint_le(total_len)?;
            }
            child_ptrs.push((child_addr, child_nrec));
        }

        for (i, (child_addr, child_nrec)) in child_ptrs.into_iter().enumerate() {
            if !self.is_undef_addr(child_addr) && child_nrec > 0 {
                self.walk_v2_btree_node(
                    child_addr,
                    btree_type,
                    record_size,
                    child_depth,
                    child_nrec,
                    bytes_nrec,
                    bytes_total,
                    visited,
                    out,
                )?;
            }
            if let Some(rec) = local_records.get(i) {
                if out.len() >= MAX_CHUNKS_PER_READ {
                    return Err(CodecError::OutOfBounds);
                }
                out.push((btree_type, rec.clone()));
            }
        }
        Ok(())
    }

    // ------------------------------------------------------------------------
    // Fractal Heap (`FRHP`, `FHDB`, `FHIB`)
    // ------------------------------------------------------------------------

    fn parse_fractal_heap_header(&self, addr: u64) -> Result<FractalHeapHeader, CodecError> {
        let off = self.resolve_addr(addr)?;
        let mut r = SliceReader::new(self.data, off)?;
        if r.read_bytes(4)? != b"FRHP" {
            return Err(CodecError::MalformedHeader(
                "Missing HDF5 FRHP signature".to_string(),
            ));
        }
        let version = r.read_u8()?;
        if version != 0 {
            return Err(CodecError::MalformedHeader(format!(
                "Unsupported FRHP version {version}"
            )));
        }
        let heap_id_len = usize::from(r.read_u16_le()?);
        let io_filters_encoded_len = usize::from(r.read_u16_le()?);
        let flags = r.read_u8()?;
        let max_size_managed_obj = r.read_u32_le()?;

        let _next_huge_id = self.read_length(&mut r)?;
        let huge_btree_addr = self.read_offset(&mut r)?;
        let _free_space_managed = self.read_length(&mut r)?;
        let _free_space_mgr_addr = self.read_offset(&mut r)?;
        let _managed_space_total = self.read_length(&mut r)?;
        let _managed_space_alloc = self.read_length(&mut r)?;
        let _managed_space_iter_off = self.read_length(&mut r)?;
        let _num_managed_objs = self.read_length(&mut r)?;
        let _huge_obj_size = self.read_length(&mut r)?;
        let _num_huge_objs = self.read_length(&mut r)?;
        let _tiny_obj_size = self.read_length(&mut r)?;
        let _num_tiny_objs = self.read_length(&mut r)?;

        let table_width = usize::from(r.read_u16_le()?);
        let starting_block_size = self.read_length(&mut r)?;
        let max_direct_block_size = self.read_length(&mut r)?;
        let max_heap_size_bits = r.read_u16_le()?;
        let _starting_num_rows_root_indirect = r.read_u16_le()?;
        let root_block_addr = self.read_offset(&mut r)?;
        let cur_num_rows_root_indirect = usize::from(r.read_u16_le()?);

        let (filtered_root_dblock_size, filters) = if io_filters_encoded_len > 0 {
            let fsize = self.read_length(&mut r)?;
            let _fmask = r.read_u32_le()?;
            let fbytes = r.read_bytes(io_filters_encoded_len)?;
            let parsed_filters = parse_filter_pipeline_msg(fbytes)?;
            (Some(fsize), parsed_filters)
        } else {
            (None, Vec::new())
        };

        if table_width == 0 || starting_block_size == 0 || max_direct_block_size == 0 {
            return Err(CodecError::MalformedHeader(
                "Invalid fractal heap doubling table parameters".to_string(),
            ));
        }

        Ok(FractalHeapHeader {
            heap_id_len,
            flags,
            max_size_managed_obj,
            huge_btree_addr,
            table_width,
            starting_block_size,
            max_direct_block_size,
            max_heap_size_bits,
            root_block_addr,
            cur_num_rows_root_indirect,
            io_filters_encoded_len,
            filtered_root_dblock_size,
            filters,
        })
    }

    fn read_fractal_heap_object(
        &self,
        heap: &FractalHeapHeader,
        heap_id: &[u8],
    ) -> Result<Vec<u8>, CodecError> {
        if heap_id.is_empty() {
            return Err(CodecError::MalformedHeader(
                "Empty fractal heap ID".to_string(),
            ));
        }
        let first = heap_id[0];
        let id_type = (first >> 4) & 0x03;
        match id_type {
            0 => {
                // Managed object
                let offset_bytes = usize::from(heap.max_heap_size_bits).div_ceil(8).clamp(1, 8);
                let max_obj_lim = heap
                    .max_direct_block_size
                    .min(u64::from(heap.max_size_managed_obj.max(1)));
                let len_bits = if max_obj_lim <= 1 {
                    1usize
                } else {
                    (64 - (max_obj_lim - 1).leading_zeros()) as usize
                };
                let len_bytes = len_bits.div_ceil(8).clamp(1, 8);
                if 1 + offset_bytes + len_bytes > heap_id.len() {
                    return Err(CodecError::OutOfBounds);
                }
                let obj_off = read_uint_le_slice(&heap_id[1..1 + offset_bytes])?;
                let obj_len = usize::try_from(read_uint_le_slice(
                    &heap_id[1 + offset_bytes..1 + offset_bytes + len_bytes],
                )?)
                .map_err(|_| CodecError::OutOfBounds)?;
                if obj_len > MAX_DECODED_IMAGE_BYTES {
                    return Err(CodecError::OutOfBounds);
                }
                self.read_fractal_managed_object(heap, obj_off, obj_len)
            }
            1 => {
                // Tiny object (stored inline inside heap ID)
                let (len, start) = if heap.heap_id_len <= 16 {
                    (usize::from(first & 0x0F) + 1, 1usize)
                } else {
                    if heap_id.len() < 2 {
                        return Err(CodecError::OutOfBounds);
                    }
                    (
                        ((usize::from(first & 0x0F) << 8) | usize::from(heap_id[1])) + 1,
                        2usize,
                    )
                };
                let end = start.checked_add(len).ok_or(CodecError::OutOfBounds)?;
                let slice = heap_id.get(start..end).ok_or(CodecError::OutOfBounds)?;
                Ok(slice.to_vec())
            }
            2 => {
                // Huge object
                if self.is_undef_addr(heap.huge_btree_addr)
                    && 1 + self.sb.offset_size + self.sb.length_size <= heap_id.len()
                {
                    let obj_addr = read_uint_le_slice(&heap_id[1..1 + self.sb.offset_size])?;
                    let obj_len = usize::try_from(read_uint_le_slice(
                        &heap_id[1 + self.sb.offset_size
                            ..1 + self.sb.offset_size + self.sb.length_size],
                    )?)
                    .map_err(|_| CodecError::OutOfBounds)?;
                    if obj_len > MAX_DECODED_IMAGE_BYTES {
                        return Err(CodecError::OutOfBounds);
                    }
                    let off = self.resolve_addr(obj_addr)?;
                    let end = off.checked_add(obj_len).ok_or(CodecError::OutOfBounds)?;
                    return Ok(self
                        .data
                        .get(off..end)
                        .ok_or(CodecError::OutOfBounds)?
                        .to_vec());
                }
                Err(CodecError::UnsupportedFormat(
                    "Unsupported B-tree-indexed huge fractal heap object".to_string(),
                ))
            }
            _ => Err(CodecError::MalformedHeader(format!(
                "Invalid fractal heap ID type {id_type}"
            ))),
        }
    }

    fn read_fractal_managed_object(
        &self,
        heap: &FractalHeapHeader,
        obj_off: u64,
        obj_len: usize,
    ) -> Result<Vec<u8>, CodecError> {
        if self.is_undef_addr(heap.root_block_addr) {
            return Err(CodecError::OutOfBounds);
        }
        if heap.cur_num_rows_root_indirect == 0 {
            let dblock_size = heap.starting_block_size;
            let raw = self.read_fractal_direct_block(
                heap,
                heap.root_block_addr,
                dblock_size,
                heap.filtered_root_dblock_size,
                0,
            )?;
            let start = usize::try_from(obj_off).map_err(|_| CodecError::OutOfBounds)?;
            let end = start.checked_add(obj_len).ok_or(CodecError::OutOfBounds)?;
            return Ok(raw.get(start..end).ok_or(CodecError::OutOfBounds)?.to_vec());
        }

        let mut visited = HashSet::new();
        self.locate_in_fractal_indirect(
            heap,
            heap.root_block_addr,
            heap.cur_num_rows_root_indirect,
            obj_off,
            obj_len,
            0,
            &mut visited,
        )
    }

    #[allow(clippy::too_many_arguments)]
    fn locate_in_fractal_indirect(
        &self,
        heap: &FractalHeapHeader,
        iblock_addr: u64,
        nrows: usize,
        obj_off: u64,
        obj_len: usize,
        depth: usize,
        visited: &mut HashSet<u64>,
    ) -> Result<Vec<u8>, CodecError> {
        if depth > MAX_RECURSION_DEPTH || !visited.insert(iblock_addr) {
            return Err(CodecError::MalformedHeader(
                "Fractal heap indirect block depth/cycle limit exceeded".to_string(),
            ));
        }
        let off = self.resolve_addr(iblock_addr)?;
        let mut r = SliceReader::new(self.data, off)?;
        if r.read_bytes(4)? != b"FHIB" {
            return Err(CodecError::MalformedHeader(
                "Missing HDF5 FHIB signature".to_string(),
            ));
        }
        let version = r.read_u8()?;
        if version != 0 {
            return Err(CodecError::MalformedHeader(format!(
                "Unsupported FHIB version {version}"
            )));
        }
        let _heap_hdr_addr = self.read_offset(&mut r)?;
        let block_off_len = usize::from(heap.max_heap_size_bits).div_ceil(8).clamp(1, 8);
        let block_offset = r.read_uint_le(block_off_len)?;
        if obj_off < block_offset {
            return Err(CodecError::OutOfBounds);
        }
        let local_off = obj_off - block_offset;

        // Compute row sizes and locate (target_row, target_col)
        let mut row_start = 0u64;
        let mut found_row = None;
        let mut found_col = 0usize;
        let mut found_block_size = 0u64;
        let mut found_block_base = 0u64;

        for row in 0..nrows {
            let bsize = if row <= 1 {
                heap.starting_block_size
            } else {
                heap.starting_block_size
                    .checked_shl((row - 1) as u32)
                    .ok_or(CodecError::OutOfBounds)?
            };
            let row_span = bsize
                .checked_mul(heap.table_width as u64)
                .ok_or(CodecError::OutOfBounds)?;
            if local_off < row_start.saturating_add(row_span) {
                let in_row = local_off - row_start;
                found_row = Some(row);
                found_col = usize::try_from(in_row / bsize).map_err(|_| CodecError::OutOfBounds)?;
                found_block_size = bsize;
                found_block_base = block_offset + row_start + (found_col as u64) * bsize;
                break;
            }
            row_start = row_start
                .checked_add(row_span)
                .ok_or(CodecError::OutOfBounds)?;
        }

        let target_row = found_row.ok_or(CodecError::OutOfBounds)?;

        // Determine how many direct-block rows exist in this indirect block
        let mut max_dblock_rows = 0usize;
        for row in 0..nrows {
            let bsize = if row <= 1 {
                heap.starting_block_size
            } else {
                heap.starting_block_size
                    .checked_shl((row - 1) as u32)
                    .ok_or(CodecError::OutOfBounds)?
            };
            if bsize <= heap.max_direct_block_size {
                max_dblock_rows = row + 1;
            } else {
                break;
            }
        }

        let dblock_entry_size = if heap.io_filters_encoded_len > 0 {
            self.sb.offset_size + self.sb.length_size + 4
        } else {
            self.sb.offset_size
        };

        if target_row < max_dblock_rows {
            let entry_idx = target_row
                .checked_mul(heap.table_width)
                .and_then(|v| v.checked_add(found_col))
                .ok_or(CodecError::OutOfBounds)?;
            r.skip(
                entry_idx
                    .checked_mul(dblock_entry_size)
                    .ok_or(CodecError::OutOfBounds)?,
            )?;
            let child_addr = self.read_offset(&mut r)?;
            let (fsize, fmask) = if heap.io_filters_encoded_len > 0 {
                (Some(self.read_length(&mut r)?), r.read_u32_le()?)
            } else {
                (None, 0)
            };
            let raw =
                self.read_fractal_direct_block(heap, child_addr, found_block_size, fsize, fmask)?;
            let rel =
                usize::try_from(obj_off - found_block_base).map_err(|_| CodecError::OutOfBounds)?;
            let end = rel.checked_add(obj_len).ok_or(CodecError::OutOfBounds)?;
            return Ok(raw.get(rel..end).ok_or(CodecError::OutOfBounds)?.to_vec());
        }

        // Skip all direct block entries to reach child indirect block entries
        let direct_bytes = max_dblock_rows
            .checked_mul(heap.table_width)
            .and_then(|v| v.checked_mul(dblock_entry_size))
            .ok_or(CodecError::OutOfBounds)?;
        r.skip(direct_bytes)?;
        let iblock_idx = (target_row - max_dblock_rows)
            .checked_mul(heap.table_width)
            .and_then(|v| v.checked_add(found_col))
            .ok_or(CodecError::OutOfBounds)?;
        r.skip(
            iblock_idx
                .checked_mul(self.sb.offset_size)
                .ok_or(CodecError::OutOfBounds)?,
        )?;
        let child_iblock_addr = self.read_offset(&mut r)?;

        // Compute number of rows in child indirect block:
        // log2(found_block_size) - log2(starting_block_size * table_width) + 1
        let base_span = heap
            .starting_block_size
            .checked_mul(heap.table_width as u64)
            .ok_or(CodecError::OutOfBounds)?;
        let child_nrows = if found_block_size >= base_span && base_span > 0 {
            let ratio = found_block_size / base_span;
            (63 - ratio.leading_zeros()) as usize + 1
        } else {
            1
        };

        self.locate_in_fractal_indirect(
            heap,
            child_iblock_addr,
            child_nrows,
            obj_off,
            obj_len,
            depth + 1,
            visited,
        )
    }

    fn read_fractal_direct_block(
        &self,
        heap: &FractalHeapHeader,
        dblock_addr: u64,
        uncompressed_size: u64,
        filtered_size: Option<u64>,
        filter_mask: u32,
    ) -> Result<Vec<u8>, CodecError> {
        let out_size = usize::try_from(uncompressed_size).map_err(|_| CodecError::OutOfBounds)?;
        if out_size > MAX_DECODED_IMAGE_BYTES {
            return Err(CodecError::OutOfBounds);
        }
        let off = self.resolve_addr(dblock_addr)?;
        let raw = if let Some(fsz) = filtered_size {
            let fsz_usize = usize::try_from(fsz).map_err(|_| CodecError::OutOfBounds)?;
            let end = off.checked_add(fsz_usize).ok_or(CodecError::OutOfBounds)?;
            let compressed = self.data.get(off..end).ok_or(CodecError::OutOfBounds)?;
            apply_filter_pipeline_decode(compressed, &heap.filters, filter_mask, out_size)?
        } else {
            let end = off.checked_add(out_size).ok_or(CodecError::OutOfBounds)?;
            self.data
                .get(off..end)
                .ok_or(CodecError::OutOfBounds)?
                .to_vec()
        };
        if raw.get(0..4) != Some(b"FHDB") {
            return Err(CodecError::MalformedHeader(
                "Missing HDF5 FHDB signature in fractal heap direct block".to_string(),
            ));
        }
        let _checksum_present = (heap.flags & 0x02) != 0;
        Ok(raw)
    }

    // ------------------------------------------------------------------------
    // Dataset Layout Reading & Chunk Collection
    // ------------------------------------------------------------------------

    fn read_layout_full(
        &self,
        dims: &[u64],
        elem_size: usize,
        total_bytes: usize,
        layout: &DataLayout,
        filters: &[FilterSpec],
        fill_value: Option<&[u8]>,
    ) -> Result<Vec<u8>, CodecError> {
        match layout {
            DataLayout::Compact { data } => {
                if data.len() < total_bytes {
                    return Err(CodecError::OutOfBounds);
                }
                Ok(data[..total_bytes].to_vec())
            }
            DataLayout::Contiguous { addr, size } => {
                if self.is_undef_addr(*addr) || *size == 0 {
                    return Ok(alloc_filled_buffer(total_bytes, elem_size, fill_value));
                }
                let off = self.resolve_addr(*addr)?;
                let avail = usize::try_from(*size).map_err(|_| CodecError::OutOfBounds)?;
                let copy_len = total_bytes.min(avail);
                let end = off.checked_add(copy_len).ok_or(CodecError::OutOfBounds)?;
                let slice = self.data.get(off..end).ok_or(CodecError::OutOfBounds)?;
                if copy_len == total_bytes {
                    Ok(slice.to_vec())
                } else {
                    let mut buf = alloc_filled_buffer(total_bytes, elem_size, fill_value);
                    buf[..copy_len].copy_from_slice(slice);
                    Ok(buf)
                }
            }
            DataLayout::Chunked { chunk_dims, index } => {
                if chunk_dims.len() != dims.len() || chunk_dims.contains(&0) {
                    return Err(CodecError::MalformedHeader(
                        "Chunk dimensions mismatch dataset rank".to_string(),
                    ));
                }
                let chunks = self.collect_chunks(dims, chunk_dims, elem_size, index, filters)?;
                let mut chunk_elems = 1u64;
                for &cd in chunk_dims {
                    chunk_elems = chunk_elems.checked_mul(cd).ok_or(CodecError::OutOfBounds)?;
                }
                let chunk_raw_bytes = usize::try_from(
                    chunk_elems
                        .checked_mul(elem_size as u64)
                        .ok_or(CodecError::OutOfBounds)?,
                )
                .map_err(|_| CodecError::OutOfBounds)?;
                if chunk_raw_bytes > MAX_DECODED_IMAGE_BYTES {
                    return Err(CodecError::OutOfBounds);
                }

                let mut out = alloc_filled_buffer(total_bytes, elem_size, fill_value);
                for chunk in chunks {
                    if self.is_undef_addr(chunk.addr) || chunk.offsets.len() < dims.len() {
                        continue;
                    }
                    let decoded = self.decode_chunk_bytes(
                        chunk.addr,
                        chunk.size_on_disk,
                        chunk.filter_mask,
                        chunk_raw_bytes,
                        filters,
                    )?;
                    copy_nd_chunk_into_output(
                        &mut out,
                        dims,
                        &decoded,
                        &chunk.offsets[..dims.len()],
                        chunk_dims,
                        elem_size,
                    )?;
                }
                Ok(out)
            }
        }
    }

    fn decode_chunk_bytes(
        &self,
        addr: u64,
        size_on_disk: u64,
        filter_mask: u32,
        uncompressed_bytes: usize,
        filters: &[FilterSpec],
    ) -> Result<Vec<u8>, CodecError> {
        let off = self.resolve_addr(addr)?;
        let disk_len = usize::try_from(size_on_disk).map_err(|_| CodecError::OutOfBounds)?;
        let end = off.checked_add(disk_len).ok_or(CodecError::OutOfBounds)?;
        let raw = self.data.get(off..end).ok_or(CodecError::OutOfBounds)?;
        if filters.is_empty() {
            if raw.len() < uncompressed_bytes {
                return Err(CodecError::OutOfBounds);
            }
            Ok(raw[..uncompressed_bytes].to_vec())
        } else {
            apply_filter_pipeline_decode(raw, filters, filter_mask, uncompressed_bytes)
        }
    }

    fn collect_chunks(
        &self,
        dims: &[u64],
        chunk_dims: &[u64],
        elem_size: usize,
        index: &ChunkIndex,
        filters: &[FilterSpec],
    ) -> Result<Vec<ChunkDescriptor>, CodecError> {
        let mut chunk_bytes = elem_size as u64;
        for &cd in chunk_dims {
            chunk_bytes = chunk_bytes.checked_mul(cd).ok_or(CodecError::OutOfBounds)?;
        }
        let grid_dims: Vec<u64> = dims
            .iter()
            .zip(chunk_dims.iter())
            .map(|(&d, &c)| d.div_ceil(c))
            .collect();

        match index {
            ChunkIndex::V1BTree { btree_addr } => {
                if self.is_undef_addr(*btree_addr) {
                    return Ok(Vec::new());
                }
                let mut out = Vec::new();
                let mut visited = HashSet::new();
                self.walk_v1_chunk_btree(*btree_addr, dims.len(), 0, &mut visited, &mut out)?;
                Ok(out)
            }
            ChunkIndex::SingleChunk {
                addr,
                filtered_size,
                filter_mask,
            } => {
                if self.is_undef_addr(*addr) {
                    return Ok(Vec::new());
                }
                Ok(vec![ChunkDescriptor {
                    offsets: vec![0u64; dims.len()],
                    addr: *addr,
                    size_on_disk: filtered_size.unwrap_or(chunk_bytes),
                    filter_mask: *filter_mask,
                }])
            }
            ChunkIndex::Implicit { addr } => {
                if self.is_undef_addr(*addr) {
                    return Ok(Vec::new());
                }
                let total_chunks = grid_dims
                    .iter()
                    .try_fold(1u64, |acc, &g| acc.checked_mul(g))
                    .ok_or(CodecError::OutOfBounds)?;
                let n = usize::try_from(total_chunks).map_err(|_| CodecError::OutOfBounds)?;
                if n > MAX_CHUNKS_PER_READ {
                    return Err(CodecError::OutOfBounds);
                }
                let mut out = Vec::with_capacity(n);
                for idx in 0..total_chunks {
                    let offsets = linear_chunk_index_to_offsets(idx, &grid_dims, chunk_dims)?;
                    let c_addr = addr
                        .checked_add(
                            idx.checked_mul(chunk_bytes)
                                .ok_or(CodecError::OutOfBounds)?,
                        )
                        .ok_or(CodecError::OutOfBounds)?;
                    out.push(ChunkDescriptor {
                        offsets,
                        addr: c_addr,
                        size_on_disk: chunk_bytes,
                        filter_mask: 0,
                    });
                }
                Ok(out)
            }
            ChunkIndex::FixedArray { addr, .. } => {
                if self.is_undef_addr(*addr) {
                    return Ok(Vec::new());
                }
                self.read_fixed_array_chunks(*addr, &grid_dims, chunk_dims, chunk_bytes)
            }
            ChunkIndex::ExtensibleArray { addr } => {
                if self.is_undef_addr(*addr) {
                    return Ok(Vec::new());
                }
                self.read_extensible_array_chunks(*addr, &grid_dims, chunk_dims, chunk_bytes)
            }
            ChunkIndex::V2BTree { addr } => {
                if self.is_undef_addr(*addr) {
                    return Ok(Vec::new());
                }
                self.read_v2_btree_chunks(*addr, chunk_dims, chunk_bytes, !filters.is_empty())
            }
        }
    }

    fn walk_v1_chunk_btree(
        &self,
        node_addr: u64,
        rank: usize,
        depth: usize,
        visited: &mut HashSet<u64>,
        out: &mut Vec<ChunkDescriptor>,
    ) -> Result<(), CodecError> {
        if depth > MAX_RECURSION_DEPTH || visited.len() >= MAX_BTREE_NODES {
            return Err(CodecError::MalformedHeader(
                "HDF5 v1 chunk B-tree depth or node limit exceeded".to_string(),
            ));
        }
        if !visited.insert(node_addr) {
            return Err(CodecError::MalformedHeader(
                "Cyclic HDF5 v1 chunk B-tree node".to_string(),
            ));
        }
        let off = self.resolve_addr(node_addr)?;
        let mut r = SliceReader::new(self.data, off)?;
        if r.read_bytes(4)? != b"TREE" {
            return Err(CodecError::MalformedHeader(
                "Missing TREE signature in chunk B-tree".to_string(),
            ));
        }
        let node_type = r.read_u8()?;
        if node_type != 1 {
            return Err(CodecError::MalformedHeader(format!(
                "Expected chunk TREE node_type 1, got {node_type}"
            )));
        }
        let node_level = r.read_u8()?;
        let entries_used = usize::from(r.read_u16_le()?);
        let _left = self.read_offset(&mut r)?;
        let _right = self.read_offset(&mut r)?;

        let ndims_key = rank + 1;
        let mut entries = Vec::with_capacity(entries_used);
        for _ in 0..entries_used {
            let chunk_size = u64::from(r.read_u32_le()?);
            let filter_mask = r.read_u32_le()?;
            let mut offsets = Vec::with_capacity(rank);
            for d in 0..ndims_key {
                let coord = r.read_u64_le()?;
                if d < rank {
                    offsets.push(coord);
                }
            }
            let child_addr = self.read_offset(&mut r)?;
            entries.push((chunk_size, filter_mask, offsets, child_addr));
        }

        for (chunk_size, filter_mask, offsets, child_addr) in entries {
            if self.is_undef_addr(child_addr) {
                continue;
            }
            if node_level == 0 {
                if out.len() >= MAX_CHUNKS_PER_READ {
                    return Err(CodecError::OutOfBounds);
                }
                out.push(ChunkDescriptor {
                    offsets,
                    addr: child_addr,
                    size_on_disk: chunk_size,
                    filter_mask,
                });
            } else {
                self.walk_v1_chunk_btree(child_addr, rank, depth + 1, visited, out)?;
            }
        }
        Ok(())
    }

    fn read_fixed_array_chunks(
        &self,
        fahd_addr: u64,
        grid_dims: &[u64],
        chunk_dims: &[u64],
        uncompressed_chunk_bytes: u64,
    ) -> Result<Vec<ChunkDescriptor>, CodecError> {
        let off = self.resolve_addr(fahd_addr)?;
        let mut r = SliceReader::new(self.data, off)?;
        if r.read_bytes(4)? != b"FAHD" {
            return Err(CodecError::MalformedHeader(
                "Missing FAHD signature".to_string(),
            ));
        }
        let version = r.read_u8()?;
        if version != 0 {
            return Err(CodecError::MalformedHeader(format!(
                "Unsupported FAHD version {version}"
            )));
        }
        let client_id = r.read_u8()?; // 0 = non-filtered, 1 = filtered
        let entry_size = usize::from(r.read_u8()?);
        let page_bits = r.read_u8()?;
        let max_nelmts = self.read_length(&mut r)?;
        let dblock_addr = self.read_offset(&mut r)?;

        if self.is_undef_addr(dblock_addr) || max_nelmts == 0 {
            return Ok(Vec::new());
        }
        let max_n = usize::try_from(max_nelmts).map_err(|_| CodecError::OutOfBounds)?;
        if max_n > MAX_CHUNKS_PER_READ || entry_size < self.sb.offset_size {
            return Err(CodecError::OutOfBounds);
        }

        let db_off = self.resolve_addr(dblock_addr)?;
        let mut dr = SliceReader::new(self.data, db_off)?;
        if dr.read_bytes(4)? != b"FADB" {
            return Err(CodecError::MalformedHeader(
                "Missing FADB signature".to_string(),
            ));
        }
        let db_ver = dr.read_u8()?;
        let db_cid = dr.read_u8()?;
        if db_ver != 0 || db_cid != client_id {
            return Err(CodecError::MalformedHeader(
                "Mismatched FADB header".to_string(),
            ));
        }
        let _hdr_addr = self.read_offset(&mut dr)?;

        let page_size = 1usize
            .checked_shl(u32::from(page_bits))
            .ok_or(CodecError::OutOfBounds)?;
        let is_paged = max_n > page_size;
        let mut out = Vec::new();

        if !is_paged {
            for idx in 0..max_n {
                let entry = dr.read_bytes(entry_size)?;
                if let Some(desc) = self.parse_chunk_array_entry(
                    entry,
                    client_id == 1,
                    idx as u64,
                    grid_dims,
                    chunk_dims,
                    uncompressed_chunk_bytes,
                )? {
                    out.push(desc);
                }
            }
        } else {
            let npages = max_n.div_ceil(page_size);
            let bitmap_bytes = npages.div_ceil(8);
            let bitmap = dr.read_bytes(bitmap_bytes)?.to_vec();
            let _hdr_checksum = dr.read_u32_le()?;

            for page_idx in 0..npages {
                let start_el = page_idx * page_size;
                let page_nelmts = page_size.min(max_n - start_el);
                let init = (bitmap[page_idx / 8] & (1u8 << (page_idx % 8))) != 0;
                if init {
                    for local_i in 0..page_nelmts {
                        let entry = dr.read_bytes(entry_size)?;
                        if let Some(desc) = self.parse_chunk_array_entry(
                            entry,
                            client_id == 1,
                            (start_el + local_i) as u64,
                            grid_dims,
                            chunk_dims,
                            uncompressed_chunk_bytes,
                        )? {
                            out.push(desc);
                        }
                    }
                    let _page_checksum = dr.read_u32_le()?;
                } else {
                    dr.skip(
                        page_nelmts
                            .checked_mul(entry_size)
                            .and_then(|v| v.checked_add(4))
                            .ok_or(CodecError::OutOfBounds)?,
                    )?;
                }
            }
        }
        Ok(out)
    }

    fn read_extensible_array_chunks(
        &self,
        eahd_addr: u64,
        grid_dims: &[u64],
        chunk_dims: &[u64],
        uncompressed_chunk_bytes: u64,
    ) -> Result<Vec<ChunkDescriptor>, CodecError> {
        let off = self.resolve_addr(eahd_addr)?;
        let mut r = SliceReader::new(self.data, off)?;
        if r.read_bytes(4)? != b"EAHD" {
            return Err(CodecError::MalformedHeader(
                "Missing EAHD signature".to_string(),
            ));
        }
        let version = r.read_u8()?;
        if version != 0 {
            return Err(CodecError::MalformedHeader(format!(
                "Unsupported EAHD version {version}"
            )));
        }
        let client_id = r.read_u8()?;
        let entry_size = usize::from(r.read_u8()?);
        let max_nelmts_bits = u32::from(r.read_u8()?);
        let idx_blk_nelmts = usize::from(r.read_u8()?);
        let data_blk_min_nelmts = usize::from(r.read_u8()?);
        let sup_blk_min_dblk_ptrs = usize::from(r.read_u8()?);
        let data_blk_page_max_bits = u32::from(r.read_u8()?);

        let _num_sblks = self.read_length(&mut r)?;
        let _size_sblks = self.read_length(&mut r)?;
        let _num_dblks = self.read_length(&mut r)?;
        let _size_dblks = self.read_length(&mut r)?;
        let max_idx_set = self.read_length(&mut r)?;
        let _nelmts = self.read_length(&mut r)?;
        let iblk_addr = self.read_offset(&mut r)?;

        if self.is_undef_addr(iblk_addr) || max_idx_set == 0 {
            return Ok(Vec::new());
        }
        if max_idx_set > MAX_CHUNKS_PER_READ as u64 || entry_size < self.sb.offset_size {
            return Err(CodecError::OutOfBounds);
        }

        let ib_off = self.resolve_addr(iblk_addr)?;
        let mut ir = SliceReader::new(self.data, ib_off)?;
        if ir.read_bytes(4)? != b"EAIB" {
            return Err(CodecError::MalformedHeader(
                "Missing EAIB signature".to_string(),
            ));
        }
        let _iv = ir.read_u8()?;
        let _ic = ir.read_u8()?;
        let _hdr_addr = self.read_offset(&mut ir)?;

        let mut out = Vec::new();
        let mut cur_idx = 0u64;

        // 1. Inline elements in index block
        for _ in 0..idx_blk_nelmts {
            let entry = ir.read_bytes(entry_size)?;
            if cur_idx < max_idx_set {
                if let Some(desc) = self.parse_chunk_array_entry(
                    entry,
                    client_id == 1,
                    cur_idx,
                    grid_dims,
                    chunk_dims,
                    uncompressed_chunk_bytes,
                )? {
                    out.push(desc);
                }
            }
            cur_idx += 1;
        }

        // 2. Direct data block pointers in index block (2 * (min_dblk_ptrs_in_idx))
        // Per HDF5 H5EA: number of direct block pointers in EAIB = 2 * ((log2(sup_blk_min_dblk_ptrs)?) -> actually 2 * (min_dblk_nelmts doubling until sup_blk_min_dblk_ptrs)):
        // Wait: in HDF5 spec, number of data block pointers in index block = 2 * (sup_blk_min_dblk_ptrs_log2) -> exact formula:
        // Direct data blocks in EAIB hold sizes: M, M, 2M, 2M, 4M, 4M, ... until block size / M == sup_blk_min_dblk_ptrs (i.e. while ndblks_in_sblk < sup_blk_min_dblk_ptrs).
        let idx_dblk_ptrs = if sup_blk_min_dblk_ptrs <= 1 {
            0usize
        } else {
            let mut count = 0usize;
            let mut ptrs = 1usize;
            while ptrs < sup_blk_min_dblk_ptrs && count < 64 {
                count += 2;
                ptrs = ptrs.saturating_mul(2);
            }
            count
        };

        let dblk_page_nelmts = 1usize
            .checked_shl(data_blk_page_max_bits)
            .ok_or(CodecError::OutOfBounds)?;
        let blk_off_bytes = usize::try_from(max_nelmts_bits.div_ceil(8))
            .unwrap_or(8)
            .clamp(1, 8);

        for d_i in 0..idx_dblk_ptrs {
            let dblk_addr = self.read_offset(&mut ir)?;
            let dblk_nelmts = data_blk_min_nelmts
                .checked_shl((d_i / 2) as u32)
                .ok_or(CodecError::OutOfBounds)?;
            if !self.is_undef_addr(dblk_addr) && cur_idx < max_idx_set {
                self.read_ea_data_block(
                    dblk_addr,
                    client_id == 1,
                    entry_size,
                    blk_off_bytes,
                    dblk_nelmts,
                    dblk_page_nelmts,
                    cur_idx,
                    max_idx_set,
                    grid_dims,
                    chunk_dims,
                    uncompressed_chunk_bytes,
                    &mut out,
                )?;
            }
            cur_idx = cur_idx.saturating_add(dblk_nelmts as u64);
        }

        // 3. Superblock pointers in index block (if needed for large 1D chunked arrays)
        let mut sblk_idx = 0usize;
        while cur_idx < max_idx_set && ir.remaining() >= self.sb.offset_size + 4 && sblk_idx < 64 {
            let sblk_addr = self.read_offset(&mut ir)?;
            // Superblock doubling geometry per HDF5 H5EA
            let ndblks = sup_blk_min_dblk_ptrs
                .checked_shl((sblk_idx / 2) as u32)
                .ok_or(CodecError::OutOfBounds)?;
            let dblk_nelmts = data_blk_min_nelmts
                .checked_shl((sblk_idx.div_ceil(2) + idx_dblk_ptrs / 2) as u32)
                .ok_or(CodecError::OutOfBounds)?;
            let sblk_total_nelmts = (ndblks as u64)
                .checked_mul(dblk_nelmts as u64)
                .ok_or(CodecError::OutOfBounds)?;

            if !self.is_undef_addr(sblk_addr) {
                let sb_off = self.resolve_addr(sblk_addr)?;
                let mut sr = SliceReader::new(self.data, sb_off)?;
                if sr.read_bytes(4)? == b"EASB" {
                    let _sv = sr.read_u8()?;
                    let _sc = sr.read_u8()?;
                    let _shdr = self.read_offset(&mut sr)?;
                    let _sboff = sr.read_uint_le(blk_off_bytes)?;
                    let is_paged = dblk_nelmts > dblk_page_nelmts;
                    if is_paged {
                        let pages_per_dblk = dblk_nelmts.div_ceil(dblk_page_nelmts);
                        let bm_bytes = (ndblks * pages_per_dblk).div_ceil(8);
                        sr.skip(bm_bytes)?;
                    }
                    let mut sub_idx = cur_idx;
                    for _ in 0..ndblks {
                        let dblk_addr = self.read_offset(&mut sr)?;
                        if !self.is_undef_addr(dblk_addr) && sub_idx < max_idx_set {
                            self.read_ea_data_block(
                                dblk_addr,
                                client_id == 1,
                                entry_size,
                                blk_off_bytes,
                                dblk_nelmts,
                                dblk_page_nelmts,
                                sub_idx,
                                max_idx_set,
                                grid_dims,
                                chunk_dims,
                                uncompressed_chunk_bytes,
                                &mut out,
                            )?;
                        }
                        sub_idx = sub_idx.saturating_add(dblk_nelmts as u64);
                    }
                }
            }
            cur_idx = cur_idx.saturating_add(sblk_total_nelmts);
            sblk_idx += 1;
        }

        Ok(out)
    }

    #[allow(clippy::too_many_arguments)]
    fn read_ea_data_block(
        &self,
        dblk_addr: u64,
        filtered: bool,
        entry_size: usize,
        blk_off_bytes: usize,
        dblk_nelmts: usize,
        page_nelmts: usize,
        start_idx: u64,
        max_idx_set: u64,
        grid_dims: &[u64],
        chunk_dims: &[u64],
        uncompressed_chunk_bytes: u64,
        out: &mut Vec<ChunkDescriptor>,
    ) -> Result<(), CodecError> {
        let off = self.resolve_addr(dblk_addr)?;
        let mut dr = SliceReader::new(self.data, off)?;
        if dr.read_bytes(4)? != b"EADB" {
            return Err(CodecError::MalformedHeader(
                "Missing EADB signature".to_string(),
            ));
        }
        let _ver = dr.read_u8()?;
        let _cid = dr.read_u8()?;
        let _hdr = self.read_offset(&mut dr)?;
        let _boff = dr.read_uint_le(blk_off_bytes)?;

        let is_paged = dblk_nelmts > page_nelmts;
        if !is_paged {
            for i in 0..dblk_nelmts {
                let entry = dr.read_bytes(entry_size)?;
                let idx = start_idx + i as u64;
                if idx < max_idx_set {
                    if let Some(desc) = self.parse_chunk_array_entry(
                        entry,
                        filtered,
                        idx,
                        grid_dims,
                        chunk_dims,
                        uncompressed_chunk_bytes,
                    )? {
                        out.push(desc);
                    }
                }
            }
        } else {
            let _hdr_cksum = dr.read_u32_le()?;
            let npages = dblk_nelmts.div_ceil(page_nelmts);
            for p in 0..npages {
                let base = p * page_nelmts;
                let count = page_nelmts.min(dblk_nelmts - base);
                for j in 0..count {
                    let entry = dr.read_bytes(entry_size)?;
                    let idx = start_idx + (base + j) as u64;
                    if idx < max_idx_set {
                        if let Some(desc) = self.parse_chunk_array_entry(
                            entry,
                            filtered,
                            idx,
                            grid_dims,
                            chunk_dims,
                            uncompressed_chunk_bytes,
                        )? {
                            out.push(desc);
                        }
                    }
                }
                let _page_cksum = dr.read_u32_le()?;
            }
        }
        Ok(())
    }

    fn parse_chunk_array_entry(
        &self,
        entry: &[u8],
        filtered: bool,
        linear_idx: u64,
        grid_dims: &[u64],
        chunk_dims: &[u64],
        uncompressed_chunk_bytes: u64,
    ) -> Result<Option<ChunkDescriptor>, CodecError> {
        let addr = read_uint_le_slice(&entry[..self.sb.offset_size])?;
        if self.is_undef_addr(addr) {
            return Ok(None);
        }
        let (size_on_disk, filter_mask) = if filtered {
            let csize_len = entry
                .len()
                .checked_sub(self.sb.offset_size + 4)
                .ok_or(CodecError::OutOfBounds)?;
            let csize =
                read_uint_le_slice(&entry[self.sb.offset_size..self.sb.offset_size + csize_len])?;
            let fm_off = self.sb.offset_size + csize_len;
            let fmask = u32::from_le_bytes([
                entry[fm_off],
                entry[fm_off + 1],
                entry[fm_off + 2],
                entry[fm_off + 3],
            ]);
            (csize, fmask)
        } else {
            (uncompressed_chunk_bytes, 0)
        };
        let offsets = linear_chunk_index_to_offsets(linear_idx, grid_dims, chunk_dims)?;
        Ok(Some(ChunkDescriptor {
            offsets,
            addr,
            size_on_disk,
            filter_mask,
        }))
    }

    fn read_v2_btree_chunks(
        &self,
        bthd_addr: u64,
        chunk_dims: &[u64],
        uncompressed_chunk_bytes: u64,
        has_filters: bool,
    ) -> Result<Vec<ChunkDescriptor>, CodecError> {
        let records = self.collect_v2_btree_records(bthd_addr)?;
        let rank = chunk_dims.len();
        let mut out = Vec::with_capacity(records.len());
        for (rec_type, rec) in records {
            let filtered = rec_type == 11 || (rec_type != 10 && has_filters);
            if filtered {
                // Record: addr (offset_size) + chunk_size (variable) + filter_mask (4) + scaled_coords (rank * 8)
                let fixed_tail = 4 + rank * 8;
                let csize_len = rec
                    .len()
                    .checked_sub(self.sb.offset_size + fixed_tail)
                    .ok_or(CodecError::OutOfBounds)?;
                if csize_len == 0 || csize_len > 8 {
                    return Err(CodecError::MalformedHeader(
                        "Invalid v2 B-tree filtered chunk record".to_string(),
                    ));
                }
                let addr = read_uint_le_slice(&rec[..self.sb.offset_size])?;
                let size_on_disk =
                    read_uint_le_slice(&rec[self.sb.offset_size..self.sb.offset_size + csize_len])?;
                let fm_off = self.sb.offset_size + csize_len;
                let filter_mask = u32::from_le_bytes([
                    rec[fm_off],
                    rec[fm_off + 1],
                    rec[fm_off + 2],
                    rec[fm_off + 3],
                ]);
                let mut offsets = Vec::with_capacity(rank);
                let coords_start = fm_off + 4;
                for (d, &cdim) in chunk_dims.iter().enumerate().take(rank) {
                    let s = coords_start + d * 8;
                    let scaled = u64::from_le_bytes([
                        rec[s],
                        rec[s + 1],
                        rec[s + 2],
                        rec[s + 3],
                        rec[s + 4],
                        rec[s + 5],
                        rec[s + 6],
                        rec[s + 7],
                    ]);
                    offsets.push(scaled.checked_mul(cdim).ok_or(CodecError::OutOfBounds)?);
                }
                out.push(ChunkDescriptor {
                    offsets,
                    addr,
                    size_on_disk,
                    filter_mask,
                });
            } else {
                // Record type 10: addr (offset_size) + scaled_coords (rank * 8)
                if rec.len() < self.sb.offset_size + rank * 8 {
                    return Err(CodecError::OutOfBounds);
                }
                let addr = read_uint_le_slice(&rec[..self.sb.offset_size])?;
                let mut offsets = Vec::with_capacity(rank);
                for (d, &cdim) in chunk_dims.iter().enumerate().take(rank) {
                    let s = self.sb.offset_size + d * 8;
                    let scaled = u64::from_le_bytes([
                        rec[s],
                        rec[s + 1],
                        rec[s + 2],
                        rec[s + 3],
                        rec[s + 4],
                        rec[s + 5],
                        rec[s + 6],
                        rec[s + 7],
                    ]);
                    offsets.push(scaled.checked_mul(cdim).ok_or(CodecError::OutOfBounds)?);
                }
                out.push(ChunkDescriptor {
                    offsets,
                    addr,
                    size_on_disk: uncompressed_chunk_bytes,
                    filter_mask: 0,
                });
            }
        }
        Ok(out)
    }

    // ------------------------------------------------------------------------
    // Global Heap (`GCOL`) & String Decoding
    // ------------------------------------------------------------------------

    fn read_global_heap_object(
        &self,
        gcol_addr: u64,
        obj_index: u32,
    ) -> Result<&'a [u8], CodecError> {
        if self.is_undef_addr(gcol_addr) || obj_index == 0 {
            return Ok(&[]);
        }
        let off = self.resolve_addr(gcol_addr)?;
        let mut r = SliceReader::new(self.data, off)?;
        if r.read_bytes(4)? != b"GCOL" {
            return Err(CodecError::MalformedHeader(
                "Missing HDF5 GCOL signature".to_string(),
            ));
        }
        let version = r.read_u8()?;
        if version != 1 {
            return Err(CodecError::MalformedHeader(format!(
                "Unsupported GCOL version {version}"
            )));
        }
        r.skip(3)?;
        let coll_size =
            usize::try_from(self.read_length(&mut r)?).map_err(|_| CodecError::OutOfBounds)?;
        let coll_end = off.checked_add(coll_size).ok_or(CodecError::OutOfBounds)?;
        if coll_end > self.data.len() {
            return Err(CodecError::OutOfBounds);
        }

        let mut cr = SliceReader::new(&self.data[..coll_end], r.pos)?;
        let mut scanned = 0usize;
        while cr.remaining() >= 8 + self.sb.length_size && scanned < MAX_GCOL_OBJECTS {
            scanned += 1;
            let idx = u32::from(cr.read_u16_le()?);
            let _refcount = cr.read_u16_le()?;
            let _reserved = cr.read_u32_le()?;
            let obj_size =
                usize::try_from(self.read_length(&mut cr)?).map_err(|_| CodecError::OutOfBounds)?;
            if idx == 0 {
                // Free space sentinel (end of active objects in collection)
                break;
            }
            if obj_size > cr.remaining() {
                return Err(CodecError::OutOfBounds);
            }
            let obj_start = cr.pos;
            let obj_bytes = cr.read_bytes(obj_size)?;
            if idx == obj_index {
                return Ok(obj_bytes);
            }
            // GCOL objects are padded to 8-byte boundaries
            cr.align_from(obj_start, 8)?;
        }

        Err(CodecError::MalformedHeader(format!(
            "Global heap object index {obj_index} not found in GCOL at {gcol_addr}"
        )))
    }

    fn decode_strings_from_raw(
        &self,
        raw: &[u8],
        dt: &Hdf5Datatype,
    ) -> Result<Vec<String>, CodecError> {
        match dt {
            Hdf5Datatype::FixedString { size, padding, .. } => {
                if *size == 0 {
                    return Ok(Vec::new());
                }
                let mut out = Vec::with_capacity(raw.len() / *size);
                for chunk in raw.chunks_exact(*size) {
                    out.push(trim_hdf5_string(chunk, *padding));
                }
                Ok(out)
            }
            Hdf5Datatype::VarLenString { padding, .. } => {
                let rec_size = 4 + self.sb.offset_size + 4;
                let mut out = Vec::with_capacity(raw.len() / rec_size);
                for chunk in raw.chunks_exact(rec_size) {
                    let seq_len = usize::try_from(u32::from_le_bytes([
                        chunk[0], chunk[1], chunk[2], chunk[3],
                    ]))
                    .map_err(|_| CodecError::OutOfBounds)?;
                    let gcol_addr = read_uint_le_slice(&chunk[4..4 + self.sb.offset_size])?;
                    let idx_off = 4 + self.sb.offset_size;
                    let obj_idx = u32::from_le_bytes([
                        chunk[idx_off],
                        chunk[idx_off + 1],
                        chunk[idx_off + 2],
                        chunk[idx_off + 3],
                    ]);
                    if seq_len == 0 || self.is_undef_addr(gcol_addr) {
                        out.push(String::new());
                    } else {
                        let bytes = self.read_global_heap_object(gcol_addr, obj_idx)?;
                        let actual = &bytes[..bytes.len().min(seq_len)];
                        out.push(trim_hdf5_string(actual, *padding));
                    }
                }
                Ok(out)
            }
            _ => Err(CodecError::MalformedHeader(format!(
                "Expected HDF5 string datatype, got {dt:?}"
            ))),
        }
    }

    fn decode_attr_as_string(&self, attr: &Hdf5Attribute) -> Result<String, CodecError> {
        match &attr.datatype {
            Hdf5Datatype::FixedString { size, padding, .. } => {
                // Imaris `.ims` commonly stores string attributes as 1D arrays of 1-byte FixedString chars!
                if *size == 1 && attr.shape.len() == 1 && attr.shape[0] > 1 {
                    return Ok(trim_hdf5_string(&attr.raw_data, *padding));
                }
                let strs = self.decode_strings_from_raw(&attr.raw_data, &attr.datatype)?;
                if strs.is_empty() {
                    Ok(String::new())
                } else if strs.len() == 1 {
                    Ok(strs[0].clone())
                } else if *size == 1 {
                    Ok(strs.concat())
                } else {
                    Ok(strs.join(","))
                }
            }
            Hdf5Datatype::VarLenString { .. } => {
                let strs = self.decode_strings_from_raw(&attr.raw_data, &attr.datatype)?;
                Ok(strs.join(","))
            }
            Hdf5Datatype::FixedPoint { .. } | Hdf5Datatype::Float { .. } => {
                let vals =
                    decode_numeric_to_f64(&attr.raw_data, &attr.datatype, self.sb.offset_size)?;
                if vals.len() == 1 {
                    Ok(format!("{}", vals[0]))
                } else {
                    Ok(vals
                        .iter()
                        .map(|v| format!("{v}"))
                        .collect::<Vec<_>>()
                        .join(","))
                }
            }
            _ => Ok(String::from_utf8_lossy(&attr.raw_data)
                .trim_end_matches('\0')
                .to_string()),
        }
    }
}

// ============================================================================
// Superblock Parser (v0, v1, v2, v3)
// ============================================================================

fn parse_superblock(bytes: &[u8], off: usize) -> Result<Superblock, CodecError> {
    let mut r = SliceReader::new(bytes, off)?;
    if r.read_bytes(8)? != HDF5_MAGIC {
        return Err(CodecError::InvalidMagic);
    }
    let version = r.read_u8()?;
    match version {
        0 | 1 => {
            let _free_space_ver = r.read_u8()?;
            let _root_sym_ver = r.read_u8()?;
            let _res0 = r.read_u8()?;
            let _shared_hdr_ver = r.read_u8()?;
            let offset_size = usize::from(r.read_u8()?);
            let length_size = usize::from(r.read_u8()?);
            let _res1 = r.read_u8()?;
            if !matches!(offset_size, 2 | 4 | 8) || !matches!(length_size, 2 | 4 | 8) {
                return Err(CodecError::MalformedHeader(format!(
                    "Invalid HDF5 offset/length sizes: {offset_size}/{length_size}"
                )));
            }
            let _group_leaf_k = r.read_u16_le()?;
            let _group_internal_k = r.read_u16_le()?;
            let _flags = r.read_u32_le()?;
            if version == 1 {
                let _indexed_k = r.read_u16_le()?;
                let _res2 = r.read_u16_le()?;
            }
            let base_addr = r.read_uint_le(offset_size)?;
            let _free_space_addr = r.read_uint_le(offset_size)?;
            let _eof_addr = r.read_uint_le(offset_size)?;
            let _driver_info_addr = r.read_uint_le(offset_size)?;

            // Root group symbol table entry
            let _link_name_off = r.read_uint_le(offset_size)?;
            let root_group_addr = r.read_uint_le(offset_size)?;
            let cache_type = r.read_u32_le()?;
            let _res3 = r.read_u32_le()?;
            let scratch = r.read_bytes(16)?;
            let root_symbol_table = if cache_type == 1 && offset_size * 2 <= 16 {
                let btree = read_uint_le_slice(&scratch[..offset_size])?;
                let heap = read_uint_le_slice(&scratch[offset_size..offset_size * 2])?;
                Some((btree, heap))
            } else {
                None
            };

            Ok(Superblock {
                version,
                offset_size,
                length_size,
                base_addr,
                root_group_addr,
                root_symbol_table,
            })
        }
        2 | 3 => {
            let offset_size = usize::from(r.read_u8()?);
            let length_size = usize::from(r.read_u8()?);
            let _flags = r.read_u8()?;
            if !matches!(offset_size, 2 | 4 | 8) || !matches!(length_size, 2 | 4 | 8) {
                return Err(CodecError::MalformedHeader(format!(
                    "Invalid HDF5 v{version} offset/length sizes: {offset_size}/{length_size}"
                )));
            }
            let base_addr = r.read_uint_le(offset_size)?;
            let _ext_addr = r.read_uint_le(offset_size)?;
            let _eof_addr = r.read_uint_le(offset_size)?;
            let root_group_addr = r.read_uint_le(offset_size)?;
            let _checksum = r.read_u32_le()?;

            Ok(Superblock {
                version,
                offset_size,
                length_size,
                base_addr,
                root_group_addr,
                root_symbol_table: None,
            })
        }
        _ => Err(CodecError::UnsupportedFormat(format!(
            "Unsupported HDF5 superblock version {version}"
        ))),
    }
}

// ============================================================================
// Datatype, Fill Value & Filter Pipeline Parsers
// ============================================================================

fn parse_datatype_msg(r: &mut SliceReader<'_>) -> Result<Hdf5Datatype, CodecError> {
    parse_datatype_msg_depth(r, 0)
}

fn parse_datatype_msg_depth(
    r: &mut SliceReader<'_>,
    depth: usize,
) -> Result<Hdf5Datatype, CodecError> {
    if depth > MAX_RECURSION_DEPTH {
        return Err(CodecError::MalformedHeader(
            "HDF5 datatype recursion depth exceeded".to_string(),
        ));
    }
    let class_and_ver = r.read_u8()?;
    let class = class_and_ver & 0x0F;
    let version = class_and_ver >> 4;
    let b1 = u32::from(r.read_u8()?);
    let b2 = u32::from(r.read_u8()?);
    let b3 = u32::from(r.read_u8()?);
    let cbf = b1 | (b2 << 8) | (b3 << 16);
    let size = usize::try_from(r.read_u32_le()?).map_err(|_| CodecError::OutOfBounds)?;

    match class {
        0 => {
            // Fixed-point integer
            let byte_order = if (cbf & 0x01) == 0 {
                Hdf5ByteOrder::Little
            } else {
                Hdf5ByteOrder::Big
            };
            let signed = (cbf & 0x08) != 0;
            let _bit_offset = r.read_u16_le()?;
            let bit_precision = r.read_u16_le()?;
            Ok(Hdf5Datatype::FixedPoint {
                size,
                signed,
                byte_order,
                bit_precision,
            })
        }
        1 => {
            // IEEE floating-point
            let byte_order = if (cbf & 0x01) == 0 {
                Hdf5ByteOrder::Little
            } else {
                Hdf5ByteOrder::Big
            };
            r.skip(12)?; // bit_offset, bit_precision, exp/mant fields, exp_bias
            Ok(Hdf5Datatype::Float { size, byte_order })
        }
        2 => {
            // Time
            r.skip(2)?;
            Ok(Hdf5Datatype::Opaque { size })
        }
        3 => {
            // Fixed-length string
            let padding = match cbf & 0x0F {
                0 => Hdf5StringPadding::NullTerm,
                1 => Hdf5StringPadding::NullPad,
                _ => Hdf5StringPadding::SpacePad,
            };
            let utf8 = ((cbf >> 4) & 0x0F) == 1;
            Ok(Hdf5Datatype::FixedString {
                size,
                padding,
                utf8,
            })
        }
        4 => {
            // Bitfield
            r.skip(4)?;
            Ok(Hdf5Datatype::Opaque { size })
        }
        5 => {
            // Opaque
            let tag_len = (cbf & 0xFF) as usize;
            let padded = (tag_len + 7) & !7;
            r.skip(padded.min(r.remaining()))?;
            Ok(Hdf5Datatype::Opaque { size })
        }
        6 => {
            // Compound
            let n_members = (cbf & 0xFFFF) as usize;
            if n_members > 4096 {
                return Err(CodecError::OutOfBounds);
            }
            let mut members = Vec::with_capacity(n_members);
            let off_bytes = min_bytes_for_u64(size as u64);
            for _ in 0..n_members {
                let name_start = r.pos;
                let mut name_bytes = Vec::new();
                while r.remaining() > 0 {
                    let c = r.read_u8()?;
                    if c == 0 {
                        break;
                    }
                    name_bytes.push(c);
                }
                if version < 3 {
                    r.align_from(name_start, 8)?;
                }
                let name = String::from_utf8_lossy(&name_bytes).to_string();
                let byte_offset = if version == 3 {
                    usize::try_from(r.read_uint_le(off_bytes)?)
                        .map_err(|_| CodecError::OutOfBounds)?
                } else {
                    usize::try_from(r.read_u32_le()?).map_err(|_| CodecError::OutOfBounds)?
                };
                if version == 1 {
                    let _dim = r.read_u8()?;
                    r.skip(3)?;
                    let _perm = r.read_u32_le()?;
                    let _res = r.read_u32_le()?;
                    r.skip(16)?;
                }
                let member_dt = parse_datatype_msg_depth(r, depth + 1)?;
                members.push(Hdf5CompoundMember {
                    name,
                    byte_offset,
                    datatype: member_dt,
                });
            }
            Ok(Hdf5Datatype::Compound { size, members })
        }
        7 => {
            // Reference
            Ok(Hdf5Datatype::Opaque { size })
        }
        8 => {
            // Enum — decode using its underlying integer base datatype
            let base = parse_datatype_msg_depth(r, depth + 1)?;
            Ok(base)
        }
        9 => {
            // Variable-length (string or sequence)
            let vl_type = cbf & 0x0F;
            let padding = match (cbf >> 4) & 0x0F {
                0 => Hdf5StringPadding::NullTerm,
                1 => Hdf5StringPadding::NullPad,
                _ => Hdf5StringPadding::SpacePad,
            };
            let utf8 = ((cbf >> 8) & 0x0F) == 1;
            let base = parse_datatype_msg_depth(r, depth + 1)?;
            if vl_type == 1 {
                Ok(Hdf5Datatype::VarLenString { padding, utf8 })
            } else {
                Ok(Hdf5Datatype::VarLenSequence {
                    base: Box::new(base),
                })
            }
        }
        10 => {
            // Array
            let ndims = usize::from(r.read_u8()?);
            if version == 2 {
                r.skip(3)?;
            }
            r.skip(ndims.checked_mul(4).ok_or(CodecError::OutOfBounds)?)?;
            if version == 2 {
                r.skip(ndims.checked_mul(4).ok_or(CodecError::OutOfBounds)?)?;
            }
            let _base = parse_datatype_msg_depth(r, depth + 1)?;
            Ok(Hdf5Datatype::Opaque { size })
        }
        _ => Ok(Hdf5Datatype::Opaque { size }),
    }
}

fn parse_fill_value_msg(msg: &[u8]) -> Result<Option<Vec<u8>>, CodecError> {
    if msg.len() < 4 {
        return Ok(None);
    }
    let mut r = SliceReader::new(msg, 0)?;
    let version = r.read_u8()?;
    match version {
        1 | 2 => {
            let _space_alloc = r.read_u8()?;
            let _fill_time = r.read_u8()?;
            let defined = r.read_u8()?;
            if defined == 0 || r.remaining() < 4 {
                return Ok(None);
            }
            let sz = usize::try_from(r.read_u32_le()?).map_err(|_| CodecError::OutOfBounds)?;
            if sz == 0 || sz > r.remaining() || sz > 65_536 {
                return Ok(None);
            }
            Ok(Some(r.read_bytes(sz)?.to_vec()))
        }
        3 => {
            let flags = r.read_u8()?;
            let defined = (flags & 0x20) != 0;
            if !defined || r.remaining() < 4 {
                return Ok(None);
            }
            let sz = usize::try_from(r.read_u32_le()?).map_err(|_| CodecError::OutOfBounds)?;
            if sz == 0 || sz > r.remaining() || sz > 65_536 {
                return Ok(None);
            }
            Ok(Some(r.read_bytes(sz)?.to_vec()))
        }
        _ => Ok(None),
    }
}

fn parse_filter_pipeline_msg(msg: &[u8]) -> Result<Vec<FilterSpec>, CodecError> {
    let mut r = SliceReader::new(msg, 0)?;
    let version = r.read_u8()?;
    let n_filters = usize::from(r.read_u8()?);
    if n_filters > 32 {
        return Err(CodecError::MalformedHeader(
            "Too many HDF5 filters in pipeline".to_string(),
        ));
    }
    if version == 1 {
        r.skip(6)?;
    } else if version != 2 {
        return Err(CodecError::MalformedHeader(format!(
            "Unsupported HDF5 filter pipeline version {version}"
        )));
    }

    let mut filters = Vec::with_capacity(n_filters);
    for _ in 0..n_filters {
        let id = r.read_u16_le()?;
        let name_len = if version == 1 || id >= 256 {
            usize::from(r.read_u16_le()?)
        } else {
            0
        };
        let flags = r.read_u16_le()?;
        let num_cd_vals = usize::from(r.read_u16_le()?);
        if name_len > 0 {
            if version == 1 {
                let padded = (name_len + 7) & !7;
                r.skip(padded)?;
            } else {
                r.skip(name_len)?;
            }
        }
        if num_cd_vals > 256 {
            return Err(CodecError::OutOfBounds);
        }
        let mut cd_values = Vec::with_capacity(num_cd_vals);
        for _ in 0..num_cd_vals {
            cd_values.push(r.read_u32_le()?);
        }
        if version == 1 && (num_cd_vals % 2 == 1) {
            r.skip(4)?;
        }
        filters.push(FilterSpec {
            id,
            flags,
            cd_values,
        });
    }
    Ok(filters)
}

// ============================================================================
// Filter Pipeline Decoding (Reverse Order: Fletcher32 -> Deflate -> Unshuffle)
// ============================================================================

fn apply_filter_pipeline_decode(
    input: &[u8],
    filters: &[FilterSpec],
    filter_mask: u32,
    expected_uncompressed: usize,
) -> Result<Vec<u8>, CodecError> {
    let mut buf = input.to_vec();
    for (idx, filter) in filters.iter().enumerate().rev() {
        // Bit `idx` set in filter_mask means this filter was skipped when writing this chunk
        if idx < 32 && ((filter_mask >> idx) & 1) != 0 {
            continue;
        }
        match filter.id {
            FILTER_FLETCHER32 => {
                if buf.len() < 4 {
                    return Err(CodecError::MalformedHeader(
                        "Truncated HDF5 fletcher32 chunk".to_string(),
                    ));
                }
                let payload_len = buf.len() - 4;
                let stored = u32::from_le_bytes([
                    buf[payload_len],
                    buf[payload_len + 1],
                    buf[payload_len + 2],
                    buf[payload_len + 3],
                ]);
                let computed = hdf5_fletcher32(&buf[..payload_len]);
                // Accept exact match (or big-endian variant in legacy HDF5 <=1.6.2)
                if computed != stored && computed.swap_bytes() != stored {
                    return Err(CodecError::MalformedHeader(format!(
                        "HDF5 fletcher32 checksum mismatch (stored=0x{stored:08x}, computed=0x{computed:08x})"
                    )));
                }
                buf.truncate(payload_len);
            }
            FILTER_DEFLATE => {
                let limit = expected_uncompressed
                    .saturating_add(64)
                    .min(MAX_DECODED_IMAGE_BYTES);
                let mut decoder = ZlibDecoder::new(Cursor::new(&buf));
                let mut out = Vec::with_capacity(expected_uncompressed.min(1024 * 1024));
                let mut limited = (&mut decoder).take((limit as u64).saturating_add(1));
                limited.read_to_end(&mut out).map_err(|e| {
                    CodecError::MalformedHeader(format!("HDF5 deflate decompression failed: {e}"))
                })?;
                if out.len() > limit {
                    return Err(CodecError::OutOfBounds);
                }
                buf = out;
            }
            FILTER_SHUFFLE => {
                let width = filter
                    .cd_values
                    .first()
                    .copied()
                    .and_then(|v| usize::try_from(v).ok())
                    .unwrap_or(1);
                if width > 1 && buf.len() >= width {
                    buf = unshuffle_bytes(&buf, width);
                }
            }
            other => {
                let optional = (filter.flags & 0x0001) != 0;
                if !optional {
                    return Err(CodecError::UnsupportedFormat(format!(
                        "Unsupported mandatory HDF5 filter ID {other}"
                    )));
                }
            }
        }
    }
    Ok(buf)
}

fn unshuffle_bytes(src: &[u8], elem_width: usize) -> Vec<u8> {
    let n_elems = src.len() / elem_width;
    let rem = src.len() % elem_width;
    let mut out = vec![0u8; src.len()];
    for byte_idx in 0..elem_width {
        let plane_off = byte_idx * n_elems;
        for elem_idx in 0..n_elems {
            out[elem_idx * elem_width + byte_idx] = src[plane_off + elem_idx];
        }
    }
    if rem > 0 {
        let tail = n_elems * elem_width;
        out[tail..].copy_from_slice(&src[tail..]);
    }
    out
}

/// HDF5 Fletcher-32 checksum (16-bit word sum modulo 65535).
fn hdf5_fletcher32(data: &[u8]) -> u32 {
    let mut sum1: u32 = 0;
    let mut sum2: u32 = 0;
    let mut i = 0usize;
    let len = data.len();
    while i < len {
        let hi = u32::from(data[i]);
        let lo = if i + 1 < len {
            u32::from(data[i + 1])
        } else {
            0
        };
        let word = (hi << 8) | lo;
        sum1 = (sum1 + word) % 65535;
        sum2 = (sum2 + sum1) % 65535;
        i += 2;
    }
    (sum2 << 16) | sum1
}

// ============================================================================
// Chunk Assembly & Subregion Copy Helpers
// ============================================================================

fn linear_chunk_index_to_offsets(
    mut linear_idx: u64,
    grid_dims: &[u64],
    chunk_dims: &[u64],
) -> Result<Vec<u64>, CodecError> {
    let rank = grid_dims.len();
    let mut offsets = vec![0u64; rank];
    for d in (0..rank).rev() {
        let g = grid_dims[d].max(1);
        let coord = linear_idx % g;
        linear_idx /= g;
        offsets[d] = coord
            .checked_mul(chunk_dims[d])
            .ok_or(CodecError::OutOfBounds)?;
    }
    Ok(offsets)
}

fn alloc_filled_buffer(total_bytes: usize, elem_size: usize, fill_value: Option<&[u8]>) -> Vec<u8> {
    let mut buf = vec![0u8; total_bytes];
    if let Some(fv) = fill_value {
        if fv.len() == elem_size && elem_size > 0 && fv.iter().any(|&b| b != 0) {
            for slot in buf.chunks_exact_mut(elem_size) {
                slot.copy_from_slice(fv);
            }
        }
    }
    buf
}

fn copy_nd_chunk_into_output(
    out: &mut [u8],
    dims: &[u64],
    chunk: &[u8],
    chunk_offsets: &[u64],
    chunk_dims: &[u64],
    elem_size: usize,
) -> Result<(), CodecError> {
    let rank = dims.len();
    if rank == 0 {
        let n = elem_size.min(out.len()).min(chunk.len());
        out[..n].copy_from_slice(&chunk[..n]);
        return Ok(());
    }
    if rank == 1 {
        let start = chunk_offsets[0];
        if start >= dims[0] {
            return Ok(());
        }
        let count = chunk_dims[0].min(dims[0] - start);
        let dst_off = usize::try_from(
            start
                .checked_mul(elem_size as u64)
                .ok_or(CodecError::OutOfBounds)?,
        )
        .map_err(|_| CodecError::OutOfBounds)?;
        let nbytes = usize::try_from(
            count
                .checked_mul(elem_size as u64)
                .ok_or(CodecError::OutOfBounds)?,
        )
        .map_err(|_| CodecError::OutOfBounds)?;
        let dst_end = dst_off.checked_add(nbytes).ok_or(CodecError::OutOfBounds)?;
        if let (Some(d), Some(s)) = (out.get_mut(dst_off..dst_end), chunk.get(..nbytes)) {
            d.copy_from_slice(s);
        }
        return Ok(());
    }

    // Compute contiguous inner-most row length and iterate outer coordinates
    let inner = rank - 1;
    if chunk_offsets[inner] >= dims[inner] {
        return Ok(());
    }
    let copy_inner = chunk_dims[inner].min(dims[inner] - chunk_offsets[inner]);
    let row_bytes = usize::try_from(
        copy_inner
            .checked_mul(elem_size as u64)
            .ok_or(CodecError::OutOfBounds)?,
    )
    .map_err(|_| CodecError::OutOfBounds)?;

    let mut out_strides = vec![1u64; rank];
    let mut chk_strides = vec![1u64; rank];
    for d in (0..rank - 1).rev() {
        out_strides[d] = out_strides[d + 1]
            .checked_mul(dims[d + 1])
            .ok_or(CodecError::OutOfBounds)?;
        chk_strides[d] = chk_strides[d + 1]
            .checked_mul(chunk_dims[d + 1])
            .ok_or(CodecError::OutOfBounds)?;
    }

    let mut outer_limits = Vec::with_capacity(inner);
    for d in 0..inner {
        if chunk_offsets[d] >= dims[d] {
            return Ok(());
        }
        outer_limits.push(chunk_dims[d].min(dims[d] - chunk_offsets[d]));
    }

    let mut coord = vec![0u64; inner];
    loop {
        let mut dst_elem = chunk_offsets[inner];
        let mut src_elem = 0u64;
        for d in 0..inner {
            let out_coord = chunk_offsets[d]
                .checked_add(coord[d])
                .ok_or(CodecError::OutOfBounds)?;
            dst_elem = dst_elem
                .checked_add(
                    out_coord
                        .checked_mul(out_strides[d])
                        .ok_or(CodecError::OutOfBounds)?,
                )
                .ok_or(CodecError::OutOfBounds)?;
            src_elem = src_elem
                .checked_add(
                    coord[d]
                        .checked_mul(chk_strides[d])
                        .ok_or(CodecError::OutOfBounds)?,
                )
                .ok_or(CodecError::OutOfBounds)?;
        }
        let dst_off = usize::try_from(
            dst_elem
                .checked_mul(elem_size as u64)
                .ok_or(CodecError::OutOfBounds)?,
        )
        .map_err(|_| CodecError::OutOfBounds)?;
        let src_off = usize::try_from(
            src_elem
                .checked_mul(elem_size as u64)
                .ok_or(CodecError::OutOfBounds)?,
        )
        .map_err(|_| CodecError::OutOfBounds)?;
        let dst_end = dst_off
            .checked_add(row_bytes)
            .ok_or(CodecError::OutOfBounds)?;
        let src_end = src_off
            .checked_add(row_bytes)
            .ok_or(CodecError::OutOfBounds)?;
        if let (Some(d), Some(s)) = (out.get_mut(dst_off..dst_end), chunk.get(src_off..src_end)) {
            d.copy_from_slice(s);
        }

        // Increment multi-index
        let mut dim = inner;
        while dim > 0 {
            dim -= 1;
            coord[dim] += 1;
            if coord[dim] < outer_limits[dim] {
                break;
            }
            coord[dim] = 0;
            if dim == 0 {
                return Ok(());
            }
        }
    }
}

#[allow(clippy::too_many_arguments)]
fn copy_3d_subregion(
    out: &mut [u8],
    out_y: usize,
    out_x: usize,
    z_range: &Range<u64>,
    y_range: &Range<u64>,
    x_range: &Range<u64>,
    src: &[u8],
    src_origin: &[u64; 3],
    src_dims: &[u64; 3],
    elem_size: usize,
) -> Result<(), CodecError> {
    let z0 = z_range.start.max(src_origin[0]);
    let z1 = z_range.end.min(src_origin[0].saturating_add(src_dims[0]));
    let y0 = y_range.start.max(src_origin[1]);
    let y1 = y_range.end.min(src_origin[1].saturating_add(src_dims[1]));
    let x0 = x_range.start.max(src_origin[2]);
    let x1 = x_range.end.min(src_origin[2].saturating_add(src_dims[2]));
    if z0 >= z1 || y0 >= y1 || x0 >= x1 {
        return Ok(());
    }
    let row_bytes = usize::try_from(
        (x1 - x0)
            .checked_mul(elem_size as u64)
            .ok_or(CodecError::OutOfBounds)?,
    )
    .map_err(|_| CodecError::OutOfBounds)?;
    let src_dy = usize::try_from(src_dims[1]).map_err(|_| CodecError::OutOfBounds)?;
    let src_dx = usize::try_from(src_dims[2]).map_err(|_| CodecError::OutOfBounds)?;

    for z in z0..z1 {
        let sz = (z - src_origin[0]) as usize;
        let dz = (z - z_range.start) as usize;
        for y in y0..y1 {
            let sy = (y - src_origin[1]) as usize;
            let dy = (y - y_range.start) as usize;
            let sx = (x0 - src_origin[2]) as usize;
            let dx = (x0 - x_range.start) as usize;

            let src_off = sz
                .checked_mul(src_dy)
                .and_then(|v| v.checked_add(sy))
                .and_then(|v| v.checked_mul(src_dx))
                .and_then(|v| v.checked_add(sx))
                .and_then(|v| v.checked_mul(elem_size))
                .ok_or(CodecError::OutOfBounds)?;
            let dst_off = dz
                .checked_mul(out_y)
                .and_then(|v| v.checked_add(dy))
                .and_then(|v| v.checked_mul(out_x))
                .and_then(|v| v.checked_add(dx))
                .and_then(|v| v.checked_mul(elem_size))
                .ok_or(CodecError::OutOfBounds)?;
            let dst_end = dst_off
                .checked_add(row_bytes)
                .ok_or(CodecError::OutOfBounds)?;
            let src_end = src_off
                .checked_add(row_bytes)
                .ok_or(CodecError::OutOfBounds)?;
            if let (Some(d), Some(s)) = (out.get_mut(dst_off..dst_end), src.get(src_off..src_end)) {
                d.copy_from_slice(s);
            }
        }
    }
    Ok(())
}

// ============================================================================
// Typed Numeric & String Conversion Helpers
// ============================================================================

fn read_cstr(buf: &[u8], off: usize) -> Result<String, CodecError> {
    let tail = buf.get(off..).ok_or(CodecError::OutOfBounds)?;
    let end = tail.iter().position(|&b| b == 0).unwrap_or(tail.len());
    Ok(String::from_utf8_lossy(&tail[..end]).to_string())
}

fn trim_hdf5_string(bytes: &[u8], padding: Hdf5StringPadding) -> String {
    let trimmed = match padding {
        Hdf5StringPadding::NullTerm => {
            let end = bytes.iter().position(|&b| b == 0).unwrap_or(bytes.len());
            &bytes[..end]
        }
        Hdf5StringPadding::NullPad => {
            let mut end = bytes.len();
            while end > 0 && bytes[end - 1] == 0 {
                end -= 1;
            }
            &bytes[..end]
        }
        Hdf5StringPadding::SpacePad => {
            let mut end = bytes.len();
            while end > 0 && (bytes[end - 1] == b' ' || bytes[end - 1] == 0) {
                end -= 1;
            }
            &bytes[..end]
        }
    };
    String::from_utf8_lossy(trimmed).to_string()
}

pub fn decode_numeric_to_f64(
    raw: &[u8],
    dt: &Hdf5Datatype,
    _offset_size: usize,
) -> Result<Vec<f64>, CodecError> {
    match dt {
        Hdf5Datatype::FixedPoint {
            size,
            signed,
            byte_order,
            ..
        } => {
            let le = *byte_order == Hdf5ByteOrder::Little;
            let count = raw.len() / (*size).max(1);
            let mut out = Vec::with_capacity(count);
            match (*size, *signed) {
                (1, false) => out.extend(raw.iter().map(|&b| f64::from(b))),
                (1, true) => out.extend(raw.iter().map(|&b| f64::from(b as i8))),
                (2, false) => {
                    for c in raw.chunks_exact(2) {
                        let v = if le {
                            u16::from_le_bytes([c[0], c[1]])
                        } else {
                            u16::from_be_bytes([c[0], c[1]])
                        };
                        out.push(f64::from(v));
                    }
                }
                (2, true) => {
                    for c in raw.chunks_exact(2) {
                        let v = if le {
                            i16::from_le_bytes([c[0], c[1]])
                        } else {
                            i16::from_be_bytes([c[0], c[1]])
                        };
                        out.push(f64::from(v));
                    }
                }
                (4, false) => {
                    for c in raw.chunks_exact(4) {
                        let v = if le {
                            u32::from_le_bytes([c[0], c[1], c[2], c[3]])
                        } else {
                            u32::from_be_bytes([c[0], c[1], c[2], c[3]])
                        };
                        out.push(f64::from(v));
                    }
                }
                (4, true) => {
                    for c in raw.chunks_exact(4) {
                        let v = if le {
                            i32::from_le_bytes([c[0], c[1], c[2], c[3]])
                        } else {
                            i32::from_be_bytes([c[0], c[1], c[2], c[3]])
                        };
                        out.push(f64::from(v));
                    }
                }
                (8, false) => {
                    for c in raw.chunks_exact(8) {
                        let v = if le {
                            u64::from_le_bytes([c[0], c[1], c[2], c[3], c[4], c[5], c[6], c[7]])
                        } else {
                            u64::from_be_bytes([c[0], c[1], c[2], c[3], c[4], c[5], c[6], c[7]])
                        };
                        out.push(v as f64);
                    }
                }
                (8, true) => {
                    for c in raw.chunks_exact(8) {
                        let v = if le {
                            i64::from_le_bytes([c[0], c[1], c[2], c[3], c[4], c[5], c[6], c[7]])
                        } else {
                            i64::from_be_bytes([c[0], c[1], c[2], c[3], c[4], c[5], c[6], c[7]])
                        };
                        out.push(v as f64);
                    }
                }
                _ => {
                    return Err(CodecError::UnsupportedFormat(format!(
                        "Unsupported HDF5 integer size {size}"
                    )));
                }
            }
            Ok(out)
        }
        Hdf5Datatype::Float { size, byte_order } => {
            let le = *byte_order == Hdf5ByteOrder::Little;
            let count = raw.len() / (*size).max(1);
            let mut out = Vec::with_capacity(count);
            match *size {
                2 => {
                    for c in raw.chunks_exact(2) {
                        let bits = if le {
                            u16::from_le_bytes([c[0], c[1]])
                        } else {
                            u16::from_be_bytes([c[0], c[1]])
                        };
                        out.push(f64::from(f16::from_bits(bits).to_f32()));
                    }
                }
                4 => {
                    for c in raw.chunks_exact(4) {
                        let v = if le {
                            f32::from_le_bytes([c[0], c[1], c[2], c[3]])
                        } else {
                            f32::from_be_bytes([c[0], c[1], c[2], c[3]])
                        };
                        out.push(f64::from(v));
                    }
                }
                8 => {
                    for c in raw.chunks_exact(8) {
                        let v = if le {
                            f64::from_le_bytes([c[0], c[1], c[2], c[3], c[4], c[5], c[6], c[7]])
                        } else {
                            f64::from_be_bytes([c[0], c[1], c[2], c[3], c[4], c[5], c[6], c[7]])
                        };
                        out.push(v);
                    }
                }
                _ => {
                    return Err(CodecError::UnsupportedFormat(format!(
                        "Unsupported HDF5 float size {size}"
                    )));
                }
            }
            Ok(out)
        }
        _ => Err(CodecError::MalformedHeader(format!(
            "Cannot convert HDF5 datatype {dt:?} to numeric f64"
        ))),
    }
}

pub fn decode_numeric_to_u16(
    raw: &[u8],
    dt: &Hdf5Datatype,
    offset_size: usize,
) -> Result<Vec<u16>, CodecError> {
    if let Hdf5Datatype::FixedPoint {
        size: 2,
        signed: false,
        byte_order,
        ..
    } = dt
    {
        let le = *byte_order == Hdf5ByteOrder::Little;
        let mut out = Vec::with_capacity(raw.len() / 2);
        for c in raw.chunks_exact(2) {
            out.push(if le {
                u16::from_le_bytes([c[0], c[1]])
            } else {
                u16::from_be_bytes([c[0], c[1]])
            });
        }
        return Ok(out);
    }
    if let Hdf5Datatype::FixedPoint {
        size: 1,
        signed: false,
        ..
    } = dt
    {
        return Ok(raw.iter().map(|&b| u16::from(b)).collect());
    }
    let vals = decode_numeric_to_f64(raw, dt, offset_size)?;
    Ok(vals
        .into_iter()
        .map(|v| {
            if !v.is_finite() || v <= 0.0 {
                0
            } else if v >= f64::from(u16::MAX) {
                u16::MAX
            } else {
                v.round() as u16
            }
        })
        .collect())
}

pub fn decode_numeric_to_i64(
    raw: &[u8],
    dt: &Hdf5Datatype,
    offset_size: usize,
) -> Result<Vec<i64>, CodecError> {
    if let Hdf5Datatype::FixedPoint {
        size,
        signed,
        byte_order,
        ..
    } = dt
    {
        let le = *byte_order == Hdf5ByteOrder::Little;
        let mut out = Vec::with_capacity(raw.len() / (*size).max(1));
        match (*size, *signed) {
            (1, false) => out.extend(raw.iter().map(|&b| i64::from(b))),
            (1, true) => out.extend(raw.iter().map(|&b| i64::from(b as i8))),
            (2, false) => {
                for c in raw.chunks_exact(2) {
                    let v = if le {
                        u16::from_le_bytes([c[0], c[1]])
                    } else {
                        u16::from_be_bytes([c[0], c[1]])
                    };
                    out.push(i64::from(v));
                }
            }
            (2, true) => {
                for c in raw.chunks_exact(2) {
                    let v = if le {
                        i16::from_le_bytes([c[0], c[1]])
                    } else {
                        i16::from_be_bytes([c[0], c[1]])
                    };
                    out.push(i64::from(v));
                }
            }
            (4, false) => {
                for c in raw.chunks_exact(4) {
                    let v = if le {
                        u32::from_le_bytes([c[0], c[1], c[2], c[3]])
                    } else {
                        u32::from_be_bytes([c[0], c[1], c[2], c[3]])
                    };
                    out.push(i64::from(v));
                }
            }
            (4, true) => {
                for c in raw.chunks_exact(4) {
                    let v = if le {
                        i32::from_le_bytes([c[0], c[1], c[2], c[3]])
                    } else {
                        i32::from_be_bytes([c[0], c[1], c[2], c[3]])
                    };
                    out.push(i64::from(v));
                }
            }
            (8, false) => {
                for c in raw.chunks_exact(8) {
                    let v = if le {
                        u64::from_le_bytes([c[0], c[1], c[2], c[3], c[4], c[5], c[6], c[7]])
                    } else {
                        u64::from_be_bytes([c[0], c[1], c[2], c[3], c[4], c[5], c[6], c[7]])
                    };
                    out.push(i64::try_from(v).unwrap_or(i64::MAX));
                }
            }
            (8, true) => {
                for c in raw.chunks_exact(8) {
                    let v = if le {
                        i64::from_le_bytes([c[0], c[1], c[2], c[3], c[4], c[5], c[6], c[7]])
                    } else {
                        i64::from_be_bytes([c[0], c[1], c[2], c[3], c[4], c[5], c[6], c[7]])
                    };
                    out.push(v);
                }
            }
            _ => {
                return Err(CodecError::UnsupportedFormat(format!(
                    "Unsupported integer width {size}"
                )));
            }
        }
        return Ok(out);
    }
    let vals = decode_numeric_to_f64(raw, dt, offset_size)?;
    Ok(vals.into_iter().map(|v| v.round() as i64).collect())
}
