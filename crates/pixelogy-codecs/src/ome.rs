use crate::error::CodecError;
use crate::tiff_io::{
    decode_ifd_plane, TiffDocument, MAX_CHANNELS, MAX_DECODED_IMAGE_BYTES, MAX_PLANES,
    TAG_IMAGE_DESCRIPTION,
};
use crate::types::{ChannelMeta, DecodedImage, DetectedFormat, PhysicalCalibration, PixelType};
use quick_xml::events::{BytesStart, Event};
use quick_xml::reader::Reader;
use quick_xml::XmlVersion;
use std::collections::{BTreeMap, BTreeSet, HashSet};

/// Longest attribute value accepted anywhere in an OME-XML document.
const MAX_OME_ATTR_BYTES: usize = 64 * 1024;
/// Longest retained name, id, or companion filename (channel names are copied onto every plane).
const MAX_OME_NAME_BYTES: usize = 4 * 1024;
/// Most heap that retained OME metadata may occupy after parsing.
const MAX_OME_RETAINED_BYTES: usize = 64 * 1024 * 1024;

#[derive(Debug, Clone)]
pub struct OmeTiffDataEntry {
    pub first_c: usize,
    pub first_z: usize,
    pub first_t: usize,
    pub ifd: usize,
    pub plane_count: Option<usize>,
    pub uuid_filename: Option<String>,
}

#[derive(Debug, Clone)]
pub struct OmeMetadata {
    pub image_name: Option<String>,
    pub dimension_order: String,
    pub pixel_type: Option<PixelType>,
    pub size_x: u32,
    pub size_y: u32,
    pub size_z: usize,
    pub size_c: usize,
    pub size_t: usize,
    pub calibration: PhysicalCalibration,
    pub channels: Vec<ChannelMeta>,
    pub tiff_data: Vec<OmeTiffDataEntry>,
    pub plane_exposures_ms: BTreeMap<(usize, usize, usize), f64>,
}

impl OmeMetadata {
    /// Approximate heap held by the parsed metadata, charged against the decoded-image budget.
    fn retained_bytes(&self) -> usize {
        let channels: usize = self.channels.iter().map(channel_retained_bytes).sum();
        let tiff_data: usize = self.tiff_data.iter().map(tiff_data_retained_bytes).sum();
        self.image_name.as_ref().map_or(0, String::len)
            + self.dimension_order.len()
            + channels
            + tiff_data
            + self.plane_exposures_ms.len() * PLANE_EXPOSURE_BYTES
    }
}

const PLANE_EXPOSURE_BYTES: usize = std::mem::size_of::<((usize, usize, usize), f64)>();

fn channel_retained_bytes(ch: &ChannelMeta) -> usize {
    std::mem::size_of::<ChannelMeta>()
        + ch.id.len()
        + ch.name.len()
        + ch.color_hex.as_ref().map_or(0, String::len)
        + ch.fluorophore.as_ref().map_or(0, String::len)
}

fn tiff_data_retained_bytes(td: &OmeTiffDataEntry) -> usize {
    std::mem::size_of::<OmeTiffDataEntry>() + td.uuid_filename.as_ref().map_or(0, String::len)
}

fn convert_length_to_um(value: f64, unit: &str) -> Option<f64> {
    if !value.is_finite() || value <= 0.0 {
        return None;
    }
    let converted = match unit.trim() {
        "µm" | "μm" | "um" | "micron" | "microns" | "micrometer" | "micrometers" | "µ" | "μ" => {
            value
        }
        "nm" | "nanometer" | "nanometers" => value / 1_000.0,
        "mm" | "millimeter" | "millimeters" => value * 1_000.0,
        "cm" | "centimeter" | "centimeters" => value * 10_000.0,
        "m" | "meter" | "meters" => value * 1_000_000.0,
        "Å" | "A" | "angstrom" | "angstroms" => value / 10_000.0,
        // Non-physical units ("pixel", "px", "reference frame", empty, or unknown) are uncalibrated (P1-PX-1).
        _ => return None,
    };
    (converted.is_finite() && converted > 0.0).then_some(converted)
}

fn convert_time_to_s(value: f64, unit: &str) -> Option<f64> {
    if !value.is_finite() || value <= 0.0 {
        return None;
    }
    let converted = match unit.trim() {
        "s" | "sec" | "second" | "seconds" => value,
        "ms" | "millisecond" | "milliseconds" => value / 1_000.0,
        "µs" | "μs" | "us" | "microsecond" | "microseconds" => value / 1_000_000.0,
        "min" | "minute" | "minutes" => value * 60.0,
        "h" | "hr" | "hour" | "hours" => value * 3_600.0,
        _ => return None,
    };
    (converted.is_finite() && converted > 0.0).then_some(converted)
}

fn parse_ome_color_hex(raw: &str) -> Option<String> {
    let trimmed = raw.trim();
    if trimmed.starts_with('#') && trimmed.len() == 7 {
        return Some(trimmed.to_ascii_uppercase());
    }
    let signed: i32 = trimmed.parse().ok()?;
    let rgba = signed as u32;
    let r = (rgba >> 24) & 0xFF;
    let g = (rgba >> 16) & 0xFF;
    let b = (rgba >> 8) & 0xFF;
    Some(format!("#{r:02X}{g:02X}{b:02X}"))
}

fn parse_ome_pixel_type(raw: &str) -> Option<PixelType> {
    match raw.trim().to_ascii_lowercase().as_str() {
        "uint8" => Some(PixelType::U8),
        "uint12" => Some(PixelType::U12),
        "uint16" => Some(PixelType::U16),
        "int8" | "int16" => Some(PixelType::I16),
        "float16" | "half" => Some(PixelType::F16),
        "float" | "float32" => Some(PixelType::F32),
        "double" | "float64" => Some(PixelType::F64),
        _ => None,
    }
}

fn read_attrs(e: &BytesStart<'_>) -> Result<BTreeMap<String, String>, CodecError> {
    let mut map = BTreeMap::new();
    for attr in e.attributes() {
        let attr = attr.map_err(|err| CodecError::XmlParse(err.to_string()))?;
        let key = attr.key.local_name().into_inner().to_string();
        let val = attr
            .normalized_value(XmlVersion::Implicit1_0)
            .map_err(|err| CodecError::XmlParse(err.to_string()))?;
        if val.len() > MAX_OME_ATTR_BYTES {
            return Err(CodecError::MalformedHeader(format!(
                "OME-XML attribute of {} bytes exceeds the {MAX_OME_ATTR_BYTES}-byte limit",
                val.len()
            )));
        }
        map.insert(key, val.into_owned());
    }
    Ok(map)
}

/// Fetch a non-empty attribute that will be retained, enforcing the name-length limit.
fn retained_attr(
    attrs: &BTreeMap<String, String>,
    key: &str,
) -> Result<Option<String>, CodecError> {
    match attrs.get(key).filter(|v| !v.is_empty()) {
        Some(v) if v.len() > MAX_OME_NAME_BYTES => Err(CodecError::MalformedHeader(format!(
            "OME-XML {key} of {} bytes exceeds the {MAX_OME_NAME_BYTES}-byte limit",
            v.len()
        ))),
        found => Ok(found.cloned()),
    }
}

/// Parse an optional plane index or count, rejecting values that are not non-negative integers.
fn index_attr(attrs: &BTreeMap<String, String>, key: &str) -> Result<Option<usize>, CodecError> {
    attrs
        .get(key)
        .map(|raw| {
            raw.trim().parse::<usize>().map_err(|_| {
                CodecError::MalformedHeader(format!(
                    "OME-XML {key} is not a valid plane index or count"
                ))
            })
        })
        .transpose()
}

struct OmeParseState {
    image_name: Option<String>,
    dimension_order: String,
    pixel_type: Option<PixelType>,
    size_x: u32,
    size_y: u32,
    size_z: usize,
    size_c: usize,
    size_t: usize,
    calibration: PhysicalCalibration,
    channels: Vec<ChannelMeta>,
    tiff_data: Vec<OmeTiffDataEntry>,
    plane_exposures_ms: BTreeMap<(usize, usize, usize), f64>,
    in_first_image: bool,
    seen_first_image: bool,
    current_tiff_data: Option<OmeTiffDataEntry>,
    retained_bytes: usize,
}

impl OmeParseState {
    /// Charge metadata that outlives parsing, failing before it can grow without limit.
    fn retain(&mut self, bytes: usize) -> Result<(), CodecError> {
        self.retained_bytes = self.retained_bytes.saturating_add(bytes);
        if self.retained_bytes > MAX_OME_RETAINED_BYTES {
            return Err(CodecError::MalformedHeader(
                "OME-XML metadata exceeds the 64 MiB retained-size limit".to_string(),
            ));
        }
        Ok(())
    }

    fn push_tiff_data(&mut self, entry: OmeTiffDataEntry) -> Result<(), CodecError> {
        if self.tiff_data.len() >= MAX_PLANES {
            return Err(CodecError::MalformedHeader(format!(
                "OME-XML declares more than {MAX_PLANES} TiffData elements"
            )));
        }
        self.retain(tiff_data_retained_bytes(&entry))?;
        self.tiff_data.push(entry);
        Ok(())
    }

    fn handle_element(
        &mut self,
        name: &str,
        attrs: BTreeMap<String, String>,
        is_empty: bool,
    ) -> Result<(), CodecError> {
        match name {
            "Image" => {
                if !self.seen_first_image {
                    self.seen_first_image = true;
                    self.in_first_image = true;
                    self.image_name = retained_attr(&attrs, "Name")?;
                }
            }
            "Pixels" if self.in_first_image => {
                if let Some(order) = retained_attr(&attrs, "DimensionOrder")? {
                    self.dimension_order = order;
                }
                if let Some(t) = attrs.get("Type") {
                    self.pixel_type = parse_ome_pixel_type(t);
                }
                if let Some(v) = attrs.get("SizeX").and_then(|s| s.parse().ok()) {
                    self.size_x = v;
                }
                if let Some(v) = attrs.get("SizeY").and_then(|s| s.parse().ok()) {
                    self.size_y = v;
                }
                if let Some(v) = attrs.get("SizeZ").and_then(|s| s.parse::<usize>().ok()) {
                    self.size_z = v.max(1);
                }
                if let Some(v) = attrs.get("SizeC").and_then(|s| s.parse::<usize>().ok()) {
                    self.size_c = v.max(1);
                }
                if let Some(v) = attrs.get("SizeT").and_then(|s| s.parse::<usize>().ok()) {
                    self.size_t = v.max(1);
                }

                if let Some(px) = attrs
                    .get("PhysicalSizeX")
                    .and_then(|s| s.parse::<f64>().ok())
                {
                    let u = attrs
                        .get("PhysicalSizeXUnit")
                        .map(String::as_str)
                        .unwrap_or("µm");
                    self.calibration.size_x = convert_length_to_um(px, u);
                }
                if let Some(py) = attrs
                    .get("PhysicalSizeY")
                    .and_then(|s| s.parse::<f64>().ok())
                {
                    let u = attrs
                        .get("PhysicalSizeYUnit")
                        .map(String::as_str)
                        .unwrap_or("µm");
                    self.calibration.size_y = convert_length_to_um(py, u);
                }
                if let Some(pz) = attrs
                    .get("PhysicalSizeZ")
                    .and_then(|s| s.parse::<f64>().ok())
                {
                    let u = attrs
                        .get("PhysicalSizeZUnit")
                        .map(String::as_str)
                        .unwrap_or("µm");
                    self.calibration.size_z = convert_length_to_um(pz, u);
                }
                self.calibration.unit = "µm".to_string();
                if self.calibration.size_x.is_none() && self.calibration.size_y.is_none() {
                    self.calibration.source = "uncalibrated".to_string();
                } else {
                    self.calibration.source = "ome_xml".to_string();
                }
                if let Some(ti) = attrs
                    .get("TimeIncrement")
                    .and_then(|s| s.parse::<f64>().ok())
                {
                    let u = attrs
                        .get("TimeIncrementUnit")
                        .map(String::as_str)
                        .unwrap_or("s");
                    self.calibration.time_increment_s = convert_time_to_s(ti, u);
                }
            }
            "Channel" if self.in_first_image => {
                let idx = self.channels.len();
                if idx >= MAX_CHANNELS {
                    return Err(CodecError::MalformedHeader(format!(
                        "OME-XML declares more than {MAX_CHANNELS} channels"
                    )));
                }
                let fluorophore = retained_attr(&attrs, "Fluor")?;
                let id = retained_attr(&attrs, "ID")?.unwrap_or_else(|| format!("Channel:0:{idx}"));
                let name = retained_attr(&attrs, "Name")?
                    .or_else(|| fluorophore.clone())
                    .unwrap_or_else(|| format!("Channel {idx}"));
                let color_hex = attrs.get("Color").and_then(|c| parse_ome_color_hex(c));
                let excitation_nm = attrs
                    .get("ExcitationWavelength")
                    .and_then(|s| s.parse::<f64>().ok());
                let emission_nm = attrs
                    .get("EmissionWavelength")
                    .and_then(|s| s.parse::<f64>().ok());
                let channel = ChannelMeta {
                    index: idx,
                    id,
                    name,
                    color_hex,
                    excitation_nm,
                    emission_nm,
                    fluorophore,
                    exposure_ms: None,
                    display_min: None,
                    display_max: None,
                };
                self.retain(channel_retained_bytes(&channel))?;
                self.channels.push(channel);
            }
            "TiffData" if self.in_first_image => {
                let entry = OmeTiffDataEntry {
                    first_c: index_attr(&attrs, "FirstC")?.unwrap_or(0),
                    first_z: index_attr(&attrs, "FirstZ")?.unwrap_or(0),
                    first_t: index_attr(&attrs, "FirstT")?.unwrap_or(0),
                    ifd: index_attr(&attrs, "IFD")?.unwrap_or(0),
                    plane_count: index_attr(&attrs, "PlaneCount")?,
                    uuid_filename: None,
                };
                if is_empty {
                    self.push_tiff_data(entry)?;
                } else {
                    self.current_tiff_data = Some(entry);
                }
            }
            "UUID" if self.in_first_image => {
                if let Some(ref mut td) = self.current_tiff_data {
                    if let Some(fname) = retained_attr(&attrs, "FileName")? {
                        td.uuid_filename = Some(fname);
                    }
                }
            }
            "Plane" if self.in_first_image => {
                let the_c = index_attr(&attrs, "TheC")?.unwrap_or(0);
                let the_z = index_attr(&attrs, "TheZ")?.unwrap_or(0);
                let the_t = index_attr(&attrs, "TheT")?.unwrap_or(0);
                if let Some(exp) = attrs
                    .get("ExposureTime")
                    .and_then(|s| s.parse::<f64>().ok())
                {
                    let u = attrs
                        .get("ExposureTimeUnit")
                        .map(String::as_str)
                        .unwrap_or("s");
                    if let Some(exp_s) = convert_time_to_s(exp, u) {
                        self.retain(PLANE_EXPOSURE_BYTES)?;
                        self.plane_exposures_ms
                            .insert((the_c, the_z, the_t), exp_s * 1_000.0);
                    }
                }
            }
            _ => {}
        }
        Ok(())
    }
}

/// Parse an OME-XML (`2016-06`) metadata document into structured `OmeMetadata`.
pub fn parse_ome_xml(xml: &str) -> Result<OmeMetadata, CodecError> {
    let mut reader = Reader::from_str(xml);
    reader.config_mut().trim_text(true);

    let mut state = OmeParseState {
        image_name: None,
        dimension_order: "XYZCT".to_string(),
        pixel_type: None,
        size_x: 0,
        size_y: 0,
        size_z: 1,
        size_c: 1,
        size_t: 1,
        calibration: PhysicalCalibration {
            unit: "µm".to_string(),
            source: "ome_xml".to_string(),
            ..PhysicalCalibration::default()
        },
        channels: Vec::new(),
        tiff_data: Vec::new(),
        plane_exposures_ms: BTreeMap::new(),
        in_first_image: false,
        seen_first_image: false,
        current_tiff_data: None,
        retained_bytes: 0,
    };

    loop {
        match reader
            .read_event()
            .map_err(|e| CodecError::XmlParse(e.to_string()))?
        {
            Event::Start(e) => {
                let local = e.local_name().into_inner().to_string();
                let attrs = read_attrs(&e)?;
                state.handle_element(&local, attrs, false)?;
            }
            Event::Empty(e) => {
                let local = e.local_name().into_inner().to_string();
                let attrs = read_attrs(&e)?;
                state.handle_element(&local, attrs, true)?;
            }
            Event::End(e) => {
                let local = e.local_name().into_inner();
                if local == "Image" && state.in_first_image {
                    state.in_first_image = false;
                } else if local == "TiffData" {
                    if let Some(td) = state.current_tiff_data.take() {
                        state.push_tiff_data(td)?;
                    }
                }
            }
            Event::Eof => break,
            _ => {}
        }
    }

    if !state.seen_first_image {
        return Err(CodecError::XmlParse(
            "OME-XML contains no <Image> element".to_string(),
        ));
    }

    // Attach channel exposure times from plane 0 when available
    for ch in &mut state.channels {
        if ch.exposure_ms.is_none() {
            if let Some(&exp) = state.plane_exposures_ms.get(&(ch.index, 0, 0)) {
                ch.exposure_ms = Some(exp);
            }
        }
    }

    Ok(OmeMetadata {
        image_name: state.image_name,
        dimension_order: state.dimension_order,
        pixel_type: state.pixel_type,
        size_x: state.size_x,
        size_y: state.size_y,
        size_z: state.size_z,
        size_c: state.size_c,
        size_t: state.size_t,
        calibration: state.calibration,
        channels: state.channels,
        tiff_data: state.tiff_data,
        plane_exposures_ms: state.plane_exposures_ms,
    })
}

fn czt_total_planes(size_c: usize, size_z: usize, size_t: usize) -> Result<usize, CodecError> {
    size_c
        .checked_mul(size_z)
        .and_then(|cz| cz.checked_mul(size_t))
        .ok_or(CodecError::OutOfBounds)
}

fn czt_at_index(
    dimension_order: &str,
    size_c: usize,
    size_z: usize,
    size_t: usize,
    idx: usize,
) -> Option<(usize, usize, usize)> {
    let total = czt_total_planes(size_c, size_z, size_t).ok()?;
    if idx >= total || size_c == 0 || size_z == 0 || size_t == 0 {
        return None;
    }
    let (c, z, t) = match dimension_order.to_ascii_uppercase().as_str() {
        "XYCZT" => {
            let c = idx % size_c;
            let rem = idx / size_c;
            let z = rem % size_z;
            let t = rem / size_z;
            (c, z, t)
        }
        "XYCTZ" => {
            let c = idx % size_c;
            let rem = idx / size_c;
            let t = rem % size_t;
            let z = rem / size_t;
            (c, z, t)
        }
        "XYZTC" => {
            let z = idx % size_z;
            let rem = idx / size_z;
            let t = rem % size_t;
            let c = rem / size_t;
            (c, z, t)
        }
        "XYTZC" => {
            let t = idx % size_t;
            let rem = idx / size_t;
            let z = rem % size_z;
            let c = rem / size_z;
            (c, z, t)
        }
        "XYTCZ" => {
            let t = idx % size_t;
            let rem = idx / size_t;
            let c = rem % size_c;
            let z = rem / size_c;
            (c, z, t)
        }
        // Default XYZCT
        _ => {
            let z = idx % size_z;
            let rem = idx / size_z;
            let c = rem % size_c;
            let t = rem / size_c;
            (c, z, t)
        }
    };
    Some((c, z, t))
}

fn czt_to_index(
    dimension_order: &str,
    size_c: usize,
    size_z: usize,
    size_t: usize,
    c: usize,
    z: usize,
    t: usize,
) -> Option<usize> {
    if c >= size_c || z >= size_z || t >= size_t {
        return None;
    }
    match dimension_order.to_ascii_uppercase().as_str() {
        "XYCZT" => t
            .checked_mul(size_z)?
            .checked_add(z)?
            .checked_mul(size_c)?
            .checked_add(c),
        "XYCTZ" => z
            .checked_mul(size_t)?
            .checked_add(t)?
            .checked_mul(size_c)?
            .checked_add(c),
        "XYZTC" => c
            .checked_mul(size_t)?
            .checked_add(t)?
            .checked_mul(size_z)?
            .checked_add(z),
        "XYTZC" => c
            .checked_mul(size_z)?
            .checked_add(z)?
            .checked_mul(size_t)?
            .checked_add(t),
        "XYTCZ" => z
            .checked_mul(size_c)?
            .checked_add(c)?
            .checked_mul(size_t)?
            .checked_add(t),
        // Default XYZCT
        _ => t
            .checked_mul(size_c)?
            .checked_add(c)?
            .checked_mul(size_z)?
            .checked_add(z),
    }
}

fn basename_matches(uuid_filename: &str, current_name: &str) -> bool {
    let base_uuid = uuid_filename
        .rsplit(['/', '\\'])
        .next()
        .unwrap_or(uuid_filename);
    let base_cur = current_name
        .rsplit(['/', '\\'])
        .next()
        .unwrap_or(current_name);
    base_uuid.eq_ignore_ascii_case(base_cur)
}

/// Where one decoded plane comes from and which `(c, z, t)` coordinate it fills.
struct OmePlaneMapping {
    ifd: usize,
    c: usize,
    z: usize,
    t: usize,
}

/// Expand one `<TiffData>` element into plane mappings for a file holding `ifd_count` IFDs.
///
/// Coordinates outside the declared dimensions, and coordinates already present in `seen`, are
/// malformed metadata: guessing a position would silently mislabel a channel, slice, or frame.
fn map_tiff_data_planes(
    ome: &OmeMetadata,
    td: &OmeTiffDataEntry,
    plane_c_count: usize,
    ifd_count: usize,
    seen: &mut HashSet<(usize, usize, usize)>,
) -> Result<Vec<OmePlaneMapping>, CodecError> {
    let out_of_range = || {
        CodecError::MalformedHeader(format!(
            "OME-XML TiffData (C={}, Z={}, T={}) runs outside the declared {plane_c_count}x{}x{} C/Z/T planes",
            td.first_c, td.first_z, td.first_t, ome.size_z, ome.size_t
        ))
    };
    let start = czt_to_index(
        &ome.dimension_order,
        plane_c_count,
        ome.size_z,
        ome.size_t,
        td.first_c,
        td.first_z,
        td.first_t,
    )
    .ok_or_else(out_of_range)?;
    let total = czt_total_planes(plane_c_count, ome.size_z, ome.size_t)?;
    let requested = match td.plane_count {
        Some(n) => n,
        None if ome.tiff_data.len() == 1 && td.ifd == 0 => total.saturating_sub(start),
        None => 1,
    };
    let count = requested.min(ifd_count.saturating_sub(td.ifd));
    if seen.len().saturating_add(count) > MAX_PLANES {
        return Err(CodecError::OutOfBounds);
    }

    let mut mappings = Vec::with_capacity(count);
    for offset in 0..count {
        let (c, z, t) = start
            .checked_add(offset)
            .and_then(|pos| {
                czt_at_index(
                    &ome.dimension_order,
                    plane_c_count,
                    ome.size_z,
                    ome.size_t,
                    pos,
                )
            })
            .ok_or_else(out_of_range)?;
        if !seen.insert((c, z, t)) {
            return Err(CodecError::MalformedHeader(format!(
                "OME-XML maps more than one TIFF page to plane C={c}, Z={z}, T={t}"
            )));
        }
        mappings.push(OmePlaneMapping {
            ifd: td.ifd + offset,
            c,
            z,
            t,
        });
    }
    Ok(mappings)
}

/// Fallback plane mapping when OME-XML `<TiffData><UUID FileName="...">` references missing
/// external companion file(s) (for example after renaming a single-file OME-TIFF), while the
/// opened TIFF itself contains valid local IFDs.
///
/// Rejects corrupt OME-XML coordinates (out-of-range or duplicate `(c, z, t)`) when mapping
/// single-file renamed `<TiffData>` entries, and returns an empty vector only if no local IFDs
/// can be mapped.
fn build_local_ifd_fallback_mappings(
    ome: &OmeMetadata,
    plane_c_count: usize,
    ifd_count: usize,
    unique_missing_files: usize,
) -> Result<Vec<OmePlaneMapping>, CodecError> {
    if ifd_count == 0 {
        return Ok(Vec::new());
    }
    let full_seq_len = czt_total_planes(plane_c_count, ome.size_z, ome.size_t)?;
    let max_local_planes = ifd_count.min(MAX_PLANES);

    if unique_missing_files <= 1 && !ome.tiff_data.is_empty() {
        let mut seen = HashSet::new();
        let mut mapped = Vec::new();
        for td in &ome.tiff_data {
            mapped.extend(map_tiff_data_planes(
                ome,
                td,
                plane_c_count,
                ifd_count,
                &mut seen,
            )?);
        }
        if !mapped.is_empty() {
            return Ok(mapped);
        }
    }

    let count = full_seq_len.min(max_local_planes);
    let mut sequential = Vec::with_capacity(count);
    for idx in 0..count {
        if let Some((c, z, t)) = czt_at_index(
            &ome.dimension_order,
            plane_c_count,
            ome.size_z,
            ome.size_t,
            idx,
        ) {
            sequential.push(OmePlaneMapping { ifd: idx, c, z, t });
        }
    }
    Ok(sequential)
}

/// Add `bytes` to the running decode total, failing once it exceeds `MAX_DECODED_IMAGE_BYTES`.
fn charge_budget(total: &mut usize, bytes: usize) -> Result<(), CodecError> {
    *total = total
        .checked_add(bytes)
        .filter(|&t| t <= MAX_DECODED_IMAGE_BYTES)
        .ok_or(CodecError::OutOfBounds)?;
    Ok(())
}

/// Decode an OME-TIFF (`2016-06` XML) hyperstack into a normalized `DecodedImage`.
pub fn decode_ome_tiff(bytes: &[u8], name: &str) -> Result<DecodedImage, CodecError> {
    let doc = TiffDocument::parse(bytes)?;
    let desc = doc.ifds[0]
        .tag_ascii(bytes, TAG_IMAGE_DESCRIPTION)
        .ok_or_else(|| CodecError::XmlParse("Missing OME-XML ImageDescription".to_string()))?;
    let ome = parse_ome_xml(&desc)?;

    if ome.size_c > MAX_CHANNELS {
        return Err(CodecError::OutOfBounds);
    }

    let first_ifd = &doc.ifds[0];
    let size_x = if ome.size_x > 0 {
        ome.size_x
    } else {
        first_ifd.width
    };
    let size_y = if ome.size_y > 0 {
        ome.size_y
    } else {
        first_ifd.height
    };

    // Determine effective planar channel count (e.g., RGB chunky IFD has samples_per_pixel == 3)
    let spp = usize::from(first_ifd.samples_per_pixel);
    let plane_c_count = if spp > 1 && ome.size_c == spp {
        1
    } else {
        ome.size_c
    };

    let full_seq_len = czt_total_planes(plane_c_count, ome.size_z, ome.size_t)?;
    let max_local_planes = doc.ifds.len().min(MAX_PLANES);
    let mut plane_mappings: Vec<OmePlaneMapping> = Vec::new();
    let mut external_companions: Vec<String> = Vec::new();

    if ome.tiff_data.is_empty() {
        let count = full_seq_len.min(max_local_planes);
        plane_mappings.reserve(count);
        for idx in 0..count {
            if let Some((c, z, t)) = czt_at_index(
                &ome.dimension_order,
                plane_c_count,
                ome.size_z,
                ome.size_t,
                idx,
            ) {
                plane_mappings.push(OmePlaneMapping { ifd: idx, c, z, t });
            }
        }
    } else {
        let mut seen_planes = HashSet::new();
        let mut seen_companions: BTreeSet<&str> = BTreeSet::new();
        for td in &ome.tiff_data {
            if let Some(ref fname) = td.uuid_filename {
                if !fname.is_empty() && !name.is_empty() && !basename_matches(fname, name) {
                    if seen_companions.insert(fname) {
                        external_companions.push(fname.clone());
                    }
                    continue;
                }
            }
            plane_mappings.extend(map_tiff_data_planes(
                &ome,
                td,
                plane_c_count,
                doc.ifds.len(),
                &mut seen_planes,
            )?);
        }
    }

    let mut companion_fallback_local = false;
    if plane_mappings.is_empty() {
        if !external_companions.is_empty() {
            if !doc.ifds.is_empty() {
                let fallback = build_local_ifd_fallback_mappings(
                    &ome,
                    plane_c_count,
                    doc.ifds.len(),
                    external_companions.len(),
                )?;
                if !fallback.is_empty() {
                    plane_mappings = fallback;
                    companion_fallback_local = true;
                }
            }
            if plane_mappings.is_empty() {
                return Err(CodecError::MalformedHeader(format!(
                    "OME-TIFF references only external companion file(s): {}",
                    external_companions.join(", ")
                )));
            }
        } else {
            plane_mappings.push(OmePlaneMapping {
                ifd: 0,
                c: 0,
                z: 0,
                t: 0,
            });
        }
    }

    let mut planes = Vec::with_capacity(plane_mappings.len());
    let mut cumulative_bytes = 0usize;
    charge_budget(&mut cumulative_bytes, ome.retained_bytes())?;
    for m in plane_mappings {
        let label = ome.channels.get(m.c).map(|ch| ch.name.clone());
        charge_budget(&mut cumulative_bytes, label.as_ref().map_or(0, String::len))?;
        let plane = decode_ifd_plane(bytes, &doc.ifds[m.ifd], m.c, m.z, m.t, label)?;
        charge_budget(&mut cumulative_bytes, plane.pixels.byte_len())?;
        planes.push(plane);
    }

    let first_plane = &planes[0];
    let source_pixel_type = ome.pixel_type.unwrap_or(first_plane.source_pixel_type);
    let effective_bit_depth = if source_pixel_type == first_plane.source_pixel_type {
        first_plane.effective_bit_depth
    } else {
        source_pixel_type.default_effective_bit_depth()
    };

    let mut channels = ome.channels;
    while channels.len() < ome.size_c {
        let idx = channels.len();
        channels.push(ChannelMeta {
            index: idx,
            id: format!("Channel:0:{idx}"),
            name: format!("Channel {idx}"),
            color_hex: None,
            excitation_nm: None,
            emission_nm: None,
            fluorophore: None,
            exposure_ms: None,
            display_min: None,
            display_max: None,
        });
    }

    let mut metadata = BTreeMap::new();
    metadata.insert("ome_schema".to_string(), "2016-06".to_string());
    metadata.insert("ifd_count".to_string(), doc.ifds.len().to_string());
    metadata.insert("is_bigtiff".to_string(), doc.is_bigtiff.to_string());
    if !external_companions.is_empty() {
        metadata.insert(
            "ome.external_companions".to_string(),
            external_companions.join(","),
        );
    }
    if companion_fallback_local {
        metadata.insert(
            "ome.companion_fallback".to_string(),
            "local_ifds".to_string(),
        );
    }

    Ok(DecodedImage {
        format: DetectedFormat::OmeTiff,
        name: ome.image_name.unwrap_or_else(|| name.to_string()),
        size_x,
        size_y,
        size_z: ome.size_z,
        size_c: ome.size_c,
        size_t: ome.size_t,
        dimension_order: ome.dimension_order,
        source_pixel_type,
        effective_bit_depth,
        calibration: ome.calibration,
        channels,
        pyramid_levels: doc.inspect_pyramid_levels(),
        planes,
        linearization_applied: None,
        metadata,
        embedded_rois: Vec::new(),
    })
}

/// Validate a `<UUID FileName="..."/>` companion filename strictly as a single basename component
/// (rejecting any `/`, `\`, `..`, or NUL bytes so path traversal is impossible).
#[cfg(not(target_arch = "wasm32"))]
fn safe_sibling_basename(raw: &str) -> Option<&str> {
    if raw.is_empty()
        || raw.contains('/')
        || raw.contains('\\')
        || raw.contains('\0')
        || raw == "."
        || raw == ".."
    {
        return None;
    }
    let mut comps = std::path::Path::new(raw).components();
    match (comps.next(), comps.next()) {
        (Some(std::path::Component::Normal(_)), None) => Some(raw),
        _ => None,
    }
}

#[cfg(not(target_arch = "wasm32"))]
pub(crate) fn open_regular_file_no_follow(
    path: &std::path::Path,
) -> Result<(std::fs::File, u64), CodecError> {
    let lmeta = std::fs::symlink_metadata(path)?;
    if lmeta.file_type().is_symlink() {
        return Err(CodecError::Io(std::io::Error::new(
            std::io::ErrorKind::InvalidInput,
            format!(
                "SYMLINK_REFUSED: Refusing to open symlink: {}",
                path.display()
            ),
        )));
    }
    let mut opts = std::fs::OpenOptions::new();
    opts.read(true);
    #[cfg(unix)]
    {
        use std::os::unix::fs::OpenOptionsExt;
        #[cfg(any(
            target_os = "macos",
            target_os = "ios",
            target_os = "freebsd",
            target_os = "dragonfly",
            target_os = "openbsd",
            target_os = "netbsd"
        ))]
        const NOFOLLOW_NONBLOCK: i32 = 0x0100 | 0x0004;
        #[cfg(all(
            target_os = "linux",
            not(any(target_arch = "arm", target_arch = "aarch64"))
        ))]
        const NOFOLLOW_NONBLOCK: i32 = 0x20000 | 0x0800;
        #[cfg(all(target_os = "linux", any(target_arch = "arm", target_arch = "aarch64")))]
        const NOFOLLOW_NONBLOCK: i32 = 0x10000 | 0x0800;
        #[cfg(not(any(
            target_os = "macos",
            target_os = "ios",
            target_os = "freebsd",
            target_os = "dragonfly",
            target_os = "openbsd",
            target_os = "netbsd",
            target_os = "linux"
        )))]
        const NOFOLLOW_NONBLOCK: i32 = 0;
        opts.custom_flags(NOFOLLOW_NONBLOCK);
    }
    let file = opts.open(path)?;
    let meta = file.metadata()?;
    if !meta.is_file() {
        return Err(CodecError::Io(std::io::Error::new(
            std::io::ErrorKind::InvalidInput,
            format!("Refusing to read non-regular file: {}", path.display()),
        )));
    }
    Ok((file, meta.len()))
}

#[cfg(not(target_arch = "wasm32"))]
pub(crate) fn read_bounded_regular_file(
    path: &std::path::Path,
    max_bytes: usize,
) -> Result<Vec<u8>, CodecError> {
    let (file, file_len) = open_regular_file_no_follow(path)?;
    read_bounded_open_file(file, file_len, max_bytes)
}

/// Read an already opened file, checking its length up front and capping the read itself in case
/// the file grows meanwhile.
#[cfg(not(target_arch = "wasm32"))]
pub(crate) fn read_bounded_open_file(
    file: std::fs::File,
    file_len: u64,
    max_bytes: usize,
) -> Result<Vec<u8>, CodecError> {
    use std::io::Read;
    if file_len > max_bytes as u64 {
        return Err(CodecError::OutOfBounds);
    }
    let mut bytes = Vec::with_capacity(file_len.min(4 * 1024 * 1024) as usize);
    file.take((max_bytes as u64).saturating_add(1))
        .read_to_end(&mut bytes)?;
    if bytes.len() > max_bytes {
        return Err(CodecError::OutOfBounds);
    }
    Ok(bytes)
}

/// Decode an OME-TIFF from disk, automatically loading any sibling companion files referenced by
/// `<TiffData><UUID FileName="..."/></TiffData>` in the same directory (strictly basename-only,
/// zero path traversal, bounded by `MAX_DECODED_IMAGE_BYTES` and `MAX_PLANES`).
#[cfg(not(target_arch = "wasm32"))]
pub fn decode_ome_tiff_path(path: &std::path::Path) -> Result<DecodedImage, CodecError> {
    let bytes = read_bounded_regular_file(path, MAX_DECODED_IMAGE_BYTES)?;
    let name = path
        .file_name()
        .and_then(|s| s.to_str())
        .unwrap_or("untitled.ome.tif");

    let doc = TiffDocument::parse(&bytes)?;
    let desc = doc.ifds[0]
        .tag_ascii(&bytes, TAG_IMAGE_DESCRIPTION)
        .ok_or_else(|| CodecError::XmlParse("Missing OME-XML ImageDescription".to_string()))?;
    let ome = parse_ome_xml(&desc)?;

    if ome.size_c > MAX_CHANNELS {
        return Err(CodecError::OutOfBounds);
    }

    // Fast path: no sibling companion references -> reuse in-memory decoder
    let has_external_ref = ome.tiff_data.iter().any(|td| {
        td.uuid_filename
            .as_deref()
            .is_some_and(|f| !f.is_empty() && !basename_matches(f, name))
    });
    if !has_external_ref {
        return decode_ome_tiff(&bytes, name);
    }

    let parent_dir = path
        .parent()
        .filter(|p| !p.as_os_str().is_empty())
        .unwrap_or_else(|| std::path::Path::new("."));
    let canon_parent = std::fs::canonicalize(parent_dir)?;
    let first_ifd = &doc.ifds[0];
    let size_x = if ome.size_x > 0 {
        ome.size_x
    } else {
        first_ifd.width
    };
    let size_y = if ome.size_y > 0 {
        ome.size_y
    } else {
        first_ifd.height
    };
    let spp = usize::from(first_ifd.samples_per_pixel);
    let plane_c_count = if spp > 1 && ome.size_c == spp {
        1
    } else {
        ome.size_c
    };

    // Cache loaded sibling files (keyed by validated basename)
    let mut companion_cache: BTreeMap<String, Option<(Vec<u8>, TiffDocument)>> = BTreeMap::new();
    let mut companion_raw_bytes_loaded = bytes.len();
    let mut loaded_companions: Vec<String> = Vec::new();
    let mut missing_companions: Vec<String> = Vec::new();
    let mut unsafe_companions: BTreeSet<&str> = BTreeSet::new();

    // Map every plane to its (file, IFD) source first, so conflicting coordinates are rejected
    // before any pixels are decoded.
    let mut seen_planes = HashSet::new();
    let mut plan: Vec<(Option<String>, OmePlaneMapping)> = Vec::new();

    for td in &ome.tiff_data {
        let is_local = td
            .uuid_filename
            .as_deref()
            .is_none_or(|f| f.is_empty() || basename_matches(f, name));

        let companion_key: Option<String> = if is_local {
            None
        } else {
            let raw_fname = td.uuid_filename.as_deref().unwrap_or("");
            let Some(safe_base) = safe_sibling_basename(raw_fname) else {
                if unsafe_companions.insert(raw_fname) {
                    missing_companions.push(raw_fname.to_string());
                }
                continue;
            };
            if !companion_cache.contains_key(safe_base) {
                let sibling_path = parent_dir.join(safe_base);
                let remaining = MAX_DECODED_IMAGE_BYTES.saturating_sub(companion_raw_bytes_loaded);
                let loaded_opt =
                    if let Ok(sib_bytes) = read_bounded_regular_file(&sibling_path, remaining) {
                        if let Ok(canon_sibling) = std::fs::canonicalize(&sibling_path) {
                            if canon_sibling.starts_with(&canon_parent) {
                                match TiffDocument::parse(&sib_bytes) {
                                    Ok(sib_doc) => {
                                        companion_raw_bytes_loaded = companion_raw_bytes_loaded
                                            .saturating_add(sib_bytes.len());
                                        loaded_companions.push(safe_base.to_string());
                                        Some((sib_bytes, sib_doc))
                                    }
                                    Err(_) => None,
                                }
                            } else {
                                None
                            }
                        } else {
                            None
                        }
                    } else {
                        None
                    };
                if loaded_opt.is_none() {
                    missing_companions.push(safe_base.to_string());
                }
                companion_cache.insert(safe_base.to_string(), loaded_opt);
            }
            if companion_cache
                .get(safe_base)
                .and_then(|opt| opt.as_ref())
                .is_none()
            {
                continue;
            }
            Some(safe_base.to_string())
        };

        let ifd_count = match &companion_key {
            None => doc.ifds.len(),
            Some(key) => companion_cache
                .get(key)
                .and_then(|opt| opt.as_ref())
                .map_or(0, |(_, sib_doc)| sib_doc.ifds.len()),
        };
        for mapping in map_tiff_data_planes(&ome, td, plane_c_count, ifd_count, &mut seen_planes)? {
            plan.push((companion_key.clone(), mapping));
        }
    }

    let mut companion_fallback_local = false;
    if plan.is_empty() && !missing_companions.is_empty() && !doc.ifds.is_empty() {
        let fallback = build_local_ifd_fallback_mappings(
            &ome,
            plane_c_count,
            doc.ifds.len(),
            missing_companions.len(),
        )?;
        if !fallback.is_empty() {
            for mapping in fallback {
                plan.push((None, mapping));
            }
            companion_fallback_local = true;
        }
    }

    let mut planes = Vec::with_capacity(plan.len());
    let mut cumulative_decoded_bytes = 0usize;
    charge_budget(&mut cumulative_decoded_bytes, ome.retained_bytes())?;
    for (companion_key, m) in plan {
        let (src_bytes, src_doc): (&[u8], &TiffDocument) = match &companion_key {
            None => (&bytes, &doc),
            Some(key) => {
                let (sib_bytes, sib_doc) = companion_cache
                    .get(key)
                    .and_then(|opt| opt.as_ref())
                    .ok_or(CodecError::OutOfBounds)?;
                (sib_bytes.as_slice(), sib_doc)
            }
        };
        let label = ome.channels.get(m.c).map(|ch| ch.name.clone());
        charge_budget(
            &mut cumulative_decoded_bytes,
            label.as_ref().map_or(0, String::len),
        )?;
        let plane = decode_ifd_plane(src_bytes, &src_doc.ifds[m.ifd], m.c, m.z, m.t, label)?;
        charge_budget(&mut cumulative_decoded_bytes, plane.pixels.byte_len())?;
        planes.push(plane);
    }

    if planes.is_empty() {
        return Err(CodecError::MalformedHeader(format!(
            "OME-TIFF references only missing external companion file(s): {}",
            missing_companions.join(", ")
        )));
    }

    // Sort planes canonically by (t, z, c) so companion channels interleave predictably
    planes.sort_by_key(|p| (p.t, p.z, p.c));

    let first_plane = &planes[0];
    let source_pixel_type = ome.pixel_type.unwrap_or(first_plane.source_pixel_type);
    let effective_bit_depth = if source_pixel_type == first_plane.source_pixel_type {
        first_plane.effective_bit_depth
    } else {
        source_pixel_type.default_effective_bit_depth()
    };

    let mut channels = ome.channels;
    while channels.len() < ome.size_c {
        let idx = channels.len();
        channels.push(ChannelMeta {
            index: idx,
            id: format!("Channel:0:{idx}"),
            name: format!("Channel {idx}"),
            color_hex: None,
            excitation_nm: None,
            emission_nm: None,
            fluorophore: None,
            exposure_ms: None,
            display_min: None,
            display_max: None,
        });
    }

    let mut metadata = BTreeMap::new();
    metadata.insert("ome_schema".to_string(), "2016-06".to_string());
    metadata.insert("ifd_count".to_string(), doc.ifds.len().to_string());
    metadata.insert("is_bigtiff".to_string(), doc.is_bigtiff.to_string());
    if !loaded_companions.is_empty() {
        metadata.insert(
            "ome.loaded_companions".to_string(),
            loaded_companions.join(","),
        );
    }
    if !missing_companions.is_empty() {
        metadata.insert(
            "ome.external_companions".to_string(),
            missing_companions.join(","),
        );
    }
    if companion_fallback_local {
        metadata.insert(
            "ome.companion_fallback".to_string(),
            "local_ifds".to_string(),
        );
    }

    Ok(DecodedImage {
        format: DetectedFormat::OmeTiff,
        name: ome.image_name.unwrap_or_else(|| name.to_string()),
        size_x,
        size_y,
        size_z: ome.size_z,
        size_c: ome.size_c,
        size_t: ome.size_t,
        dimension_order: ome.dimension_order,
        source_pixel_type,
        effective_bit_depth,
        calibration: ome.calibration,
        channels,
        pyramid_levels: doc.inspect_pyramid_levels(),
        planes,
        linearization_applied: None,
        metadata,
        embedded_rois: Vec::new(),
    })
}
