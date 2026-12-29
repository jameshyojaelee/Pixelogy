//! Lossless ImageJ/Fiji `.roi` and `RoiSet.zip` round trips, including slide-scale positions.

use pixelogy_codecs::imagej::{
    decode_roi, decode_roi_zip, encode_roi, encode_roi_zip, ImageJRoi, RoiType,
    ROI_OPTION_SUB_PIXEL_RESOLUTION,
};
use pixelogy_codecs::CodecError;
use std::io::{Cursor, Write};

fn path_roi(roi_type: RoiType, coordinates: Vec<(f32, f32)>) -> ImageJRoi {
    ImageJRoi {
        name: format!("{roi_type:?}"),
        roi_type,
        coordinates,
        stroke_color: 0xFF12_AB34,
        stroke_width: 1.5,
        position: 7,
        c_position: 2,
        z_position: 3,
        t_position: 4,
        ..ImageJRoi::default()
    }
}

fn options(bytes: &[u8]) -> u16 {
    u16::from_be_bytes([bytes[50], bytes[51]])
}

fn f32_at(bytes: &[u8], off: usize) -> f32 {
    f32::from_be_bytes(bytes[off..off + 4].try_into().unwrap())
}

const PATH_TYPES: [RoiType; 7] = [
    RoiType::Polygon,
    RoiType::FreeLine,
    RoiType::PolyLine,
    RoiType::Freehand,
    RoiType::Traced,
    RoiType::Angle,
    RoiType::Point,
];

#[test]
fn every_path_type_round_trips_past_i16_and_subpixel() {
    let cases = [
        vec![(1.0, 2.0), (30.0, 4.0), (9.0, 50.0)],
        vec![(1.25, 2.5), (30.75, 4.0), (9.0, 50.125)],
        // Absolute position above i16::MAX with a small span.
        vec![
            (49_900.0, 40_000.0),
            (50_000.0, 40_010.0),
            (49_950.0, 40_100.0),
        ],
        // Span above i16::MAX, which used to clamp to 32,767.
        vec![(0.0, 0.0), (50_000.0, 10.0), (25_000.0, 45_000.0)],
        vec![(10.0, 10.0), (120_000.0, 10.5), (60_000.0, 90_000.0)],
        vec![(-6_000.0, -5_500.0), (40.0, 10.0), (20.0, 90.0)],
    ];
    for roi_type in PATH_TYPES {
        for coordinates in &cases {
            let roi = path_roi(roi_type, coordinates.clone());
            let decoded = decode_roi(&encode_roi(&roi).unwrap()).unwrap();
            assert_eq!(decoded.coordinates, *coordinates, "{roi_type:?}");
            assert_eq!(decoded.roi_type, roi_type);
            assert_eq!(decoded.name, roi.name);
            assert_eq!(decoded.stroke_color, roi.stroke_color);
            assert_eq!(decoded.stroke_width, roi.stroke_width);
            assert_eq!(
                (
                    decoded.position,
                    decoded.c_position,
                    decoded.z_position,
                    decoded.t_position
                ),
                (7, 2, 3, 4)
            );
            let xs = coordinates.iter().map(|c| c.0);
            assert_eq!(
                decoded.left,
                xs.clone().fold(f32::MAX, f32::min).floor() as i32
            );
            assert_eq!(decoded.right, xs.fold(f32::MIN, f32::max).ceil() as i32);
        }
    }
}

#[test]
fn wide_polygon_uses_the_imagej_subpixel_layout() {
    let coordinates = vec![(0.0, 5.0), (50_000.0, 5.0), (50_000.0, 45_000.0)];
    let bytes = encode_roi(&path_roi(RoiType::Polygon, coordinates.clone())).unwrap();
    assert_ne!(options(&bytes) & ROI_OPTION_SUB_PIXEL_RESOLUTION, 0);
    // RoiDecoder.java reads xf at COORDINATES + 4 * n and yf at COORDINATES + 8 * n.
    let n = usize::from(u16::from_be_bytes([bytes[16], bytes[17]]));
    assert_eq!(n, 3);
    for (i, &(x, y)) in coordinates.iter().enumerate() {
        assert_eq!(f32_at(&bytes, 64 + 4 * n + i * 4), x);
        assert_eq!(f32_at(&bytes, 64 + 8 * n + i * 4), y);
    }
    // RoiDecoder.getShort reads this field as unsigned.
    assert_eq!(u16::from_be_bytes([bytes[14], bytes[15]]), 50_000);
}

#[test]
fn small_whole_pixel_polygon_keeps_the_compact_integer_layout() {
    let bytes = encode_roi(&path_roi(
        RoiType::Polygon,
        vec![(3.0, 4.0), (32_000.0, 4.0), (3.0, 90.0)],
    ))
    .unwrap();
    assert_eq!(options(&bytes) & ROI_OPTION_SUB_PIXEL_RESOLUTION, 0);
}

#[test]
fn rectangles_ovals_and_lines_round_trip_past_i16() {
    for roi_type in [RoiType::Rect, RoiType::Oval] {
        for (top, left, bottom, right) in [
            (10, 20, 45, 60),
            (30_000, 40_000, 50_000, 49_999),
            (10, 20, 90_000, 120_000),
        ] {
            let roi = ImageJRoi {
                roi_type,
                top,
                left,
                bottom,
                right,
                ..ImageJRoi::default()
            };
            let bytes = encode_roi(&roi).unwrap();
            let decoded = decode_roi(&bytes).unwrap();
            assert_eq!(
                (decoded.top, decoded.left, decoded.bottom, decoded.right),
                (top, left, bottom, right)
            );
            let wide = right > 32_767;
            assert_eq!(decoded.subpixel_resolution, wide);
            assert_eq!(
                decoded.bounds_f32,
                wide.then_some((
                    left as f32,
                    top as f32,
                    (right - left) as f32,
                    (bottom - top) as f32
                ))
            );
        }
    }
    let line = path_roi(RoiType::Line, vec![(50_000.0, 40_000.5), (12.25, 7.0)]);
    let decoded = decode_roi(&encode_roi(&line).unwrap()).unwrap();
    assert_eq!(decoded.coordinates, line.coordinates);
}

#[test]
fn fiji_unsigned_bounds_are_not_read_as_negative() {
    // Fiji writes a plain rectangle at x = 40,000 with only the wrapped 16-bit fields.
    let mut bytes = encode_roi(&ImageJRoi {
        bottom: 30,
        right: 30,
        ..ImageJRoi::default()
    })
    .unwrap();
    bytes[10..12].copy_from_slice(&40_000u16.to_be_bytes());
    bytes[14..16].copy_from_slice(&40_500u16.to_be_bytes());
    let decoded = decode_roi(&bytes).unwrap();
    assert_eq!((decoded.left, decoded.right), (40_000, 40_500));
}

#[test]
fn composite_paths_round_trip_with_holes() {
    let path = vec![
        0.0, 0.0, 0.0, 1.0, 50_000.0, 0.0, 1.0, 50_000.0, 40_000.0, 4.0, //
        0.0, 10.0, 10.0, 1.0, 10.0, 20.0, 1.0, 20.0, 20.0, 4.0,
    ];
    let roi = ImageJRoi {
        name: "ring".to_string(),
        bottom: 40_000,
        right: 50_000,
        shape_roi_path: Some(path.clone()),
        ..ImageJRoi::default()
    };
    let decoded = decode_roi(&encode_roi(&roi).unwrap()).unwrap();
    assert_eq!(decoded.shape_roi_path, Some(path));
    assert_eq!((decoded.bottom, decoded.right), (40_000, 50_000));
    assert_eq!(decoded.name, "ring");
}

#[test]
fn counts_above_u16_follow_imagej() {
    let coordinates: Vec<(f32, f32)> = (0..70_000)
        .map(|i| ((i % 300) as f32, (i / 300) as f32))
        .collect();
    let points = path_roi(RoiType::Point, coordinates.clone());
    let decoded = decode_roi(&encode_roi(&points).unwrap()).unwrap();
    assert_eq!(decoded.coordinates, coordinates);

    let outline = path_roi(RoiType::Polygon, coordinates.clone());
    let decoded = decode_roi(&encode_roi(&outline).unwrap()).unwrap();
    assert_eq!(decoded.roi_type, RoiType::Rect);
    assert_eq!(decoded.shape_roi_path.unwrap().len(), 70_000 * 3 + 1);

    assert!(encode_roi(&path_roi(RoiType::PolyLine, coordinates)).is_err());
}

#[test]
fn unrepresentable_coordinates_are_an_error() {
    for bad in [f32::NAN, f32::INFINITY, 2.0e7] {
        assert!(matches!(
            encode_roi(&path_roi(RoiType::Polygon, vec![(0.0, 0.0), (bad, 1.0)])),
            Err(CodecError::MalformedHeader(_))
        ));
    }
}

#[test]
fn zip_keeps_repeated_and_unsafe_names() {
    let mut rois: Vec<ImageJRoi> = ["Tumor", "Tumor", "a/../b", "", "Tumor-0002"]
        .into_iter()
        .map(|name| ImageJRoi {
            name: name.to_string(),
            ..path_roi(
                RoiType::Polygon,
                vec![(0.0, 0.0), (50_000.0, 1.0), (2.0, 9.5)],
            )
        })
        .collect();
    let bytes = encode_roi_zip(&rois).unwrap();
    let decoded = decode_roi_zip(&bytes).unwrap();
    rois[3].name = "roi_0003".to_string(); // Fiji also falls back to the entry name.
    assert_eq!(
        decoded.iter().map(|r| &r.name).collect::<Vec<_>>(),
        rois.iter().map(|r| &r.name).collect::<Vec<_>>()
    );
    assert!(decoded.iter().all(|r| r.coordinates == rois[0].coordinates));
}

#[test]
fn zip_skips_macos_resource_forks() {
    let roi = encode_roi(&path_roi(RoiType::Line, vec![(1.0, 2.0), (3.0, 4.0)])).unwrap();
    let mut writer = zip::ZipWriter::new(Cursor::new(Vec::new()));
    for (name, data) in [
        ("set/one.roi", roi.as_slice()),
        ("__MACOSX/set/._one.roi", b"\x00\x05\x16\x07".as_slice()),
    ] {
        writer
            .start_file(name, zip::write::SimpleFileOptions::default())
            .unwrap();
        writer.write_all(data).unwrap();
    }
    let bytes = writer.finish().unwrap().into_inner();
    assert_eq!(decode_roi_zip(&bytes).unwrap().len(), 1);
}
