//! Loop 6 regression tests for OME-Zarr / OME-XML calibration rigor (`P1-PX-1`)
//! and `O_NOFOLLOW | O_NONBLOCK` bounded regular-file opens (`P2-PX-1`).

use pixelogy_codecs::ome::{decode_ome_tiff_path, parse_ome_xml};
use pixelogy_codecs::pyramid::{inspect_pyramid_levels_path, read_pyramid_tile_path};
use pixelogy_codecs::zarr::decode_ome_zarr_memory;

#[test]
fn uncalibrated_and_pixel_unit_ome_zarr_never_fabricates_one_micron_per_pixel() {
    let zgroup = br#"{"zarr_format": 2}"#.to_vec();
    let zarray = br#"{
      "zarr_format": 2,
      "shape": [2, 2],
      "chunks": [2, 2],
      "dtype": "<u2",
      "compressor": null,
      "fill_value": 0,
      "order": "C",
      "filters": null,
      "dimension_separator": "/"
    }"#
    .to_vec();
    let chunk = vec![0u8; 8];

    for (label, zattrs) in [
        (
            "no_unit_and_identity_scale",
            r#"{
              "multiscales": [{
                "version": "0.4",
                "axes": [{"name": "y", "type": "space"}, {"name": "x", "type": "space"}],
                "datasets": [{"path": "0", "coordinateTransformations": [{"type": "scale", "scale": [1.0, 1.0]}]}]
              }]
            }"#,
        ),
        (
            "pixel_custom_unit",
            r#"{
              "multiscales": [{
                "version": "0.4",
                "axes": [
                  {"name": "y", "type": "space", "unit": "pixel"},
                  {"name": "x", "type": "space", "unit": "pixel"}
                ],
                "datasets": [{"path": "0", "coordinateTransformations": [{"type": "scale", "scale": [2.0, 2.0]}]}]
              }]
            }"#,
        ),
        (
            "non_positive_scale",
            r#"{
              "multiscales": [{
                "version": "0.4",
                "axes": [
                  {"name": "y", "type": "space", "unit": "micrometer"},
                  {"name": "x", "type": "space", "unit": "micrometer"}
                ],
                "datasets": [{"path": "0", "coordinateTransformations": [{"type": "scale", "scale": [0.0, -0.5]}]}]
              }]
            }"#,
        ),
    ] {
        let entries = vec![
            (".zgroup".to_string(), zgroup.clone()),
            (".zattrs".to_string(), zattrs.as_bytes().to_vec()),
            ("0/.zarray".to_string(), zarray.clone()),
            ("0/0/0".to_string(), chunk.clone()),
        ];
        let dec = decode_ome_zarr_memory(&entries, "uncal.zarr").unwrap();
        assert_eq!(
            dec.calibration.size_x, None,
            "case {label} must not fabricate size_x"
        );
        assert_eq!(
            dec.calibration.size_y, None,
            "case {label} must not fabricate size_y"
        );
        assert_eq!(dec.calibration.source, "uncalibrated");
    }
}

#[test]
fn ome_xml_rejects_non_physical_or_non_positive_calibration_and_converts_nm() {
    for bad_xml in [
        r#"<OME><Image ID="Image:0"><Pixels ID="Pixels:0" DimensionOrder="XYZCT" Type="uint16" SizeX="16" SizeY="16" SizeZ="1" SizeC="1" SizeT="1" PhysicalSizeX="1.0" PhysicalSizeXUnit="pixel" PhysicalSizeY="1.0" PhysicalSizeYUnit="px"/></Image></OME>"#,
        r#"<OME><Image ID="Image:0"><Pixels ID="Pixels:0" DimensionOrder="XYZCT" Type="uint16" SizeX="16" SizeY="16" SizeZ="1" SizeC="1" SizeT="1" PhysicalSizeX="1.0" PhysicalSizeXUnit="reference frame"/></Image></OME>"#,
        r#"<OME><Image ID="Image:0"><Pixels ID="Pixels:0" DimensionOrder="XYZCT" Type="uint16" SizeX="16" SizeY="16" SizeZ="1" SizeC="1" SizeT="1" PhysicalSizeX="0" PhysicalSizeY="-2.5"/></Image></OME>"#,
    ] {
        let ome = parse_ome_xml(bad_xml).unwrap();
        assert_eq!(ome.calibration.size_x, None);
        assert_eq!(ome.calibration.size_y, None);
        assert_eq!(ome.calibration.source, "uncalibrated");
    }

    let valid_nm = r#"<OME><Image ID="Image:0"><Pixels ID="Pixels:0" DimensionOrder="XYZCT" Type="uint16" SizeX="16" SizeY="16" SizeZ="1" SizeC="1" SizeT="1" PhysicalSizeX="250" PhysicalSizeXUnit="nm" PhysicalSizeY="250" PhysicalSizeYUnit="nm"/></Image></OME>"#;
    let ome_ok = parse_ome_xml(valid_nm).unwrap();
    assert!((ome_ok.calibration.size_x.unwrap() - 0.25).abs() < 1e-9);
    assert_eq!(ome_ok.calibration.source, "ome_xml");
}

#[cfg(unix)]
#[test]
fn ome_and_pyramid_path_readers_refuse_symlinks_via_o_nofollow() {
    let dir = std::env::temp_dir().join(format!(
        "pixelogy_loop6_codec_sym_{}",
        std::process::id()
    ));
    let _ = std::fs::remove_dir_all(&dir);
    std::fs::create_dir_all(&dir).unwrap();

    let real_tif = dir.join("real.ome.tif");
    let pixels = vec![100u16; 16 * 16];
    let ome_desc = r#"<?xml version="1.0" encoding="UTF-8"?><OME xmlns="http://www.openmicroscopy.org/Schemas/OME/2016-06"><Image ID="Image:0"><Pixels ID="Pixels:0" DimensionOrder="XYZCT" Type="uint16" SizeX="16" SizeY="16" SizeZ="1" SizeC="1" SizeT="1"><TiffData/></Pixels></Image></OME>"#;
    let tiff_bytes = pixelogy_codecs::encode_tiff_u16(16, 16, 1, &pixels, Some(ome_desc)).unwrap();
    std::fs::write(&real_tif, &tiff_bytes).unwrap();

    let sym_tif = dir.join("link.ome.tif");
    std::os::unix::fs::symlink(&real_tif, &sym_tif).unwrap();

    assert!(
        decode_ome_tiff_path(&real_tif).is_ok(),
        "regular OME-TIFF must decode cleanly"
    );
    assert!(
        decode_ome_tiff_path(&sym_tif).is_err(),
        "symlink OME-TIFF must be rejected by O_NOFOLLOW"
    );
    assert!(
        inspect_pyramid_levels_path(&sym_tif).is_err(),
        "symlink pyramid path must be rejected by O_NOFOLLOW"
    );
    assert!(
        read_pyramid_tile_path(&sym_tif, 0, 0, 0, 16).is_err(),
        "symlink pyramid tile read must be rejected by O_NOFOLLOW"
    );

    let _ = std::fs::remove_dir_all(&dir);
}
