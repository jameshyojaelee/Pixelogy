import { describe, expect, it } from 'vitest';
import {
  decodeImageJRoiWasm,
  decodeImageJRoiZipWasm,
  encodeImageJRoiWasm,
  encodeImageJRoiZipWasm,
  sniffFormatWasm,
  type ImageJRoi,
  type ImageJRoiType,
} from '../src/index.js';

describe('ImageJ/Fiji .roi and RoiSet.zip WASM bridge', () => {
  it('round-trips every standard ROI type with metadata and coordinates > 32,767 px', async () => {
    const pathTypes: ImageJRoiType[] = [
      'Polygon',
      'Freehand',
      'PolyLine',
      'FreeLine',
      'Traced',
      'Angle',
      'Point',
    ];

    for (const roiType of pathTypes) {
      const coords: [number, number][] = [
        [10.25, 20.5],
        [49_500.75, 20.5],
        [25_000.0, 42_100.25],
      ];
      const input: Partial<ImageJRoi> = {
        name: `Test_${roiType}`,
        roi_type: roiType,
        coordinates: coords,
        stroke_color: 0xff33aa66,
        stroke_width: 2.5,
        position: 5,
        c_position: 2,
        z_position: 4,
        t_position: 3,
      };
      const bytes = await encodeImageJRoiWasm(input);
      expect(bytes.byteLength).toBeGreaterThan(64);
      const sniffed = await sniffFormatWasm(bytes, `test_${roiType}.roi`);
      expect(sniffed.format).toBe('image_j_roi');

      const decoded = await decodeImageJRoiWasm(bytes);
      expect(decoded.roi_type).toBe(roiType);
      expect(decoded.name).toBe(`Test_${roiType}`);
      expect(decoded.coordinates).toEqual(coords);
      expect(decoded.stroke_color).toBe(0xff33aa66);
      expect(decoded.stroke_width).toBeCloseTo(2.5, 4);
      expect(decoded.position).toBe(5);
      expect(decoded.c_position).toBe(2);
      expect(decoded.z_position).toBe(4);
      expect(decoded.t_position).toBe(3);
      expect(decoded.subpixel_resolution).toBe(true);
    }
  });

  it('round-trips Rect, Oval, Line, and composite ShapeRoi with holes', async () => {
    const rectBytes = await encodeImageJRoiWasm({
      name: 'SlideRect',
      roi_type: 'Rect',
      left: 40_000,
      top: 35_000,
      right: 50_000,
      bottom: 48_000,
      stroke_color: 0xff0072b2,
    });
    const rect = await decodeImageJRoiWasm(rectBytes);
    expect(rect.roi_type).toBe('Rect');
    expect([rect.left, rect.top, rect.right, rect.bottom]).toEqual([40_000, 35_000, 50_000, 48_000]);
    expect(rect.bounds_f32).toEqual([40_000, 35_000, 10_000, 13_000]);

    const ovalBytes = await encodeImageJRoiWasm({
      name: 'SubpixelOval',
      roi_type: 'Oval',
      bounds_f32: [12.5, 18.25, 44.5, 30.75],
    });
    const oval = await decodeImageJRoiWasm(ovalBytes);
    expect(oval.roi_type).toBe('Oval');
    expect(oval.bounds_f32).toEqual([12.5, 18.25, 44.5, 30.75]);

    const lineBytes = await encodeImageJRoiWasm({
      name: 'LongLine',
      roi_type: 'Line',
      coordinates: [
        [100.5, 200.25],
        [50_000.0, 44_000.5],
      ],
    });
    const line = await decodeImageJRoiWasm(lineBytes);
    expect(line.roi_type).toBe('Line');
    expect(line.coordinates).toEqual([
      [100.5, 200.25],
      [50_000.0, 44_000.5],
    ]);

    const shapePath = [
      0, 0, 0, 1, 100, 0, 1, 100, 100, 1, 0, 100, 4,
      0, 20, 20, 1, 20, 80, 1, 80, 80, 1, 80, 20, 4,
    ];
    const compBytes = await encodeImageJRoiWasm({
      name: 'CompositeRing',
      roi_type: 'Rect',
      left: 0,
      top: 0,
      right: 100,
      bottom: 100,
      shape_roi_path: shapePath,
    });
    const comp = await decodeImageJRoiWasm(compBytes);
    expect(comp.shape_roi_path).toEqual(shapePath);
  });

  it('round-trips a multi-ROI RoiSet.zip archive and sniffs it as image_j_roi_zip', async () => {
    const inputs: Partial<ImageJRoi>[] = [
      { name: 'Tumor', roi_type: 'Polygon', coordinates: [[0, 0], [50_000, 0], [25_000, 40_000]] },
      { name: 'Tumor', roi_type: 'Oval', left: 10, top: 20, right: 60, bottom: 80 },
      { name: 'Markers', roi_type: 'Point', coordinates: [[5, 6], [15.5, 25.25], [48_000, 12]] },
    ];
    const zipBytes = await encodeImageJRoiZipWasm(inputs);
    const sniffed = await sniffFormatWasm(zipBytes, 'RoiSet.zip');
    expect(sniffed.format).toBe('image_j_roi_zip');

    const decoded = await decodeImageJRoiZipWasm(zipBytes);
    expect(decoded).toHaveLength(3);
    expect(decoded.map((r) => r.name)).toEqual(['Tumor', 'Tumor', 'Markers']);
    expect(decoded[0]!.coordinates).toEqual([[0, 0], [50_000, 0], [25_000, 40_000]]);
    expect(decoded[2]!.coordinates).toEqual([[5, 6], [15.5, 25.25], [48_000, 12]]);
  });

  it('rejects malformed ROI payloads cleanly', async () => {
    await expect(decodeImageJRoiWasm(new Uint8Array([1, 2, 3, 4]))).rejects.toThrow();
    await expect(decodeImageJRoiZipWasm(new Uint8Array([0x50, 0x4b, 0, 0]))).rejects.toThrow();
  });
});
