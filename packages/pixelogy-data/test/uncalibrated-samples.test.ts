import { readFileSync } from 'node:fs';
import { describe, expect, it } from 'vitest';
import { decodeBytesWasm } from '../src/wasm-bridge.js';

const sample = (name: string) =>
  new Uint8Array(readFileSync(new URL(`../../../apps/web/public/samples/${name}`, import.meta.url)));

describe('Bundled PNG calibration', () => {
  it('reads the 96 dpi H-DAB sample as uncalibrated pixels', async () => {
    // 96 dpi is a screen setting. Read as a pixel size it drew a false "10 mm" scale bar.
    const { summary } = await decodeBytesWasm(sample('cmmi_ihc_hdab.png'), 'cmmi_ihc_hdab.png');
    expect([summary.size_x, summary.size_y]).toEqual([512, 512]);
    expect(summary.calibration).toMatchObject({ size_x: null, size_y: null, unit: 'px', source: 'uncalibrated' });
  });
});
