import { describe, expect, it } from 'vitest';
import {
  OSI_HANDOFF_V2_SCHEMA_VERSION,
  OSI_PANEL_SVG_RASTER_V1_CONTRACT,
  OSI_PANEL_SVG_V1_CONTRACT,
  OsiHandoffError,
  buildHonestOsiCalibration,
  buildOsiPanelSvgHandoffBundle,
  canonicalJson,
  generateOsiUuidV4,
  generateOsiUuidV7,
  hasOsiAbsolutePathToken,
  renderBlotLaneProfileSvg,
  renderFigureSceneVectorSvg,
  sanitizeOsiHandoffLabel,
  sanitizeOsiSvg,
  sha256Hex,
  validateOsiHandoffV2Envelope,
} from '../src/index.js';
import { FigureSceneIRSchema } from '@pixelogy/data';

describe('Loop 9 spec-locked osi.panel.svg/1 & osi-handoff-v2 exporter', () => {
  it('matches exact osi-core::sanitize_svg golden cleanSha256 byte-for-byte and preserves interleaved text/tspan & apostrophes', () => {
    // Exact golden test vector from osi-core::sanitize_svg (loop_05_rev-studios.md [Repro 12])
    const rawSvg =
      '<svg xmlns="http://www.w3.org/2000/svg" width="100" height="100">\n  <rect x="0" y="0" width="50" height="50" fill="#0072B2"/>\n</svg>';
    const res = sanitizeOsiSvg(rawSvg);
    expect(res.hasRaster).toBe(false);
    expect(res.cleanSvg).toBe(
      '<svg xmlns="http://www.w3.org/2000/svg" xmlns:xlink="http://www.w3.org/1999/xlink" width="100" height="100"><rect x="0" y="0" width="50" height="50" fill="#0072B2"></rect></svg>',
    );
    expect(res.cleanSha256).toBe(
      '6645ce5c22d5b4970508682d45125f72eae347b240ae9de405621783c2499b10',
    );

    // Interleaved <text> + <tspan>, <style> rule specificity inlining, and single-quote preservation
    const styledSvg = `<?xml version="1.0" encoding="UTF-8"?>
      <!-- harmless comment -->
      <svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 120 40" data-extra="stripped">
        <title>Ignored Non-Visual Title</title>
        <style>
          text { fill: #111111; }
          .accent { fill: #0072B2; font-weight: bold; }
        </style>
        <text x="10" y="20" font-family="Arial, 'Liberation Sans', sans-serif">Lane 1: <tspan class="accent">pAKT</tspan> band</text>
      </svg>`;
    const styledRes = sanitizeOsiSvg(styledSvg);
    expect(styledRes.cleanSvg).not.toContain('<title>');
    expect(styledRes.cleanSvg).not.toContain('<style>');
    expect(styledRes.cleanSvg).not.toContain('data-extra');
    expect(styledRes.cleanSvg).not.toContain('&apos;');
    expect(styledRes.cleanSvg).toContain(
      `font-family="Arial, 'Liberation Sans', sans-serif" style="fill: #111111">Lane 1: <tspan style="fill: #0072B2; font-weight: bold">pAKT</tspan> band</text>`,
    );
    // Idempotence: running sanitizeOsiSvg on cleanSvg produces identical bytes and hash
    const secondPass = sanitizeOsiSvg(styledRes.cleanSvg);
    expect(secondPass.cleanSvg).toBe(styledRes.cleanSvg);
    expect(secondPass.cleanSha256).toBe(styledRes.cleanSha256);
    expect(secondPass.rawSha256).toBe(styledRes.cleanSha256);
  });

  it('refuses <script>, <filter>, <foreignObject>, <switch>, event handlers, external URLs, XXE, PIs, <use> bombs & rasters in osi.panel.svg/1', () => {
    const attackPayloads = [
      '<svg xmlns="http://www.w3.org/2000/svg"><script>alert(1)</script></svg>',
      '<svg xmlns="http://www.w3.org/2000/svg"><svg:script>alert(1)</svg:script></svg>',
      '<svg xmlns="http://www.w3.org/2000/svg"><SCRIPT>alert(1)</SCRIPT></svg>',
      '<svg xmlns="http://www.w3.org/2000/svg"><metadata><g><script>alert(1)</script></g></metadata></svg>',
      '<svg xmlns="http://www.w3.org/2000/svg"><foreignObject><div xmlns="http://www.w3.org/1999/xhtml">x</div></foreignObject></svg>',
      '<svg xmlns="http://www.w3.org/2000/svg"><defs><filter id="f1"></filter></defs><rect width="10" height="10" filter="url(#f1)"/></svg>',
      '<svg xmlns="http://www.w3.org/2000/svg"><switch><text>A</text></switch></svg>',
      '<svg xmlns="http://www.w3.org/2000/svg"><mask id="m1"></mask></svg>',
      '<svg xmlns="http://www.w3.org/2000/svg"><pattern id="p1"></pattern></svg>',
      '<svg xmlns="http://www.w3.org/2000/svg"><marker id="mk1"></marker></svg>',
      '<svg xmlns="http://www.w3.org/2000/svg"><symbol id="s1"></symbol></svg>',
      '<svg xmlns="http://www.w3.org/2000/svg"><animate attributeName="x" from="0" to="10"/></svg>',
      '<svg xmlns="http://www.w3.org/2000/svg"><rect width="10" height="10" onload="alert(1)"/></svg>',
      '<svg xmlns="http://www.w3.org/2000/svg"><title onclick="alert(1)">T</title></svg>',
      '<svg xmlns="http://www.w3.org/2000/svg"><rect width="10" height="10" fill="url(https://evil.example/x)"/></svg>',
      '<svg xmlns="http://www.w3.org/2000/svg"><style>@import url("https://evil.example/a.css");</style></svg>',
      '<svg xmlns="http://www.w3.org/2000/svg"><rect style="fill: \\75\\72\\6c(https://evil.example)"/></svg>',
      '<!DOCTYPE svg [<!ENTITY xxe SYSTEM "file:///etc/passwd">]><svg xmlns="http://www.w3.org/2000/svg"><text>&xxe;</text></svg>',
      '<?xml version="1.0"?><?xml-stylesheet type="text/xsl" href="evil.xsl"?><svg xmlns="http://www.w3.org/2000/svg"></svg>',
      '<svg xmlns="http://www.w3.org/2000/svg"><defs><g id="a"><use href="#b"/></g><g id="b"><rect width="1" height="1"/></g></defs><use href="#a"/></svg>',
      '<svg xmlns="http://www.w3.org/2000/svg"><rect id="dup" width="1" height="1"/><rect id="dup" width="2" height="2"/><use href="#dup"/></svg>',
      '<svg xmlns="http://www.w3.org/2000/svg"><image href="https://evil.example/p.png" width="10" height="10"/></svg>',
    ];

    for (const badSvg of attackPayloads) {
      expect(() => sanitizeOsiSvg(badSvg), `Expected firewall refusal for: ${badSvg}`).toThrow(
        OsiHandoffError,
      );
    }

    // Valid minimal 1x1 lossless PNG embedded in <image> is refused under osi.panel.svg/1,
    // but accepted (with cleanSha256) under osi.panel.svg-raster/1.
    const tinyPngB64 =
      'iVBORw0KGgoAAAANSUhEUgAAAAEAAAABCAIAAACQd1PeAAAADElEQVR4nGP4z8AAAAMBAQDJ/pLvAAAAAElFTkSuQmCC';
    const svgWithPng = `<svg xmlns="http://www.w3.org/2000/svg" width="10" height="10"><image x="0" y="0" width="10" height="10" href="data:image/png;base64,${tinyPngB64}"/></svg>`;

    expect(() =>
      buildOsiPanelSvgHandoffBundle({
        svg: svgWithPng,
        payloadContract: OSI_PANEL_SVG_V1_CONTRACT,
        label: 'Raster Attempt',
        sourceSha256: 'a'.repeat(64),
        umPerPx: null,
      }),
    ).toThrow(/forbids embedded raster/);

    const rasterBundle = buildOsiPanelSvgHandoffBundle({
      svg: svgWithPng,
      payloadContract: OSI_PANEL_SVG_RASTER_V1_CONTRACT,
      label: 'Explicit Raster Panel',
      sourceSha256: 'a'.repeat(64),
      umPerPx: 0.25,
    });
    expect(rasterBundle.envelope.payloadContract).toBe('osi.panel.svg-raster/1');
    expect(rasterBundle.envelope.calibration).toEqual({ status: 'measured', umPerPx: 0.25 });
  });

  it('enforces RFC 8785 JCS canonicalization, honest calibration (measured vs refused), path/prototype guards & linear-time ReDoS immunity', () => {
    // 1. RFC 8785 JCS key order, -0 -> 0, and non-finite / lone-surrogate refusal
    expect(canonicalJson({ z: 1, a: -0, m: { b: true, a: null } })).toBe(
      '{"a":0,"m":{"a":null,"b":true},"z":1}',
    );
    expect(() => canonicalJson({ x: Number.NaN })).toThrow(/NaN/);
    expect(() => canonicalJson({ x: Number.POSITIVE_INFINITY })).toThrow(/Infinity/);
    expect(() => canonicalJson({ bad: 'unpaired-\ud800-surrogate' })).toThrow(/surrogate/);

    // 2. Honest calibration rules
    expect(buildHonestOsiCalibration({ umPerPx: null, renderedWidthPx: 256, renderedHeightPx: 128 })).toEqual({
      status: 'refused',
      umPerPx: null,
      renderedWidthPx: 256,
      renderedHeightPx: 128,
    });
    expect(buildHonestOsiCalibration({ umPerPx: 0.108 })).toEqual({
      status: 'measured',
      umPerPx: 0.108,
    });
    expect(() => buildHonestOsiCalibration({ umPerPx: 0 })).toThrow(OsiHandoffError);
    expect(() => buildHonestOsiCalibration({ umPerPx: -1.5 })).toThrow(OsiHandoffError);
    expect(() => buildHonestOsiCalibration({ umPerPx: Number.NaN })).toThrow(OsiHandoffError);
    expect(() =>
      buildHonestOsiCalibration({ umPerPx: null, umPerExportedPx: 0.5 }),
    ).toThrow(OsiHandoffError);

    // 3. Render pure-vector blot lane profile SVG -> rawSha256 === cleanSha256!
    const svg = renderBlotLaneProfileSvg({
      title: 'pAKT - GAPDH Densitometry',
      lanes: [
        {
          laneIndex: 1,
          label: 'WT Ctrl',
          rawProfile: [800, 820, 4500, 12400, 4200, 810, 795],
          baselineProfile: [795, 800, 805, 810, 805, 800, 795],
          bands: [
            {
              bandIndex: 1,
              yCenterPx: 3,
              yStartPx: 2,
              yEndPx: 4,
              peakIntensity: 12400,
              backgroundSubtractedDensity: 18600,
              snr: 42.5,
              lowSnr: false,
            },
          ],
        },
        {
          laneIndex: 2,
          label: 'KO Faint',
          rawProfile: [800, 810, 960, 1080, 940, 805, 790],
          baselineProfile: [900, 900, 900, 900, 900, 900, 900],
          backgroundClippedFraction: 0.5714,
          bands: [
            {
              bandIndex: 1,
              yCenterPx: 3,
              yStartPx: 2,
              yEndPx: 4,
              peakIntensity: 1080,
              backgroundSubtractedDensity: 280,
              snr: 1.8,
              lowSnr: true,
              backgroundClippedFraction: 0.3333,
              backgroundOversubtracted: true,
            },
          ],
        },
      ],
    });
    expect(svg).not.toContain('<filter');
    expect(svg).not.toContain('<script');
    expect(svg).not.toContain('<foreignObject');
    expect(svg).not.toContain('<image');
    expect(svg).toContain('LOW_BAND_SNR');
    expect(svg).toContain('BG_CLIP');

    const handoffId = generateOsiUuidV4('seed-loop9');
    const artifactId = generateOsiUuidV7(1_766_675_000_000, 'seed-loop9');
    const bundle = buildOsiPanelSvgHandoffBundle({
      svg,
      label: 'pAKT / GAPDH /Users/alice/secret_blot.tif',
      fileName: 'blot-lane-profile.svg',
      sourceSha256: '1'.repeat(64),
      umPerPx: null,
      handoffId,
      artifactId,
      createdAtIso: '2026-12-25T15:00:00.000Z',
    });

    // Exported pure-vector SVG is already in exact osi-core canonical form!
    expect(bundle.cleanSvg).toBe(bundle.svg);
    expect(bundle.rawSha256).toBe(bundle.cleanSha256);
    expect(bundle.envelope.schemaVersion).toBe(OSI_HANDOFF_V2_SCHEMA_VERSION);
    expect(bundle.envelope.payloadContract).toBe(OSI_PANEL_SVG_V1_CONTRACT);
    expect(bundle.envelope.calibration).toEqual({ status: 'refused', umPerPx: null });
    expect(bundle.envelope.label).not.toContain('/Users/alice');
    expect(hasOsiAbsolutePathToken(bundle.envelope)).toBe(false);
    expect(bundle.envelopeCanonicalJson).toBe(canonicalJson(bundle.envelope));
    expect(bundle.envelopeSha256).toBe(sha256Hex(bundle.envelopeCanonicalJson));

    // Tampered envelope rejections: contradictory calibration, host path in label, reserved fileName, unknown keys
    const bytes = new TextEncoder().encode(bundle.svg);
    expect(() =>
      validateOsiHandoffV2Envelope(
        { ...bundle.envelope, calibration: { status: 'measured', umPerPx: null } },
        bytes,
      ),
    ).toThrow(OsiHandoffError);
    expect(() =>
      validateOsiHandoffV2Envelope(
        { ...bundle.envelope, calibration: { status: 'refused', umPerPx: 0.5 } },
        bytes,
      ),
    ).toThrow(OsiHandoffError);
    expect(() =>
      validateOsiHandoffV2Envelope(
        { ...bundle.envelope, label: '/Users/alice/clinical_patient.svs' },
        bytes,
      ),
    ).toThrow(OsiHandoffError);
    expect(() =>
      validateOsiHandoffV2Envelope({ ...bundle.envelope, fileName: 'envelope.json' }, bytes),
    ).toThrow(OsiHandoffError);
    expect(() =>
      validateOsiHandoffV2Envelope({ ...bundle.envelope, extraField: 123 }, bytes),
    ).toThrow(OsiHandoffError);

    // 4. FigureSceneIR vector schematic export (calibrated vs uncalibrated)
    const figCalibrated = FigureSceneIRSchema.parse({
      schemaVersion: 'figure-scene-ir-v1',
      figureId: 'fig_cal',
      title: 'Confocal Figure',
      journalPreset: 'nature',
      widthMm: 89,
      heightMm: 65,
      targetDpi: 300,
      backgroundColorHex: '#FFFFFF',
      colorProfile: 'sRGB_IEC61966_2_1',
      editableText: true,
      losslessOnly: true,
      panels: [
        {
          panelId: 'p_a',
          label: 'a',
          kind: 'micrograph',
          boundsMm: { xMm: 4, yMm: 10, widthMm: 81, heightMm: 50 },
          effectiveDpi: 300,
          scaleBar: {
            physicalLength: 20,
            unit: 'um',
            barHeightMm: 0.8,
            position: 'bottom_right',
            colorHex: '#FFFFFF',
            showLabel: true,
            fontPt: 7,
          },
          spliceMarkers: [],
          kdaTicks: [],
        },
      ],
      annotations: [],
    });
    const figSvg = renderFigureSceneVectorSvg(figCalibrated, {
      panelUmPerPx: { p_a: 0.108 },
      panelSourceWidthPx: { p_a: 1024 },
    });
    const figSanitized = sanitizeOsiSvg(figSvg);
    expect(figSanitized.cleanSvg).toBe(figSvg);
    expect(figSanitized.hasRaster).toBe(false);
    expect(figSvg).toContain('20 um');

    // 5. ReDoS linear-time verification (< 100 ms on 20 KB adversarial mimeType & CSS strings)
    const t0 = performance.now();
    const evilMime = `image/svg+xml${'; a=b'.repeat(60)}\x00`;
    expect(() =>
      validateOsiHandoffV2Envelope({ ...bundle.envelope, mimeType: evilMime }),
    ).toThrow(OsiHandoffError);
    const evilCssSvg = `<svg xmlns="http://www.w3.org/2000/svg"><style>${' '.repeat(2000)}${'a'.repeat(20000)}</style></svg>`;
    expect(() => sanitizeOsiSvg(evilCssSvg)).toThrow(OsiHandoffError);
    expect(performance.now() - t0).toBeLessThan(150);
  });

  it('regressions for Gate B red-team findings 1..5: uncalibrated/clamped scale bars, NaN dimensions, XML 1.0 NUL/C0 entities, multi-prefix & surrogate labels, and .svg extension', () => {
    // Finding 1A: Uncalibrated FigureSceneIR with panel.scaleBar present MUST NOT fabricate a 20%-width scale bar!
    const sceneWithBar = FigureSceneIRSchema.parse({
      schemaVersion: 'figure-scene-ir-v1',
      figureId: 'fig_scale_test',
      title: 'Scale Metrology Check',
      journalPreset: 'nature',
      widthMm: 48,
      heightMm: 48,
      targetDpi: 300,
      backgroundColorHex: '#FFFFFF',
      colorProfile: 'sRGB_IEC61966_2_1',
      editableText: true,
      losslessOnly: true,
      panels: [
        {
          panelId: 'p1',
          label: 'a',
          kind: 'micrograph',
          boundsMm: { xMm: 4, yMm: 8, widthMm: 40, heightMm: 36 },
          sourceCropPx: { x: 0, y: 0, width: 4000, height: 3600 },
          effectiveDpi: 300,
          scaleBar: {
            physicalLength: 50,
            unit: 'um',
            barHeightMm: 0.8,
            position: 'bottom_right',
            colorHex: '#FFFFFF',
            showLabel: true,
            fontPt: 7,
          },
          spliceMarkers: [],
          kdaTicks: [],
        },
      ],
      annotations: [],
    });

    const uncalSvg = renderFigureSceneVectorSvg(sceneWithBar);
    expect(uncalSvg).not.toContain('scalebar-');
    expect(uncalSvg).not.toContain('50 um');

    // Finding 1B: Calibrated panel with 1 um (0.2 mm < 1.5 mm) and 250 um (50 mm > 37 mm) snaps both width & label 1:1 with zero clamping distortion!
    const smallBarScene = {
      ...sceneWithBar,
      panels: [
        {
          ...sceneWithBar.panels[0]!,
          scaleBar: { ...sceneWithBar.panels[0]!.scaleBar!, physicalLength: 1, unit: 'um' as const },
        },
      ],
    };
    const smallBarSvg = renderFigureSceneVectorSvg(smallBarScene, { panelUmPerPx: { p1: 0.05 } });
    // fovUm = 4000 * 0.05 = 200 um across 40 mm -> 10 um = exact 2 mm (>= 1.5 mm)
    expect(smallBarSvg).toContain('width="2"');
    expect(smallBarSvg).toContain('>10 um</text>');
    expect(smallBarSvg).not.toContain('>1 um</text>');

    const hugeBarScene = {
      ...sceneWithBar,
      panels: [
        {
          ...sceneWithBar.panels[0]!,
          scaleBar: { ...sceneWithBar.panels[0]!.scaleBar!, physicalLength: 250, unit: 'um' as const },
        },
      ],
    };
    const hugeBarSvg = renderFigureSceneVectorSvg(hugeBarScene, { panelUmPerPx: { p1: 0.05 } });
    // fovUm = 200 um across 40 mm -> 100 um = exact 20 mm (<= 37 mm)
    expect(hugeBarSvg).toContain('width="20"');
    expect(hugeBarSvg).toContain('>100 um</text>');
    expect(hugeBarSvg).not.toContain('>250 um</text>');

    // Finding 2: NaN / Infinity SVG dimensions and band coordinates rejected with HANDOFF_NON_FINITE
    expect(() =>
      renderBlotLaneProfileSvg({
        title: 'Test',
        lanes: [{ laneIndex: 1, rawProfile: [10, 20, 30] }],
        widthPx: Number.NaN,
        laneRowHeightPx: Number.NaN,
      }),
    ).toThrow(OsiHandoffError);
    expect(() =>
      renderBlotLaneProfileSvg({
        title: 'Test',
        lanes: [
          {
            laneIndex: 1,
            rawProfile: [10, 20, 30],
            bands: [
              {
                bandIndex: 1,
                yCenterPx: Number.NaN,
                yStartPx: 0,
                yEndPx: 2,
                peakIntensity: 20,
                backgroundSubtractedDensity: 30,
              },
            ],
          },
        ],
      }),
    ).toThrow(OsiHandoffError);
    expect(() =>
      sanitizeOsiSvg('<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 NaN NaN" width="NaN" height="NaN"></svg>'),
    ).toThrow(OsiHandoffError);

    // Finding 3: XML 1.0 NUL / C0 control entity & raw control char rejection matching Rust roxmltree
    for (const illegalXml of [
      '<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 10 10"><text x="1" y="5">A&#0;B</text></svg>',
      '<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 10 10"><text x="1" y="5">A&#x07;B</text></svg>',
      '<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 10 10"><text x="1" y="5">A&#x1f;B</text></svg>',
      '<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 10 10"><text x="1" y="5">A&#xffff;B</text></svg>',
      '<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 10 10"><text x="1" y="5">A\u0000B</text></svg>',
    ]) {
      expect(() => sanitizeOsiSvg(illegalXml)).toThrow(OsiHandoffError);
    }

    // Finding 4A & 4B: Multi-prefix `/file:secret`, `file:file:secret`, and surrogate-pair truncation at 512 code units
    for (const trickyLabel of ['/file:secret', 'file:file:secret', '///file:///a/b/secret', 'C:\\file:secret']) {
      const cleaned = sanitizeOsiHandoffLabel(trickyLabel);
      expect(hasOsiAbsolutePathToken(cleaned)).toBe(false);
      expect(cleaned).toBe('secret');
    }
    const boundarySurrogateLabel = sanitizeOsiHandoffLabel(`${'a'.repeat(511)}🧬`);
    expect(boundarySurrogateLabel.length).toBe(511);
    expect(() => canonicalJson({ label: boundarySurrogateLabel })).not.toThrow();

    const exactFitEmojiLabel = sanitizeOsiHandoffLabel(`${'a'.repeat(510)}🧬`);
    expect(exactFitEmojiLabel.length).toBe(512);
    expect(exactFitEmojiLabel.endsWith('🧬')).toBe(true);
    expect(() => canonicalJson({ label: exactFitEmojiLabel })).not.toThrow();

    // Finding 5C: SVG contracts strictly require `.svg` extension on fileName
    const validSvg = '<svg xmlns="http://www.w3.org/2000/svg" width="10" height="10"><rect x="0" y="0" width="5" height="5" fill="#0072B2"></rect></svg>';
    expect(() =>
      buildOsiPanelSvgHandoffBundle({
        svg: validSvg,
        label: 'Panel',
        fileName: 'not-svg.txt',
        sourceSha256: 'e'.repeat(64),
        umPerPx: null,
      }),
    ).toThrow(OsiHandoffError);
  });

  it('Loop 11 P0-PX-11-5: matches Rust osi-core::svg_firewall::sanitize_svg across all 5 divergent cases (cleanSha256 parity)', () => {
    // 1. spoofed_svg_prefix: xmlns:svg bound to foreign URI must strip <svg:rect> (matches osi-core cleanSha256)
    const spoofed =
      '<svg xmlns="http://www.w3.org/2000/svg" xmlns:svg="http://example.com/not-svg"><svg:rect x="0" y="0" width="10" height="10"/></svg>';
    const spoofedRes = sanitizeOsiSvg(spoofed);
    const expectedEmptySvg =
      '<svg xmlns="http://www.w3.org/2000/svg" xmlns:xlink="http://www.w3.org/1999/xlink"></svg>';
    expect(spoofedRes.cleanSvg).toBe(expectedEmptySvg);
    expect(spoofedRes.cleanSha256).toBe(sha256Hex(expectedEmptySvg));

    // 2. custom_prefix_valid: <s:svg xmlns:s="http://www.w3.org/2000/svg"><s:rect .../></s:svg>
    const customPrefix =
      '<s:svg xmlns:s="http://www.w3.org/2000/svg"><s:rect x="0" y="0" width="10" height="10"/></s:svg>';
    const unprefixed =
      '<svg xmlns="http://www.w3.org/2000/svg"><rect x="0" y="0" width="10" height="10"/></svg>';
    const customRes = sanitizeOsiSvg(customPrefix);
    const unprefixedRes = sanitizeOsiSvg(unprefixed);
    expect(customRes.cleanSvg).toBe(unprefixedRes.cleanSvg);
    expect(customRes.cleanSha256).toBe(unprefixedRes.cleanSha256);

    // 3. bare_ampersand_text: unescaped '&' in XML text MUST throw (matching roxmltree)
    expect(() =>
      sanitizeOsiSvg('<svg xmlns="http://www.w3.org/2000/svg"><text>A & B</text></svg>'),
    ).toThrow(OsiHandoffError);
    expect(() =>
      sanitizeOsiSvg('<svg xmlns="http://www.w3.org/2000/svg"><text x="1 & 2">ok</text></svg>'),
    ).toThrow(OsiHandoffError);

    // 4. jpeg_image: valid minimal JPEG with APP1 EXIF & COM metadata stripped -> accepted in svg-raster/1, refused in svg/1
    // Construct a minimal structurally valid JPEG: SOI + APP1(EXIF) + COM + SOF0 + SOS + scan + EOI
    const jpegWithMeta = Uint8Array.from([
      0xff, 0xd8, // SOI
      0xff, 0xe1, 0x00, 0x08, 0x45, 0x78, 0x69, 0x66, 0x00, 0x00, // APP1 Exif (must be stripped!)
      0xff, 0xfe, 0x00, 0x05, 0x50, 0x48, 0x49, // COM "PHI" (must be stripped!)
      0xff, 0xc0, 0x00, 0x0b, 0x08, 0x00, 0x01, 0x00, 0x01, 0x01, 0x01, 0x11, 0x00, // SOF0
      0xff, 0xda, 0x00, 0x08, 0x01, 0x01, 0x00, 0x00, 0x3f, 0x00, // SOS
      0x7f, // scan payload
      0xff, 0xd9, // EOI
    ]);
    const expectedCleanJpeg = Uint8Array.from([
      0xff, 0xd8,
      0xff, 0xc0, 0x00, 0x0b, 0x08, 0x00, 0x01, 0x00, 0x01, 0x01, 0x01, 0x11, 0x00,
      0xff, 0xda, 0x00, 0x08, 0x01, 0x01, 0x00, 0x00, 0x3f, 0x00,
      0x7f,
      0xff, 0xd9,
    ]);
    const jpegB64 = Buffer.from(jpegWithMeta).toString('base64');
    const cleanJpegB64 = Buffer.from(expectedCleanJpeg).toString('base64');
    const jpegSvg = `<svg xmlns="http://www.w3.org/2000/svg" width="10" height="10"><image x="0" y="0" width="10" height="10" href="data:image/jpeg;base64,${jpegB64}"/></svg>`;
    const jpegRes = sanitizeOsiSvg(jpegSvg);
    expect(jpegRes.hasRaster).toBe(true);
    expect(jpegRes.cleanSvg).toContain(`xlink:href="data:image/jpeg;base64,${cleanJpegB64}"`);
    expect(() =>
      buildOsiPanelSvgHandoffBundle({
        svg: jpegSvg,
        payloadContract: OSI_PANEL_SVG_V1_CONTRACT,
        label: 'JPEG refused in vector-only',
        sourceSha256: 'a'.repeat(64),
        umPerPx: null,
      }),
    ).toThrow(OsiHandoffError);
    const jpegRasterBundle = buildOsiPanelSvgHandoffBundle({
      svg: jpegSvg,
      payloadContract: OSI_PANEL_SVG_RASTER_V1_CONTRACT,
      label: 'JPEG allowed in svg-raster',
      sourceSha256: 'a'.repeat(64),
      umPerPx: 0.25,
    });
    expect(jpegRasterBundle.cleanSha256).toBe(jpegRes.cleanSha256);

    // 5. anchor_element: <a> unwraps to <g> outside <text> and <tspan> inside <text>, dropping href/xlink:href
    const anchorSvg =
      '<svg xmlns="http://www.w3.org/2000/svg"><a href="#x"><rect x="0" y="0" width="10" height="10"/></a></svg>';
    const anchorRes = sanitizeOsiSvg(anchorSvg);
    expect(anchorRes.cleanSvg).toBe(
      '<svg xmlns="http://www.w3.org/2000/svg" xmlns:xlink="http://www.w3.org/1999/xlink"><g><rect x="0" y="0" width="10" height="10"></rect></g></svg>',
    );
    const textAnchorSvg =
      '<svg xmlns="http://www.w3.org/2000/svg"><text x="1" y="5"><a href="https://example.com">Label</a></text></svg>';
    const textAnchorRes = sanitizeOsiSvg(textAnchorSvg);
    expect(textAnchorRes.cleanSvg).toBe(
      '<svg xmlns="http://www.w3.org/2000/svg" xmlns:xlink="http://www.w3.org/1999/xlink"><text x="1" y="5"><tspan>Label</tspan></text></svg>',
    );
  });

  it('Loop 11 P0-PX-11-2 & P1-PX-11-6 & P2-PX-11-7: refuses effectiveDpi fallback, honors external_below, and preserves float32 OD scaling', () => {
    // 1. renderFigureSceneVectorSvg must NEVER infer FOV pixels from effectiveDpi=300
    const sceneNoCrop = FigureSceneIRSchema.parse({
      schemaVersion: 'figure-scene-ir-v1',
      figureId: 'fig_confocal',
      title: 'Confocal Scale Check',
      journalPreset: 'nature',
      widthMm: 89,
      heightMm: 65,
      targetDpi: 300,
      backgroundColorHex: '#FFFFFF',
      colorProfile: 'sRGB_IEC61966_2_1',
      editableText: true,
      losslessOnly: true,
      panels: [
        {
          panelId: 'p_conf',
          label: 'a',
          kind: 'micrograph',
          boundsMm: { xMm: 4, yMm: 10, widthMm: 81, heightMm: 50 },
          effectiveDpi: 300,
          scaleBar: {
            physicalLength: 10,
            unit: 'um',
            physicalSizeUmPerPx: 0.325,
            barHeightMm: 0.8,
            position: 'external_below',
            colorHex: '#000000',
            showLabel: true,
            fontPt: 7,
          },
          spliceMarkers: [],
          kdaTicks: [],
        },
      ],
      annotations: [],
    });

    // Without sourceCropPx OR panelSourceWidthPx, scale bar MUST be omitted (never 2.6051 mm from effectiveDpi=300!)
    const noWidthSvg = renderFigureSceneVectorSvg(sceneNoCrop);
    expect(noWidthSvg).not.toContain('scalebar-');

    // With explicit panelSourceWidthPx: 128 -> FOV = 41.6 um -> 10 um = exact 19.4712 mm across 81 mm panel!
    const exactSvg = renderFigureSceneVectorSvg(sceneNoCrop, {
      panelSourceWidthPx: { p_conf: 128 },
    });
    expect(exactSvg).toContain('width="19.4712"');
    expect(exactSvg).toContain('>10 um</text>');
    // external_below places bar y at b.yMm + b.heightMm + 1.2 = 61.2 mm (strictly below panel bottom 60 mm!)
    expect(exactSvg).toContain('y="61.2"');

    // 2. renderBlotLaneProfileSvg must scale float32 OD profiles (< 1.0) to full plot height (never squashed to max 1)
    const odSvg = renderBlotLaneProfileSvg({
      title: 'Float32 Optical Density',
      yAxisUnitLabel: 'OD',
      lanes: [
        {
          laneIndex: 1,
          label: 'OD Lane',
          rawProfile: [0.01, 0.02, 0.15, 0.02, 0.01],
        },
      ],
    });
    expect(odSvg).toContain('Locked Scale Max 0.15 OD');
    expect(odSvg).not.toContain('Locked Scale Max 1 ');
    // Peak value 0.15 should reach topY = 48 (40 header + 8 margin), NOT squashed around y = 118!
    expect(odSvg).toContain(',48 ');
  });
});
