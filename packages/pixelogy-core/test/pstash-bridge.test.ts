import { describe, expect, it } from 'vitest';
import { PStashGelLadderV1, encodeZ1Handoff } from '@pixelogy/data';
import {
  assignLadderPeaks,
  detectPStashClipboardPayload,
  fitPchipLadderCalibration,
  matchPStashGelLanes,
  parsePStashGelLadder,
} from '../src/index.js';

const PSTASH_PAYLOAD: PStashGelLadderV1 = {
  protocol: 'pstash-gel-ladder-v1',
  sourceApp: 'pStash',
  sourceVersion: '1.2.0',
  handoffId: 'psg_01JX9D4K7N',
  sentAt: '2026-12-18T16:30:00Z',
  studyTitle: 'pAAV-CAG-GFP Cloning Verification Digest',
  gelConditions: {
    matrix: 'agarose',
    percentage: 1.0,
    buffer: 'TAE',
    stain: 'SYBR_Safe',
  },
  ladder: {
    presetId: 'NEB_1kb_Plus_N3200',
    name: 'NEB 1 kb Plus DNA Ladder',
    laneIndex: 1,
    bandsBp: [10000, 6000, 4000, 3000, 2000, 1500, 1000, 700, 500, 300, 100],
    brightReferenceBandsBp: [3000, 1000, 500],
  },
  matchingDefaults: {
    sizeTolerancePct: 6.0,
    minRelativePeakSnr: 3.5,
  },
  lanes: [
    { laneIndex: 1, role: 'ladder', label: '1 kb Plus' },
    {
      laneIndex: 2,
      role: 'restriction_digest',
      label: 'Clone #1 (EcoRI + NotI)',
      plasmidId: 'pST_00412',
      constructName: 'pAAV-CAG-GFP',
      enzymes: ['EcoRI-HF', 'NotI-HF'],
      topology: 'linear',
      expectedFragmentsBp: [4680, 720],
    },
    {
      laneIndex: 3,
      role: 'restriction_digest',
      label: 'Clone #2 (Partial Digest)',
      plasmidId: 'pST_00412',
      constructName: 'pAAV-CAG-GFP',
      enzymes: ['EcoRI-HF', 'NotI-HF'],
      topology: 'linear',
      expectedFragmentsBp: [4680, 720],
      expectedTotalSizeBp: 5400,
    },
    {
      laneIndex: 4,
      role: 'restriction_digest',
      label: 'Clone #3 (Missing Insert)',
      plasmidId: 'pST_00412',
      constructName: 'pAAV-CAG-GFP',
      enzymes: ['EcoRI-HF', 'NotI-HF'],
      topology: 'linear',
      expectedFragmentsBp: [4680, 720],
    },
    {
      laneIndex: 5,
      role: 'uncut_control',
      label: 'Uncut Plasmid',
      plasmidId: 'pST_00412',
      constructName: 'pAAV-CAG-GFP',
      topology: 'supercoiled_circular',
      expectedTotalSizeBp: 5400,
    },
    {
      laneIndex: 6,
      role: 'negative_control',
      label: 'H2O NTC',
      expectedFragmentsBp: [],
    },
  ],
};

// Realistic agarose gel migration: Rf roughly linear in log10(bp) with subtle sigmoidal curvature
function syntheticMigrationForBp(bp: number): number {
  const log = Math.log10(bp);
  // Maps 10,000 bp (log=4) -> 0.12, 100 bp (log=2) -> 0.90
  return 0.90 - (log - 2.0) * 0.39 + 0.012 * Math.sin((log - 2.0) * Math.PI);
}

describe('pStash Bridge (`pstash-gel-ladder-v1`): PCHIP Calibration & Digest Band Matching', () => {
  it('parses JSON, z1. URL hashes, and smart clipboard payloads', () => {
    const fromJson = parsePStashGelLadder(JSON.stringify(PSTASH_PAYLOAD));
    expect(fromJson.studyTitle).toBe(PSTASH_PAYLOAD.studyTitle);

    const z1 = encodeZ1Handoff(PSTASH_PAYLOAD);
    const fromUrl = parsePStashGelLadder(`https://pixelogy.app/#handoff=${z1}`);
    expect(fromUrl.handoffId).toBe(PSTASH_PAYLOAD.handoffId);

    expect(detectPStashClipboardPayload(JSON.stringify(PSTASH_PAYLOAD))?.handoffId).toBe('psg_01JX9D4K7N');
    expect(detectPStashClipboardPayload('unrelated clipboard text')).toBeNull();
  });

  it('fits a strictly monotonic PCHIP calibration curve with exact anchor reproduction & extrapolation flags', () => {
    const ladderPeaks = PSTASH_PAYLOAD.ladder.bandsBp.map((bp) => ({
      migrationDist: syntheticMigrationForBp(bp),
      snr: PSTASH_PAYLOAD.ladder.brightReferenceBandsBp.includes(bp) ? 40 : 18,
      intensity: PSTASH_PAYLOAD.ladder.brightReferenceBandsBp.includes(bp) ? 30000 : 12000,
    }));

    const anchors = assignLadderPeaks(PSTASH_PAYLOAD.ladder, ladderPeaks);
    const cal = fitPchipLadderCalibration(anchors);

    expect(cal.isStrictlyMonotonic).toBe(true);
    expect(cal.rSquaredLogLinear).toBeGreaterThan(0.99);

    // Every anchor interpolates exact known bp with < 0.01% error
    for (const anchor of anchors) {
      const pred = cal.predictBp(anchor.migrationDist);
      expect(pred.extrapolated).toBe(false);
      expect(Math.abs(pred.sizeBp - anchor.sizeBp) / anchor.sizeBp).toBeLessThan(1e-4);
    }

    // Strict monotonicity across 200 dense samples (zero cubic spline oscillation/overshoot)
    let prevBp = Infinity;
    for (let i = 0; i <= 200; i += 1) {
      const dist = cal.minMigration + ((cal.maxMigration - cal.minMigration) * i) / 200;
      const bp = cal.predictBp(dist).sizeBp;
      expect(bp).toBeLessThan(prevBp);
      prevBp = bp;
    }

    // Extrapolation flag outside ladder bounds
    expect(cal.predictBp(cal.minMigration - 0.05).extrapolated).toBe(true);
    expect(cal.predictBp(cal.maxMigration + 0.05).extrapolated).toBe(true);

    // Inverse lookup predictMigrationDist roundtrips predictBp
    const targetDist = cal.predictMigrationDist(4680);
    expect(targetDist.extrapolated).toBe(false);
    expect(cal.predictBp(targetDist.migrationDist).sizeBp).toBeCloseTo(4680, 1);
  });

  it('classifies MATCH_OK, Likely Partial Digest, MISSING_BAND, SUPERCOILED_SHIFT_EXPECTED, and NTC_CONTAMINATION', () => {
    const anchors = PSTASH_PAYLOAD.ladder.bandsBp.map((bp) => ({
      migrationDist: syntheticMigrationForBp(bp),
      sizeBp: bp,
    }));
    const cal = fitPchipLadderCalibration(anchors);

    const summary = matchPStashGelLanes(PSTASH_PAYLOAD, cal, [
      {
        laneIndex: 1,
        peaks: anchors.map((a) => ({ migrationDist: a.migrationDist, snr: 20 })),
      },
      // Lane 2: Exact match (4680 bp + 720 bp with realistic +1.5% measurement jitter)
      {
        laneIndex: 2,
        peaks: [
          { migrationDist: cal.predictMigrationDist(4730).migrationDist, snr: 25 },
          { migrationDist: cal.predictMigrationDist(731).migrationDist, snr: 14 },
        ],
      },
      // Lane 3: Partial digest (4680 + 720 + uncut linear 5400 = 4680 + 720!)
      {
        laneIndex: 3,
        peaks: [
          { migrationDist: cal.predictMigrationDist(5420).migrationDist, snr: 18 },
          { migrationDist: cal.predictMigrationDist(4670).migrationDist, snr: 22 },
          { migrationDist: cal.predictMigrationDist(718).migrationDist, snr: 12 },
        ],
      },
      // Lane 4: Missing 720 bp insert band (only 4680 bp backbone present; sub-SNR noise ignored)
      {
        laneIndex: 4,
        peaks: [
          { migrationDist: cal.predictMigrationDist(4690).migrationDist, snr: 24 },
          { migrationDist: cal.predictMigrationDist(720).migrationDist, snr: 1.8 }, // below 3.5 SNR
        ],
      },
      // Lane 5: Supercoiled uncut plasmid running faster (~3700 bp apparent vs 5400 bp linear)
      {
        laneIndex: 5,
        peaks: [{ migrationDist: cal.predictMigrationDist(3700).migrationDist, snr: 30 }],
      },
      // Lane 6: Contaminated H2O NTC with unexpected 760 bp amplicon band
      {
        laneIndex: 6,
        peaks: [{ migrationDist: cal.predictMigrationDist(760).migrationDist, snr: 11.2 }],
      },
    ]);

    const byLane = Object.fromEntries(summary.laneResults.map((r) => [r.laneIndex, r]));

    expect(byLane[2]!.primaryStatus).toBe('MATCH_OK');
    expect(byLane[2]!.bands[0]!.callout).toContain('exp 4680 bp');

    expect(byLane[3]!.primaryStatus).toBe('PARTIAL_DIGEST');
    expect(byLane[3]!.flags[0]!.label).toBe('Likely Partial Digest');
    expect(byLane[3]!.flags[0]!.constituentFragmentsBp).toEqual([4680, 720]);

    expect(byLane[4]!.primaryStatus).toBe('MISSING_BAND');
    expect(byLane[4]!.missingFragmentsBp).toEqual([720]);

    expect(byLane[5]!.primaryStatus).toBe('SUPERCOILED_SHIFT_EXPECTED');

    expect(byLane[6]!.primaryStatus).toBe('NTC_CONTAMINATION');
    expect(summary.hasNtcContamination).toBe(true);
    expect(summary.hasPartialDigest).toBe(true);
    expect(summary.hasMissingBands).toBe(true);
    expect(summary.allLanesPassed).toBe(false);

    // Clean NTC + unexpected non-partial extra band check
    const cleanNtcSummary = matchPStashGelLanes(PSTASH_PAYLOAD, cal, [
      { laneIndex: 1, peaks: anchors.map((a) => ({ migrationDist: a.migrationDist, snr: 20 })) },
      {
        laneIndex: 2,
        peaks: [
          { migrationDist: cal.predictMigrationDist(4680).migrationDist, snr: 25 },
          { migrationDist: cal.predictMigrationDist(720).migrationDist, snr: 16 },
          { migrationDist: cal.predictMigrationDist(1900).migrationDist, snr: 12 }, // unexpected non-sum
        ],
      },
      { laneIndex: 3, peaks: [{ migrationDist: cal.predictMigrationDist(4680).migrationDist, snr: 20 }, { migrationDist: cal.predictMigrationDist(720).migrationDist, snr: 14 }] },
      { laneIndex: 4, peaks: [{ migrationDist: cal.predictMigrationDist(4680).migrationDist, snr: 20 }, { migrationDist: cal.predictMigrationDist(720).migrationDist, snr: 14 }] },
      { laneIndex: 5, peaks: [{ migrationDist: cal.predictMigrationDist(3650).migrationDist, snr: 22 }] },
      { laneIndex: 6, peaks: [] }, // clean NTC
    ]);
    const cleanByLane = Object.fromEntries(cleanNtcSummary.laneResults.map((r) => [r.laneIndex, r]));
    expect(cleanByLane[2]!.primaryStatus).toBe('UNEXPECTED_BAND');
    expect(cleanByLane[6]!.primaryStatus).toBe('MATCH_OK');
    expect(cleanNtcSummary.hasNtcContamination).toBe(false);
  });

  it('blocks z1. decompression bombs, guards flat/non-monotonic PCHIP curves, prevents empty-fragment partial-digest Infinity, and aligns URL/JSON detection', () => {
    // 1. z1. decompression bomb (~10.5 MB inflated from ~14 KB compressed) rejected immediately
    const bomb = encodeZ1Handoff(' '.repeat(10 * 1024 * 1024), 1024 * 1024);
    expect(() => parsePStashGelLadder(bomb)).toThrow(RangeError);
    expect(detectPStashClipboardPayload(bomb)).toBeNull();

    // 2. PCHIP predictMigrationDist never returns Infinity/NaN on flat endpoints and handles ascending ladders
    const flatCal = fitPchipLadderCalibration([
      { migrationDist: 0.1, sizeBp: 1000 },
      { migrationDist: 0.2, sizeBp: 1000 },
      { migrationDist: 0.8, sizeBp: 200 },
    ]);
    const flatPred = flatCal.predictMigrationDist(1500);
    expect(Number.isFinite(flatPred.migrationDist)).toBe(true);
    expect(flatPred.extrapolated).toBe(true);

    const ascCal = fitPchipLadderCalibration([
      { migrationDist: 0.1, sizeBp: 200 },
      { migrationDist: 0.5, sizeBp: 1000 },
      { migrationDist: 0.9, sizeBp: 5000 },
    ]);
    const ascPred = ascCal.predictMigrationDist(1000);
    expect(ascPred.migrationDist).toBeCloseTo(0.5, 4);
    expect(ascPred.extrapolated).toBe(false);

    // 3. Lane with expectedTotalSizeBp=3000 and omitted/single-fragment expectedFragmentsBp must NOT emit PARTIAL_DIGEST with expectedBp=0/Infinity
    const cal = fitPchipLadderCalibration([
      { migrationDist: 0.1, sizeBp: 10000 },
      { migrationDist: 0.35, sizeBp: 3000 },
      { migrationDist: 0.65, sizeBp: 1000 },
      { migrationDist: 0.9, sizeBp: 250 },
    ]);
    const singleFragPayload = {
      ...PSTASH_PAYLOAD,
      lanes: [
        PSTASH_PAYLOAD.lanes[0]!,
        {
          laneIndex: 2,
          role: 'sample' as const,
          label: 'NoFragmentsSpecified',
          expectedTotalSizeBp: 3000,
        },
        {
          laneIndex: 3,
          role: 'restriction_digest' as const,
          label: 'SingleCut',
          expectedTotalSizeBp: 3000,
          expectedFragmentsBp: [3000],
        },
      ],
    };
    const matchRes = matchPStashGelLanes(singleFragPayload, cal, [
      { laneIndex: 1, peaks: [] },
      { laneIndex: 2, peaks: [{ migrationDist: cal.predictMigrationDist(3000).migrationDist, snr: 18 }] },
      {
        laneIndex: 3,
        peaks: [
          { migrationDist: cal.predictMigrationDist(3000).migrationDist, snr: 20 },
          { migrationDist: cal.predictMigrationDist(3010).migrationDist, snr: 15 },
        ],
      },
    ]);
    for (const lr of matchRes.laneResults) {
      for (const fl of lr.flags) {
        expect(fl.code).not.toBe('PARTIAL_DIGEST');
        if (fl.errorPct !== undefined) {
          expect(Number.isFinite(fl.errorPct)).toBe(true);
        }
      }
    }

    // 4. Query-param ?handoff=z1... detected on clipboard, and JSON containing "handoff=z1.abc" parses as JSON
    const z1 = encodeZ1Handoff(PSTASH_PAYLOAD);
    const queryDetected = detectPStashClipboardPayload(`https://pixelogy.app/?handoff=${z1}`);
    expect(queryDetected?.handoffId).toBe(PSTASH_PAYLOAD.handoffId);

    const jsonWithHandoffText = JSON.stringify({
      ...PSTASH_PAYLOAD,
      studyTitle: 'See handoff=z1.notactuallycompressed for notes',
    });
    const parsedJson = parsePStashGelLadder(jsonWithHandoffText);
    expect(parsedJson.studyTitle).toContain('handoff=z1.notactuallycompressed');

    // 5. Multi-chunk streaming z1 payload (>10 KB compressed, >64 KB inflated) roundtrips without Inflate buffer-reuse corruption
    const manyLanes = Array.from({ length: 420 }, (_, i) => ({
      laneIndex: i + 1,
      role: i === 0 ? ('ladder' as const) : ('restriction_digest' as const),
      label: `Clone_${i}_${Math.sin(i * 12.9898).toFixed(8)}`,
      constructName: `pConstruct_${i}_${(i * 2654435761) >>> 0}`,
      enzymes: ['EcoRI-HF', 'NotI-HF'],
      topology: 'linear' as const,
      expectedFragmentsBp: [4680 + (i % 97), 720 + (i % 31)],
    }));
    const multiChunkPayload: PStashGelLadderV1 = {
      ...PSTASH_PAYLOAD,
      studyTitle: 'Multi-Chunk Inflate Buffer Safety Check',
      lanes: manyLanes,
    };
    const multiZ1 = encodeZ1Handoff(multiChunkPayload, 128 * 1024);
    expect(multiZ1.length).toBeGreaterThan(8192);
    const parsedMulti = parsePStashGelLadder(multiZ1);
    expect(parsedMulti.lanes).toHaveLength(420);
    expect(parsedMulti.lanes[419]!.label).toBe(manyLanes[419]!.label);

    // Truncated z1 stream is rejected cleanly
    expect(() => parsePStashGelLadder(multiZ1.slice(0, 64))).toThrow();
  });

  it('uses bright-reference / top-aligned prefix matching with diagnosticNote, flags empty uncut_control as MISSING_BAND, and rejects invalid z1 base64url', () => {
    // 1. Fewer peaks than ladder bands: top-aligned contiguous prefix with diagnosticNote
    const fewerPeaks = [0.12, 0.20, 0.27, 0.32].map((migrationDist) => ({ migrationDist, snr: 20 }));
    const prefixAnchors = assignLadderPeaks(PSTASH_PAYLOAD.ladder, fewerPeaks);
    expect(prefixAnchors.map((a) => a.sizeBp)).toEqual([10000, 6000, 4000, 3000]);
    expect(prefixAnchors[0]!.diagnosticNote).toMatch(/top-aligned contiguous prefix/i);

    // Bright-reference-anchored contiguous slice when intensity identifies bright reference bands (3000, 1000)
    const brightSlicePeaks = [
      { migrationDist: 0.30, snr: 20, intensity: 30000 }, // 3000 bp (bright)
      { migrationDist: 0.38, snr: 15, intensity: 10000 }, // 2000 bp
      { migrationDist: 0.45, snr: 15, intensity: 10000 }, // 1500 bp
      { migrationDist: 0.52, snr: 22, intensity: 32000 }, // 1000 bp (bright)
    ];
    const brightAnchored = assignLadderPeaks(PSTASH_PAYLOAD.ladder, brightSlicePeaks);
    expect(brightAnchored.map((a) => a.sizeBp)).toEqual([3000, 2000, 1500, 1000]);
    expect(brightAnchored[0]!.diagnosticNote).toMatch(/brightReferenceBandsBp/i);

    // 2. uncut_control with 0 peaks flags MISSING_BAND
    const cal = fitPchipLadderCalibration(
      PSTASH_PAYLOAD.ladder.bandsBp.map((bp) => ({ migrationDist: syntheticMigrationForBp(bp), sizeBp: bp })),
    );
    const missingUncut = matchPStashGelLanes(PSTASH_PAYLOAD, cal, [
      { laneIndex: 1, peaks: [] },
      { laneIndex: 2, peaks: [{ migrationDist: cal.predictMigrationDist(4680).migrationDist, snr: 20 }, { migrationDist: cal.predictMigrationDist(720).migrationDist, snr: 20 }] },
      { laneIndex: 3, peaks: [{ migrationDist: cal.predictMigrationDist(4680).migrationDist, snr: 20 }, { migrationDist: cal.predictMigrationDist(720).migrationDist, snr: 20 }] },
      { laneIndex: 4, peaks: [{ migrationDist: cal.predictMigrationDist(4680).migrationDist, snr: 20 }, { migrationDist: cal.predictMigrationDist(720).migrationDist, snr: 20 }] },
      { laneIndex: 5, peaks: [] }, // empty uncut_control!
      { laneIndex: 6, peaks: [] },
    ]);
    const lane5 = missingUncut.laneResults.find((l) => l.laneIndex === 5)!;
    expect(lane5.primaryStatus).toBe('MISSING_BAND');
    expect(lane5.flags[0]!.code).toBe('MISSING_BAND');
    expect(missingUncut.hasMissingBands).toBe(true);
    expect(missingUncut.allLanesPassed).toBe(false);

    // 3. Invalid base64url chars in z1. rejected
    expect(() => parsePStashGelLadder('z1.bad+chars/here==')).toThrow(/non-base64url/i);
  });
});
