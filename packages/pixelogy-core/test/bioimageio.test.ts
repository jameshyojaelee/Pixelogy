import { describe, expect, it } from 'vitest';
import {
  OnnxLicenseViolationError,
  SYNTHETIC_PLACEHOLDER_MODEL_SHA256S,
  parseBioImageIoRdfYaml,
  sha256Hex,
} from '../src/index.js';

const GOOD_SHA = sha256Hex('bioimageio-clean-onnx-weights-v1');

function makeRdfYaml(overrides: {
  name?: string;
  id?: string;
  license?: string;
  source?: string;
  sha256?: string;
  trainingData?: string;
  axes?: string;
} = {}): string {
  return `
format_version: 0.5.3
id: ${overrides.id ?? 'bioimageio-clean-nuclei-2d'}
name: "${overrides.name ?? 'Clean Fluorescence Nuclei 2D'}"
license: ${overrides.license ?? 'MIT'}
description: "Compact ONNX nuclear segmentation model."
tags: [nuclei, fluorescence, onnx]
training_data:
  id: "${overrides.trainingData ?? 'BBBC039 (CC0-1.0)'}"
inputs:
  - name: raw_image
    axes: ${overrides.axes ?? 'bcyx'}
    preprocessing:
      - id: zero_mean_unit_variance
      - id: scale_range
    test_tensor:
      source: https://example.org/bioimageio/test_input.npy
outputs:
  - name: probability_map
    axes: ${overrides.axes ?? 'bcyx'}
    test_tensor:
      source: https://example.org/bioimageio/test_output.npy
weights:
  onnx:
    source: ${overrides.source ?? 'https://example.org/bioimageio/model.onnx'}
    sha256: ${overrides.sha256 ?? GOOD_SHA}
`;
}

describe('BioImage.IO rdf.yaml Parser & Provenance Gate', () => {
  it('parses a clean permissive MIT BioImage.IO descriptor and stamps permissive_verified_upstream', () => {
    const res = parseBioImageIoRdfYaml(makeRdfYaml());
    expect(res.id).toBe('bioimageio-clean-nuclei-2d');
    expect(res.name).toBe('Clean Fluorescence Nuclei 2D');
    expect(res.license).toBe('MIT');
    expect(res.onnxSourceUrl).toBe('https://example.org/bioimageio/model.onnx');
    expect(res.onnxSha256).toBe(GOOD_SHA);
    expect(res.inputs).toHaveLength(1);
    expect(res.inputs[0]?.name).toBe('raw_image');
    expect(res.inputs[0]?.axes).toBe('bcyx');
    expect(res.inputs[0]?.preprocessing).toEqual(['zero_mean_unit_variance', 'scale_range']);
    expect(res.outputs).toHaveLength(1);
    expect(res.outputs[0]?.name).toBe('probability_map');
    expect(res.preprocessing).toEqual(['zero_mean_unit_variance', 'scale_range']);
    expect(res.testInputs).toEqual(['https://example.org/bioimageio/test_input.npy']);
    expect(res.testOutputs).toEqual(['https://example.org/bioimageio/test_output.npy']);
    expect(res.commercialSafe).toBe(true);
    expect(res.provenanceTier).toBe('permissive_verified_upstream');
    expect(res.validation.valid).toBe(true);
    expect(res.manifest.expectedSha256).toBe(GOOD_SHA);
    expect(res.manifest.supports2d).toBe(true);
    expect(res.manifest.supports3d).toBe(false);
  });

  it('detects 3D BioImage.IO models from Z-axis tensor declarations', () => {
    const res = parseBioImageIoRdfYaml(makeRdfYaml({ axes: 'bczyx' }));
    expect(res.manifest.supports3d).toBe(true);
    expect(res.manifest.supports2d).toBe(false);
    expect(res.manifest.tier).toBe('tier_b_gpu_ort');
  });

  it('blocks non-commercial licenses and restricted datasets by default, and allows explicit research-only opt-in', () => {
    const ncYaml = makeRdfYaml({
      name: 'Research-Only TissueNet Model',
      license: 'CC-BY-NC-4.0',
      trainingData: 'TissueNet v1.1',
    });

    // Default strict commercial-safe gate blocks it
    expect(() => parseBioImageIoRdfYaml(ncYaml)).toThrow(OnnxLicenseViolationError);
    expect(() => parseBioImageIoRdfYaml(ncYaml, { allowResearchOnlyNoncommercial: false })).toThrow(
      OnnxLicenseViolationError,
    );

    // Explicit opt-in permits it with community_bioimageio tier and commercialSafe=false
    const optIn = parseBioImageIoRdfYaml(ncYaml, { allowResearchOnlyNoncommercial: true });
    expect(optIn.provenanceTier).toBe('community_bioimageio');
    expect(optIn.commercialSafe).toBe(false);
    expect(optIn.manifest.provenanceTier).toBe('community_bioimageio');
    expect(optIn.manifest.commercialSafe).toBe(false);
    expect(optIn.validation.valid).toBe(false);
  });

  it('unconditionally blocks copyleft licenses, synthetic placeholder hashes, and insecure HTTP URLs even under research-only opt-in', () => {
    const copyleftGpl = makeRdfYaml({ license: 'GPL-3.0-only' });
    const copyleftSa = makeRdfYaml({ license: 'CC-BY-SA-4.0' });
    const badSha = makeRdfYaml({ sha256: 'not-a-sha' });
    const placeholderSha = makeRdfYaml({ sha256: SYNTHETIC_PLACEHOLDER_MODEL_SHA256S[0]! });
    const httpUrl = makeRdfYaml({ source: 'http://insecure.example.org/model.onnx' });

    for (const yaml of [copyleftGpl, copyleftSa, badSha, placeholderSha, httpUrl]) {
      expect(() => parseBioImageIoRdfYaml(yaml, { allowResearchOnlyNoncommercial: true })).toThrow(
        OnnxLicenseViolationError,
      );
    }
  });

  it('rejects empty or incomplete rdf.yaml descriptors', () => {
    expect(() => parseBioImageIoRdfYaml('')).toThrow();
    expect(() => parseBioImageIoRdfYaml('name: OnlyName\n')).toThrow(/license/i);
    expect(() => parseBioImageIoRdfYaml('name: MissingWeights\nlicense: MIT\n')).toThrow(
      /weights\.onnx/i,
    );
  });
});
