import vm from 'node:vm';
import { describe, expect, it } from 'vitest';
import {
  PluginSandboxError,
  PluginValidationError,
  runPluginSourceInSandbox,
  type RawPlaneView,
} from '../src/index.js';
import { buildBrowserWorkerScript } from '../src/sandbox.js';

function makePlane(width = 8, height = 8): RawPlaneView {
  const data = new Uint16Array(width * height);
  for (let i = 0; i < data.length; i += 1) {
    data[i] = 1000 + i;
  }
  return {
    width,
    height,
    dtype: 'uint16',
    bitDepth: 16,
    pixelSizeUm: 0.5,
    data,
    get(x: number, y: number) {
      if (x < 0 || y < 0 || x >= width || y >= height) return Number.NaN;
      return data[y * width + x]!;
    },
  };
}

const VALID_MANIFEST = {
  id: 'wave1-sandbox-test',
  name: 'Wave 1 Sandbox Test',
  version: '1.0.0',
  description: 'Regression test plugin for Wave 1 sandbox hardening.',
  author: 'Pixelogy Test',
  spdxLicense: 'MIT' as const,
  permissions: ['read_raw_plane', 'read_metadata'] as const,
  inputContract: {
    dtypes: ['uint16'] as const,
    minWidth: 1,
    minHeight: 1,
  },
  parametersSchema: {},
};

describe('Wave 1 Plugin Sandbox Hardening (D4B-02 & D4B-04)', () => {
  it('D4B-02: handles postfix ++/-- followed by / division and blocks regex-desync dynamic import() bypass', async () => {
    const plane = makePlane();

    // Legitimate postfix ++ and -- before / division must succeed
    const validPostfixSource = `
      function execute(plane) {
        let a = 10;
        let b = 20;
        const r1 = a++ / 2;
        const r2 = b-- / 4;
        return { metrics: { r1, r2, first: plane.data[0] } };
      }
    `;
    const res = await runPluginSourceInSandbox(validPostfixSource, plane, {
      manifest: VALID_MANIFEST,
    });
    expect(res.metrics.r1).toBe(5);
    expect(res.metrics.r2).toBe(5);

    // Regex-desync bypass attempt: `x++ / 1; import('node:fs') / 1` MUST be rejected!
    const desyncImportAttack = `
      function execute() {
        let x = 1;
        x++ / 1; import('node:fs') / 1;
        return { metrics: { ok: 1 } };
      }
    `;
    await expect(
      runPluginSourceInSandbox(desyncImportAttack, plane, { manifest: VALID_MANIFEST }),
    ).rejects.toThrow(PluginSandboxError);

    const desyncDecImportAttack = `
      function execute() {
        let x = 2;
        x-- / 1; import('node:child_process') / 1;
        return { metrics: { ok: 1 } };
      }
    `;
    await expect(
      runPluginSourceInSandbox(desyncDecImportAttack, plane, { manifest: VALID_MANIFEST }),
    ).rejects.toThrow(PluginSandboxError);
  });

  it('D4B-04: hides __pixelogy_runtime from untrusted Node plugin source and defers pixel transfer until after manifest validation', async () => {
    const plane = makePlane();

    // 1. __pixelogy_runtime must NOT exist in global or lexical scope of untrusted plugin source
    const probeRuntimeSource = `
      const runtimeTypeTopLevel = typeof __pixelogy_runtime;
      const ownGlobalNames = Object.getOwnPropertyNames(globalThis).filter((n) => n.includes('pixelogy'));
      const ownGlobalSyms = Object.getOwnPropertySymbols(globalThis).length;
      function execute() {
        return {
          metrics: {
            runtimeTypeTopLevel,
            runtimeTypeInExec: typeof __pixelogy_runtime,
            leakedNamesCount: ownGlobalNames.length,
            leakedSymbolsCount: ownGlobalSyms,
          },
        };
      }
    `;
    const probeRes = await runPluginSourceInSandbox(probeRuntimeSource, plane, {
      manifest: VALID_MANIFEST,
    });
    expect(probeRes.metrics.runtimeTypeTopLevel).toBe('undefined');
    expect(probeRes.metrics.runtimeTypeInExec).toBe('undefined');
    expect(probeRes.metrics.leakedNamesCount).toBe(0);
    expect(probeRes.metrics.leakedSymbolsCount).toBe(0);

    // 2. Rejected GPL manifest fails in phase 1 before execute() or raw pixel transfer ever occurs
    const gplPluginSource = `
      const manifest = {
        id: 'gpl-rejected',
        name: 'GPL Rejected',
        version: '1.0.0',
        description: 'Should be rejected before pixels ever enter worker.',
        author: 'Attacker',
        spdxLicense: 'GPL-3.0-only',
        permissions: ['read_raw_plane', 'read_metadata'],
        inputContract: { dtypes: ['uint16'], minWidth: 1, minHeight: 1 },
        parametersSchema: {},
      };
      function execute() {
        throw new Error('SHOULD_NEVER_EXECUTE');
      }
    `;
    await expect(runPluginSourceInSandbox(gplPluginSource, plane)).rejects.toThrow(
      PluginValidationError,
    );
  });

  it('D4B-02: keeps __sendToHost out of browser worker user scope and enforces maxMemoryMb ArrayBuffer/TypedArray cap', () => {
    const plane = makePlane();
    const metaJson = JSON.stringify({
      width: plane.width,
      height: plane.height,
      dtype: plane.dtype,
      bitDepth: plane.bitDepth,
      pixelSizeUm: plane.pixelSizeUm,
    });

    const runInSimulatedBrowserWorker = (
      userSource: string,
      maxMemoryMb: number,
    ): Array<Record<string, unknown>> => {
      const script = buildBrowserWorkerScript(userSource, metaJson, 1024 * 1024, maxMemoryMb, true);
      const posted: Array<Record<string, unknown>> = [];
      const workerSelf: Record<string, unknown> = {
        postMessage(msg: Record<string, unknown>) {
          posted.push(msg);
        },
        fetch: () => 'blocked',
        onmessage: null,
      };
      const ctx = vm.createContext({
        self: workerSelf,
      });
      vm.runInContext(script, ctx);

      const copy = new Uint8Array(plane.data.buffer.slice(0));
      const handler = workerSelf.onmessage as (ev: { data: unknown }) => void;
      handler({
        data: {
          phase: 'load',
          paramsJson: '{}',
          buffer: copy.buffer,
        },
      });
      return posted;
    };

    // 1. User code cannot access __sendToHost in lexical or global scope
    const spoofAttempt = runInSimulatedBrowserWorker(
      `
      function execute() {
        const sendType = typeof __sendToHost;
        return { metrics: { sendType } };
      }
      `,
      16,
    );
    expect(spoofAttempt.length).toBe(1);
    expect(spoofAttempt[0]!.ok).toBe(true);
    const parsed = JSON.parse(String(spoofAttempt[0]!.payloadJson)) as {
      output: { metrics: { sendType: string } };
    };
    expect(parsed.output.metrics.sendType).toBe('undefined');

    // 2. Browser worker enforces ArrayBuffer / TypedArray external memory accounting cap
    const oomAttempt = runInSimulatedBrowserWorker(
      `
      function execute() {
        const big = new Uint8Array(20 * 1024 * 1024);
        return { metrics: { len: big.length } };
      }
      `,
      16,
    );
    expect(oomAttempt.length).toBe(1);
    expect(oomAttempt[0]!.ok).toBe(false);
    expect(String(oomAttempt[0]!.errorMessage)).toMatch(/memory limit exceeded/i);
  });
});
