import { execFileSync } from 'node:child_process';
import fs from 'node:fs';
import http from 'node:http';
import os from 'node:os';
import path from 'node:path';
import { BIOSUITE_PORTS, DesktopRuntimeFileSchema } from '@pixelogy/data';

export interface BinaryProbeResult {
  name: string;
  installed: boolean;
  path: string | null;
  version: string | null;
}

export interface BridgeProbeResult {
  service: string;
  port: number;
  runtimePath: string;
  reachable: boolean;
  pidAlive: boolean;
  pid?: number;
  bridgeMode?: string;
  mcpHttpUrl?: string | null;
  httpBaseUrl?: string;
  permissionsSecure: boolean;
  reason?: string;
}

export interface DoctorReport {
  ok: boolean;
  bridge: BridgeProbeResult;
  siblingBridges: {
    sigcurve: BridgeProbeResult;
    flowcyto: BridgeProbeResult;
  };
  bioformats2raw: BinaryProbeResult;
  personalAiClis: Record<'claude' | 'codex' | 'gemini' | 'ollama', BinaryProbeResult>;
  mcpTokenPresent: boolean;
  mcpTokenPermissionsSecure: boolean;
}

export interface DoctorDependencies {
  homeDir?: string;
  pixelogyHomeDir?: string;
  probeBinary?: (name: string) => BinaryProbeResult;
  probeHttpHealth?: (url: string, port: number) => Promise<boolean>;
}

export function defaultProbeBinary(name: string): BinaryProbeResult {
  const cmd = process.platform === 'win32' ? 'where' : 'which';
  try {
    const out = execFileSync(cmd, [name], {
      encoding: 'utf8',
      stdio: ['ignore', 'pipe', 'ignore'],
      timeout: 1500,
    }).trim();
    const binPath = out.split(/\r?\n/)[0]?.trim() || null;
    if (!binPath) {
      return { name, installed: false, path: null, version: null };
    }
    let version: string | null = null;
    try {
      const vOut = execFileSync(binPath, ['--version'], {
        encoding: 'utf8',
        stdio: ['ignore', 'pipe', 'pipe'],
        timeout: 1500,
      }).trim();
      version = vOut.split(/\r?\n/)[0]?.slice(0, 120) ?? null;
    } catch {
      version = null;
    }
    return { name, installed: true, path: binPath, version };
  } catch {
    return { name, installed: false, path: null, version: null };
  }
}

export function defaultProbeHttpHealth(urlStr: string, port: number): Promise<boolean> {
  return new Promise((resolve) => {
    const req = http.get(
      urlStr,
      {
        host: '127.0.0.1',
        port,
        path: '/health',
        headers: { Host: `127.0.0.1:${port}` },
        timeout: 800,
      },
      (res) => {
        res.resume();
        resolve((res.statusCode ?? 500) >= 200 && (res.statusCode ?? 500) < 300);
      },
    );
    req.on('error', () => resolve(false));
    req.on('timeout', () => {
      req.destroy();
      resolve(false);
    });
  });
}

function isPosixModeOwnerOnly(filePath: string): boolean {
  if (process.platform === 'win32' || !fs.existsSync(filePath)) {
    return true;
  }
  const mode = fs.statSync(filePath).mode & 0o077;
  return mode === 0;
}

export async function probeRuntimeBridge(params: {
  service: string;
  defaultPort: number;
  runtimePath: string;
  probeHealth?: (url: string, port: number) => Promise<boolean>;
}): Promise<BridgeProbeResult> {
  if (!fs.existsSync(params.runtimePath)) {
    return {
      service: params.service,
      port: params.defaultPort,
      runtimePath: params.runtimePath,
      reachable: false,
      pidAlive: false,
      permissionsSecure: true,
      reason: 'desktop-runtime.json not found (desktop/MCP HTTP bridge not running)',
    };
  }

  const permissionsSecure = isPosixModeOwnerOnly(params.runtimePath);
  if (!permissionsSecure) {
    return {
      service: params.service,
      port: params.defaultPort,
      runtimePath: params.runtimePath,
      reachable: false,
      pidAlive: false,
      permissionsSecure: false,
      reason: 'Insecure permissions on desktop-runtime.json (must be 0600 owner-only)',
    };
  }

  try {
    const rawJson = JSON.parse(fs.readFileSync(params.runtimePath, 'utf8')) as Record<
      string,
      unknown
    >;
    let pid: number;
    let bridgeMode = typeof rawJson.bridgeMode === 'string' ? rawJson.bridgeMode : 'mcp_http';
    let mcpHttpUrl: string | null | undefined;
    let httpBaseUrl: string | undefined =
      typeof rawJson.httpBaseUrl === 'string' ? rawJson.httpBaseUrl : undefined;
    let portUrlSource = '';

    if (bridgeMode === 'desktop_ai_cli_only' && rawJson.mcpHttpUrl == null) {
      if (typeof rawJson.pid !== 'number' || !Number.isInteger(rawJson.pid) || rawJson.pid <= 0) {
        throw new Error('Missing valid positive pid in desktop-runtime.json');
      }
      pid = rawJson.pid;
      mcpHttpUrl = null;
      portUrlSource =
        httpBaseUrl ??
        (typeof rawJson.wsUrl === 'string' ? rawJson.wsUrl : '');
    } else {
      const parsed = DesktopRuntimeFileSchema.parse(rawJson);
      pid = parsed.pid;
      mcpHttpUrl = parsed.mcpHttpUrl;
      portUrlSource = parsed.mcpHttpUrl ?? parsed.wsUrl;
    }

    let pidAlive = false;
    try {
      process.kill(pid, 0);
      pidAlive = true;
    } catch {
      pidAlive = false;
    }

    const portMatch = /:(\d+)(?:\/|$)/.exec(portUrlSource);
    const activePort = portMatch?.[1] ? Number.parseInt(portMatch[1], 10) : params.defaultPort;

    let reachable = pidAlive;
    if (pidAlive && params.service === 'pixelogy') {
      const checkFn = params.probeHealth ?? defaultProbeHttpHealth;
      reachable = await checkFn(`http://127.0.0.1:${activePort}/health`, activePort);
    }

    return {
      service: params.service,
      port: activePort,
      runtimePath: params.runtimePath,
      reachable,
      pidAlive,
      pid,
      bridgeMode,
      mcpHttpUrl,
      ...(httpBaseUrl ? { httpBaseUrl } : {}),
      permissionsSecure,
      ...(reachable ? {} : { reason: pidAlive ? 'HTTP /health probe failed' : 'Stale PID in desktop-runtime.json' }),
    };
  } catch (err) {
    return {
      service: params.service,
      port: params.defaultPort,
      runtimePath: params.runtimePath,
      reachable: false,
      pidAlive: false,
      permissionsSecure,
      reason: `Malformed runtime file: ${err instanceof Error ? err.message : String(err)}`,
    };
  }
}

export async function runDoctorDiagnostics(deps?: DoctorDependencies): Promise<DoctorReport> {
  const homeDir = path.resolve(deps?.homeDir ?? os.homedir());
  const pixelogyHome = path.resolve(deps?.pixelogyHomeDir ?? path.join(homeDir, '.pixelogy'));
  const probeBin = deps?.probeBinary ?? defaultProbeBinary;

  const bridge = await probeRuntimeBridge({
    service: 'pixelogy',
    defaultPort: BIOSUITE_PORTS.pixelogy,
    runtimePath: path.join(pixelogyHome, 'desktop-runtime.json'),
    probeHealth: deps?.probeHttpHealth,
  });

  const sigcurve = await probeRuntimeBridge({
    service: 'sigcurve',
    defaultPort: BIOSUITE_PORTS.sigcurve,
    runtimePath: path.join(homeDir, '.sigcurve', 'desktop-runtime.json'),
  });

  const flowcyto = await probeRuntimeBridge({
    service: 'flowcyto',
    defaultPort: BIOSUITE_PORTS.flowcyto,
    runtimePath: path.join(homeDir, '.flowcyto', 'desktop-runtime.json'),
  });

  const bioformats2raw = probeBin('bioformats2raw');
  const personalAiClis = {
    claude: probeBin('claude'),
    codex: probeBin('codex'),
    gemini: probeBin('gemini'),
    ollama: probeBin('ollama'),
  };

  const tokenPath = path.join(pixelogyHome, 'mcp-token');
  const mcpTokenPresent = fs.existsSync(tokenPath);
  const mcpTokenPermissionsSecure = isPosixModeOwnerOnly(tokenPath);

  return {
    ok: bridge.permissionsSecure && mcpTokenPermissionsSecure,
    bridge,
    siblingBridges: { sigcurve, flowcyto },
    bioformats2raw,
    personalAiClis,
    mcpTokenPresent,
    mcpTokenPermissionsSecure,
  };
}
