import fs from 'node:fs';
import os from 'node:os';
import path from 'node:path';
import { afterEach, describe, expect, it } from 'vitest';
import {
  installAgentHosts,
  quoteShellArg,
} from '../src/agent-installer.js';
import { EXIT_CODES, mergeCodexTomlMcpServer, runCli, validateTomlStructure } from '../src/index.js';

const tempDirs: string[] = [];

function makeTempDir(prefix = 'pixelogy-w1-cli-'): string {
  const dir = fs.mkdtempSync(path.join(os.tmpdir(), prefix));
  tempDirs.push(dir);
  return dir;
}

afterEach(() => {
  while (tempDirs.length > 0) {
    fs.rmSync(tempDirs.pop()!, { recursive: true, force: true });
  }
});

describe('Wave 1 CLI Installer, Shell Quoting & TOML Hardening (D4B-01, D4B-05, D4B-11)', () => {
  it('D4B-01: defaults cloud hosts to metrics_only_redaction while keeping Ollama on airgapped_local_only', async () => {
    const home = makeTempDir('px-w1-home-');
    const proj = makeTempDir('px-w1-proj-');

    const res = installAgentHosts({
      host: 'all',
      scope: 'user',
      dryRun: true,
      homeDir: home,
      cwd: proj,
      platform: 'darwin',
      env: {},
    });

    expect(res.privacyTier).toBe('metrics_only_redaction');

    const claudeCode = res.actions.find((a) => a.host === 'claude-code')!;
    const claudeJson = JSON.parse(claudeCode.previewContent!) as {
      mcpServers: { pixelogy: { env?: Record<string, string> } };
    };
    expect(claudeJson.mcpServers.pixelogy.env?.PIXELOGY_PRIVACY_MODE).toBe(
      'metrics_only_redaction',
    );

    const chatgpt = res.actions.find((a) => a.host === 'chatgpt')!;
    const chatgptCard = JSON.parse(chatgpt.previewContent!) as {
      privacyTier: string;
      startCommand: string;
    };
    expect(chatgptCard.privacyTier).toBe('metrics_only_redaction');
    expect(chatgptCard.startCommand).toContain('--privacy metrics_only');

    const ollama = res.actions.find((a) => a.host === 'ollama')!;
    const ollamaCfg = JSON.parse(ollama.previewContent!) as {
      mcpServer: { args: string[]; env: Record<string, string> };
    };
    expect(ollamaCfg.mcpServer.env.PIXELOGY_PRIVACY_MODE).toBe('airgapped_local_only');
    expect(ollamaCfg.mcpServer.args).toContain('airgapped');

    // CLI invocation without --privacy also defaults to metrics_only_redaction for cloud hosts
    const cliDry = await runCli(['install-agent', '--host', 'claude-code', '--dry-run', '--json'], {
      homeDir: home,
      cwd: proj,
      env: {},
    });
    expect(cliDry.exitCode).toBe(EXIT_CODES.OK);
    expect((cliDry.envelope.data as { privacyTier: string }).privacyTier).toBe(
      'metrics_only_redaction',
    );
  });

  it('D4B-05: safely single-quotes ChatGPT startCommand on POSIX and double-quotes safely on win32', () => {
    const home = makeTempDir('px-w1-gpt-home-');
    const trickyVault = path.join(home, "lab's $(whoami) `id` vault");
    fs.mkdirSync(trickyVault, { recursive: true });

    const posixRes = installAgentHosts({
      host: 'chatgpt',
      scope: 'user',
      dryRun: true,
      homeDir: home,
      cwd: home,
      workspaceRoot: trickyVault,
      command: "/opt/my lab's/pixelogy",
      platform: 'linux',
      env: {},
    });
    const posixCard = posixRes.actions[0]!.connectorCard as { startCommand: string };
    expect(posixCard.startCommand).toContain("'/opt/my lab'\\''s/pixelogy'");
    expect(posixCard.startCommand).toContain("'mcp' 'http'");
    expect(posixCard.startCommand).toContain(
      `--workspace-root '${trickyVault.replace(/'/g, "'\\''")}'`,
    );

    // Windows quoting escapes embedded quotes and %VAR% expansions
    expect(quoteShellArg('C:\\Users\\Dr "A"\\%TEMP%\\vault', 'win32')).toBe(
      '"C:\\Users\\Dr \\"A\\"\\%%TEMP%%\\vault"',
    );
  });

  it('D4B-11: enforces separator-safe CODEX_HOME/APPDATA containment, rejects forbidden roots, quotes TOML keys, and strips inline env table keys', () => {
    const base = makeTempDir('px-w1-d4b11-');
    const home = path.join(base, 'alice');
    const siblingPrefixDir = path.join(base, 'alice2');
    fs.mkdirSync(home, { recursive: true });
    fs.mkdirSync(siblingPrefixDir, { recursive: true });

    // Forbidden CODEX_HOME roots rejected
    for (const badCodexHome of ['/', '/etc', os.tmpdir(), path.join(home, '.ssh')]) {
      expect(() =>
        installAgentHosts({
          host: 'codex',
          scope: 'user',
          dryRun: true,
          homeDir: home,
          cwd: home,
          env: { CODEX_HOME: badCodexHome },
        }),
      ).toThrow(/FORBIDDEN_CONFIG_ROOT/);
    }

    // Forbidden APPDATA root rejected on win32
    expect(() =>
      installAgentHosts({
        host: 'claude-desktop',
        scope: 'user',
        dryRun: true,
        homeDir: home,
        cwd: home,
        platform: 'win32',
        env: { APPDATA: '/etc' },
      }),
    ).toThrow(/FORBIDDEN_CONFIG_ROOT/);

    // Separator-safe containment: /.../alice2 is NOT treated as inside /.../alice
    const siblingRes = installAgentHosts({
      host: 'codex',
      scope: 'user',
      dryRun: true,
      homeDir: home,
      cwd: home,
      env: { CODEX_HOME: siblingPrefixDir },
    });
    expect(siblingRes.actions[0]!.configPath).toBe(path.join(siblingPrefixDir, 'config.toml'));

    // TOML key validation & quoting
    expect(() =>
      mergeCodexTomlMcpServer('', 'bad\nkey', { command: 'pixelogy', args: [] }),
    ).toThrow(/control character/i);
    expect(() =>
      mergeCodexTomlMcpServer('', 'pixelogy', {
        command: 'pixelogy',
        args: [],
        env: { 'BAD\x00KEY': '1' },
      }),
    ).toThrow(/control character/i);

    const quotedMerged = mergeCodexTomlMcpServer('', 'my.server', {
      command: 'pixelogy',
      args: ['mcp', 'stdio'],
      env: { 'custom.key': 'val' },
    });
    expect(quotedMerged).toContain('[mcp_servers."my.server"]');
    expect(quotedMerged).toContain('[mcp_servers."my.server".env]');
    expect(quotedMerged).toContain('"custom.key" = "val"');
    expect(() => validateTomlStructure(quotedMerged)).not.toThrow();

    // Strip matching keys from inline `env = { ... }` while preserving sibling keys
    const inlineWithSibling = [
      '[mcp_servers.pixelogy]',
      'command = "old"',
      'args = ["old"]',
      'env = { PIXELOGY_PRIVACY_MODE = "airgapped_local_only", KEEP_ME = "yes" }',
      '',
    ].join('\n');
    const strippedKeepSibling = mergeCodexTomlMcpServer(inlineWithSibling, 'pixelogy', {
      command: 'pixelogy',
      args: ['mcp', 'stdio'],
      removeEnvKeys: ['PIXELOGY_PRIVACY_MODE'],
    });
    expect(strippedKeepSibling).not.toContain('PIXELOGY_PRIVACY_MODE');
    expect(strippedKeepSibling).toContain('env = { KEEP_ME = "yes" }');
    expect(() => validateTomlStructure(strippedKeepSibling)).not.toThrow();

    // Drop inline `env = { ... }` completely when all keys were removed
    const inlineOnlyPrivacy = [
      '[mcp_servers.pixelogy]',
      'command = "old"',
      'args = ["old"]',
      'env = { PIXELOGY_PRIVACY_MODE = "airgapped_local_only" }',
      '',
    ].join('\n');
    const strippedEmpty = mergeCodexTomlMcpServer(inlineOnlyPrivacy, 'pixelogy', {
      command: 'pixelogy',
      args: ['mcp', 'stdio'],
      removeEnvKeys: ['PIXELOGY_PRIVACY_MODE'],
    });
    expect(strippedEmpty).not.toContain('PIXELOGY_PRIVACY_MODE');
    expect(strippedEmpty).not.toContain('env =');
    expect(() => validateTomlStructure(strippedEmpty)).not.toThrow();
  });
});
