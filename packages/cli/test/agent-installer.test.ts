import fs from 'node:fs';
import os from 'node:os';
import path from 'node:path';
import { afterEach, describe, expect, it } from 'vitest';
import {
  EXIT_CODES,
  computeBackupPath,
  mergeCodexTomlMcpServer,
  runCli,
  surgicalMergeJsonMcpServer,
  validateTomlStructure,
  writeFileAtomicWithBackup,
} from '../src/index.js';

const tempDirs: string[] = [];

function makeTempDir(prefix = 'pixelogy-agent-test-'): string {
  const dir = fs.mkdtempSync(path.join(os.tmpdir(), prefix));
  tempDirs.push(dir);
  return dir;
}

afterEach(() => {
  while (tempDirs.length > 0) {
    fs.rmSync(tempDirs.pop()!, { recursive: true, force: true });
  }
});

describe('@pixelogy/cli init-agent and 6-host non-destructive install-agent', () => {
  it('scaffolds AGENTS.md, CLAUDE.md, and SKILL.md via init-agent and creates .bak backups on --force', async () => {
    const projectDir = makeTempDir('pixelogy-init-');

    const res1 = await runCli(['init-agent', projectDir, '--with-project-mcp', '--json'], {
      cwd: projectDir,
    });
    expect(res1.exitCode).toBe(EXIT_CODES.OK);
    expect(fs.existsSync(path.join(projectDir, 'AGENTS.md'))).toBe(true);
    expect(fs.existsSync(path.join(projectDir, 'CLAUDE.md'))).toBe(true);
    expect(fs.existsSync(path.join(projectDir, 'SKILL.md'))).toBe(true);
    expect(fs.existsSync(path.join(projectDir, '.mcp.json'))).toBe(true);

    // Non-destructive second run without --force skips existing files
    fs.writeFileSync(path.join(projectDir, 'AGENTS.md'), '# Custom Lab Rules\n');
    const res2 = await runCli(['init-agent', projectDir, '--json'], { cwd: projectDir });
    expect(res2.exitCode).toBe(EXIT_CODES.OK);
    expect(fs.readFileSync(path.join(projectDir, 'AGENTS.md'), 'utf8')).toBe('# Custom Lab Rules\n');

    // Run with --force backs up original content into .bak.<timestamp> before atomic replace
    const res3 = await runCli(['init-agent', projectDir, '--force', '--json'], { cwd: projectDir });
    expect(res3.exitCode).toBe(EXIT_CODES.OK);
    const agentsAction = (
      res3.envelope.data as { files: Array<{ file: string; backupPath: string | null }> }
    ).files.find((f) => f.file === 'AGENTS.md');
    expect(agentsAction?.backupPath).toBeTruthy();
    expect(fs.readFileSync(agentsAction!.backupPath!, 'utf8')).toBe('# Custom Lab Rules\n');
    expect(fs.readFileSync(path.join(projectDir, 'AGENTS.md'), 'utf8')).toContain(
      'Raw Pixels Are Immutable',
    );
  });

  it('performs comment-preserving TOML merge for Codex CLI with exact .bak backup', async () => {
    const home = makeTempDir('pixelogy-codex-home-');
    const codexDir = path.join(home, '.codex');
    fs.mkdirSync(codexDir, { recursive: true });
    const tomlPath = path.join(codexDir, 'config.toml');

    const originalToml = [
      '# Top-level user Codex configuration comment',
      'model = "o3"  # inline model comment',
      '',
      '# Existing sibling MCP server MUST remain intact',
      '[mcp_servers.pstash]',
      'command = "pstash-mcp"',
      'args = ["stdio"]',
      '',
    ].join('\n');
    fs.writeFileSync(tomlPath, originalToml, 'utf8');

    const res = await runCli(
      ['install-agent', '--host', 'codex', '--privacy', 'metrics_only', '--json'],
      { homeDir: home, cwd: home, env: {} },
    );
    expect(res.exitCode).toBe(EXIT_CODES.OK);

    const action = (
      res.envelope.data as {
        actions: Array<{ host: string; backupPath: string | null; configPath: string }>;
      }
    ).actions[0]!;
    expect(action.host).toBe('codex');
    expect(action.backupPath).toMatch(/config\.toml\.bak\.\d{8}-\d{6}/);
    // Exact byte-for-byte backup of original TOML
    expect(fs.readFileSync(action.backupPath!, 'utf8')).toBe(originalToml);

    const updatedToml = fs.readFileSync(tomlPath, 'utf8');
    // All user comments & sibling sections preserved!
    expect(updatedToml).toContain('# Top-level user Codex configuration comment');
    expect(updatedToml).toContain('model = "o3"  # inline model comment');
    expect(updatedToml).toContain('# Existing sibling MCP server MUST remain intact');
    expect(updatedToml).toContain('[mcp_servers.pstash]');
    expect(updatedToml).toContain('command = "pstash-mcp"');
    // Pixelogy section & env cleanly merged (resolves absolute Node + local CLI entrypoint when pixelogy is not on PATH)
    expect(updatedToml).toContain('[mcp_servers.pixelogy]');
    expect(updatedToml).toContain(`command = "${process.execPath.replace(/\\/g, '\\\\')}"`);
    expect(updatedToml).toContain('"mcp", "stdio", "--workspace-root",');
    expect(updatedToml).not.toContain('npx');
    expect(updatedToml).toContain('[mcp_servers.pixelogy.env]');
    expect(updatedToml).toContain('PIXELOGY_PRIVACY_MODE = "metrics_only_redaction"');

    // Re-running updates in place without duplicating [mcp_servers.pixelogy]
    const resAgain = await runCli(
      ['install-agent', '--host', 'codex', '--privacy', 'airgapped', '--json'],
      { homeDir: home, cwd: home, env: {} },
    );
    expect(resAgain.exitCode).toBe(EXIT_CODES.OK);
    const updatedAgain = fs.readFileSync(tomlPath, 'utf8');
    expect(updatedAgain.match(/\[mcp_servers\.pixelogy\]/g)?.length).toBe(1);
    expect(updatedAgain).toContain('PIXELOGY_PRIVACY_MODE = "airgapped_local_only"');
    expect(updatedAgain).toContain('# Top-level user Codex configuration comment');
  });

  it('merges JSON configs surgically with .bak backups across all 6 hosts and respects --dry-run', async () => {
    const home = makeTempDir('pixelogy-all-hosts-');

    // Pre-populate Claude Code & Antigravity configs with sibling servers
    const claudeCodePath = path.join(home, '.claude.json');
    const originalClaudeJson = `${JSON.stringify(
      {
        theme: 'dark',
        mcpServers: { sigcurve: { command: 'sigcurve-mcp', args: [] } },
      },
      null,
      2,
    )}\n`;
    fs.writeFileSync(claudeCodePath, originalClaudeJson);

    const agyDir = path.join(home, '.gemini', 'config');
    fs.mkdirSync(agyDir, { recursive: true });
    const agyPath = path.join(agyDir, 'mcp_config.json');
    fs.writeFileSync(
      agyPath,
      JSON.stringify({ mcpServers: { flowcyto: { command: 'flowcyto-mcp', args: [] } } }, null, 2),
    );

    // 1. Dry-run MUST NOT mutate files or write .bak files
    const dryRes = await runCli(['install-agent', '--host', 'all', '--dry-run', '--json'], {
      homeDir: home,
      cwd: home,
      platform: 'darwin',
      env: {},
    });
    expect(dryRes.exitCode).toBe(EXIT_CODES.OK);
    const dryActions = (
      dryRes.envelope.data as {
        actions: Array<{ host: string; status: string; wouldBackupPath?: string | null }>;
      }
    ).actions;
    expect(dryActions.length).toBe(6);
    expect(dryActions.every((a) => a.status === 'dry_run')).toBe(true);
    expect(fs.readFileSync(claudeCodePath, 'utf8')).toBe(originalClaudeJson);
    expect(fs.existsSync(path.join(home, '.pixelogy', 'ollama-bridge.json'))).toBe(false);

    // 2. Real install across all 6 hosts
    const applyRes = await runCli(
      ['install-agent', '--host', 'all', '--privacy', 'metrics_only', '--json'],
      { homeDir: home, cwd: home, platform: 'darwin', env: {} },
    );
    expect(applyRes.exitCode).toBe(EXIT_CODES.OK);

    const appliedActions = (
      applyRes.envelope.data as {
        actions: Array<{ host: string; configPath: string; backupPath: string | null }>;
      }
    ).actions;
    expect(appliedActions.length).toBe(6);

    // Claude Code: sibling server & unrelated keys preserved + .bak created
    const ccAction = appliedActions.find((a) => a.host === 'claude-code')!;
    expect(ccAction.backupPath).toBeTruthy();
    expect(fs.readFileSync(ccAction.backupPath!, 'utf8')).toBe(originalClaudeJson);
    const mergedClaude = JSON.parse(fs.readFileSync(claudeCodePath, 'utf8')) as {
      theme: string;
      mcpServers: Record<string, { command: string; env?: Record<string, string> }>;
    };
    expect(mergedClaude.theme).toBe('dark');
    expect(mergedClaude.mcpServers.sigcurve!.command).toBe('sigcurve-mcp');
    expect(mergedClaude.mcpServers.pixelogy!.command).toBe(process.execPath);
    expect(mergedClaude.mcpServers.pixelogy!.env?.PIXELOGY_PRIVACY_MODE).toBe(
      'metrics_only_redaction',
    );

    // Antigravity: sibling server preserved + .bak created
    const agyAction = appliedActions.find((a) => a.host === 'antigravity')!;
    expect(agyAction.backupPath).toBeTruthy();
    const mergedAgy = JSON.parse(fs.readFileSync(agyPath, 'utf8')) as {
      mcpServers: Record<string, { command: string }>;
    };
    expect(mergedAgy.mcpServers.flowcyto!.command).toBe('flowcyto-mcp');
    expect(mergedAgy.mcpServers.pixelogy!.command).toBe(process.execPath);

    // Claude Desktop (macOS path)
    const cdAction = appliedActions.find((a) => a.host === 'claude-desktop')!;
    expect(cdAction.configPath).toContain('Library/Application Support/Claude');
    expect(fs.existsSync(cdAction.configPath)).toBe(true);

    // ChatGPT Streamable HTTP connector card
    const gptAction = appliedActions.find((a) => a.host === 'chatgpt')!;
    const gptCard = JSON.parse(fs.readFileSync(gptAction.configPath, 'utf8')) as {
      endpointUrl: string;
      publicTunnelAutoCreated: boolean;
    };
    expect(gptCard.endpointUrl).toBe('http://127.0.0.1:47851/mcp');
    expect(gptCard.publicTunnelAutoCreated).toBe(false);

    // Ollama bridge profile respects explicit --privacy metrics_only (never silently upgraded to airgapped)
    const ollamaAction = appliedActions.find((a) => a.host === 'ollama')!;
    const ollamaCfg = JSON.parse(fs.readFileSync(ollamaAction.configPath, 'utf8')) as {
      ollamaHost: string;
      num_ctx: number;
      mcpServer: { args: string[]; env: Record<string, string> };
    };
    expect(ollamaCfg.ollamaHost).toBe('http://127.0.0.1:11434');
    expect(ollamaCfg.num_ctx).toBeGreaterThanOrEqual(16384);
    expect(ollamaCfg.mcpServer.args).toContain('metrics_only');
    expect(ollamaCfg.mcpServer.env.PIXELOGY_PRIVACY_MODE).toBe('metrics_only_redaction');
    expect(ollamaCfg.mcpServer.env.PIXELOGY_LOCAL_VISION_ENDPOINT).toBeUndefined();
  });

  it('handles complex Codex TOML (multi-line arrays, [[array_of_tables]], quoted headers, inline env) cleanly', async () => {
    const home = makeTempDir('pixelogy-toml-complex-');
    const codexDir = path.join(home, '.codex');
    fs.mkdirSync(codexDir, { recursive: true });
    const tomlPath = path.join(codexDir, 'config.toml');

    const complexToml = [
      '# Complex real-world Codex config',
      'features = [',
      '  "fast-edit",',
      '  "shell-snapshot",',
      ']',
      '',
      '[mcp_servers."pixelogy"]',
      'command = "old-pixelogy"',
      'args = [',
      '  "old",',
      '  "args",',
      ']',
      'env = { OLD_KEY = "1" }',
      '',
      '[[profiles]]',
      'name = "bio"',
      'model = "o4-mini"',
      '',
    ].join('\n');
    fs.writeFileSync(tomlPath, complexToml, 'utf8');

    const res = await runCli(
      ['install-agent', '--host', 'codex', '--privacy', 'metrics_only', '--json'],
      { homeDir: home, cwd: home, env: {} },
    );
    expect(res.exitCode).toBe(EXIT_CODES.OK);

    const merged = fs.readFileSync(tomlPath, 'utf8');
    // Multi-line root array & [[profiles]] untouched
    expect(merged).toContain('"fast-edit",');
    expect(merged).toContain('[[profiles]]\nname = "bio"\nmodel = "o4-mini"');
    // Old multi-line args & conflicting inline env removed cleanly (no duplicate [mcp_servers.pixelogy])
    expect(merged).not.toContain('"old",');
    expect(merged).not.toContain('env = { OLD_KEY');
    expect(merged).toContain(`command = "${process.execPath.replace(/\\/g, '\\\\')}"`);
    expect(merged).toContain('"mcp", "stdio", "--workspace-root",');
    expect(merged).not.toContain('npx');
    expect(merged).toContain('[mcp_servers.pixelogy.env]');
    expect(merged).toContain('PIXELOGY_PRIVACY_MODE = "metrics_only_redaction"');
  });

  it('preserves sibling .mcp.json servers on init-agent --force, guards --scope project, and preserves symlinks', async () => {
    const home = makeTempDir('pixelogy-scope-home-');
    const proj = makeTempDir('pixelogy-scope-proj-');

    // 1. Existing .mcp.json with sibling server MUST NOT be wiped by init-agent --with-project-mcp --force
    const mcpPath = path.join(proj, '.mcp.json');
    fs.writeFileSync(
      mcpPath,
      JSON.stringify({ mcpServers: { pstash: { command: 'pstash-mcp', args: [] } } }, null, 2),
    );

    const initRes = await runCli(
      ['init-agent', proj, '--with-project-mcp', '--force', '--airgapped', '--json'],
      { cwd: proj, homeDir: home, env: {} },
    );
    expect(initRes.exitCode).toBe(EXIT_CODES.OK);
    const mergedMcp = JSON.parse(fs.readFileSync(mcpPath, 'utf8')) as {
      mcpServers: Record<string, { command: string; args?: string[]; env?: Record<string, string> }>;
    };
    expect(mergedMcp.mcpServers.pstash!.command).toBe('pstash-mcp');
    expect(mergedMcp.mcpServers.pixelogy!.command).toBe(process.execPath);
    expect(mergedMcp.mcpServers.pixelogy!.args?.slice(-4)).toEqual([
      'mcp',
      'stdio',
      '--workspace-root',
      proj,
    ]);
    expect(path.isAbsolute(mergedMcp.mcpServers.pixelogy!.args?.[0] ?? '')).toBe(true);
    expect(mergedMcp.mcpServers.pixelogy!.env?.PIXELOGY_PRIVACY_MODE).toBe(
      'airgapped_local_only',
    );

    // 2. install-agent --scope project --host all MUST NOT touch homeDir
    const projInstall = await runCli(
      ['install-agent', '--host', 'all', '--scope', 'project', '--json'],
      { cwd: proj, homeDir: home, platform: 'darwin', env: {} },
    );
    expect(projInstall.exitCode).toBe(EXIT_CODES.OK);
    expect(fs.existsSync(path.join(home, '.pixelogy'))).toBe(false);
    expect(fs.existsSync(path.join(home, 'Library'))).toBe(false);
    expect(fs.existsSync(path.join(proj, '.codex', 'config.toml'))).toBe(true);
    expect(fs.existsSync(path.join(proj, '.agents', 'mcp_config.json'))).toBe(true);

    // Explicit user-only host with --scope project -> exit 2
    const badScope = await runCli(
      ['install-agent', '--host', 'claude-desktop', '--scope', 'project', '--json'],
      { cwd: proj, homeDir: home, env: {} },
    );
    expect(badScope.exitCode).toBe(EXIT_CODES.USAGE_OR_SCHEMA);

    // 3. Symlinked config target is refused by default under --scope user (P0-PX-1 / P0-XS-1), leaving external target untouched
    const realTarget = path.join(proj, 'real-claude.json');
    fs.writeFileSync(realTarget, JSON.stringify({ mcpServers: {} }, null, 2));
    const symlinkPath = path.join(home, '.claude.json');
    fs.symlinkSync(realTarget, symlinkPath);

    const symRes = await runCli(['install-agent', '--host', 'claude-code', '--json'], {
      cwd: proj,
      homeDir: home,
      env: {},
    });
    expect(symRes.exitCode).toBe(EXIT_CODES.FORMAT_OR_IO);
    expect(symRes.envelope.error?.message).toContain('SYMLINK_REFUSED');
    expect(fs.lstatSync(symlinkPath).isSymbolicLink()).toBe(true);
    expect(JSON.parse(fs.readFileSync(realTarget, 'utf8')).mcpServers).toEqual({});
    fs.unlinkSync(symlinkPath);

    // 3b. When a global `pixelogy` executable IS on PATH, install-agent writes its resolved absolute path + scoped --workspace-root
    const fakeBinDir = path.join(proj, 'global-bin');
    fs.mkdirSync(fakeBinDir, { recursive: true });
    const fakePixelogyBin = path.join(
      fakeBinDir,
      process.platform === 'win32' ? 'pixelogy.exe' : 'pixelogy',
    );
    fs.writeFileSync(fakePixelogyBin, '#!/bin/sh\nexit 0\n', { mode: 0o755 });
    const binRes = await runCli(['install-agent', '--host', 'claude-code', '--dry-run', '--json'], {
      cwd: proj,
      homeDir: home,
      env: { PATH: fakeBinDir },
    });
    expect(binRes.exitCode).toBe(EXIT_CODES.OK);
    const binPreview = (
      binRes.envelope.data as { actions: Array<{ previewContent?: string }> }
    ).actions[0]!.previewContent!;
    expect(JSON.parse(binPreview).mcpServers.pixelogy.command).toBe(fakePixelogyBin);
    expect(JSON.parse(binPreview).mcpServers.pixelogy.args).toEqual([
      'mcp',
      'stdio',
      '--workspace-root',
      path.join(home, 'OSI-Vault'),
    ]);

    // 4. writeFileAtomicWithBackup cleans up .tmp.* files on validation failure
    const failTarget = path.join(proj, 'fail-target.json');
    fs.writeFileSync(failTarget, '{"ok":true}\n');
    let calls = 0;
    expect(() =>
      writeFileAtomicWithBackup(failTarget, '{"ok":false}\n', {
        validate: () => {
          calls += 1;
          if (calls === 2) {
            throw new Error('simulated post-write verification failure');
          }
        },
      }),
    ).toThrow(/verification failure/);
    const leftoverTmps = fs
      .readdirSync(proj)
      .filter((name) => name.startsWith('fail-target.json.tmp.'));
    expect(leftoverTmps).toEqual([]);
  });

  it('Finding 8: enforces symlink containment, lstat/O_NOFOLLOW backup safety, 0600 user config modes, non-object mcpServers rejection, and hardened Codex TOML merge/validation', async () => {
    const home = makeTempDir('pixelogy-f8-home-');
    const proj = makeTempDir('pixelogy-f8-proj-');
    const outside = makeTempDir('pixelogy-f8-out-');

    // 1. computeBackupPath uses lstatSync so a dangling symlink at .bak.<ts> is NOT reused/followed
    const fixedDate = new Date(2026, 11, 20, 12, 0, 0);
    const targetFile = path.join(proj, 'config.json');
    fs.writeFileSync(targetFile, '{"v":1}\n');
    const expectedFirstBak = `${targetFile}.bak.20261220-120000`;
    fs.symlinkSync(path.join(outside, 'does-not-exist-trap'), expectedFirstBak);
    expect(computeBackupPath(targetFile, fixedDate)).toBe(`${expectedFirstBak}.1`);
    const atomicRes = writeFileAtomicWithBackup(targetFile, '{"v":2}\n', { now: fixedDate });
    expect(atomicRes.backupPath).toBe(`${expectedFirstBak}.1`);
    expect(fs.existsSync(path.join(outside, 'does-not-exist-trap'))).toBe(false);

    // 2. Escaping symlink rejected under --scope project and init-agent
    const outsideFile = path.join(outside, 'pwned.md');
    fs.writeFileSync(outsideFile, 'ORIGINAL');
    fs.symlinkSync(outsideFile, path.join(proj, 'AGENTS.md'));
    const initEscape = await runCli(['init-agent', proj, '--force', '--json'], { cwd: proj });
    expect(initEscape.exitCode).toBe(EXIT_CODES.FORMAT_OR_IO);
    expect(fs.readFileSync(outsideFile, 'utf8')).toBe('ORIGINAL');

    const projMcpLink = path.join(proj, '.mcp.json');
    const outsideJson = path.join(outside, 'outside-mcp.json');
    fs.writeFileSync(outsideJson, '{"mcpServers":{}}');
    fs.symlinkSync(outsideJson, projMcpLink);
    const installEscape = await runCli(
      ['install-agent', '--host', 'claude-code', '--scope', 'project', '--json'],
      { cwd: proj, homeDir: home, env: {} },
    );
    expect(installEscape.exitCode).toBe(EXIT_CODES.FORMAT_OR_IO);
    expect(fs.readFileSync(outsideJson, 'utf8')).toBe('{"mcpServers":{}}');

    // 3. User-scoped configs and their .bak backups enforce 0o600 on POSIX
    if (process.platform !== 'win32') {
      const preExisting = path.join(home, '.claude.json');
      fs.writeFileSync(preExisting, '{"mcpServers":{}}\n', { mode: 0o644 });
      const userInstall = await runCli(
        ['install-agent', '--host', 'all', '--scope', 'user', '--json'],
        { cwd: proj, homeDir: home, platform: 'linux', env: {} },
      );
      expect(userInstall.exitCode).toBe(EXIT_CODES.OK);
      const actions = (
        userInstall.envelope.data as {
          actions: Array<{ host: string; configPath: string; backupPath: string | null }>;
        }
      ).actions;
      for (const h of ['claude-code', 'claude-desktop', 'antigravity', 'codex']) {
        const act = actions.find((a) => a.host === h)!;
        expect(fs.statSync(act.configPath).mode & 0o077, `${h} config must be 0600`).toBe(0);
        if (act.backupPath) {
          expect(fs.statSync(act.backupPath).mode & 0o077, `${h} .bak must be 0600`).toBe(0);
        }
      }
    }

    // 4. surgicalMergeJsonMcpServer rejects non-object mcpServers instead of silently wiping
    expect(() =>
      surgicalMergeJsonMcpServer('{"mcpServers": ["not-an-object"]}', 'pixelogy', { command: 'pixelogy' }),
    ).toThrow(/mcpServers.*object/i);
    expect(() =>
      surgicalMergeJsonMcpServer('{"mcpServers": null}', 'pixelogy', { command: 'pixelogy' }),
    ).toThrow(/mcpServers.*object/i);

    // 5. Codex TOML: strips env.* dotted keys, clears stale PIXELOGY_PRIVACY_MODE on explicit --privacy open,
    //    scopes [[array_of_tables]] subtables, checks dotted-key prefixes, and escapes control chars
    const dottedEnvToml = [
      '[mcp_servers.pixelogy]',
      'command = "old"',
      'args = ["old"]',
      'env.PIXELOGY_PRIVACY_MODE = "airgapped_local_only"',
      'env.LEGACY_VAR = "yes"',
      '',
      '[[profiles]]',
      'name = "a"',
      '[profiles.env]',
      'FOO = "1"',
      '',
      '[[profiles]]',
      'name = "b"',
      '[profiles.env]',
      'FOO = "2"',
      '',
    ].join('\n');
    const mergedWithEnv = mergeCodexTomlMcpServer(dottedEnvToml, 'pixelogy', {
      command: 'pixelogy',
      args: ['mcp', 'stdio'],
      env: { PIXELOGY_PRIVACY_MODE: 'metrics_only_redaction' },
    });
    expect(mergedWithEnv).not.toContain('env.PIXELOGY_PRIVACY_MODE');
    expect(mergedWithEnv).not.toContain('env.LEGACY_VAR');
    expect(mergedWithEnv).toContain('[mcp_servers.pixelogy.env]');
    expect(() => validateTomlStructure(mergedWithEnv)).not.toThrow();

    // Explicit --privacy open clears stale PIXELOGY_PRIVACY_MODE from [mcp_servers.pixelogy.env]
    const clearedOpen = mergeCodexTomlMcpServer(mergedWithEnv, 'pixelogy', {
      command: 'pixelogy',
      args: ['mcp', 'stdio'],
      removeEnvKeys: ['PIXELOGY_PRIVACY_MODE'],
    });
    expect(clearedOpen).not.toContain('PIXELOGY_PRIVACY_MODE');
    expect(() => validateTomlStructure(clearedOpen)).not.toThrow();

    // Dotted-key prefix conflict detected by validateTomlStructure
    expect(() =>
      validateTomlStructure('[mcp_servers.pixelogy]\nenv.FOO = "1"\n[mcp_servers.pixelogy.env]\nBAR = "2"\n'),
    ).toThrow(/conflict/i);

    // ASCII control characters escaped cleanly in TOML strings
    const ctrlMerged = mergeCodexTomlMcpServer('', 'pixelogy', {
      command: 'pixelogy',
      args: ['a\x00b\x08c\x0cd\x1fe\x7f'],
    });
    expect(ctrlMerged).toContain('\\u0000');
    expect(ctrlMerged).toContain('\\b');
    expect(ctrlMerged).toContain('\\f');
    expect(ctrlMerged).toContain('\\u001f');
    expect(ctrlMerged).toContain('\\u007f');
    expect(() => validateTomlStructure(ctrlMerged)).not.toThrow();
  });
});
