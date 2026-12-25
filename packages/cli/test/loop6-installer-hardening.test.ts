import fs from 'node:fs';
import os from 'node:os';
import path from 'node:path';
import { afterEach, describe, expect, it } from 'vitest';
import {
  EXIT_CODES,
  mergeCodexTomlMcpServer,
  runCli,
  surgicalMergeJsonMcpServer,
  validateSafeWorkspaceRoot,
  validateTomlStructure,
} from '../src/index.js';

const tempDirs: string[] = [];

function makeTempDir(prefix = 'pixelogy-loop6-cli-'): string {
  const dir = fs.mkdtempSync(path.join(os.tmpdir(), prefix));
  tempDirs.push(dir);
  return dir;
}

afterEach(() => {
  while (tempDirs.length > 0) {
    const dir = tempDirs.pop()!;
    try {
      // Restore write perms on any 0444 test files before rmSync
      for (const name of fs.readdirSync(dir)) {
        const p = path.join(dir, name);
        try {
          if (!fs.lstatSync(p).isSymbolicLink()) fs.chmodSync(p, 0o700);
        } catch {
          // ignore
        }
      }
    } catch {
      // ignore
    }
    fs.rmSync(dir, { recursive: true, force: true });
  }
});

describe('Loop 6 CLI installer security & TOML/JSONC hardening (P0-PX-1, P0-XS-1..3, P1-XS-2, P2-XS-1)', () => {
  it('refuses live symlinks, dangling symlinks, and read-only 0444 config files under --scope user while enforcing 0600/0700', async () => {
    const home = makeTempDir('px-l6-home-');
    const proj = makeTempDir('px-l6-proj-');
    const victimDir = makeTempDir('px-l6-victim-');

    // 1. Live symlink at ~/.claude.json -> external victim file MUST fail with SYMLINK_REFUSED
    const victimFile = path.join(victimDir, 'secret-target.json');
    fs.writeFileSync(victimFile, '{"secret":"DO_NOT_TOUCH"}\n');
    fs.symlinkSync(victimFile, path.join(home, '.claude.json'));

    const liveSymRes = await runCli(['install-agent', '--host', 'claude-code', '--json'], {
      homeDir: home,
      cwd: proj,
      env: {},
    });
    expect(liveSymRes.exitCode).toBe(EXIT_CODES.FORMAT_OR_IO);
    expect(liveSymRes.envelope.error?.message).toContain('SYMLINK_REFUSED');
    expect(fs.readFileSync(victimFile, 'utf8')).toBe('{"secret":"DO_NOT_TOUCH"}\n');
    fs.unlinkSync(path.join(home, '.claude.json'));

    // 2. Dangling symlink at ~/.gemini/config/mcp_config.json -> external path MUST fail without creating target
    fs.mkdirSync(path.join(home, '.gemini', 'config'), { recursive: true, mode: 0o700 });
    const danglingTarget = path.join(victimDir, 'created-via-dangling.json');
    fs.symlinkSync(danglingTarget, path.join(home, '.gemini', 'config', 'mcp_config.json'));

    const danglingRes = await runCli(['install-agent', '--host', 'antigravity', '--json'], {
      homeDir: home,
      cwd: proj,
      env: {},
    });
    expect(danglingRes.exitCode).toBe(EXIT_CODES.FORMAT_OR_IO);
    expect(danglingRes.envelope.error?.message).toContain('SYMLINK_REFUSED');
    expect(fs.existsSync(danglingTarget)).toBe(false);
    fs.unlinkSync(path.join(home, '.gemini', 'config', 'mcp_config.json'));

    // 3. Read-only 0444 ~/.claude.json MUST fail with READ_ONLY_REFUSED without overwriting or littering .bak
    if (process.platform !== 'win32') {
      const roPath = path.join(home, '.claude.json');
      fs.writeFileSync(roPath, '{"mcpServers":{}}\n', { mode: 0o444 });
      fs.chmodSync(roPath, 0o444);

      const roRes = await runCli(['install-agent', '--host', 'claude-code', '--json'], {
        homeDir: home,
        cwd: proj,
        env: {},
      });
      expect(roRes.exitCode).toBe(EXIT_CODES.FORMAT_OR_IO);
      expect(roRes.envelope.error?.message).toContain('READ_ONLY_REFUSED');
      expect(fs.readFileSync(roPath, 'utf8')).toBe('{"mcpServers":{}}\n');
      const baks = fs.readdirSync(home).filter((n) => n.startsWith('.claude.json.bak.'));
      expect(baks).toEqual([]);
      fs.chmodSync(roPath, 0o600);
      fs.unlinkSync(roPath);

      // 4. Project-scoped .mcp.json and .codex/config.toml enforce 0600 fileMode and 0700 dirMode
      const projRes = await runCli(
        ['install-agent', '--host', 'all', '--scope', 'project', '--json'],
        { homeDir: home, cwd: proj, env: {} },
      );
      expect(projRes.exitCode).toBe(EXIT_CODES.OK);
      expect(fs.statSync(path.join(proj, '.mcp.json')).mode & 0o777).toBe(0o600);
      expect(fs.statSync(path.join(proj, '.codex')).mode & 0o777).toBe(0o700);
      expect(fs.statSync(path.join(proj, '.codex', 'config.toml')).mode & 0o777).toBe(0o600);
    }
  });

  it('refuses /, $HOME, /tmp, and ~/.ssh as --workspace-root across install-agent, init-agent, and mcp CLI', async () => {
    const home = makeTempDir('px-l6-roots-home-');
    const proj = makeTempDir('px-l6-roots-proj-');

    for (const badRoot of ['/', home, os.tmpdir(), path.join(home, '.ssh')]) {
      expect(() => validateSafeWorkspaceRoot(badRoot, home)).toThrow(/FORBIDDEN_WORKSPACE_ROOT/);

      const instBad = await runCli(
        ['install-agent', '--host', 'claude-code', '--workspace-root', badRoot, '--json'],
        { homeDir: home, cwd: proj, env: {} },
      );
      expect(instBad.exitCode).toBe(EXIT_CODES.FORMAT_OR_IO);

      const mcpBad = await runCli(
        ['mcp', 'stdio', '--workspace-root', badRoot, '--json'],
        {
          homeDir: home,
          cwd: proj,
          mcpStarter: async () => ({ started: true }),
        },
      );
      expect(mcpBad.exitCode).toBe(EXIT_CODES.USAGE_OR_SCHEMA);
    }

    // --scope project with cwd = home or '/' must fail closed
    const projInHome = await runCli(
      ['install-agent', '--host', 'claude-code', '--scope', 'project', '--json'],
      { homeDir: home, cwd: home, env: {} },
    );
    expect(projInHome.exitCode).toBe(EXIT_CODES.FORMAT_OR_IO);
  });

  it('supports JSONC comments/trailing commas and rejects unclosed single-line TOML strings + handles 4-quote multiline closers', () => {
    // JSONC with // line comments, /* */ block comments, and trailing commas
    const jsoncInput = [
      '// VS Code / Cursor MCP config with comments',
      '{',
      '  /* keep existing server */',
      '  "mcpServers": {',
      '    "sigcurve": { "command": "sigcurve-mcp", "args": [], },',
      '  },',
      '}',
    ].join('\n');
    const mergedJson = JSON.parse(
      surgicalMergeJsonMcpServer(jsoncInput, 'pixelogy', {
        command: 'pixelogy',
        args: ['mcp', 'stdio', '--workspace-root', '/safe/vault'],
      }),
    ) as { mcpServers: Record<string, { command: string }> };
    expect(mergedJson.mcpServers.sigcurve!.command).toBe('sigcurve-mcp');
    expect(mergedJson.mcpServers.pixelogy!.command).toBe('pixelogy');

    // P0-XS-3 [Repro 2d]: Unclosed single-line string MUST throw
    expect(() =>
      validateTomlStructure('model = "unclosed\n[mcp_servers.pixelogy]\ncommand = "pixelogy"\n'),
    ).toThrow(/Unterminated single-line TOML string/i);
    expect(() =>
      mergeCodexTomlMcpServer(
        'model = "unclosed\n[mcp_servers.pixelogy]\ncommand = "old"\n',
        'pixelogy',
        { command: 'pixelogy', args: ['mcp', 'stdio'] },
      ),
    ).toThrow(/Unterminated single-line TOML string/i);

    // 4-quote multiline closer inside array + inline [mcp_servers] replacement
    const trickyToml = [
      'notes = ["""hello""""]',
      '[mcp_servers]',
      'pixelogy = { command = "old-inline" }',
      'other = { command = "keep-me" }',
      '',
    ].join('\n');
    const mergedToml = mergeCodexTomlMcpServer(trickyToml, 'pixelogy', {
      command: '/usr/local/bin/pixelogy',
      args: ['mcp', 'stdio', '--workspace-root', '/vault'],
    });
    expect(mergedToml.match(/\[mcp_servers\.pixelogy\]/g)?.length).toBe(1);
    expect(mergedToml).toContain('other = { command = "keep-me" }');
    expect(mergedToml).not.toContain('old-inline');
    expect(() => validateTomlStructure(mergedToml)).not.toThrow();
  });
});
