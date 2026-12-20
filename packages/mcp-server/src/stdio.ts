import readline from 'node:readline';
import type { Readable, Writable } from 'node:stream';
import { PixelogyMcpServer } from './protocol.js';
import { JSON_RPC_ERRORS, type McpServerOptions } from './types.js';

export interface StdioTransportOptions extends McpServerOptions {
  input?: Readable;
  output?: Writable;
  server?: PixelogyMcpServer;
}

export interface StdioTransportHandle {
  server: PixelogyMcpServer;
  close: () => void;
  closed: Promise<void>;
}

/**
 * Starts the newline-delimited JSON-RPC 2.0 STDIO MCP transport.
 * Zero open sockets; safe for Claude Desktop, Claude Code, Codex CLI, Antigravity, Cursor.
 */
export function startMcpStdioServer(options?: StdioTransportOptions): StdioTransportHandle {
  const server = options?.server ?? new PixelogyMcpServer(options);
  const input = options?.input ?? process.stdin;
  const output = options?.output ?? process.stdout;

  const rl = readline.createInterface({
    input,
    crlfDelay: Infinity,
    terminal: false,
  });

  let pending = Promise.resolve();
  let resolveClosed!: () => void;
  const closed = new Promise<void>((resolve) => {
    resolveClosed = resolve;
  });

  rl.on('line', (line) => {
    const trimmed = line.trim();
    if (trimmed.length === 0) {
      return;
    }
    pending = pending.then(async () => {
      let parsed: unknown;
      try {
        parsed = JSON.parse(trimmed);
      } catch (err) {
        const errResp = {
          jsonrpc: '2.0',
          id: null,
          error: {
            code: JSON_RPC_ERRORS.PARSE_ERROR,
            message: err instanceof Error ? err.message : 'Malformed JSON input.',
          },
        };
        output.write(`${JSON.stringify(errResp)}\n`);
        return;
      }

      const response = await server.handleMessage(parsed);
      if (response !== null) {
        output.write(`${JSON.stringify(response)}\n`);
      }
    });
  });

  rl.on('close', () => {
    void pending.finally(() => resolveClosed());
  });

  return {
    server,
    close: () => rl.close(),
    closed,
  };
}
