import type { Readable, Writable } from 'node:stream';
import { sanitizeErrorMessage } from './privacy.js';
import { PixelogyMcpServer } from './protocol.js';
import { JSON_RPC_ERRORS, type McpServerOptions } from './types.js';

export const MAX_STDIO_LINE_BYTES = 4 * 1024 * 1024; // 4 MiB line cap

export interface StdioTransportOptions extends McpServerOptions {
  input?: Readable;
  output?: Writable;
  server?: PixelogyMcpServer;
  /** Maximum bytes accepted for a single newline-delimited JSON-RPC message (default 4 MiB). */
  maxLineBytes?: number;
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
  const maxLineBytes = options?.maxLineBytes ?? MAX_STDIO_LINE_BYTES;

  let pending = Promise.resolve();
  let resolveClosed!: () => void;
  let isClosed = false;
  const closed = new Promise<void>((resolve) => {
    resolveClosed = resolve;
  });

  const enqueueLine = (line: string) => {
    const trimmed = line.trim();
    if (trimmed.length === 0) {
      return;
    }
    pending = pending
      .then(async () => {
        let parsed: unknown;
        try {
          parsed = JSON.parse(trimmed);
        } catch (err) {
          const errResp = {
            jsonrpc: '2.0',
            id: null,
            error: {
              code: JSON_RPC_ERRORS.PARSE_ERROR,
              message: sanitizeErrorMessage(
                err instanceof Error ? err.message : 'Malformed JSON input.',
                server.policy.scrubPhiMetadata,
              ),
            },
          };
          output.write(`${JSON.stringify(errResp)}\n`);
          return;
        }

        const response = await server.handleMessage(parsed);
        if (response !== null) {
          output.write(`${JSON.stringify(response)}\n`);
        }
      })
      .catch((err: unknown) => {
        const errResp = {
          jsonrpc: '2.0',
          id: null,
          error: {
            code: JSON_RPC_ERRORS.INTERNAL_ERROR,
            message: sanitizeErrorMessage(
              err instanceof Error ? err.message : 'Unexpected STDIO transport error.',
              server.policy.scrubPhiMetadata,
            ),
          },
        };
        try {
          output.write(`${JSON.stringify(errResp)}\n`);
        } catch {
          // Ignore output write failure on closed stream
        }
      });
  };

  const enqueueOversizedError = () => {
    pending = pending
      .then(async () => {
        const errResp = {
          jsonrpc: '2.0',
          id: null,
          error: {
            code: JSON_RPC_ERRORS.INVALID_REQUEST,
            message: `JSON-RPC message exceeds maximum line size of ${maxLineBytes} bytes.`,
          },
        };
        output.write(`${JSON.stringify(errResp)}\n`);
      })
      .catch(() => {
        // Ignore output write failure on closed stream
      });
  };

  let lineChunks: Buffer[] = [];
  let lineBytes = 0;
  let discardingOversized = false;

  const processSegment = (seg: Buffer, isLineEnd: boolean) => {
    if (discardingOversized) {
      if (isLineEnd) {
        discardingOversized = false;
      }
      return;
    }
    if (lineBytes + seg.length > maxLineBytes) {
      lineChunks = [];
      lineBytes = 0;
      discardingOversized = !isLineEnd;
      enqueueOversizedError();
      return;
    }
    if (seg.length > 0) {
      lineChunks.push(seg);
      lineBytes += seg.length;
    }
    if (isLineEnd) {
      const fullLine = Buffer.concat(lineChunks, lineBytes).toString('utf8').replace(/\r$/, '');
      lineChunks = [];
      lineBytes = 0;
      enqueueLine(fullLine);
    }
  };

  const onData = (rawChunk: Buffer | string) => {
    if (isClosed) return;
    const chunk = Buffer.isBuffer(rawChunk) ? rawChunk : Buffer.from(rawChunk, 'utf8');
    let offset = 0;
    while (offset < chunk.length) {
      const nlIdx = chunk.indexOf(0x0a, offset);
      if (nlIdx === -1) {
        processSegment(chunk.subarray(offset), false);
        break;
      }
      processSegment(chunk.subarray(offset, nlIdx), true);
      offset = nlIdx + 1;
    }
  };

  const finish = () => {
    if (isClosed) return;
    isClosed = true;
    input.off('data', onData);
    input.off('end', finish);
    input.off('close', finish);
    if (!discardingOversized && lineBytes > 0) {
      const tail = Buffer.concat(lineChunks, lineBytes).toString('utf8').replace(/\r$/, '');
      lineChunks = [];
      lineBytes = 0;
      enqueueLine(tail);
    }
    void pending.finally(() => resolveClosed());
  };

  input.on('data', onData);
  input.once('end', finish);
  input.once('close', finish);

  return {
    server,
    close: () => {
      finish();
    },
    closed,
  };
}
