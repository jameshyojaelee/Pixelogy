import fs from 'node:fs';
import http from 'node:http';
import path from 'node:path';
import type { AddressInfo } from 'node:net';
import {
  executeAiCliBridgeRequest,
  getAiCliBridgeStatus,
  type CliAuthProbe,
  type CliBinaryProbe,
  type CliCommandRunner,
  type OllamaLocalModelChecker,
} from './ai-cli-bridge.js';
import { sanitizeErrorMessage } from './privacy.js';
import { PixelogyMcpServer } from './protocol.js';
import {
  DEFAULT_MCP_HOST,
  DEFAULT_MCP_PORT,
  assertLoopbackBindHost,
  ensureMcpToken,
  isAllowedHostHeader,
  isAllowedOriginHeader,
  removeDesktopRuntimeFile,
  rotateMcpToken,
  verifyBearerToken,
  writeDesktopRuntimeFile,
} from './security.js';
import { JSON_RPC_ERRORS, type McpServerOptions } from './types.js';

const SAFE_MCP_HEADER_RE = /^[A-Za-z0-9._/-]{1,128}$/;

class PayloadTooLargeError extends Error {
  readonly statusCode = 413 as const;

  constructor(maxBytes: number) {
    super(`Request body exceeds limit of ${maxBytes} bytes.`);
    this.name = 'PayloadTooLargeError';
  }
}

export interface HttpMcpServerOptions extends McpServerOptions {
  /** Must strictly be `127.0.0.1`. Any non-loopback bind host is rejected. */
  host?: string;
  /** Preferred port (default 47851). Falls back to ephemeral port if busy. */
  port?: number;
  /** Automatically bind an ephemeral port if preferred port is EADDRINUSE (default true). */
  allowEphemeralFallback?: boolean;
  /** Explicit bearer token override (defaults to 0600 `~/.pixelogy/mcp-token`). */
  bearerToken?: string;
  /** Existing MCP protocol instance to reuse. */
  server?: PixelogyMcpServer;
  /** Injectable CLI probe for `/api/ai-cli/status` testing. */
  cliProbe?: CliBinaryProbe;
  /** Injectable auth readiness probe for `/api/ai-cli/status` testing. */
  cliAuthProbe?: CliAuthProbe;
  /** Injectable CLI command runner for `/api/ai-cli` testing. */
  cliRunner?: CliCommandRunner;
  /** Injectable local Ollama model checker for `airgapped_local_only` testing. */
  ollamaModelChecker?: OllamaLocalModelChecker;
  /** Maximum JSON body size in bytes (default 4 MB). */
  maxBodyBytes?: number;
  /** Explicitly allow Vite dev/preview localhost origins (:5173, :4173). Defaults to dev env check. */
  allowDevOrigins?: boolean;
}

export interface HttpMcpServerHandle {
  server: PixelogyMcpServer;
  httpServer: http.Server;
  host: '127.0.0.1';
  port: number;
  usedEphemeralFallback: boolean;
  mcpUrl: string;
  token: string;
  tokenPath: string;
  runtimePath: string;
  close: () => Promise<void>;
}

function readJsonBody(req: http.IncomingMessage, maxBytes: number): Promise<string> {
  return new Promise((resolve, reject) => {
    const contentLengthHeader = req.headers['content-length'];
    if (typeof contentLengthHeader === 'string' && contentLengthHeader.trim().length > 0) {
      const declared = Number(contentLengthHeader);
      if (Number.isFinite(declared) && declared > maxBytes) {
        req.pause();
        reject(new PayloadTooLargeError(maxBytes));
        return;
      }
    }

    const chunks: Buffer[] = [];
    let total = 0;
    let settled = false;

    req.on('data', (chunk: Buffer) => {
      if (settled) {
        return;
      }
      total += chunk.length;
      if (total > maxBytes) {
        settled = true;
        chunks.length = 0;
        req.pause();
        reject(new PayloadTooLargeError(maxBytes));
        return;
      }
      chunks.push(chunk);
    });

    req.on('end', () => {
      if (!settled) {
        settled = true;
        resolve(Buffer.concat(chunks).toString('utf8'));
      }
    });

    req.on('error', (err) => {
      if (!settled) {
        settled = true;
        reject(err);
      }
    });
  });
}

function sendPayloadTooLargeAndClose(
  req: http.IncomingMessage,
  res: http.ServerResponse,
  body: unknown,
  corsHeaders: Record<string, string>,
): void {
  const destroySocket = () => {
    if (req.socket && !req.socket.destroyed) {
      req.socket.destroy();
    }
  };
  res.once('finish', destroySocket);
  const fallbackTimer = setTimeout(destroySocket, 250);
  fallbackTimer.unref();
  writeJson(res, 413, body, { ...corsHeaders, Connection: 'close' });
}

function writeJson(
  res: http.ServerResponse,
  statusCode: number,
  body: unknown,
  extraHeaders?: Record<string, string>,
): void {
  if (res.writableEnded) {
    return;
  }
  const payload = JSON.stringify(body);
  res.writeHead(statusCode, {
    'Content-Type': 'application/json; charset=utf-8',
    'Cache-Control': 'no-store',
    ...(extraHeaders ?? {}),
  });
  res.end(payload);
}

function probeExistingHealth(port: number): Promise<boolean> {
  return new Promise((resolve) => {
    const req = http.get(
      {
        host: '127.0.0.1',
        port,
        path: '/health',
        headers: { Host: `127.0.0.1:${port}` },
        timeout: 250,
      },
      (res) => {
        const chunks: Buffer[] = [];
        res.on('data', (c: Buffer) => chunks.push(c));
        res.on('end', () => {
          if ((res.statusCode ?? 500) !== 200) {
            resolve(false);
            return;
          }
          try {
            const body = JSON.parse(Buffer.concat(chunks).toString('utf8')) as {
              ok?: unknown;
              app?: unknown;
              service?: unknown;
            };
            resolve(
              body.ok === true &&
                (String(body.app ?? '').toLowerCase() === 'pixelogy' ||
                  String(body.service ?? '').toLowerCase() === 'pixelogy-mcp-http'),
            );
          } catch {
            resolve(false);
          }
        });
      },
    );
    req.on('error', () => resolve(false));
    req.on('timeout', () => {
      req.destroy();
      resolve(false);
    });
  });
}

async function hasLiveForeignRuntime(pixelogyHomeDir: string): Promise<boolean> {
  const runtimePath = path.join(pixelogyHomeDir, 'desktop-runtime.json');
  try {
    const lstat = fs.lstatSync(runtimePath);
    if (lstat.isSymbolicLink() || !lstat.isFile()) return false;
    const raw = JSON.parse(fs.readFileSync(runtimePath, 'utf8')) as {
      pid?: unknown;
      mcpHttpUrl?: unknown;
      httpBaseUrl?: unknown;
      wsUrl?: unknown;
    };
    if (typeof raw.pid !== 'number' || raw.pid === process.pid) {
      return false;
    }
    try {
      process.kill(raw.pid, 0);
    } catch {
      return false;
    }
    const urlStr =
      (typeof raw.mcpHttpUrl === 'string' && raw.mcpHttpUrl) ||
      (typeof raw.httpBaseUrl === 'string' && raw.httpBaseUrl) ||
      (typeof raw.wsUrl === 'string' && raw.wsUrl) ||
      '';
    const match = /:(\d+)/.exec(urlStr);
    if (!match?.[1]) {
      return true;
    }
    const port = Number.parseInt(match[1], 10);
    return await probeExistingHealth(port);
  } catch {
    return false;
  }
}
function sanitizeMcpHeader(value: unknown): string | undefined {
  if (typeof value !== 'string') {
    return undefined;
  }
  return SAFE_MCP_HEADER_RE.test(value) ? value : undefined;
}

function listenLoopback(
  httpServer: http.Server,
  port: number,
): Promise<{ port: number }> {
  return new Promise((resolve, reject) => {
    const onError = (err: NodeJS.ErrnoException) => {
      httpServer.off('listening', onListening);
      reject(err);
    };
    const onListening = () => {
      httpServer.off('error', onError);
      const addr = httpServer.address() as AddressInfo;
      resolve({ port: addr.port });
    };
    httpServer.once('error', onError);
    httpServer.once('listening', onListening);
    httpServer.listen(port, DEFAULT_MCP_HOST);
  });
}

/**
 * Starts the hardened Streamable HTTP MCP Server + Local AI CLI Bridge on `127.0.0.1:47851/mcp`
 * (with ephemeral port fallback written to `~/.pixelogy/desktop-runtime.json`).
 */
export async function startMcpHttpServer(
  options?: HttpMcpServerOptions,
): Promise<HttpMcpServerHandle> {
  const host = assertLoopbackBindHost(options?.host ?? DEFAULT_MCP_HOST);
  const preferredPort = options?.port ?? DEFAULT_MCP_PORT;
  const allowFallback = options?.allowEphemeralFallback ?? true;
  const maxBodyBytes = options?.maxBodyBytes ?? 4 * 1024 * 1024;

  const mcpServer = options?.server ?? new PixelogyMcpServer(options);
  // Check for a live foreign Pixelogy runtime BEFORE rotating `~/.pixelogy/mcp-token`
  // so a secondary server instance never invalidates an active sibling runtime's token.
  const liveForeign = await hasLiveForeignRuntime(mcpServer.pixelogyHomeDir);
  const ensured =
    options?.bearerToken || liveForeign
      ? ensureMcpToken(mcpServer.pixelogyHomeDir)
      : rotateMcpToken(mcpServer.pixelogyHomeDir);
  const token = options?.bearerToken ?? ensured.token;

  let boundPort = preferredPort;

  const httpServer = http.createServer((req, res) => {
    void (async () => {
      try {
        // 1. Strict DNS-rebinding & CSRF protection: Host + Origin MUST be validated FIRST
        if (!isAllowedHostHeader(req.headers.host, boundPort)) {
          writeJson(res, 403, {
            error: 'FORBIDDEN_HOST',
            message: 'Invalid or non-loopback Host header rejected.',
          });
          return;
        }

        const originHeader =
          typeof req.headers.origin === 'string' ? req.headers.origin : undefined;
        if (
          !isAllowedOriginHeader(originHeader, boundPort, {
            allowDevOrigins: options?.allowDevOrigins,
          })
        ) {
          writeJson(res, 403, {
            error: 'FORBIDDEN_ORIGIN',
            message: 'Cross-site Origin header rejected by Pixelogy loopback guard.',
          });
          return;
        }

        const corsHeaders: Record<string, string> = originHeader
          ? {
              'Access-Control-Allow-Origin': originHeader,
              'Access-Control-Allow-Methods': 'GET, POST, OPTIONS',
              'Access-Control-Allow-Headers':
                'Authorization, Content-Type, Accept, Mcp-Method, Mcp-Name',
              Vary: 'Origin',
            }
          : {};

        if (req.method === 'OPTIONS') {
          res.writeHead(204, corsHeaders);
          res.end();
          return;
        }

        let reqUrl: URL;
        try {
          reqUrl = new URL(req.url ?? '/', `http://${host}:${boundPort}`);
        } catch {
          writeJson(
            res,
            400,
            {
              error: 'INVALID_URL',
              message: 'Malformed request URL.',
            },
            corsHeaders,
          );
          return;
        }
        const pathname = reqUrl.pathname;

        // Loopback health probe (still guarded by strict Host + Origin checks above)
        if (req.method === 'GET' && pathname === '/health') {
          writeJson(
            res,
            200,
            {
              ok: true,
              app: 'pixelogy',
              service: 'pixelogy-mcp-http',
              host,
              port: boundPort,
              privacyTier: mcpServer.policy.tier,
              mcpUrl: `http://${host}:${boundPort}/mcp`,
            },
            corsHeaders,
          );
          return;
        }

        // 2. Owner-only 0600 bearer token enforcement for ALL MCP & AI CLI routes
        if (!verifyBearerToken(req.headers.authorization, token)) {
          writeJson(
            res,
            401,
            {
              error: 'UNAUTHORIZED',
              message:
                'Valid Authorization: Bearer <token> from ~/.pixelogy/mcp-token is required.',
            },
            {
              ...corsHeaders,
              'WWW-Authenticate': 'Bearer realm="pixelogy-mcp"',
            },
          );
          return;
        }

        // 3. Personal Subscription Local CLI Bridge status
        if (req.method === 'GET' && pathname === '/api/ai-cli/status') {
          const report = getAiCliBridgeStatus(
            mcpServer.policy,
            options?.cliProbe,
            options?.cliAuthProbe,
          );
          writeJson(res, 200, report, corsHeaders);
          return;
        }

        // 4. Personal Subscription Local CLI Bridge execution
        if (req.method === 'POST' && pathname === '/api/ai-cli') {
          let rawText: string;
          try {
            rawText = await readJsonBody(req, maxBodyBytes);
          } catch (err) {
            if (err instanceof PayloadTooLargeError) {
              sendPayloadTooLargeAndClose(
                req,
                res,
                {
                  ok: false,
                  code: 'PAYLOAD_TOO_LARGE',
                  message: err.message,
                },
                corsHeaders,
              );
              return;
            }
            writeJson(
              res,
              400,
              {
                ok: false,
                code: 'BODY_READ_ERROR',
                message: sanitizeErrorMessage(
                  err instanceof Error ? err.message : String(err),
                  mcpServer.policy.scrubPhiMetadata,
                ),
              },
              corsHeaders,
            );
            return;
          }

          let body: unknown;
          try {
            body = JSON.parse(rawText) as unknown;
          } catch (err) {
            writeJson(
              res,
              400,
              {
                ok: false,
                code: 'INVALID_JSON',
                message: sanitizeErrorMessage(
                  err instanceof Error ? err.message : String(err),
                  mcpServer.policy.scrubPhiMetadata,
                ),
              },
              corsHeaders,
            );
            return;
          }

          const result = await executeAiCliBridgeRequest(body, {
            policy: mcpServer.policy,
            audit: mcpServer.audit,
            probe: options?.cliProbe,
            runner: options?.cliRunner,
            ollamaModelChecker: options?.ollamaModelChecker,
          });
          writeJson(res, result.httpStatus, result, corsHeaders);
          return;
        }

        // 5. Streamable HTTP MCP Endpoint (`POST /mcp` -> JSON or SSE)
        if (req.method === 'POST' && pathname === '/mcp') {
          let rawText: string;
          try {
            rawText = await readJsonBody(req, maxBodyBytes);
          } catch (err) {
            const isTooLarge = err instanceof PayloadTooLargeError;
            const errPayload = {
              jsonrpc: '2.0',
              id: null,
              error: {
                code: JSON_RPC_ERRORS.INVALID_REQUEST,
                message: sanitizeErrorMessage(
                  err instanceof Error ? err.message : 'Body read failed.',
                  mcpServer.policy.scrubPhiMetadata,
                ),
              },
            };
            if (isTooLarge) {
              sendPayloadTooLargeAndClose(req, res, errPayload, corsHeaders);
              return;
            }
            writeJson(res, 400, errPayload, corsHeaders);
            return;
          }

          let parsed: unknown;
          try {
            parsed = JSON.parse(rawText);
          } catch (err) {
            writeJson(
              res,
              400,
              {
                jsonrpc: '2.0',
                id: null,
                error: {
                  code: JSON_RPC_ERRORS.PARSE_ERROR,
                  message: sanitizeErrorMessage(
                    err instanceof Error ? err.message : 'Malformed JSON.',
                    mcpServer.policy.scrubPhiMetadata,
                  ),
                },
              },
              corsHeaders,
            );
            return;
          }

          const rawMethod =
            parsed && typeof parsed === 'object' ? (parsed as { method?: unknown }).method : undefined;
          const rpcMethod = sanitizeMcpHeader(rawMethod);
          const rawToolName =
            rpcMethod === 'tools/call' &&
            parsed &&
            typeof parsed === 'object' &&
            (parsed as { params?: { name?: unknown } }).params
              ? (parsed as { params: { name?: unknown } }).params.name
              : undefined;
          const rpcToolName = sanitizeMcpHeader(rawToolName);

          const mcpHeaders: Record<string, string> = {
            ...corsHeaders,
            ...(rpcMethod ? { 'Mcp-Method': rpcMethod } : {}),
            ...(rpcToolName ? { 'Mcp-Name': rpcToolName } : {}),
          };

          const wantsSse =
            typeof req.headers.accept === 'string' &&
            req.headers.accept.toLowerCase().includes('text/event-stream');

          const response = await mcpServer.handleMessage(parsed);

          if (response === null) {
            res.writeHead(202, mcpHeaders);
            res.end();
            return;
          }

          if (wantsSse) {
            res.writeHead(200, {
              ...mcpHeaders,
              'Content-Type': 'text/event-stream; charset=utf-8',
              'Cache-Control': 'no-cache, no-transform',
              Connection: 'keep-alive',
            });
            res.write(`event: message\ndata: ${JSON.stringify(response)}\n\n`);
            res.end();
            return;
          }

          writeJson(res, 200, response, mcpHeaders);
          return;
        }

        writeJson(
          res,
          404,
          {
            error: 'NOT_FOUND',
            message: `Route ${req.method} ${pathname} not found.`,
          },
          corsHeaders,
        );
      } catch (err) {
        if (!res.headersSent && !res.writableEnded) {
          writeJson(res, 500, {
            error: 'INTERNAL_SERVER_ERROR',
            message: sanitizeErrorMessage(
              err instanceof Error ? err.message : 'Unexpected server error.',
              mcpServer.policy.scrubPhiMetadata,
            ),
          });
        } else if (!res.writableEnded) {
          res.end();
        }
      }
    })();
  });

  httpServer.headersTimeout = 5_000;
  httpServer.requestTimeout = 15_000;
  httpServer.keepAliveTimeout = 5_000;
  httpServer.maxConnections = 32;

  let usedEphemeralFallback = false;
  try {
    const bound = await listenLoopback(httpServer, preferredPort);
    boundPort = bound.port;
  } catch (err) {
    const code = (err as NodeJS.ErrnoException).code;
    if (code === 'EADDRINUSE' && allowFallback && preferredPort !== 0) {
      const bound = await listenLoopback(httpServer, 0);
      boundPort = bound.port;
      usedEphemeralFallback = true;
    } else {
      throw err;
    }
  }

  let ownedRuntimeFile = false;
  let runtimePath = path.join(mcpServer.pixelogyHomeDir, 'desktop-runtime.json');
  if (!liveForeign) {
    const written = writeDesktopRuntimeFile({
      pixelogyHomeDir: mcpServer.pixelogyHomeDir,
      port: boundPort,
      token,
      privacyMode: mcpServer.policy.tier,
    });
    runtimePath = written.runtimePath;
    ownedRuntimeFile = true;
  }

  return {
    server: mcpServer,
    httpServer,
    host,
    port: boundPort,
    usedEphemeralFallback,
    mcpUrl: `http://${host}:${boundPort}/mcp`,
    token,
    tokenPath: ensured.tokenPath,
    runtimePath,
    close: () =>
      new Promise<void>((resolve, reject) => {
        if (ownedRuntimeFile) {
          removeDesktopRuntimeFile(mcpServer.pixelogyHomeDir);
        }
        httpServer.close((err) => (err ? reject(err) : resolve()));
      }),
  };
}
