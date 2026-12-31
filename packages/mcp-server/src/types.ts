import { createRequire } from 'node:module';
import type { PrivacyTier } from '@pixelogy/data';

function resolveMcpPackageVersion(): string {
  try {
    const req = createRequire(import.meta.url);
    const pkg = req('../package.json') as { version?: unknown };
    if (typeof pkg?.version === 'string' && pkg.version.trim().length > 0) {
      return pkg.version.trim();
    }
  } catch {
    // Fallback when running from an isolated bundle without ../package.json
  }
  return '0.2.4';
}

export const MCP_PROTOCOL_VERSION = '2025-06-18';
export const MCP_SUPPORTED_VERSIONS = ['2025-06-18', '2025-03-26', '2024-11-05'] as const;
export const MCP_SERVER_NAME = '@pixelogy/mcp-server';
export const MCP_SERVER_VERSION = resolveMcpPackageVersion();

export type JsonRpcId = string | number | null;

export interface JsonRpcRequest {
  jsonrpc: '2.0';
  id?: JsonRpcId;
  method: string;
  params?: Record<string, unknown>;
}

export interface JsonRpcErrorObject {
  code: number;
  message: string;
  data?: unknown;
}

export interface JsonRpcResponse {
  jsonrpc: '2.0';
  id: JsonRpcId;
  result?: unknown;
  error?: JsonRpcErrorObject;
}

export const JSON_RPC_ERRORS = {
  PARSE_ERROR: -32700,
  INVALID_REQUEST: -32600,
  METHOD_NOT_FOUND: -32601,
  INVALID_PARAMS: -32602,
  INTERNAL_ERROR: -32603,
} as const;

export interface McpToolAnnotations {
  title?: string;
  readOnlyHint: boolean;
  idempotentHint: boolean;
  destructiveHint: boolean;
  openWorldHint: boolean;
}

export interface JsonSchemaObject {
  type: 'object';
  properties?: Record<string, unknown>;
  required?: string[];
  additionalProperties?: boolean;
  description?: string;
  $schema?: string;
}

export interface McpTextContent {
  type: 'text';
  text: string;
}

export interface McpImageContent {
  type: 'image';
  data: string;
  mimeType: 'image/png';
  annotations?: {
    audience?: Array<'assistant' | 'user'>;
    priority?: number;
  };
}

export type McpContentBlock = McpTextContent | McpImageContent;

export interface McpToolCallResult {
  content: McpContentBlock[];
  structuredContent: Record<string, unknown>;
  isError?: boolean;
}

export interface McpToolDescriptor {
  name: string;
  title: string;
  description: string;
  inputSchema: JsonSchemaObject;
  outputSchema: JsonSchemaObject;
  annotations: McpToolAnnotations;
}

export interface McpResourceDescriptor {
  uri: string;
  name: string;
  title?: string;
  description: string;
  mimeType: string;
}

export interface McpResourceTemplateDescriptor {
  uriTemplate: string;
  name: string;
  title?: string;
  description: string;
  mimeType: string;
}

export interface McpResourceReadContent {
  uri: string;
  mimeType: string;
  text?: string;
  blob?: string;
}

export interface McpServerOptions {
  /** Base directory for `~/.pixelogy` runtime state, token, policy, and audit log. */
  pixelogyHomeDir?: string;
  /** Optional privacy tier override (always applied monotonically upward when policy file is stricter). */
  privacyTier?: PrivacyTier;
  /** Optional explicit local loopback vision endpoint for air-gapped local vision (e.g. Ollama). */
  localVisionEndpoint?: string;
  /** Optional host identifier to inform privacy gating (e.g. 'local_ollama', 'claude_desktop'). */
  clientHost?: string;
  /** Optional explicit workspace root directory (required for local filesystem reads). */
  workspaceRoot?: string;
  /** Opt-in flag to preload starter Western blot demo fixture (default false: `--no-demo`). */
  preloadStarterFixture?: boolean;
}

export interface ToolExecutionContext {
  privacyTier: PrivacyTier;
  pixelogyHomeDir: string;
  localVisionEndpoint?: string;
  clientHost: string;
  isLocalLoopbackVisionCaller: boolean;
  workspaceRoot?: string;
  /** Optional hash-bound per-image approval set for <=512px stripped QC thumbnails under Summary-Only. */
  approvedThumbnailSha256?: Set<string>;
}
