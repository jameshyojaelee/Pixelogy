import path from 'node:path';
import type { PrivacyPolicy } from '@pixelogy/data';
import { McpAuditLogger } from './audit.js';
import { PixelogyMcpState } from './engine.js';
import {
  loadEffectivePrivacyPolicy,
  resolvePixelogyHomeDir,
  sanitizeErrorMessage,
} from './privacy.js';
import {
  BIOIMG_RESOURCE_TEMPLATES,
  STATIC_BIOIMG_RESOURCES,
  readBioimgResource,
} from './resources.js';
import {
  createToolRegistry,
  executeRegisteredTool,
  type RegisteredTool,
} from './tools.js';
import {
  JSON_RPC_ERRORS,
  MCP_PROTOCOL_VERSION,
  MCP_SERVER_NAME,
  MCP_SERVER_VERSION,
  MCP_SUPPORTED_VERSIONS,
  type JsonRpcId,
  type JsonRpcRequest,
  type JsonRpcResponse,
  type McpServerOptions,
  type ToolExecutionContext,
} from './types.js';

export class PixelogyMcpServer {
  readonly state: PixelogyMcpState;
  readonly registry: Map<string, RegisteredTool>;
  readonly audit: McpAuditLogger;
  readonly policy: PrivacyPolicy;
  readonly pixelogyHomeDir: string;
  readonly workspaceRoot?: string;
  readonly approvedThumbnailSha256 = new Set<string>();
  private readonly clientHost: string;

  constructor(options?: McpServerOptions) {
    this.pixelogyHomeDir = resolvePixelogyHomeDir(options?.pixelogyHomeDir);
    this.workspaceRoot =
      options?.workspaceRoot && options.workspaceRoot.trim().length > 0
        ? path.resolve(options.workspaceRoot)
        : undefined;
    this.policy = loadEffectivePrivacyPolicy({
      pixelogyHomeDir: this.pixelogyHomeDir,
      overrideTier: options?.privacyTier,
      localVisionEndpoint: options?.localVisionEndpoint,
    });
    this.audit = new McpAuditLogger(this.pixelogyHomeDir);
    this.state = new PixelogyMcpState({
      preloadStarterFixture: options?.preloadStarterFixture ?? false,
    });
    this.registry = createToolRegistry();
    this.clientHost = options?.clientHost ?? 'local_mcp_client';
  }

  /** Approve a specific image SHA-256 for stripped <=512px QC thumbnail release under Summary-Only. */
  approveThumbnailForImage(sha256: string): void {
    if (/^[0-9a-f]{64}$/i.test(sha256)) {
      this.approvedThumbnailSha256.add(sha256.toLowerCase());
    }
  }

  getToolContext(overrides?: Partial<ToolExecutionContext>): ToolExecutionContext {
    return {
      privacyTier: this.policy.tier,
      pixelogyHomeDir: this.pixelogyHomeDir,
      localVisionEndpoint: this.policy.localVisionEndpoint,
      clientHost: overrides?.clientHost ?? this.clientHost,
      isLocalLoopbackVisionCaller:
        overrides?.isLocalLoopbackVisionCaller ??
        (this.clientHost === 'local_ollama' || this.clientHost === 'local_vllm'),
      workspaceRoot: overrides?.workspaceRoot ?? this.workspaceRoot,
      approvedThumbnailSha256: overrides?.approvedThumbnailSha256 ?? this.approvedThumbnailSha256,
    };
  }

  listTools() {
    return Array.from(this.registry.values()).map((entry) => entry.descriptor);
  }

  async handleMessage(
    raw: unknown,
    contextOverrides?: Partial<ToolExecutionContext>,
  ): Promise<JsonRpcResponse | null> {
    if (!raw || typeof raw !== 'object' || Array.isArray(raw)) {
      return this.errorResponse(null, JSON_RPC_ERRORS.INVALID_REQUEST, 'Expected JSON-RPC 2.0 object.');
    }

    const req = raw as Partial<JsonRpcRequest>;
    const id: JsonRpcId =
      typeof req.id === 'string' || typeof req.id === 'number' ? req.id : null;
    const isNotification = req.id === undefined;

    if (req.jsonrpc !== '2.0' || typeof req.method !== 'string') {
      if (isNotification) return null;
      return this.errorResponse(id, JSON_RPC_ERRORS.INVALID_REQUEST, 'Invalid JSON-RPC 2.0 request envelope.');
    }

    const params =
      req.params && typeof req.params === 'object' && !Array.isArray(req.params)
        ? req.params
        : {};

    try {
      switch (req.method) {
        case 'initialize': {
          const requestedVersion =
            typeof params.protocolVersion === 'string'
              ? params.protocolVersion
              : MCP_PROTOCOL_VERSION;
          const negotiatedVersion = (MCP_SUPPORTED_VERSIONS as readonly string[]).includes(
            requestedVersion,
          )
            ? requestedVersion
            : MCP_PROTOCOL_VERSION;
          return {
            jsonrpc: '2.0',
            id,
            result: {
              protocolVersion: negotiatedVersion,
              capabilities: {
                tools: { listChanged: false },
                resources: { subscribe: false, listChanged: false },
              },
              serverInfo: {
                name: MCP_SERVER_NAME,
                version: MCP_SERVER_VERSION,
              },
              instructions:
                'Pixelogy scientific bio-imaging MCP server. Raw 16-bit sensor arrays are immutable. Always run run_reviewer2_audit before reporting fold-changes, never waive Reviewer #2 flags without human GUI approval, and stage AI canvas edits via push_proposed_overlay (status: "proposed").',
            },
          };
        }

        case 'notifications/initialized':
        case 'notifications/cancelled':
          return null;

        case 'ping':
          return { jsonrpc: '2.0', id, result: {} };

        case 'tools/list':
          return {
            jsonrpc: '2.0',
            id,
            result: {
              tools: this.listTools(),
            },
          };

        case 'tools/call': {
          const name = typeof params.name === 'string' ? params.name : '';
          if (!name) {
            return this.errorResponse(id, JSON_RPC_ERRORS.INVALID_PARAMS, 'Missing tool "name".');
          }
          const args =
            params.arguments &&
            typeof params.arguments === 'object' &&
            !Array.isArray(params.arguments)
              ? (params.arguments as Record<string, unknown>)
              : {};
          const ctx = this.getToolContext(contextOverrides);
          const result = await executeRegisteredTool(this.registry, name, args, {
            state: this.state,
            policy: this.policy,
            ctx,
            audit: this.audit,
          });
          return { jsonrpc: '2.0', id, result };
        }

        case 'resources/list':
          return {
            jsonrpc: '2.0',
            id,
            result: {
              resources: STATIC_BIOIMG_RESOURCES,
            },
          };

        case 'resources/templates/list':
          return {
            jsonrpc: '2.0',
            id,
            result: {
              resourceTemplates: BIOIMG_RESOURCE_TEMPLATES,
            },
          };

        case 'resources/read': {
          const uri = typeof params.uri === 'string' ? params.uri : '';
          if (!uri) {
            return this.errorResponse(id, JSON_RPC_ERRORS.INVALID_PARAMS, 'Missing resource "uri".');
          }
          const ctx = this.getToolContext(contextOverrides);
          const contents = readBioimgResource(uri, {
            state: this.state,
            policy: this.policy,
            ctx,
            audit: this.audit,
          });
          return {
            jsonrpc: '2.0',
            id,
            result: { contents },
          };
        }

        default:
          if (isNotification) return null;
          return this.errorResponse(
            id,
            JSON_RPC_ERRORS.METHOD_NOT_FOUND,
            `Method "${req.method}" is not supported.`,
          );
      }
    } catch (err) {
      if (isNotification) return null;
      const rawMessage = err instanceof Error ? err.message : String(err);
      const message = sanitizeErrorMessage(rawMessage, this.policy.scrubPhiMetadata);
      return this.errorResponse(id, JSON_RPC_ERRORS.INTERNAL_ERROR, message);
    }
  }

  private errorResponse(id: JsonRpcId, code: number, message: string): JsonRpcResponse {
    return {
      jsonrpc: '2.0',
      id,
      error: { code, message },
    };
  }
}
