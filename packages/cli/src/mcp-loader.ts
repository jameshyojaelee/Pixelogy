import type * as McpServerPkg from '@pixelogy/mcp-server';

let cachedModule: typeof McpServerPkg | undefined;

/**
 * Loads `@pixelogy/mcp-server` cleanly across npm workspaces, compiled `dist/`,
 * and monorepo Vitest/tsx dev execution.
 */
export async function loadMcpServerModule(): Promise<typeof McpServerPkg> {
  if (cachedModule) {
    return cachedModule;
  }
  const candidates = [
    '@pixelogy/mcp-server',
    ['..', '..', 'mcp-server', 'dist', 'index.js'].join('/'),
    ['..', '..', 'mcp-server', 'src', 'index.js'].join('/'),
  ];
  let lastErr: unknown;
  for (const specifier of candidates) {
    try {
      cachedModule = (await import(specifier)) as typeof McpServerPkg;
      return cachedModule;
    } catch (err) {
      lastErr = err;
    }
  }
  throw lastErr instanceof Error
    ? lastErr
    : new Error('Unable to load @pixelogy/mcp-server module.');
}
