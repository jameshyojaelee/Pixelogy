const FALLBACK_PIXELOGY_VERSION = '0.3.0';

function resolveDynamicPackageVersion(): string {
  const globalOverride = (globalThis as { __PIXELOGY_VERSION__?: unknown }).__PIXELOGY_VERSION__;
  if (typeof globalOverride === 'string' && globalOverride.trim().length > 0) {
    return globalOverride.trim();
  }
  try {
    const proc = (
      globalThis as {
        process?: {
          versions?: { node?: string };
          getBuiltinModule?: (id: string) => {
            createRequire?: (url: string) => (specifier: string) => { version?: unknown };
          };
        };
      }
    ).process;
    if (proc?.versions?.node && typeof proc.getBuiltinModule === 'function') {
      const nodeModule = proc.getBuiltinModule('node:module');
      const req = nodeModule?.createRequire?.(import.meta.url);
      const pkg = req?.('../package.json');
      if (typeof pkg?.version === 'string' && pkg.version.trim().length > 0) {
        return pkg.version.trim();
      }
    }
  } catch {
    // Browser bundle or standalone execution without adjacent package.json
  }
  return FALLBACK_PIXELOGY_VERSION;
}

export const PIXELOGY_VERSION: string = resolveDynamicPackageVersion();
