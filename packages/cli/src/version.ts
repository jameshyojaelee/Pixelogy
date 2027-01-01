import { createRequire } from 'node:module';

function resolveCliVersion(): string {
  try {
    const req = createRequire(import.meta.url);
    const pkg = req('../package.json') as { version?: unknown };
    if (typeof pkg.version === 'string' && pkg.version.trim().length > 0) {
      return pkg.version.trim();
    }
  } catch {
    // Fallback if invoked outside standard package layout
  }
  return '0.3.0';
}

export const CLI_VERSION: string = resolveCliVersion();
