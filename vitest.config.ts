import { defineConfig } from 'vitest/config';
import path from 'node:path';
import { fileURLToPath } from 'node:url';

const rootDir = path.dirname(fileURLToPath(import.meta.url));

export default defineConfig({
  resolve: {
    alias: [
      {
        find: /^@pixelogy\/data$/,
        replacement: path.resolve(rootDir, 'packages/pixelogy-data/src/index.ts'),
      },
      {
        find: /^@pixelogy\/gpu$/,
        replacement: path.resolve(rootDir, 'packages/pixelogy-gpu/src/index.ts'),
      },
      {
        find: /^@pixelogy\/core$/,
        replacement: path.resolve(rootDir, 'packages/pixelogy-core/src/index.ts'),
      },
      {
        find: /^@pixelogy\/plugin-sdk$/,
        replacement: path.resolve(rootDir, 'packages/plugin-sdk/src/index.ts'),
      },
      {
        find: /^@pixelogy\/mcp-server$/,
        replacement: path.resolve(rootDir, 'packages/mcp-server/src/index.ts'),
      },
      {
        find: /^@pixelogy\/cli$/,
        replacement: path.resolve(rootDir, 'packages/cli/src/index.ts'),
      },
    ],
  },
  test: {
    testTimeout: 30_000,
    hookTimeout: 30_000,
    pool: 'forks',
    poolOptions: {
      forks: {
        maxForks: process.env.CI ? 2 : 4,
      },
    },
    include: [
      'packages/*/test/**/*.test.ts',
      'packages/*/src/**/*.test.ts',
      'apps/*/test/**/*.test.{ts,tsx}',
      'apps/*/src/**/*.test.{ts,tsx}',
    ],
    exclude: ['**/node_modules/**', '**/dist/**', '**/e2e/**', 'apps/web/tests/**'],
    environment: 'node',
  },
});
