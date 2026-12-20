#!/usr/bin/env node
import { EXIT_CODES } from './exit-codes.js';
import { runCli } from './index.js';

void runCli(process.argv.slice(2), {
  stdout: (chunk) => process.stdout.write(chunk),
  stderr: (chunk) => process.stderr.write(chunk),
})
  .then((result) => {
    process.exit(result.exitCode);
  })
  .catch((err) => {
    const message = err instanceof Error ? err.message : String(err);
    process.stderr.write(`Error (${EXIT_CODES.FORMAT_OR_IO} FORMAT_OR_IO_ERROR): ${message}\n`);
    process.exit(EXIT_CODES.FORMAT_OR_IO);
  });
