import { defineConfig } from '@playwright/test'
const production = process.env.PIXELOGY_TEST_BUILD === '1'
const port = production ? 5487 : 5386
const url = 'http://127.0.0.1:' + port

export default defineConfig({
  testDir: 'tests',
  workers: 1,
  timeout: 30000,
  use: {
    baseURL: url,
    channel: 'chrome',
    launchOptions: { args: ['--enable-unsafe-swiftshader'] },
    reducedMotion: 'reduce',
    screenshot: 'only-on-failure',
  },
  webServer: {
    command: `npm run ${production ? 'preview' : 'dev'} -- --host 127.0.0.1 --port ${port} --strictPort`,
    url,
    reuseExistingServer: !production && !process.env.CI,
  },
})
