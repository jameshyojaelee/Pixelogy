import { existsSync, readFileSync } from 'node:fs'
import { fileURLToPath, URL } from 'node:url'
import { defineConfig } from 'vite'
import react from '@vitejs/plugin-react'
import tailwindcss from '@tailwindcss/vite'

const resolve = (relative: string) => fileURLToPath(new URL(relative, import.meta.url))
const isOsiMobile = process.env.VITE_OSI_MOBILE === '1'

export default defineConfig({
  base: './',
  plugins: [
    react(),
    tailwindcss(),
    {
      name: 'pixelogy-wasm-loader',
      apply: 'build',
      generateBundle() {
        // @pixelogy/data resolves its wasm-bindgen JS via a runtime import
        // relative to assets/. Vite already fingerprints the .wasm itself.
        const loader = resolve('../../packages/pixelogy-data/wasm/pixelogy_wasm.js')
        if (existsSync(loader)) {
          this.emitFile({ type: 'asset', fileName: 'wasm/pixelogy_wasm.js', source: readFileSync(loader) })
        }
      },
    },
  ],
  resolve: {
    alias: {
      '@pixelogy/data': resolve('../../packages/pixelogy-data/src/index.ts'),
      '@pixelogy/core': resolve('../../packages/pixelogy-core/src/index.ts'),
      '@pixelogy/gpu': resolve('../../packages/pixelogy-gpu/src/index.ts'),
    },
    dedupe: ['react', 'react-dom'],
  },
  server: { fs: { allow: [resolve('../..')] } },
  build: {
    outDir: isOsiMobile ? 'dist-ios' : 'dist',
    emptyOutDir: true,
    target: 'es2022',
    rollupOptions: {
      input: isOsiMobile
        ? {
            main: resolve('index.html'),
          }
        : {
            main: resolve('index.html'),
            download: resolve('download/index.html'),
            guide: resolve('guide/index.html'),
          },
      output: {
        manualChunks(id) {
          if (id.includes('/node_modules/react-dom/') || id.includes('/node_modules/react/')) return 'react'
          if (id.includes('/node_modules/framer-motion/') || id.includes('/node_modules/motion-'))
            return 'motion'
          if (id.includes('/node_modules/zod/') || id.includes('/node_modules/fflate/')) return 'schema'
        },
      },
    },
  },
})
