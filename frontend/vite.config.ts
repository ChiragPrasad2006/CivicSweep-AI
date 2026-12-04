import { defineConfig } from 'vitest/config'
import { loadEnv } from 'vite'
import react from '@vitejs/plugin-react'
import tailwindcss from '@tailwindcss/vite'

export default defineConfig(async ({ mode, command }) => {
  const env = loadEnv(mode, process.cwd(), 'VITE_')
  // Dev-only mock backend: `npm run dev:mock` (mode "mock" sets VITE_MOCK=1 via .env.mock).
  // Never active for `vite build`.
  const useMock = command === 'serve' && (env.VITE_MOCK === '1' || process.env.VITE_MOCK === '1')

  const apiTarget = process.env.VITE_API_BASE_URL || 'http://127.0.0.1:8000'
  const wsTarget = apiTarget.replace(/^http/, 'ws')
  const proxy = {
    '/api': { target: apiTarget, changeOrigin: true },
    '/media': { target: apiTarget, changeOrigin: true },
    '/ws': { target: wsTarget, ws: true },
  }

  const plugins = [react(), tailwindcss()]
  if (useMock) {
    const { mockBackend } = await import('./mock/mockBackend.ts')
    plugins.push(mockBackend())
  }

  return {
    plugins,
    server: {
      port: 5173,
      proxy: useMock ? undefined : proxy,
    },
    preview: {
      port: 4173,
      proxy,
    },
    test: {
      environment: 'jsdom',
      globals: true,
    },
  }
})
