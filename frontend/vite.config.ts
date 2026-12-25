import { defineConfig } from 'vite'
import react from '@vitejs/plugin-react'

const proxy = Object.fromEntries(
  ['/api', '/mcp', '/healthz'].map(path => [path, { target: 'http://127.0.0.1:38080' }]),
)

export default defineConfig({
  plugins: [react()],
  server: { port: 38173, strictPort: true, proxy },
  preview: { port: 38173, strictPort: true, proxy },
})
