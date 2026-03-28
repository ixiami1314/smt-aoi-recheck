import { defineConfig } from 'vite'
 import vue from '@vitejs/plugin-vue'

export default defineConfig({
  plugins: [vue()],
  server: {
    port: 5173,
    proxy: {
      '/api': {
        target: 'http://office-242:8100',
        changeOrigin: true,
      },
    },
  },
})
