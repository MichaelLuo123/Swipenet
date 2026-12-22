import { defineConfig } from 'vite'

export default defineConfig(({ command, isPreview }) => ({
  root: 'web',
  base: command === 'build' || isPreview ? '/Swipenet/' : '/',
  build: { outDir: '../dist', emptyOutDir: true },
  server: {
    host: '127.0.0.1',
    fs: { allow: ['.', '../node_modules', '../results/milestone2/swipenet.onnx'] },
  },
}))
