/**
 * Static build with relative URLs: `dist/` works from any folder, from file:// and inside an iframe.
 * The app is one classic script (Chrome refuses module scripts from file://) and the data is bundled
 * into it, so there is nothing to fetch.
 */
import react from '@vitejs/plugin-react';
import { defineConfig, type Plugin } from 'vitest/config';

function classicScript(): Plugin {
  return {
    name: 'dff-classic-script',
    apply: 'build',
    enforce: 'post',
    transformIndexHtml(html) {
      return html
        .replace(/<script type="module" crossorigin src=/g, '<script defer src=')
        .replace(/<script type="module" src=/g, '<script defer src=')
        .replace(/<link rel="stylesheet" crossorigin href=/g, '<link rel="stylesheet" href=');
    },
  };
}

export default defineConfig({
  base: './',
  plugins: [react(), classicScript()],
  build: {
    target: 'es2022',
    assetsInlineLimit: 0,
    modulePreload: false,
    cssCodeSplit: false,
    rollupOptions: { output: { format: 'iife' } },
  },
  server: { port: 5181, strictPort: false },
  preview: { port: 5182 },
  test: { environment: 'node', include: ['test/**/*.test.ts'] },
});
