import fs from 'node:fs';
import path from 'node:path';
import { fileURLToPath } from 'node:url';
import { defineConfig, type Plugin } from 'vitest/config';
import react from '@vitejs/plugin-react';

const __dirname = path.dirname(fileURLToPath(import.meta.url));

const isolationHeaders = {
  'Cross-Origin-Opener-Policy': 'same-origin',
  'Cross-Origin-Embedder-Policy': 'require-corp',
};

/**
 * Serves /wasm/*.mjs and /wasm/*.wasm directly as raw static assets in Vite dev mode,
 * bypassing Vite's public-directory `?import` restriction when onnxruntime-web dynamically
 * imports its Emscripten `.mjs` glue modules inside Web Workers.
 */
function servePublicWasmPlugin(): Plugin {
  const wasmDir = path.resolve(__dirname, 'public', 'wasm');
  const recordingsDir = path.resolve(__dirname, '..', 'eval', 'recordings');

  return {
    name: 'serve-public-wasm-and-eval-recordings',
    configureServer(server) {
      server.middlewares.use((req, res, next) => {
        const rawUrl = req.url?.split('?')[0];
        if (!rawUrl) return next();

        // Local disk auto-persistence for Phase-0 Real-Audio-Recorder clips (`eval/recordings/*.wav`)
        if (rawUrl === '/api/eval-recordings' && req.method === 'GET') {
          fs.mkdirSync(recordingsDir, { recursive: true });
          const files = fs
            .readdirSync(recordingsDir)
            .filter((f) => f.toLowerCase().endsWith('.wav'))
            .map((f) => f.slice(0, -4));
          res.statusCode = 200;
          res.setHeader('Content-Type', 'application/json');
          res.end(JSON.stringify({ files }));
          return;
        }

        if (rawUrl.startsWith('/api/eval-recordings/')) {
          const id = decodeURIComponent(rawUrl.slice('/api/eval-recordings/'.length)).replace(
            /[^a-zA-Z0-9_-]/g,
            ''
          );
          if (!id) {
            res.statusCode = 400;
            res.end('Invalid id');
            return;
          }
          fs.mkdirSync(recordingsDir, { recursive: true });
          const wavPath = path.join(recordingsDir, `${id}.wav`);

          if (req.method === 'GET') {
            if (!fs.existsSync(wavPath)) {
              res.statusCode = 404;
              res.end('Not found');
              return;
            }
            res.statusCode = 200;
            res.setHeader('Content-Type', 'audio/wav');
            fs.createReadStream(wavPath).pipe(res);
            return;
          }

          if (req.method === 'PUT') {
            const chunks: Buffer[] = [];
            req.on('data', (c: Buffer) => chunks.push(c));
            req.on('end', () => {
              fs.writeFileSync(wavPath, Buffer.concat(chunks));
              res.statusCode = 200;
              res.setHeader('Content-Type', 'application/json');
              res.end(JSON.stringify({ saved: `${id}.wav` }));
            });
            return;
          }

          if (req.method === 'DELETE') {
            if (fs.existsSync(wavPath)) fs.unlinkSync(wavPath);
            res.statusCode = 200;
            res.end('Deleted');
            return;
          }
        }

        if (!rawUrl.startsWith('/wasm/')) {
          return next();
        }
        const filename = path.basename(rawUrl);
        const filePath = path.join(wasmDir, filename);
        if (!fs.existsSync(filePath)) {
          return next();
        }
        const contentType = filename.endsWith('.wasm')
          ? 'application/wasm'
          : filename.endsWith('.mjs') || filename.endsWith('.js')
            ? 'application/javascript; charset=utf-8'
            : 'application/octet-stream';
        res.statusCode = 200;
        res.setHeader('Content-Type', 'content-type' in res ? contentType : contentType);
        res.setHeader('Cross-Origin-Opener-Policy', 'same-origin');
        res.setHeader('Cross-Origin-Embedder-Policy', 'require-corp');
        res.setHeader('Cross-Origin-Resource-Policy', 'same-origin');
        fs.createReadStream(filePath).pipe(res);
      });
    },
  };
}

export default defineConfig({
  plugins: [servePublicWasmPlugin(), react()],
  build: {
    copyPublicDir: process.env.VITE_CLOUDFLARE_BUILD !== '1',
  },
  server: {
    port: 5173,
    headers: isolationHeaders,
    fs: {
      allow: ['..'],
    },
  },
  preview: {
    port: 4173,
    headers: isolationHeaders,
  },
  worker: {
    format: 'es',
  },
  optimizeDeps: {
    exclude: ['@huggingface/transformers', 'onnxruntime-web'],
  },
  test: {
    environment: 'jsdom',
    globals: true,
    include: ['src/__tests__/**/*.test.ts'],
  },
});
