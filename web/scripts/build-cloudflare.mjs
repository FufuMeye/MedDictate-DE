import fs from 'node:fs';
import path from 'node:path';
import { execSync } from 'node:child_process';
import { fileURLToPath } from 'node:url';

const __dirname = path.dirname(fileURLToPath(import.meta.url));
const webDir = path.resolve(__dirname, '..');
const outDir = path.join(webDir, 'dist-cf');
const MAX_CF_FILE_BYTES = 24.9 * 1024 * 1024; // Cloudflare Pages limit is 25 MiB

// 1. Clean output dir and run Vite build without copying public/models (816 MB)
fs.rmSync(outDir, { recursive: true, force: true });
execSync('npx tsc --noEmit', { cwd: webDir, stdio: 'inherit' });
execSync('npx vite build --outDir dist-cf --emptyOutDir', {
  cwd: webDir,
  stdio: 'inherit',
  env: { ...process.env, VITE_CLOUDFLARE_BUILD: '1' },
});

// 2. Copy required public runtime assets (_headers for COOP/COEP + AudioWorklet)
//    Note: In Cloudflare Pages mode (`huggingface-hub`), ONNX models load from Hugging Face Hub CDN
//    and CPU WASM SIMD binaries load from jsDelivr (`onnxruntime-web@1.31.1`), keeping the deploy < 2 MB!
const publicDir = path.join(webDir, 'public');
for (const file of ['audio-processor.worklet.js', '_headers']) {
  const src = path.join(publicDir, file);
  if (fs.existsSync(src)) {
    fs.copyFileSync(src, path.join(outDir, file));
  }
}

// 3. Remove unused bundled .wasm and legacy Whisper worker from Cloudflare static output
const assetsDir = path.join(outDir, 'assets');
if (fs.existsSync(assetsDir)) {
  for (const file of fs.readdirSync(assetsDir)) {
    const p = path.join(assetsDir, file);
    if (file.endsWith('.wasm') || file.startsWith('whisperTransformers.worker')) {
      fs.unlinkSync(p);
      console.log(`[build-cf] Pruned CDN-served/unused asset: ${file}`);
    }
  }
}

// 4. Verify every single file in dist-cf is strictly < 25 MiB
let totalBytes = 0;
let fileCount = 0;
const oversized = [];

function walk(dir) {
  for (const entry of fs.readdirSync(dir, { withFileTypes: true })) {
    const full = path.join(dir, entry.name);
    if (entry.isDirectory()) {
      walk(full);
    } else {
      const size = fs.statSync(full).size;
      totalBytes += size;
      fileCount += 1;
      if (size > MAX_CF_FILE_BYTES) {
        oversized.push({ file: path.relative(outDir, full), mib: (size / 1048576).toFixed(2) });
      }
    }
  }
}
walk(outDir);

if (oversized.length > 0) {
  console.error('[build-cf] ERROR: Files exceed Cloudflare Pages 25 MiB limit:', oversized);
  process.exit(1);
}

console.log(
  `[build-cf] Ready: ${outDir} (${fileCount} files, ${(totalBytes / 1048576).toFixed(2)} MiB total, all files < 25 MiB)`
);
