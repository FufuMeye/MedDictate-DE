import fs from 'node:fs';
import path from 'node:path';
import { fileURLToPath } from 'node:url';

const __dirname = path.dirname(fileURLToPath(import.meta.url));
const rootDir = path.resolve(__dirname, '..');
const targetDir = path.join(rootDir, 'public', 'wasm');

const candidates = [
  path.join(rootDir, 'node_modules', '@huggingface', 'transformers', 'node_modules', 'onnxruntime-web', 'dist'),
  path.join(rootDir, 'node_modules', 'onnxruntime-web', 'dist'),
];

fs.mkdirSync(targetDir, { recursive: true });

let copied = 0;
for (const srcDir of candidates) {
  if (!fs.existsSync(srcDir)) continue;
  for (const file of fs.readdirSync(srcDir)) {
    if (file.startsWith('ort-wasm') && (file.endsWith('.wasm') || file.endsWith('.mjs'))) {
      const dest = path.join(targetDir, file);
      if (!fs.existsSync(dest)) {
        fs.copyFileSync(path.join(srcDir, file), dest);
        copied += 1;
      }
    }
  }
}

console.log(`[copy-wasm] Prepared ${targetDir} (${copied} files copied)`);
