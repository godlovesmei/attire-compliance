/** Salin aset runtime WASM/MJS onnxruntime-web lokal ke `web/static/ort/` (ZERO CDN). */

import { copyFileSync, existsSync, mkdirSync, readdirSync, rmSync } from 'node:fs';
import { dirname, join, resolve } from 'node:path';
import { fileURLToPath } from 'node:url';

const here = dirname(fileURLToPath(import.meta.url));
const webRoot = resolve(here, '..');
const srcDir = join(webRoot, 'node_modules', 'onnxruntime-web', 'dist');
const dstDir = join(webRoot, 'static', 'ort');

if (!existsSync(srcDir)) {
  console.warn('[copy-ort-assets] node_modules/onnxruntime-web/dist belum tersedia; dilewati.');
  process.exit(0);
}

mkdirSync(dstDir, { recursive: true });

// Salin seluruh varian ort-wasm-simd-threaded*.{wasm,mjs} yang dibutuhkan WebGPU (JSEP) & WASM multi-thread
const patterns = /^ort-wasm-simd-threaded.*\.(wasm|mjs)$/;
const expectedFiles = new Set(
  readdirSync(srcDir).filter((name) => patterns.test(name))
);

// Bersihkan berkas lama yang tidak relevan
for (const existing of readdirSync(dstDir)) {
  if (!expectedFiles.has(existing)) {
    rmSync(join(dstDir, existing), { force: true });
  }
}

let copied = 0;
for (const name of expectedFiles) {
  copyFileSync(join(srcDir, name), join(dstDir, name));
  copied += 1;
}

console.log(`[copy-ort-assets] Menyalin ${copied} aset ORT Web lokal ke static/ort/.`);
