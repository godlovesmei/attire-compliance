/**
 * Salin HANYA aset runtime WASM/MJS `onnxruntime-web/webgpu` yang benar-benar direferensikan
 * oleh bundle ORT Web terpasang ke `web/static/ort/` (ZERO CDN, tanpa varian dead-weight).
 */

import { copyFileSync, existsSync, mkdirSync, readFileSync, readdirSync, rmSync } from 'node:fs';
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

const availableFiles = new Set(readdirSync(srcDir));

// Deteksi otomatis berkas ort-wasm-*.{wasm,mjs} yang direferensikan ort.webgpu.bundle.min.mjs
const expectedFiles = new Set();
const bundleCandidates = ['ort.webgpu.bundle.min.mjs', 'ort.webgpu.min.mjs'];
for (const entry of bundleCandidates) {
  const entryPath = join(srcDir, entry);
  if (!existsSync(entryPath)) continue;
  const content = readFileSync(entryPath, 'utf-8');
  const refs = content.match(/ort-wasm[a-z0-9_.-]*\.(?:wasm|mjs)/g) ?? [];
  for (const name of refs) {
    if (availableFiles.has(name)) {
      expectedFiles.add(name);
      // Pastikan pasangan .wasm <-> .mjs ikut tersalin bila ada di dist/
      const counterpart = name.endsWith('.mjs')
        ? name.replace(/\.mjs$/, '.wasm')
        : name.replace(/\.wasm$/, '.mjs');
      if (availableFiles.has(counterpart)) {
        expectedFiles.add(counterpart);
      }
    }
  }
}

// Fallback defensif bila struktur dist ORT berubah di versi mendatang
if (expectedFiles.size === 0) {
  const fallbackPattern = /^ort-wasm-simd-threaded\.(?:asyncify|jsep)\.(wasm|mjs)$/;
  for (const name of availableFiles) {
    if (fallbackPattern.test(name)) {
      expectedFiles.add(name);
    }
  }
}

// Bersihkan berkas lama / varian tidak terpakai di static/ort/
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

console.log(
  `[copy-ort-assets] Menyalin ${copied} aset ORT Web aktif ke static/ort/ (${[...expectedFiles].sort().join(', ')}).`
);
