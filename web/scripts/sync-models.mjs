/**
 * Salin HANYA 5 berkas .onnx terkunci Gate 0 + manifest.json dari ../models/onnx/
 * ke web/static/models/ (tidak menyertakan classifier_fp32 77MB maupun person_416).
 *
 * Aman untuk fresh clone & Vercel build: tidak pernah menggagalkan `npm run build`
 * bila file .onnx lokal belum diekspor (mis. saat memakai PUBLIC_MODEL_BASE_URL).
 */

import {
  copyFileSync,
  existsSync,
  mkdirSync,
  readFileSync,
  readdirSync,
  rmSync,
  statSync,
  writeFileSync,
} from 'node:fs';
import { dirname, join, resolve } from 'node:path';
import { fileURLToPath } from 'node:url';

const here = dirname(fileURLToPath(import.meta.url));
const webRoot = resolve(here, '..');
const srcDir = process.env.ATTIRE_MODELS_SRC_DIR
  ? resolve(process.env.ATTIRE_MODELS_SRC_DIR)
  : resolve(webRoot, '..', 'models', 'onnx');
const dstDir = process.env.ATTIRE_MODELS_DST_DIR
  ? resolve(process.env.ATTIRE_MODELS_DST_DIR)
  : join(webRoot, 'static', 'models');

const externalBaseUrl = (process.env.PUBLIC_MODEL_BASE_URL || '').trim();
const isExternalUrl = /^https?:\/\//i.test(externalBaseUrl);

const LOCKED_MODEL_KEYS = [
  'person_640',
  'person_320',
  'attribute_640',
  'classifier_fp16',
  'classifier_int8',
];

const LOCKED_FILES = [
  'yolo12n_person_640.onnx',
  'yolo12n_person_320.onnx',
  'yolo12n_attire_v1_640.onnx',
  'effnetv2s_compliance_v1_224_fp16.onnx',
  'effnetv2s_compliance_v1_224_int8.onnx',
];

function syncFilteredManifest() {
  const srcManifest = join(srcDir, 'manifest.json');
  if (!existsSync(srcManifest)) return false;
  mkdirSync(dstDir, { recursive: true });
  const raw = JSON.parse(readFileSync(srcManifest, 'utf-8'));
  const filteredModels = {};
  for (const key of LOCKED_MODEL_KEYS) {
    if (raw.models && raw.models[key]) {
      filteredModels[key] = raw.models[key];
    }
  }
  const webManifest = {
    ...raw,
    locked_gate0_set: true,
    models: filteredModels,
  };
  writeFileSync(join(dstDir, 'manifest.json'), JSON.stringify(webManifest, null, 2) + '\n', 'utf-8');
  return true;
}

const existingLocked = LOCKED_FILES.filter((fname) => existsSync(join(dstDir, fname)));

if (!existsSync(srcDir)) {
  if (existingLocked.length === LOCKED_FILES.length) {
    console.log(
      `[sync-models] ${existingLocked.length}/${LOCKED_FILES.length} model terkunci Gate 0 sudah tersedia di static/models/ ` +
        '(mode direct deploy / pre-synced); sinkronisasi dilewati.'
    );
  } else if (isExternalUrl) {
    console.log(
      `[sync-models] PUBLIC_MODEL_BASE_URL eksternal aktif (${externalBaseUrl}); ` +
        'skip sinkronisasi model lokal.'
    );
  } else {
    console.warn(
      `[sync-models] Folder ${srcDir} tidak ditemukan (${existingLocked.length}/${LOCKED_FILES.length} model lokal tersedia). ` +
        'Jalankan `uv run attire export onnx` dari root proyek untuk ekspor model lokal, ' +
        'atau set env var PUBLIC_MODEL_BASE_URL (mis. Hugging Face Hub / R2).'
    );
  }
  process.exit(0);
}

mkdirSync(dstDir, { recursive: true });

// Pastikan berkas tidak terpakai (mis. fp32 77MB / person_416) tidak pernah ikut ke static/models/
const allowed = new Set([...LOCKED_FILES, 'manifest.json']);
for (const existing of readdirSync(dstDir)) {
  if (!allowed.has(existing)) {
    rmSync(join(dstDir, existing), { force: true });
  }
}

let copied = 0;
let upToDate = 0;
const missing = [];

for (const fname of LOCKED_FILES) {
  const src = join(srcDir, fname);
  if (!existsSync(src)) {
    missing.push(fname);
    continue;
  }
  const dst = join(dstDir, fname);
  if (existsSync(dst)) {
    const sStat = statSync(src);
    const dStat = statSync(dst);
    if (sStat.size === dStat.size && dStat.mtimeMs >= sStat.mtimeMs) {
      upToDate += 1;
      continue;
    }
  }
  copyFileSync(src, dst);
  copied += 1;
}

syncFilteredManifest();

const readyCount = copied + upToDate;
if (missing.length > 0) {
  if (isExternalUrl) {
    console.log(
      `[sync-models] PUBLIC_MODEL_BASE_URL eksternal aktif (${externalBaseUrl}); ` +
        `${readyCount}/5 file .onnx lokal tersedia, build tetap dilanjutkan tanpa error.`
    );
  } else {
    console.warn(
      `[sync-models] ${readyCount}/5 model lokal tersedia. Belum ditemukan: ${missing.join(', ')}.\n` +
        '  -> Untuk menjalankan lokal, ekspor bobot dulu: `uv run attire export onnx` (dari root proyek).\n' +
        '  -> Atau set env var `PUBLIC_MODEL_BASE_URL` (mis. URL Hugging Face Hub / R2) untuk deploy tanpa file lokal.'
    );
  }
} else {
  console.log(
    `[sync-models] 5/5 model terkunci Gate 0 + manifest.json siap di static/models/ ` +
      `(${copied} disalin, ${upToDate} sudah terbaru).`
  );
}
