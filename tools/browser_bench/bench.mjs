import * as ort from '/ort/ort.webgpu.min.mjs';

const envGrid = document.getElementById('env-grid');
const statusLine = document.getElementById('status-line');
const logBox = document.getElementById('log-box');
const tbody = document.getElementById('results-tbody');
const btnAll = document.getElementById('btn-run-all');
const btnWebGPU = document.getElementById('btn-run-webgpu');
const btnWasm = document.getElementById('btn-run-wasm');
const btnSave = document.getElementById('btn-save-server');
const btnDownload = document.getElementById('btn-download-json');

// Paksa seluruh .wasm & .mjs diambil 100% dari server lokal /ort/ (ZERO CDN)
ort.env.wasm.wasmPaths = '/ort/';
ort.env.wasm.simd = true;
const desiredThreads = self.crossOriginIsolated
  ? Math.min(4, Math.max(1, navigator.hardwareConcurrency || 4))
  : 1;
ort.env.wasm.numThreads = desiredThreads;

let manifest = null;
let referenceData = null;
let lastReport = null;
let envInfo = null;

function log(msg) {
  const ts = new Date().toLocaleTimeString('id-ID', { hour12: false });
  logBox.textContent += `[${ts}] ${msg}\n`;
  logBox.scrollTop = logBox.scrollHeight;
}

function setStatus(msg) {
  statusLine.textContent = msg;
}

function setButtonsDisabled(disabled) {
  btnAll.disabled = disabled;
  btnWebGPU.disabled = disabled || !envInfo?.webgpuAvailable;
  btnWasm.disabled = disabled;
}

async function inspectEnvironment() {
  let webgpuAvailable = false;
  let shaderF16 = false;
  let adapterDesc = 'Tidak tersedia';

  if ('gpu' in navigator && navigator.gpu) {
    try {
      const adapter = await navigator.gpu.requestAdapter();
      if (adapter) {
        webgpuAvailable = true;
        shaderF16 = adapter.features.has('shader-f16');
        const info = adapter.info || (adapter.requestAdapterInfo ? await adapter.requestAdapterInfo() : null);
        adapterDesc = info
          ? `${info.vendor || ''} ${info.architecture || ''} ${info.description || ''}`.trim() || 'WebGPU Adapter'
          : 'WebGPU Adapter';
      }
    } catch (err) {
      adapterDesc = `Error: ${err.message}`;
    }
  }

  envInfo = {
    userAgent: navigator.userAgent,
    crossOriginIsolated: Boolean(self.crossOriginIsolated),
    sharedArrayBuffer: typeof SharedArrayBuffer !== 'undefined',
    hardwareConcurrency: navigator.hardwareConcurrency || 1,
    wasmThreadsConfigured: desiredThreads,
    webgpuAvailable,
    shaderF16,
    adapterDesc,
  };

  const items = [
    ['crossOriginIsolated (COOP/COEP)', envInfo.crossOriginIsolated ? 'TRUE (Valid)' : 'FALSE (Blokir SAB!)', envInfo.crossOriginIsolated],
    ['SharedArrayBuffer', envInfo.sharedArrayBuffer ? 'Tersedia' : 'Tidak tersedia', envInfo.sharedArrayBuffer],
    ['WASM Threads', `${envInfo.wasmThreadsConfigured} / ${envInfo.hardwareConcurrency} core`, envInfo.wasmThreadsConfigured > 1],
    ['WebGPU Adapter', envInfo.webgpuAvailable ? envInfo.adapterDesc : 'Tidak tersedia', envInfo.webgpuAvailable],
    ['WebGPU shader-f16', envInfo.shaderF16 ? 'Didukung (FP16 native)' : 'Tidak didukung', envInfo.shaderF16],
  ];

  envGrid.innerHTML = items
    .map(
      ([label, value, good]) =>
        `<div class="env-item"><span>${label}</span><strong class="${good ? 'ok' : 'bad'}">${value}</strong></div>`
    )
    .join('');

  if (!envInfo.webgpuAvailable) {
    btnWebGPU.disabled = true;
  }
}

async function loadImageBitmap(url) {
  const res = await fetch(url);
  if (!res.ok) throw new Error(`Gagal memuat sampel ${url}: HTTP ${res.status}`);
  const blob = await res.blob();
  return await createImageBitmap(blob);
}

function letterboxToFloat32NCHW(bitmap, imgsz, fill = 114) {
  const canvas = new OffscreenCanvas(imgsz, imgsz);
  const ctx = canvas.getContext('2d', { willReadFrequently: true });
  ctx.fillStyle = `rgb(${fill},${fill},${fill})`;
  ctx.fillRect(0, 0, imgsz, imgsz);

  const scale = Math.min(imgsz / bitmap.width, imgsz / bitmap.height);
  const newW = Math.max(1, Math.round(bitmap.width * scale));
  const newH = Math.max(1, Math.round(bitmap.height * scale));
  const padX = Math.floor((imgsz - newW) / 2);
  const padY = Math.floor((imgsz - newH) / 2);

  ctx.drawImage(bitmap, 0, 0, bitmap.width, bitmap.height, padX, padY, newW, newH);
  const rgba = ctx.getImageData(0, 0, imgsz, imgsz).data;

  const area = imgsz * imgsz;
  const tensorData = new Float32Array(3 * area);
  for (let i = 0, p = 0; i < area; i++, p += 4) {
    tensorData[i] = rgba[p] / 255.0;
    tensorData[area + i] = rgba[p + 1] / 255.0;
    tensorData[2 * area + i] = rgba[p + 2] / 255.0;
  }
  return { tensorData, scale, padX, padY, width: bitmap.width, height: bitmap.height };
}

function computeIoU(a, b) {
  const ix1 = Math.max(a[0], b[0]);
  const iy1 = Math.max(a[1], b[1]);
  const ix2 = Math.min(a[2], b[2]);
  const iy2 = Math.min(a[3], b[3]);
  const iw = Math.max(0, ix2 - ix1);
  const ih = Math.max(0, iy2 - iy1);
  const inter = iw * ih;
  if (inter <= 0) return 0;
  const areaA = Math.max(0, a[2] - a[0]) * Math.max(0, a[3] - a[1]);
  const areaB = Math.max(0, b[2] - b[0]) * Math.max(0, b[3] - b[1]);
  const union = areaA + areaB - inter;
  return union > 0 ? inter / union : 0;
}

function greedyNms(boxes, iouThr) {
  const byCls = new Map();
  for (const b of boxes) {
    if (!byCls.has(b.class_id)) byCls.set(b.class_id, []);
    byCls.get(b.class_id).push(b);
  }
  const kept = [];
  for (const list of byCls.values()) {
    list.sort((a, b) => b.confidence - a.confidence);
    const sel = [];
    for (const cand of list) {
      if (sel.every((prev) => computeIoU(cand.bbox, prev.bbox) < iouThr)) {
        sel.push(cand);
      }
    }
    kept.push(...sel);
  }
  return kept;
}

function decodeYolo(rawData, dims, meta, confThr, iouThr, targetClassId = null, perClass = null) {
  for (let i = 0; i < rawData.length; i++) {
    if (!Number.isFinite(rawData[i])) {
      return { boxes: [], hasNaN: true };
    }
  }
  const channels = dims[1];
  const anchors = dims[2];
  const numClasses = channels - 4;
  const cands = [];

  for (let a = 0; a < anchors; a++) {
    let bestCid = -1;
    let bestScore = -1;
    if (targetClassId !== null) {
      bestCid = targetClassId;
      bestScore = rawData[(4 + targetClassId) * anchors + a];
    } else {
      for (let c = 0; c < numClasses; c++) {
        const sc = rawData[(4 + c) * anchors + a];
        if (sc > bestScore) {
          bestScore = sc;
          bestCid = c;
        }
      }
    }
    const thr = perClass && perClass[String(bestCid)] !== undefined ? perClass[String(bestCid)] : confThr;
    if (bestScore < thr) continue;

    const cx = rawData[0 * anchors + a];
    const cy = rawData[1 * anchors + a];
    const bw = rawData[2 * anchors + a];
    const bh = rawData[3 * anchors + a];
    const x1 = Math.max(0, Math.min(meta.width, (cx - bw * 0.5 - meta.padX) / meta.scale));
    const y1 = Math.max(0, Math.min(meta.height, (cy - bh * 0.5 - meta.padY) / meta.scale));
    const x2 = Math.max(0, Math.min(meta.width, (cx + bw * 0.5 - meta.padX) / meta.scale));
    const y2 = Math.max(0, Math.min(meta.height, (cy + bh * 0.5 - meta.padY) / meta.scale));
    if (x2 > x1 && y2 > y1) {
      cands.push({ class_id: bestCid, confidence: bestScore, bbox: [x1, y1, x2, y2] });
    }
  }
  return { boxes: greedyNms(cands, iouThr), hasNaN: false };
}

function matchBoxes(refs, preds, matchClass = true) {
  const used = new Set();
  const ious = [];
  for (const r of refs) {
    let bestJ = -1;
    let bestIoU = 0;
    for (let j = 0; j < preds.length; j++) {
      if (used.has(j)) continue;
      if (matchClass && preds[j].class_id !== r.class_id) continue;
      const val = computeIoU(r.bbox, preds[j].bbox);
      if (val >= 0.5 && val > bestIoU) {
        bestIoU = val;
        bestJ = j;
      }
    }
    if (bestJ >= 0) {
      used.add(bestJ);
      ious.push(bestIoU);
    }
  }
  return { matched: ious.length, ious };
}

function summarizeLatency(times) {
  const sorted = [...times].sort((a, b) => a - b);
  const mean = sorted.reduce((s, v) => s + v, 0) / Math.max(1, sorted.length);
  const p50 = sorted[Math.floor(sorted.length * 0.5)] || 0;
  const p95 = sorted[Math.min(sorted.length - 1, Math.floor(sorted.length * 0.95))] || 0;
  return {
    mean_ms: Number(mean.toFixed(2)),
    p50_ms: Number(p50.toFixed(2)),
    p95_ms: Number(p95.toFixed(2)),
    fps: mean > 0 ? Number((1000 / mean).toFixed(2)) : 0,
  };
}

async function benchYoloModel(modelKey, modelMeta, backend, frameBitmaps) {
  const modelUrl = `/models/${modelMeta.file}`;
  const imgsz = modelMeta.imgsz;
  const isPerson = modelMeta.stage === 'stage0_person';
  const refField = modelKey === 'person_320'
    ? 'ref_person_320'
    : modelKey === 'person_416'
      ? 'ref_person_416'
      : modelKey === 'person_640'
        ? 'ref_person_640'
        : 'ref_attribute_640';

  log(`Memuat ${modelMeta.file} (${modelMeta.size_mb} MB) pada backend=${backend}...`);
  const tLoad0 = performance.now();
  let session;
  try {
    session = await ort.InferenceSession.create(modelUrl, {
      executionProviders: [backend],
      graphOptimizationLevel: 'all',
    });
  } catch (err) {
    log(`GAGAL init ${modelKey} [${backend}]: ${err.message}`);
    return {
      model_key: modelKey,
      file: modelMeta.file,
      backend,
      size_mb: modelMeta.size_mb,
      io_dtypes: `${modelMeta.inputs[0].dtype} -> ${modelMeta.outputs[0].dtype}`,
      error: String(err.message || err),
      passed: false,
    };
  }
  const loadMs = Number((performance.now() - tLoad0).toFixed(1));
  const inName = session.inputNames[0];
  const outName = session.outputNames[0];

  // Warmup 3x (kompilasi shader WebGPU / JIT WASM)
  const dummy = new ort.Tensor('float32', new Float32Array(3 * imgsz * imgsz), [1, 3, imgsz, imgsz]);
  for (let w = 0; w < 3; w++) {
    const out = await session.run({ [inName]: dummy });
    out[outName].dispose?.();
  }
  dummy.dispose?.();

  const times = [];
  let nanCount = 0;
  let refBoxesTotal = 0;
  let predBoxesTotal = 0;
  let matchedTotal = 0;
  const allIous = [];

  for (const item of frameBitmaps) {
    const prep = letterboxToFloat32NCHW(item.bitmap, imgsz, 114);
    const inputTensor = new ort.Tensor('float32', prep.tensorData, [1, 3, imgsz, imgsz]);
    const t0 = performance.now();
    let outputs;
    try {
      outputs = await session.run({ [inName]: inputTensor });
      const outTensor = outputs[outName];
      const rawData = await outTensor.getData();
      times.push(performance.now() - t0);

      const decoded = decodeYolo(
        rawData,
        outTensor.dims,
        prep,
        isPerson ? referenceData.person_conf : referenceData.attr_conf,
        referenceData.iou_nms,
        isPerson ? 0 : null,
        isPerson ? null : referenceData.per_class_thresholds
      );
      if (decoded.hasNaN) nanCount += 1;

      const refs = item.ref[refField] || [];
      const m = matchBoxes(refs, decoded.boxes, !isPerson);
      refBoxesTotal += refs.length;
      predBoxesTotal += decoded.boxes.length;
      matchedTotal += m.matched;
      allIous.push(...m.ious);
    } finally {
      inputTensor.dispose?.();
      if (outputs) {
        for (const t of Object.values(outputs)) t.dispose?.();
      }
    }
  }
  await session.release?.();

  const lat = summarizeLatency(times);
  const recall = refBoxesTotal > 0 ? matchedTotal / refBoxesTotal : 1.0;
  const meanIoU = allIous.length > 0 ? allIous.reduce((s, v) => s + v, 0) / allIous.length : 1.0;
  const passed = nanCount === 0 && meanIoU >= 0.92 && recall >= 0.92;

  log(
    `Selesai ${modelKey} [${backend}]: load=${loadMs}ms, mean=${lat.mean_ms}ms (${lat.fps} FPS), ` +
      `recall=${(recall * 100).toFixed(1)}%, meanIoU=${meanIoU.toFixed(4)}, NaN=${nanCount}`
  );

  return {
    model_key: modelKey,
    file: modelMeta.file,
    backend,
    size_mb: modelMeta.size_mb,
    io_dtypes: `${modelMeta.inputs[0].dtype} -> ${modelMeta.outputs[0].dtype}`,
    load_ms: loadMs,
    latency: lat,
    nan_count: nanCount,
    parity: {
      ref_boxes: refBoxesTotal,
      pred_boxes: predBoxesTotal,
      matched_boxes: matchedTotal,
      recall_vs_py_ort: Number(recall.toFixed(4)),
      mean_matched_iou: Number(meanIoU.toFixed(4)),
    },
    parity_text: `IoU ${meanIoU.toFixed(3)} · Recall ${(recall * 100).toFixed(1)}% (${matchedTotal}/${refBoxesTotal})`,
    passed,
  };
}

async function benchClassifierModel(modelKey, variantName, modelMeta, backend, cropBitmaps) {
  const modelUrl = `/models/${modelMeta.file}`;
  const imgsz = modelMeta.imgsz;
  const idxSesuai = manifest.classifier.idx_sesuai;

  log(`Memuat ${modelMeta.file} (${modelMeta.size_mb} MB) pada backend=${backend}...`);
  const tLoad0 = performance.now();
  let session;
  try {
    session = await ort.InferenceSession.create(modelUrl, {
      executionProviders: [backend],
      graphOptimizationLevel: 'all',
    });
  } catch (err) {
    log(`GAGAL init ${modelKey} [${backend}]: ${err.message}`);
    return {
      model_key: modelKey,
      file: modelMeta.file,
      backend,
      size_mb: modelMeta.size_mb,
      io_dtypes: `${modelMeta.inputs[0].dtype} -> ${modelMeta.outputs[0].dtype}`,
      error: String(err.message || err),
      passed: false,
    };
  }
  const loadMs = Number((performance.now() - tLoad0).toFixed(1));
  const inName = session.inputNames[0];
  const outName = session.outputNames[0];

  const dummy = new ort.Tensor('float32', new Float32Array(3 * imgsz * imgsz), [1, 3, imgsz, imgsz]);
  for (let w = 0; w < 3; w++) {
    const out = await session.run({ [inName]: dummy });
    out[outName].dispose?.();
  }
  dummy.dispose?.();

  const times = [];
  let nanCount = 0;
  const diffsSameVariant = [];
  const diffsVsFp32 = [];

  for (const item of cropBitmaps) {
    const prep = letterboxToFloat32NCHW(item.bitmap, imgsz, 114);
    const inputTensor = new ort.Tensor('float32', prep.tensorData, [1, 3, imgsz, imgsz]);
    const t0 = performance.now();
    let outputs;
    try {
      outputs = await session.run({ [inName]: inputTensor });
      const rawData = await outputs[outName].getData();
      times.push(performance.now() - t0);

      if (!Number.isFinite(rawData[0]) || !Number.isFinite(rawData[1])) {
        nanCount += 1;
        continue;
      }
      const pSesuai = rawData[idxSesuai];
      const refSame = item.ref.ref_probs[variantName][idxSesuai];
      const refFp32 = item.ref.ref_probs.fp32[idxSesuai];
      diffsSameVariant.push(Math.abs(pSesuai - refSame));
      diffsVsFp32.push(Math.abs(pSesuai - refFp32));
    } finally {
      inputTensor.dispose?.();
      if (outputs) {
        for (const t of Object.values(outputs)) t.dispose?.();
      }
    }
  }
  await session.release?.();

  const lat = summarizeLatency(times);
  const maxDiffSame = diffsSameVariant.length ? Math.max(...diffsSameVariant) : 1.0;
  const meanDiffSame = diffsSameVariant.length
    ? diffsSameVariant.reduce((s, v) => s + v, 0) / diffsSameVariant.length
    : 1.0;
  const maxDiffFp32 = diffsVsFp32.length ? Math.max(...diffsVsFp32) : 1.0;
  const passed = nanCount === 0 && maxDiffSame <= 0.02;

  log(
    `Selesai ${modelKey} [${backend}]: load=${loadMs}ms, mean=${lat.mean_ms}ms (${lat.fps} FPS), ` +
      `max|Δprob vs py ${variantName}|=${maxDiffSame.toFixed(5)}, max|Δvs fp32|=${maxDiffFp32.toFixed(5)}, NaN=${nanCount}`
  );

  return {
    model_key: modelKey,
    file: modelMeta.file,
    backend,
    size_mb: modelMeta.size_mb,
    io_dtypes: `${modelMeta.inputs[0].dtype} -> ${modelMeta.outputs[0].dtype}`,
    load_ms: loadMs,
    latency: lat,
    nan_count: nanCount,
    parity: {
      mean_abs_diff_vs_py_same: Number(meanDiffSame.toFixed(6)),
      max_abs_diff_vs_py_same: Number(maxDiffSame.toFixed(6)),
      max_abs_diff_vs_py_fp32: Number(maxDiffFp32.toFixed(6)),
    },
    parity_text: `max|Δ| ${maxDiffSame.toFixed(4)} (vs FP32: ${maxDiffFp32.toFixed(4)})`,
    passed,
  };
}

function renderResults(rows) {
  tbody.innerHTML = rows
    .map((r) => {
      if (r.error) {
        return `<tr>
          <td><strong>${r.model_key}</strong><br><small>${r.file}</small></td>
          <td>${r.backend}</td>
          <td>${r.size_mb} MB</td>
          <td>${r.io_dtypes}</td>
          <td colspan="4" class="bad">${r.error}</td>
          <td>ERR</td>
          <td><span class="pill pill-fail">FAIL</span></td>
        </tr>`;
      }
      const badge = r.passed
        ? '<span class="pill pill-pass">PASS</span>'
        : '<span class="pill pill-fail">CHECK</span>';
      return `<tr>
        <td><strong>${r.model_key}</strong><br><small>${r.file}</small></td>
        <td>${r.backend}</td>
        <td>${r.size_mb} MB</td>
        <td>${r.io_dtypes}</td>
        <td>${r.latency.mean_ms}</td>
        <td>${r.latency.p95_ms}</td>
        <td><strong>${r.latency.fps}</strong></td>
        <td>${r.parity_text}</td>
        <td>${r.nan_count}</td>
        <td>${badge}</td>
      </tr>`;
    })
    .join('');
}

async function runSuite(backends) {
  setButtonsDisabled(true);
  btnSave.disabled = true;
  btnDownload.disabled = true;
  const results = [];
  renderResults(results);

  try {
    setStatus(`Memuat ${referenceData.frames.length} frame & ${referenceData.crops.length} crop sampel nyata...`);
    const frameBitmaps = [];
    for (const ref of referenceData.frames) {
      frameBitmaps.push({ ref, bitmap: await loadImageBitmap(ref.url) });
    }
    const cropBitmaps = [];
    for (const ref of referenceData.crops) {
      cropBitmaps.push({ ref, bitmap: await loadImageBitmap(ref.url) });
    }

    const yoloKeys = ['person_320', 'person_416', 'person_640', 'attribute_640'].filter((k) => manifest.models[k]);
    const clfSpecs = [
      ['classifier_fp32', 'fp32'],
      ['classifier_fp16', 'fp16'],
      ['classifier_int8', 'int8'],
    ].filter(([k]) => manifest.models[k]);

    for (const backend of backends) {
      if (backend === 'webgpu' && !envInfo.webgpuAvailable) {
        log('Melewati WebGPU karena tidak tersedia pada browser/perangkat ini.');
        continue;
      }
      for (const key of yoloKeys) {
        setStatus(`Menguji ${key} pada ${backend.toUpperCase()}...`);
        const row = await benchYoloModel(key, manifest.models[key], backend, frameBitmaps);
        results.push(row);
        renderResults(results);
      }
      for (const [key, variant] of clfSpecs) {
        setStatus(`Menguji ${key} pada ${backend.toUpperCase()}...`);
        const row = await benchClassifierModel(key, variant, manifest.models[key], backend, cropBitmaps);
        results.push(row);
        renderResults(results);
      }
    }

    // Bebaskan semua ImageBitmap secara eksplisit
    for (const f of frameBitmaps) f.bitmap.close();
    for (const c of cropBitmaps) c.bitmap.close();

    lastReport = {
      generated_at: new Date().toISOString(),
      environment: envInfo,
      samples: {
        frames: referenceData.frames.length,
        crops: referenceData.crops.length,
      },
      results,
    };

    // Simpan otomatis ke outputs/reports/phase0_onnx_browser_report.json
    const saveRes = await fetch('/api/save-report', {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify(lastReport),
    });
    if (saveRes.ok) {
      const saved = await saveRes.json();
      log(`Laporan otomatis tersimpan di: ${saved.saved_to}`);
      setStatus(`Selesai! Laporan tersimpan di outputs/reports/phase0_onnx_browser_report.json`);
    } else {
      setStatus('Selesai! Klik Unduh JSON atau Simpan Laporan.');
    }
    btnSave.disabled = false;
    btnDownload.disabled = false;
  } catch (err) {
    log(`ERROR FATAL: ${err.stack || err.message}`);
    setStatus(`Gagal: ${err.message}`);
  } finally {
    setButtonsDisabled(false);
  }
}

async function bootstrap() {
  await inspectEnvironment();
  try {
    const [mRes, rRes] = await Promise.all([
      fetch('/models/manifest.json'),
      fetch('/samples/reference.json'),
    ]);
    if (!mRes.ok) throw new Error('manifest.json belum ada — jalankan `uv run attire export onnx` dulu.');
    if (!rRes.ok) throw new Error('samples/reference.json belum ada — jalankan `uv run attire export parity` dulu.');
    manifest = await mRes.json();
    referenceData = await rRes.json();
    log(
      `Siap. Model di manifest: ${Object.keys(manifest.models).join(', ')}. ` +
        `Sampel: ${referenceData.frames.length} frame + ${referenceData.crops.length} crop.`
    );
    setStatus('Siap dijalankan. Klik "Jalankan Semua (WebGPU + WASM)" untuk benchmark Phase 0.');
  } catch (err) {
    log(`Inisialisasi gagal: ${err.message}`);
    setStatus(`Belum siap: ${err.message}`);
    setButtonsDisabled(true);
  }
}

btnAll.addEventListener('click', () => runSuite(['webgpu', 'wasm']));
btnWebGPU.addEventListener('click', () => runSuite(['webgpu']));
btnWasm.addEventListener('click', () => runSuite(['wasm']));

btnSave.addEventListener('click', async () => {
  if (!lastReport) return;
  const res = await fetch('/api/save-report', {
    method: 'POST',
    headers: { 'Content-Type': 'application/json' },
    body: JSON.stringify(lastReport),
  });
  if (res.ok) {
    const d = await res.json();
    log(`Disimpan ulang ke ${d.saved_to}`);
    setStatus(`Tersimpan ke ${d.saved_to}`);
  }
});

btnDownload.addEventListener('click', () => {
  if (!lastReport) return;
  const blob = new Blob([JSON.stringify(lastReport, null, 2)], { type: 'application/json' });
  const url = URL.createObjectURL(blob);
  const a = document.createElement('a');
  a.href = url;
  a.download = 'phase0_onnx_browser_report.json';
  a.click();
  URL.revokeObjectURL(url);
});

bootstrap();
