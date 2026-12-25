/**
 * Manajemen sesi `onnxruntime-web` di Web Worker:
 * - Deteksi hardware (`WebGPU + shader-f16`, sesi campuran `WebGPU + WASM`, & `WASM multi-thread`)
 * - Cache API persisten (`attire-onnx-models-v1`) dengan streaming download progress
 * - Manajemen memori eksplisit (`try / finally` `tensor.dispose()`)
 * - Pemulihan otomatis saat WebGPU `device.lost` atau error runtime GPU -> fallback ke WASM
 */

import * as ort from 'onnxruntime-web/webgpu';

import { selectRuntimeModelSet } from '../cv/config.js';
import type { HardwareCapabilities, ModelAssignment, RuntimeModelSet } from '../cv/types.js';
import type { ModelLoadProgress } from './protocol.js';

const MODEL_CACHE_NAME = 'attire-onnx-models-v1';

interface WebGpuAdapterInfoLike {
  readonly vendor?: string;
  readonly architecture?: string;
  readonly description?: string;
}

interface WebGpuAdapterLike {
  readonly features: { has(feature: string): boolean };
  readonly info?: WebGpuAdapterInfoLike;
}

interface WebGpuNavigatorLike {
  requestAdapter(): Promise<WebGpuAdapterLike | null>;
}

interface WebGpuDeviceLike {
  readonly lost?: Promise<{ readonly message?: string; readonly reason?: string }>;
}

export interface OrtSessionBundle {
  readonly capabilities: HardwareCapabilities;
  readonly adapterDesc: string;
  readonly modelSet: RuntimeModelSet;
  readonly wasmThreads: number;
  personSession: ort.InferenceSession;
  attributeSession: ort.InferenceSession;
  classifierSession: ort.InferenceSession;
}

export interface SessionRunOutput {
  readonly data: Float32Array;
  readonly dims: readonly number[];
}

export interface DetectedHardware {
  readonly capabilities: HardwareCapabilities;
  readonly adapterDesc: string;
  readonly wasmThreads: number;
}

/** Deteksi WebGPU, `shader-f16`, `crossOriginIsolated`, & jumlah thread WASM optimal. */
export async function detectHardwareCapabilities(forceWasm = false): Promise<DetectedHardware> {
  const crossOriginIsolated = Boolean(globalThis.crossOriginIsolated);
  const hardwareConcurrency =
    typeof navigator !== 'undefined' && navigator.hardwareConcurrency
      ? navigator.hardwareConcurrency
      : 4;
  const wasmThreads = crossOriginIsolated ? Math.min(4, Math.max(1, hardwareConcurrency)) : 1;

  let webgpuAvailable = false;
  let shaderF16 = false;
  let adapterDesc = 'CPU / WASM';

  if (!forceWasm && typeof navigator !== 'undefined' && 'gpu' in navigator && navigator.gpu) {
    try {
      const gpu = navigator.gpu as unknown as WebGpuNavigatorLike;
      const adapter = await gpu.requestAdapter();
      if (adapter) {
        webgpuAvailable = true;
        shaderF16 = adapter.features.has('shader-f16');
        const info = adapter.info;
        if (info) {
          const desc = `${info.vendor ?? ''} ${info.architecture ?? ''} ${info.description ?? ''}`.trim();
          adapterDesc = desc || 'WebGPU Adapter';
        } else {
          adapterDesc = 'WebGPU Adapter';
        }
      }
    } catch (err) {
      adapterDesc = `WebGPU tidak aktif (${err instanceof Error ? err.message : String(err)})`;
    }
  }

  return {
    capabilities: {
      webgpuAvailable,
      shaderF16,
      crossOriginIsolated,
      hardwareConcurrency,
    },
    adapterDesc,
    wasmThreads,
  };
}

/** Konfigurasikan jalur `.wasm`/`.mjs` self-hosted lokal (ZERO CDN) sebelum membuat sesi. */
export function configureOrtEnv(ortWasmPath = '/ort/', wasmThreads = 1): void {
  ort.env.wasm.wasmPaths = ortWasmPath.endsWith('/') ? ortWasmPath : `${ortWasmPath}/`;
  ort.env.wasm.simd = true;
  ort.env.wasm.numThreads = wasmThreads;
}

/** Unduh bobot `.onnx` dengan Cache API persisten + streaming progress callback. */
export async function fetchModelBytesWithCache(
  baseUrl: string,
  assignment: ModelAssignment,
  onProgress?: (progress: ModelLoadProgress) => void
): Promise<Uint8Array> {
  const cleanBase = baseUrl.replace(/\/+$/, '');
  const url = `${cleanBase}/${assignment.file}`;
  const estTotal = Math.round(assignment.sizeMb * 1024 * 1024);

  // 1. Cek Cache API terlebih dulu (kunjungan ke-2: 0 MB transfer jaringan)
  let cache: Cache | null = null;
  if (typeof caches !== 'undefined') {
    try {
      cache = await caches.open(MODEL_CACHE_NAME);
      const cached = await cache.match(url);
      if (cached && cached.ok) {
        const buf = new Uint8Array(await cached.arrayBuffer());
        onProgress?.({
          modelKey: assignment.key,
          file: assignment.file,
          loadedBytes: buf.byteLength,
          totalBytes: buf.byteLength,
          percent: 100,
          fromCache: true,
          phase: 'compiling',
        });
        return buf;
      }
    } catch {
      cache = null;
    }
  }

  // 2. Fetch dengan CORS + credentials: 'omit' agar aman melewati redirect CDN (mis. Hugging Face Hub) di bawah COEP
  const response = await fetch(url, {
    mode: 'cors',
    credentials: 'omit',
    redirect: 'follow',
  });
  if (!response.ok) {
    throw new Error(`Gagal mengunduh model ${assignment.file} dari ${url} (HTTP ${response.status})`);
  }

  const contentLengthHeader = response.headers.get('content-length');
  const parsedContentLength = contentLengthHeader ? Number(contentLengthHeader) : 0;
  const totalBytes =
    Number.isFinite(parsedContentLength) && parsedContentLength > 0
      ? parsedContentLength
      : estTotal;

  let bytes: Uint8Array;
  if (response.body) {
    const reader = response.body.getReader();
    const chunks: Uint8Array[] = [];
    let loadedBytes = 0;

    while (true) {
      const { done, value } = await reader.read();
      if (done) break;
      if (value) {
        chunks.push(value);
        loadedBytes += value.byteLength;
        const pct = totalBytes > 0 ? Math.min(99, Math.round((loadedBytes / totalBytes) * 100)) : 50;
        onProgress?.({
          modelKey: assignment.key,
          file: assignment.file,
          loadedBytes,
          totalBytes,
          percent: pct,
          fromCache: false,
          phase: 'downloading',
        });
      }
    }

    bytes = new Uint8Array(loadedBytes);
    let offset = 0;
    for (const chunk of chunks) {
      bytes.set(chunk, offset);
      offset += chunk.byteLength;
    }
  } else {
    bytes = new Uint8Array(await response.arrayBuffer());
  }

  // Simpan ke Cache API untuk kunjungan berikutnya
  if (cache) {
    try {
      const copyForCache = new Uint8Array(bytes.byteLength);
      copyForCache.set(bytes);
      await cache.put(
        url,
        new Response(copyForCache.buffer, {
          status: 200,
          headers: {
            'Content-Type': 'application/octet-stream',
            'Content-Length': String(bytes.byteLength),
          },
        })
      );
    } catch {
      // Abaikan kegagalan kuota cache (mis. mode incognito) agar model tetap bisa jalan
    }
  }

  onProgress?.({
    modelKey: assignment.key,
    file: assignment.file,
    loadedBytes: bytes.byteLength,
    totalBytes: bytes.byteLength,
    percent: 100,
    fromCache: false,
    phase: 'compiling',
  });

  return bytes;
}

async function createAndWarmupSession(
  bytes: Uint8Array,
  assignment: ModelAssignment,
  onProgress?: (progress: ModelLoadProgress) => void
): Promise<ort.InferenceSession> {
  const session = await ort.InferenceSession.create(bytes, {
    executionProviders: [assignment.backend],
    graphOptimizationLevel: 'all',
  });

  // Warmup 1x dengan explicit tensor.dispose() agar shader WebGPU terkompilasi sebelum Mulai
  const inName = session.inputNames[0];
  if (inName) {
    const dummyData = new Float32Array(3 * assignment.imgsz * assignment.imgsz);
    const dummyTensor = new ort.Tensor('float32', dummyData, [
      1,
      3,
      assignment.imgsz,
      assignment.imgsz,
    ]);
    let outputs: ort.InferenceSession.OnnxValueMapType | undefined;
    try {
      outputs = await session.run({ [inName]: dummyTensor });
    } finally {
      dummyTensor.dispose();
      if (outputs) {
        for (const tensor of Object.values(outputs)) {
          tensor.dispose();
        }
      }
    }
  }

  onProgress?.({
    modelKey: assignment.key,
    file: assignment.file,
    loadedBytes: bytes.byteLength,
    totalBytes: bytes.byteLength,
    percent: 100,
    fromCache: false,
    phase: 'ready',
  });

  return session;
}

/**
 * Jalankan 1 forward pass dengan `try / finally` `tensor.dispose()` eksplisit
 * untuk mencegah kebocoran memori GPU VRAM / WASM heap.
 */
export async function runSessionFloat32(
  session: ort.InferenceSession,
  inputData: Float32Array,
  dims: readonly [number, number, number, number]
): Promise<SessionRunOutput> {
  const inName = session.inputNames[0];
  const outName = session.outputNames[0];
  if (!inName || !outName) {
    throw new Error('Metadata input/output sesi ONNX tidak lengkap.');
  }

  const inputTensor = new ort.Tensor('float32', inputData, [...dims]);
  let outputs: ort.InferenceSession.OnnxValueMapType | undefined;

  try {
    outputs = await session.run({ [inName]: inputTensor });
    const outTensor = outputs[outName];
    if (!outTensor) {
      throw new Error(`Output tensor "${outName}" tidak ditemukan.`);
    }
    const raw = await outTensor.getData();
    // Salin ke Float32Array JS terpisah sebelum membuang tensor GPU/WASM!
    const copied = new Float32Array(raw.length);
    copied.set(raw as Float32Array);
    return { data: copied, dims: [...outTensor.dims] };
  } finally {
    inputTensor.dispose();
    if (outputs) {
      for (const tensor of Object.values(outputs)) {
        tensor.dispose();
      }
    }
  }
}

/** Pasang listener WebGPU `device.lost` bila device ORT WebGPU tersedia. */
export function attachWebGpuDeviceLostHandler(onLost: (reason: string) => void): void {
  const webgpuEnv = (ort.env as { webgpu?: { device?: WebGpuDeviceLike } }).webgpu;
  const device = webgpuEnv?.device;
  if (!device || !device.lost) return;

  device.lost.then((info) => {
    const detail = info?.message || info?.reason || 'WebGPU device lost';
    onLost(detail);
  });
}

/** Cek apakah error runtime mengindikasikan kegagalan/kehilangan WebGPU device. */
export function isWebGpuRuntimeError(err: unknown): boolean {
  const text = err instanceof Error ? err.message : String(err);
  return /webgpu|gpu|device.*lost|shader|wgpu|adapter|validation error/i.test(text);
}

/** Lepas seluruh sesi ONNX secara bersih (mencegah leak VRAM/WASM saat fallback/reset). */
export async function releaseSessionBundle(bundle: OrtSessionBundle | null): Promise<void> {
  if (!bundle) return;
  const sessions = [bundle.personSession, bundle.attributeSession, bundle.classifierSession];
  for (const s of sessions) {
    try {
      await s.release();
    } catch {
      // Abaikan error release bila device GPU sudah hilang
    }
  }
}

/** Inisialisasi 3 sesi model (mendukung sesi campuran WebGPU + WASM) dengan fallback otomatis ke WASM. */
export async function initializeSessionBundle(options: {
  readonly modelBaseUrl: string;
  readonly ortWasmPath?: string;
  readonly forceWasm?: boolean;
  readonly onProgress?: (progress: ModelLoadProgress) => void;
  readonly onDeviceLost?: (reason: string) => void;
}): Promise<{ readonly bundle: OrtSessionBundle; readonly fallbackReason: string | null }> {
  const hw = await detectHardwareCapabilities(options.forceWasm ?? false);
  configureOrtEnv(options.ortWasmPath ?? '/ort/', hw.wasmThreads);

  const primarySet = selectRuntimeModelSet(hw.capabilities);

  try {
    const bundle = await loadBundleForSet(primarySet, hw, options.modelBaseUrl, options.onProgress);
    if (primarySet.tier !== 'wasm_cpu' && options.onDeviceLost) {
      attachWebGpuDeviceLostHandler(options.onDeviceLost);
    }
    return { bundle, fallbackReason: null };
  } catch (err) {
    // Jika WebGPU gagal saat init/warmup -> fallback otomatis ke WASM multi-thread
    if (primarySet.tier === 'wasm_cpu') {
      throw err;
    }
    const reason = err instanceof Error ? err.message : String(err);
    const wasmCaps: HardwareCapabilities = {
      ...hw.capabilities,
      webgpuAvailable: false,
      shaderF16: false,
    };
    const wasmSet = selectRuntimeModelSet(wasmCaps);
    const wasmHw: DetectedHardware = {
      capabilities: wasmCaps,
      adapterDesc: `Fallback WASM (${hw.wasmThreads}T)`,
      wasmThreads: hw.wasmThreads,
    };
    const bundle = await loadBundleForSet(wasmSet, wasmHw, options.modelBaseUrl, options.onProgress);
    return { bundle, fallbackReason: reason };
  }
}

async function loadBundleForSet(
  modelSet: RuntimeModelSet,
  hw: DetectedHardware,
  modelBaseUrl: string,
  onProgress?: (progress: ModelLoadProgress) => void
): Promise<OrtSessionBundle> {
  const created: ort.InferenceSession[] = [];
  try {
    const personBytes = await fetchModelBytesWithCache(modelBaseUrl, modelSet.person, onProgress);
    const personSession = await createAndWarmupSession(personBytes, modelSet.person, onProgress);
    created.push(personSession);

    const attrBytes = await fetchModelBytesWithCache(modelBaseUrl, modelSet.attribute, onProgress);
    const attributeSession = await createAndWarmupSession(attrBytes, modelSet.attribute, onProgress);
    created.push(attributeSession);

    const clfBytes = await fetchModelBytesWithCache(modelBaseUrl, modelSet.classifier, onProgress);
    const classifierSession = await createAndWarmupSession(clfBytes, modelSet.classifier, onProgress);
    created.push(classifierSession);

    return {
      capabilities: hw.capabilities,
      adapterDesc: hw.adapterDesc,
      modelSet,
      wasmThreads: hw.wasmThreads,
      personSession,
      attributeSession,
      classifierSession,
    };
  } catch (err) {
    for (const sess of created) {
      try {
        await sess.release();
      } catch {
        // Abaikan error saat rollback
      }
    }
    throw err;
  }
}
