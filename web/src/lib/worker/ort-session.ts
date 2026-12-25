/**
 * Manajemen sesi `onnxruntime-web` di Web Worker:
 * - Deteksi hardware (`WebGPU + shader-f16`, sesi campuran `WebGPU + WASM`, `WASM multi-thread`, & mode mobile hemat RAM)
 * - Cache API persisten (`attire-onnx-models-v1`) dengan streaming 1x pre-allocated buffer
 * - Manajemen memori eksplisit (`try / finally` `tensor.dispose()` & pelepasan buffer segera pasca-create)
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

function detectMobileUaInWorker(): boolean {
  if (typeof navigator === 'undefined') return false;
  return /iPad|iPhone|iPod|Android/i.test(navigator.userAgent || '');
}

/** Deteksi WebGPU, `shader-f16`, `crossOriginIsolated`, & jumlah thread WASM optimal. */
export async function detectHardwareCapabilities(
  forceWasm = false,
  lowMemory = false
): Promise<DetectedHardware> {
  const crossOriginIsolated = Boolean(globalThis.crossOriginIsolated);
  const hardwareConcurrency =
    typeof navigator !== 'undefined' && navigator.hardwareConcurrency
      ? navigator.hardwareConcurrency
      : 4;
  // Di iOS Safari / mobile, kunci ke 1 thread WASM agar tidak memicu nested pthread Worker OOM
  const wasmThreads = lowMemory
    ? 1
    : crossOriginIsolated
      ? Math.min(4, Math.max(1, hardwareConcurrency))
      : 1;

  let webgpuAvailable = false;
  let shaderF16 = false;
  let adapterDesc = lowMemory ? 'CPU / WASM (Mode Mobile Hemat RAM)' : 'CPU / WASM';

  if (
    !forceWasm &&
    !lowMemory &&
    typeof navigator !== 'undefined' &&
    'gpu' in navigator &&
    navigator.gpu
  ) {
    try {
      const gpu = navigator.gpu as unknown as WebGpuNavigatorLike;
      const adapter = await gpu.requestAdapter();
      if (adapter) {
        webgpuAvailable = true;
        shaderF16 = adapter.features.has('shader-f16');
        const info = adapter.info;
        if (info) {
          const desc =
            `${info.vendor ?? ''} ${info.architecture ?? ''} ${info.description ?? ''}`.trim();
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
  ort.env.wasm.proxy = false;
}

/**
 * Unduh bobot `.onnx` dengan Cache API persisten + streaming 1x pre-allocated buffer
 * (menghindari duplikasi chunks[] + copyForCache di RAM) sebelum InferenceSession.create().
 */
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
    throw new Error(
      `Gagal mengunduh model ${assignment.file} dari ${url} (HTTP ${response.status})`
    );
  }

  const contentLengthHeader = response.headers.get('content-length');
  const parsedContentLength = contentLengthHeader ? Number(contentLengthHeader) : 0;
  const hasExactContentLength =
    Number.isFinite(parsedContentLength) && parsedContentLength > 0;
  const totalBytes = hasExactContentLength ? parsedContentLength : estTotal;

  let bytes: Uint8Array;
  if (response.body) {
    const reader = response.body.getReader();
    let loadedBytes = 0;

    if (hasExactContentLength) {
      // Pre-alokasi 1x buffer agar puncak memori hanya 1x ukuran model (tanpa chunks[] terpisah)
      const prealloc = new Uint8Array(parsedContentLength);
      let overflowChunks: Uint8Array[] | null = null;

      while (true) {
        const { done, value } = await reader.read();
        if (done) break;
        if (value) {
          if (!overflowChunks && loadedBytes + value.byteLength <= prealloc.byteLength) {
            prealloc.set(value, loadedBytes);
          } else {
            // Fallback defensif bila ukuran stream aktual melebihi Content-Length
            if (!overflowChunks) {
              overflowChunks = [prealloc.subarray(0, loadedBytes)];
            }
            overflowChunks.push(value);
          }
          loadedBytes += value.byteLength;
          const pct = Math.min(99, Math.round((loadedBytes / totalBytes) * 100));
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

      if (overflowChunks) {
        bytes = new Uint8Array(loadedBytes);
        let offset = 0;
        for (const chunk of overflowChunks) {
          bytes.set(chunk, offset);
          offset += chunk.byteLength;
        }
        overflowChunks.length = 0;
      } else if (loadedBytes === prealloc.byteLength) {
        bytes = prealloc;
      } else {
        bytes = prealloc.slice(0, loadedBytes);
      }
    } else {
      // Fallback jika server tidak mengirimkan header Content-Length
      const chunks: Uint8Array[] = [];
      while (true) {
        const { done, value } = await reader.read();
        if (done) break;
        if (value) {
          chunks.push(value);
          loadedBytes += value.byteLength;
          const pct =
            totalBytes > 0 ? Math.min(99, Math.round((loadedBytes / totalBytes) * 100)) : 50;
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
      chunks.length = 0;
    }
  } else {
    bytes = new Uint8Array(await response.arrayBuffer());
  }

  // Simpan ke Cache API dan tunggu selesai SEBELUM InferenceSession.create() tanpa duplikasi buffer 2x
  if (cache) {
    try {
      const bufferForCache =
        bytes.byteOffset === 0 && bytes.byteLength === bytes.buffer.byteLength
          ? bytes.buffer
          : bytes.slice().buffer;
      await cache.put(
        url,
        new Response(bufferForCache as ArrayBuffer, {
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
  lowMemory: boolean,
  onProgress?: (progress: ModelLoadProgress) => void
): Promise<ort.InferenceSession> {
  const sessionOptions: ort.InferenceSession.SessionOptions = {
    executionProviders: [assignment.backend],
    graphOptimizationLevel: lowMemory ? 'basic' : 'all',
    enableCpuMemArena: !lowMemory,
    enableMemPattern: !lowMemory,
  };
  const session = await ort.InferenceSession.create(bytes, sessionOptions);

  // Warmup 1x untuk desktop/WebGPU agar shader terkompilasi sebelum Mulai;
  // di mode mobile hemat RAM (WASM CPU), lewati dummy warmup untuk mencegah lonjakan RAM awal.
  const inName = session.inputNames[0];
  if (!lowMemory && inName) {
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

/** Muat 1 sesi secara terisolasi agar buffer `.onnx` mentah segera keluar scope & bebas GC. */
async function loadSingleSession(
  modelBaseUrl: string,
  assignment: ModelAssignment,
  lowMemory: boolean,
  onProgress?: (progress: ModelLoadProgress) => void
): Promise<ort.InferenceSession> {
  let bytes: Uint8Array | null = await fetchModelBytesWithCache(
    modelBaseUrl,
    assignment,
    onProgress
  );
  try {
    return await createAndWarmupSession(bytes, assignment, lowMemory, onProgress);
  } finally {
    bytes = null;
  }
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

/** Inisialisasi 3 sesi model (desktop WebGPU/WASM 4T atau mobile WASM 1T hemat RAM) dengan fallback otomatis. */
export async function initializeSessionBundle(options: {
  readonly modelBaseUrl: string;
  readonly ortWasmPath?: string;
  readonly forceWasm?: boolean;
  readonly lowMemory?: boolean;
  readonly onProgress?: (progress: ModelLoadProgress) => void;
  readonly onDeviceLost?: (reason: string) => void;
}): Promise<{ readonly bundle: OrtSessionBundle; readonly fallbackReason: string | null }> {
  const lowMemory = options.lowMemory ?? detectMobileUaInWorker();
  const forceWasm = options.forceWasm ?? lowMemory;
  const hw = await detectHardwareCapabilities(forceWasm, lowMemory);
  configureOrtEnv(options.ortWasmPath ?? '/ort/', hw.wasmThreads);

  const primarySet = selectRuntimeModelSet(hw.capabilities);

  try {
    const bundle = await loadBundleForSet(
      primarySet,
      hw,
      options.modelBaseUrl,
      lowMemory,
      options.onProgress
    );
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
    const bundle = await loadBundleForSet(
      wasmSet,
      wasmHw,
      options.modelBaseUrl,
      lowMemory,
      options.onProgress
    );
    return { bundle, fallbackReason: reason };
  }
}

async function loadBundleForSet(
  modelSet: RuntimeModelSet,
  hw: DetectedHardware,
  modelBaseUrl: string,
  lowMemory: boolean,
  onProgress?: (progress: ModelLoadProgress) => void
): Promise<OrtSessionBundle> {
  const created: ort.InferenceSession[] = [];
  try {
    const personSession = await loadSingleSession(
      modelBaseUrl,
      modelSet.person,
      lowMemory,
      onProgress
    );
    created.push(personSession);

    const attributeSession = await loadSingleSession(
      modelBaseUrl,
      modelSet.attribute,
      lowMemory,
      onProgress
    );
    created.push(attributeSession);

    const classifierSession = await loadSingleSession(
      modelBaseUrl,
      modelSet.classifier,
      lowMemory,
      onProgress
    );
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
