/**
 * Singleton Inference Engine Store (Svelte 5 Runes).
 *
 * Hidup di root `+layout.svelte` sehingga sesi ONNX & Web Worker tetap hangat saat
 * pengguna berpindah menu (`/dashboard` <-> `/monitoring` <-> `/tentang`), sementara
 * stream kamera dilepas dengan bersih ketika keluar dari `/monitoring`.
 */

import { browser } from '$app/environment';
import { env } from '$env/dynamic/public';

import { DEFAULT_FUSION_CONFIG, DEFAULT_THRESHOLDS } from '$lib/cv/config.js';
import type {
  FusionMode,
  HardwareCapabilities,
  PerformanceProfile,
  RuntimeModelSet,
} from '$lib/cv/types.js';
import type {
  ModelLoadProgress,
  WorkerFrameResult,
  WorkerRequest,
  WorkerResponse,
} from '$lib/worker/protocol.js';

export type EngineStatus = 'idle' | 'loading' | 'ready' | 'error';

export type FrameResultListener = (result: WorkerFrameResult) => void;

/** Deteksi perangkat mobile / iOS WebKit (termasuk iPadOS desktop-UA via maxTouchPoints). */
function detectMobileOrIOS(): boolean {
  if (typeof navigator === 'undefined') return false;
  const ua = navigator.userAgent || '';
  const isIOSUa = /iPad|iPhone|iPod/i.test(ua);
  const isIPadOSDesktopUa =
    /Macintosh/i.test(ua) &&
    typeof navigator.maxTouchPoints === 'number' &&
    navigator.maxTouchPoints > 1;
  const isAndroid = /Android/i.test(ua);
  return isIOSUa || isIPadOSDesktopUa || isAndroid;
}

class InferenceEngineStore {
  status = $state<EngineStatus>('idle');
  capabilities = $state<HardwareCapabilities | null>(null);
  adapterDesc = $state<string>('Mendeteksi perangkat...');
  modelSet = $state<RuntimeModelSet | null>(null);
  wasmThreads = $state<number>(1);
  profile = $state<PerformanceProfile>('balanced');
  confThreshold = $state<number>(DEFAULT_THRESHOLDS.attributeConfDefault);
  fusionMode = $state<FusionMode>(DEFAULT_FUSION_CONFIG.mode);
  selectedTrackId = $state<number | null>(null);

  progressMap = $state<Record<string, ModelLoadProgress>>({});
  lastResult = $state<WorkerFrameResult | null>(null);
  droppedFrames = $state<number>(0);
  fallbackNotice = $state<string | null>(null);
  errorMessage = $state<string | null>(null);
  cameraActive = $state<boolean>(false);

  private worker: Worker | null = null;
  private initStarted = false;
  private frameSeq = 0;
  private activeStream: MediaStream | null = null;
  private readonly frameListeners = new Set<FrameResultListener>();

  /** Persentase progres keseluruhan loading 3 model aktif (0–100). */
  overallProgress = $derived.by(() => {
    const entries = Object.values(this.progressMap);
    if (entries.length === 0) return this.status === 'ready' ? 100 : 0;
    const sum = entries.reduce((acc, item) => {
      if (item.phase === 'ready') return acc + 100;
      if (item.phase === 'compiling') return acc + 95;
      return acc + item.percent * 0.9;
    }, 0);
    return Math.min(100, Math.round(sum / 3));
  });

  /** Label ringkas akselerasi runtime untuk ditampilkan di Tentang Sistem. */
  runtimeBadge = $derived.by(() => {
    if (this.status === 'idle') return 'Belum dimuat';
    if (!this.modelSet) return 'Memuat…';
    switch (this.modelSet.tier) {
      case 'webgpu_f16':
        return 'WebGPU FP16';
      case 'webgpu_mixed_wasm_int8':
        return `WebGPU + WASM ${this.wasmThreads}T`;
      case 'wasm_cpu':
        return `WASM ${this.wasmThreads}T (CPU)`;
    }
  });

  /** Inisialisasi Web Worker tepat 1 kali secara lazy saat pengguna membuka /monitoring (idempotent). */
  initOnce(options?: { readonly forceWasm?: boolean; readonly lowMemory?: boolean }): void {
    if (!browser) return;
    if (this.initStarted && this.status !== 'error') return;
    if (this.worker) {
      this.worker.terminate();
      this.worker = null;
    }
    this.initStarted = true;
    this.status = 'loading';
    this.errorMessage = null;
    this.progressMap = {};

    const lowMemory = options?.lowMemory ?? detectMobileOrIOS();
    const forceWasm = options?.forceWasm ?? lowMemory;
    const modelBaseUrl = (env.PUBLIC_MODEL_BASE_URL || '/models').replace(/\/+$/, '');

    try {
      this.worker = new Worker(new URL('../worker/inference.worker.ts', import.meta.url), {
        type: 'module',
      });
      this.worker.onmessage = (ev: MessageEvent<WorkerResponse>) => {
        this.handleWorkerMessage(ev.data);
      };
      this.worker.onerror = (ev) => {
        this.status = 'error';
        this.errorMessage = ev.message || 'Kesalahan internal Web Worker.';
      };

      const initReq: WorkerRequest = {
        type: 'INIT',
        payload: {
          modelBaseUrl,
          ortWasmPath: '/ort/',
          forceWasm,
          lowMemory,
        },
      };
      this.worker.postMessage(initReq);
    } catch (err) {
      this.status = 'error';
      this.errorMessage = err instanceof Error ? err.message : String(err);
    }
  }

  /** Kirim 1 frame sebagai Transferable `ImageBitmap` (zero-copy) ke Web Worker. */
  sendFrame(
    bitmap: ImageBitmap,
    options: {
      readonly nowMs?: number;
      readonly track: boolean;
      readonly forceAllStages?: boolean;
      readonly immediateHistory?: boolean;
    }
  ): number | null {
    if (!this.worker || this.status !== 'ready') {
      bitmap.close();
      return null;
    }
    const frameId = ++this.frameSeq;
    const req: WorkerRequest = {
      type: 'INFER_FRAME',
      frameId,
      bitmap,
      nowMs: options.nowMs ?? Date.now(),
      track: options.track,
      forceAllStages: options.forceAllStages ?? false,
      immediateHistory: options.immediateHistory ?? false,
    };
    this.worker.postMessage(req, [bitmap]);
    return frameId;
  }

  setProfile(nextProfile: PerformanceProfile): void {
    this.profile = nextProfile;
    this.postConfig({ profile: nextProfile });
  }

  setConfThreshold(nextConf: number): void {
    const clamped = Math.max(0.05, Math.min(0.95, Number(nextConf.toFixed(2))));
    this.confThreshold = clamped;
    this.postConfig({ confOverride: clamped });
  }

  setFusionMode(mode: FusionMode): void {
    this.fusionMode = mode;
    this.postConfig({ fusionMode: mode });
  }

  setSelectedTrackId(trackId: number | null): void {
    this.selectedTrackId = trackId;
    this.postConfig({ selectedTrackId: trackId });
  }

  resetSession(): void {
    this.lastResult = null;
    this.selectedTrackId = null;
    this.droppedFrames = 0;
    this.worker?.postMessage({ type: 'RESET' } satisfies WorkerRequest);
  }

  /** Daftarkan listener hasil inferensi frame (mis. untuk halaman Live Monitoring). */
  subscribeFrameResults(listener: FrameResultListener): () => void {
    this.frameListeners.add(listener);
    return () => {
      this.frameListeners.delete(listener);
    };
  }

  /** Simpan referensi `MediaStream` kamera aktif agar dapat dilepas otomatis saat pindah rute. */
  registerCameraStream(stream: MediaStream | null): void {
    if (this.activeStream && this.activeStream !== stream) {
      this.stopStreamTracks(this.activeStream);
    }
    this.activeStream = stream;
    this.cameraActive = Boolean(stream && stream.active);
  }

  /** Lepas seluruh track kamera dengan bersih tanpa membongkar sesi ONNX yang sudah hangat. */
  releaseCameraStream(): void {
    if (this.activeStream) {
      this.stopStreamTracks(this.activeStream);
      this.activeStream = null;
    }
    this.cameraActive = false;
  }

  dismissFallbackNotice(): void {
    this.fallbackNotice = null;
  }

  private stopStreamTracks(stream: MediaStream): void {
    for (const track of stream.getTracks()) {
      try {
        track.stop();
      } catch {
        // Abaikan bila track sudah berhenti
      }
    }
  }

  private postConfig(payload: {
    readonly confOverride?: number | null;
    readonly fusionMode?: FusionMode;
    readonly profile?: PerformanceProfile;
    readonly selectedTrackId?: number | null;
  }): void {
    if (!this.worker) return;
    this.worker.postMessage({ type: 'SET_CONFIG', payload } satisfies WorkerRequest);
  }

  private handleWorkerMessage(msg: WorkerResponse): void {
    switch (msg.type) {
      case 'PROGRESS': {
        this.progressMap = {
          ...this.progressMap,
          [msg.progress.modelKey]: msg.progress,
        };
        break;
      }

      case 'READY': {
        this.capabilities = msg.capabilities;
        this.adapterDesc = msg.adapterDesc;
        this.modelSet = msg.modelSet;
        this.wasmThreads = msg.wasmThreads;
        this.profile = msg.profile;
        this.status = 'ready';
        this.errorMessage = null;
        break;
      }

      case 'FRAME_RESULT': {
        this.lastResult = msg.result;
        for (const listener of this.frameListeners) {
          listener(msg.result);
        }
        break;
      }

      case 'FRAME_DROPPED': {
        this.droppedFrames += 1;
        break;
      }

      case 'BACKEND_FALLBACK': {
        this.modelSet = msg.newModelSet;
        this.profile = msg.newProfile;
        this.adapterDesc = `Fallback WASM (${this.wasmThreads}T)`;
        this.fallbackNotice =
          'Mode akselerasi disesuaikan otomatis agar deteksi tetap berjalan lancar di perangkat ini.';
        break;
      }

      case 'RESET_ACK': {
        break;
      }

      case 'ERROR': {
        this.errorMessage = msg.message;
        if (msg.fatal) {
          this.status = 'error';
        }
        break;
      }
    }
  }
}

export const engineStore = new InferenceEngineStore();
