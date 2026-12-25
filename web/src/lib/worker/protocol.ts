/** Kontrak pesan ber-tipe kuat antara Main Thread (`engine.svelte.ts`) dan `inference.worker.ts`. */

import type {
  BBox,
  ComplianceStatus,
  Detection,
  FusionMode,
  HardwareCapabilities,
  HistoryEventCandidate,
  PerformanceProfile,
  RuntimeModelSet,
} from '../cv/types.js';

export interface ModelLoadProgress {
  readonly modelKey: string;
  readonly file: string;
  readonly loadedBytes: number;
  readonly totalBytes: number;
  readonly percent: number;
  readonly fromCache: boolean;
  readonly phase: 'downloading' | 'compiling' | 'ready';
}

export interface PersonFrameAnalysis {
  readonly trackId: number;
  readonly bbox: BBox;
  readonly confidence: number;
  readonly predicted: boolean;
  readonly fullBodyVisible: boolean;
  readonly status: ComplianceStatus;
  readonly rawStatus: ComplianceStatus;
  readonly reason: string;
  readonly probSesuai: number | null;
  readonly probTidakSesuai: number | null;
  readonly activeViolations: readonly string[];
  readonly missingRequired: readonly string[];
  readonly attributes: readonly Detection[];
}

export interface FrameTimingReport {
  readonly personMs: number;
  readonly attributeMs: number;
  readonly classifierMs: number;
  readonly fusionMs: number;
  readonly totalMs: number;
  readonly fps: number;
  readonly stage0Skipped: boolean;
  readonly stage1CropsRun: number;
  readonly stage2CropsRun: number;
}

export interface WorkerFrameResult {
  readonly frameId: number;
  readonly timestampMs: number;
  readonly frameWidth: number;
  readonly frameHeight: number;
  readonly persons: readonly PersonFrameAnalysis[];
  readonly unassignedAttributes: readonly Detection[];
  readonly historyEvents: readonly HistoryEventCandidate[];
  readonly timing: FrameTimingReport;
  readonly activeConf: number;
  readonly profile: PerformanceProfile;
  readonly tier: RuntimeModelSet['tier'];
}

export interface WorkerInitPayload {
  readonly modelBaseUrl: string;
  readonly ortWasmPath?: string;
  readonly forceWasm?: boolean;
  /** Profil hemat RAM untuk iOS Safari / mobile: WASM 1 thread, tier 41,87 MB, tanpa MemArena. */
  readonly lowMemory?: boolean;
}

export interface WorkerRuntimeConfig {
  readonly confOverride?: number | null;
  readonly fusionMode?: FusionMode;
  readonly profile?: PerformanceProfile;
  readonly selectedTrackId?: number | null;
}

export type WorkerRequest =
  | { readonly type: 'INIT'; readonly payload: WorkerInitPayload }
  | {
      readonly type: 'INFER_FRAME';
      readonly frameId: number;
      readonly bitmap: ImageBitmap;
      readonly nowMs: number;
      readonly track: boolean;
      readonly forceAllStages: boolean;
      readonly immediateHistory?: boolean;
    }
  | { readonly type: 'SET_CONFIG'; readonly payload: WorkerRuntimeConfig }
  | { readonly type: 'RESET' }
  | { readonly type: 'RELEASE' };

export type WorkerResponse =
  | { readonly type: 'PROGRESS'; readonly progress: ModelLoadProgress }
  | {
      readonly type: 'READY';
      readonly capabilities: HardwareCapabilities;
      readonly adapterDesc: string;
      readonly modelSet: RuntimeModelSet;
      readonly wasmThreads: number;
      readonly profile: PerformanceProfile;
    }
  | { readonly type: 'FRAME_RESULT'; readonly result: WorkerFrameResult }
  | { readonly type: 'FRAME_DROPPED'; readonly frameId: number }
  | {
      readonly type: 'BACKEND_FALLBACK';
      readonly reason: string;
      readonly previousTier: RuntimeModelSet['tier'];
      readonly newModelSet: RuntimeModelSet;
      readonly newProfile: PerformanceProfile;
    }
  | { readonly type: 'RESET_ACK' }
  | { readonly type: 'ERROR'; readonly message: string; readonly fatal: boolean };
