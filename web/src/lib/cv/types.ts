/** Tipe inti deterministik pipeline YOLOv12 + EfficientNetV2-S (port 1:1 dari Python). */

export type BBox = readonly [number, number, number, number]; // [xmin, ymin, xmax, ymax]

export type AttributeClassName =
  | 'pakaian_berkerah'
  | 'jas_almamater'
  | 'kaos_oblong'
  | 'bawahan_panjang'
  | 'sepatu'
  | 'sandal';

export type AttributeRole = 'required_top' | 'required_bottom' | 'required_foot' | 'violation';

export interface ClassMeta {
  readonly id: number;
  readonly name: AttributeClassName;
  readonly displayName: string;
  readonly role: AttributeRole;
}

export interface Detection {
  readonly classId: number;
  readonly className: string;
  readonly confidence: number;
  readonly bbox: BBox;
}

export interface PersonBox {
  readonly trackId: number;
  readonly bbox: BBox;
  readonly confidence: number;
}

export type ComplianceStatus = 'SESUAI' | 'TIDAK SESUAI' | 'BELUM LENGKAP';

export type FusionMode = 'fusion' | 'rule_only' | 'classifier_only';

export interface RuleEvaluation {
  readonly status: ComplianceStatus;
  readonly reason: string;
  readonly activeViolations: readonly string[];
  readonly missingRequired: readonly string[];
  readonly topOk: boolean;
  readonly bottomOk: boolean;
  readonly footOk: boolean;
}

export interface CompliancePrediction {
  readonly label: 'sesuai' | 'tidak_sesuai';
  readonly probSesuai: number;
  readonly probTidakSesuai: number;
}

export interface FusionDecision {
  readonly status: ComplianceStatus;
  readonly reason: string;
  readonly mode: FusionMode;
  readonly ruleStatus: ComplianceStatus;
  readonly probSesuai: number | null;
  readonly probTidakSesuai: number | null;
  readonly activeViolations: readonly string[];
  readonly missingRequired: readonly string[];
}

export interface LetterboxTransform {
  readonly imgsz: number;
  readonly scale: number;
  readonly newWidth: number;
  readonly newHeight: number;
  readonly padX: number;
  readonly padY: number;
}

export interface CropRect {
  readonly x1: number;
  readonly y1: number;
  readonly x2: number;
  readonly y2: number;
  readonly width: number;
  readonly height: number;
}

export interface TrackedPerson extends PersonBox {
  /** IoU terhadap posisi track pada tick deteksi sebelumnya (untuk stationary cooldown). */
  readonly prevIoU: number;
  /** True bila posisi pada tick ini hasil prediksi tracker (Stage 0 di-skip). */
  readonly predicted: boolean;
  /** Jumlah tick track ini aktif berturut-turut. */
  readonly ageTicks: number;
  /** Jumlah tick berturut-turut tanpa match Stage 0. */
  readonly missedTicks: number;
}

export type ExecutionBackend = 'webgpu' | 'wasm';

export type PerformanceProfile = 'fast' | 'balanced' | 'accurate';

export interface HardwareCapabilities {
  readonly webgpuAvailable: boolean;
  readonly shaderF16: boolean;
  readonly crossOriginIsolated: boolean;
  readonly hardwareConcurrency: number;
}

export interface ModelAssignment {
  readonly key: string;
  readonly file: string;
  readonly imgsz: number;
  readonly backend: ExecutionBackend;
  readonly sizeMb: number;
}

/** Konfigurasi set bobot final terkunci Gate 0 (opsi 5 file backend-aware). */
export interface RuntimeModelSet {
  readonly tier: 'webgpu_f16' | 'webgpu_mixed_wasm_int8' | 'wasm_cpu';
  readonly recommendedProfile: PerformanceProfile;
  readonly person: ModelAssignment;
  readonly attribute: ModelAssignment;
  readonly classifier: ModelAssignment;
  readonly totalDownloadMb: number;
}

export interface ProfileScheduleConfig {
  readonly profile: PerformanceProfile;
  readonly label: string;
  /** Jalankan Stage 0 tiap N tick (1 = setiap tick). */
  readonly stage0EveryNTicks: number;
  /** Maksimum orang terdekat (area bbox terbesar) yang dianalisis per frame. */
  readonly maxActivePersons: number;
  /** Maksimum crop Stage 1 per tick (Infinity = semua orang, 1 = round-robin O(1)). */
  readonly stage1MaxCropsPerTick: number;
  /** Interval minimum (ms) menjalankan Stage 2 EfficientNetV2-S per trackId (0 = tiap tick). */
  readonly classifierIntervalMs: number;
  /** Aktifkan shortcut 1-orang jarak dekat (tinggi bbox >= rasio threshold). */
  readonly allowSinglePersonShortcut: boolean;
  /** Rasio tinggi bbox minimal untuk adaptive single-person shortcut. */
  readonly singlePersonShortcutHeightRatio: number;
  /** Aktifkan perlambatan re-evaluasi saat orang relatif diam & status sudah stabil. */
  readonly enableStationaryCooldown: boolean;
  /** Ambang IoU antar-tick agar track dianggap stasioner. */
  readonly stationaryIoUThreshold: number;
  /** Interval minimum (ms) re-evaluasi Stage 1 untuk track stasioner. */
  readonly stationaryStage1CooldownMs: number;
  /** Faktor pengali interval Stage 2 saat track stasioner. */
  readonly stationaryClassifierMultiplier: number;
  /** Batas interval minimal antar tick AI (ms) agar CPU low-spec tidak jenuh (0 = tanpa cap). */
  readonly minTickIntervalMs: number;
}

export interface Stage1PersonTask {
  readonly trackId: number;
  readonly bbox: BBox;
  readonly cropRect: CropRect;
  readonly useFullFrameShortcut: boolean;
}

export interface TickSchedulePlan {
  readonly tickIndex: number;
  readonly runStage0: boolean;
  readonly activePersons: readonly TrackedPerson[];
  readonly stage1Tasks: readonly Stage1PersonTask[];
  readonly stage1ReusedTrackIds: readonly number[];
  readonly stage2TrackIds: readonly number[];
  readonly stage2ReusedTrackIds: readonly number[];
}

export interface HistoryEventCandidate {
  readonly trackId: number;
  readonly timestampMs: number;
  readonly triggerType: 'initial_stable' | 'status_changed';
  readonly previousStatus: ComplianceStatus | null;
  readonly status: ComplianceStatus;
  readonly reason: string;
  readonly probSesuai: number | null;
  readonly probTidakSesuai: number | null;
  readonly attributes: readonly Detection[];
  readonly bbox: BBox;
}
