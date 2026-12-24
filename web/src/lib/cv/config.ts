/** Single source of truth konfigurasi 6 kelas, threshold, fusion, & 5 bobot ONNX Gate 0. */

import type {
  AttributeClassName,
  ClassMeta,
  FusionMode,
  HardwareCapabilities,
  ModelAssignment,
  PerformanceProfile,
  ProfileScheduleConfig,
  RuntimeModelSet,
} from './types.js';

export const ATTIRE_CLASSES: readonly ClassMeta[] = [
  { id: 0, name: 'pakaian_berkerah', displayName: 'Pakaian Berkerah', role: 'required_top' },
  { id: 1, name: 'jas_almamater', displayName: 'Jas Almamater', role: 'required_top' },
  { id: 2, name: 'kaos_oblong', displayName: 'Kaos Oblong', role: 'violation' },
  { id: 3, name: 'bawahan_panjang', displayName: 'Bawahan Panjang', role: 'required_bottom' },
  { id: 4, name: 'sepatu', displayName: 'Sepatu', role: 'required_foot' },
  { id: 5, name: 'sandal', displayName: 'Sandal', role: 'violation' },
] as const;

export const CLASS_ID_TO_NAME: Readonly<Record<number, AttributeClassName>> = {
  0: 'pakaian_berkerah',
  1: 'jas_almamater',
  2: 'kaos_oblong',
  3: 'bawahan_panjang',
  4: 'sepatu',
  5: 'sandal',
};

export const CLASS_NAME_TO_ID: Readonly<Record<AttributeClassName, number>> = {
  pakaian_berkerah: 0,
  jas_almamater: 1,
  kaos_oblong: 2,
  bawahan_panjang: 3,
  sepatu: 4,
  sandal: 5,
};

export const DEFAULT_THRESHOLDS = {
  personConf: 0.5,
  attributeConfDefault: 0.45,
  iouNms: 0.5,
  associationMinIoA: 0.5,
  perClass: {
    pakaian_berkerah: 0.45,
    jas_almamater: 0.45,
    kaos_oblong: 0.45,
    bawahan_panjang: 0.45,
    sepatu: 0.4,
    sandal: 0.4,
  } as Readonly<Record<AttributeClassName, number>>,
} as const;

export const DEFAULT_FUSION_CONFIG = {
  mode: 'fusion' as FusionMode,
  classifierVetoThreshold: 0.8,
  almamaterOverridesTshirt: true,
  smoothingWindow: 15,
  maxStaleFrames: 90,
  bottomEdgeMarginPx: 10,
  personPadRatio: 0.1,
} as const;

export const CLASSIFIER_CONFIG = {
  classNames: ['tidak_sesuai', 'sesuai'] as const,
  idxTidakSesuai: 0,
  idxSesuai: 1,
  imgsz: 224,
  letterboxFill: 114,
  bakedNormalization: true,
  bakedSoftmax: true,
} as const;

/** Set 5 berkas ONNX terkunci dari evaluasi Gate 0 (total ~90.64 MB, tanpa FP32 77 MB). */
export const LOCKED_ONNX_MODELS = {
  person640: {
    key: 'person_640',
    file: 'yolo12n_person_640.onnx',
    imgsz: 640,
    sizeMb: 10.21,
  },
  person320: {
    key: 'person_320',
    file: 'yolo12n_person_320.onnx',
    imgsz: 320,
    sizeMb: 10.09,
  },
  attribute640: {
    key: 'attribute_640',
    file: 'yolo12n_attire_v1_640.onnx',
    imgsz: 640,
    sizeMb: 10.14,
  },
  classifierFp16: {
    key: 'classifier_fp16',
    file: 'effnetv2s_compliance_v1_224_fp16.onnx',
    imgsz: 224,
    sizeMb: 38.56,
  },
  classifierInt8: {
    key: 'classifier_int8',
    file: 'effnetv2s_compliance_v1_224_int8.onnx',
    imgsz: 224,
    sizeMb: 21.64,
  },
} as const;

/** Pilih set bobot & execution provider per stage berdasarkan kemampuan perangkat. */
export function selectRuntimeModelSet(caps: HardwareCapabilities): RuntimeModelSet {
  if (caps.webgpuAvailable && caps.shaderF16) {
    const person: ModelAssignment = { ...LOCKED_ONNX_MODELS.person640, backend: 'webgpu' };
    const attribute: ModelAssignment = { ...LOCKED_ONNX_MODELS.attribute640, backend: 'webgpu' };
    const classifier: ModelAssignment = { ...LOCKED_ONNX_MODELS.classifierFp16, backend: 'webgpu' };
    return {
      tier: 'webgpu_f16',
      recommendedProfile: 'balanced',
      person,
      attribute,
      classifier,
      totalDownloadMb: Number((person.sizeMb + attribute.sizeMb + classifier.sizeMb).toFixed(2)),
    };
  }

  if (caps.webgpuAvailable && !caps.shaderF16) {
    // Hindari INT8 QDQ di WebGPU (partitioning 1.804 ms) & hindari FP32 77 MB -> hybrid WebGPU + WASM INT8
    const person: ModelAssignment = { ...LOCKED_ONNX_MODELS.person640, backend: 'webgpu' };
    const attribute: ModelAssignment = { ...LOCKED_ONNX_MODELS.attribute640, backend: 'webgpu' };
    const classifier: ModelAssignment = { ...LOCKED_ONNX_MODELS.classifierInt8, backend: 'wasm' };
    return {
      tier: 'webgpu_mixed_wasm_int8',
      recommendedProfile: 'balanced',
      person,
      attribute,
      classifier,
      totalDownloadMb: Number((person.sizeMb + attribute.sizeMb + classifier.sizeMb).toFixed(2)),
    };
  }

  const person: ModelAssignment = { ...LOCKED_ONNX_MODELS.person320, backend: 'wasm' };
  const attribute: ModelAssignment = { ...LOCKED_ONNX_MODELS.attribute640, backend: 'wasm' };
  const classifier: ModelAssignment = { ...LOCKED_ONNX_MODELS.classifierInt8, backend: 'wasm' };
  return {
    tier: 'wasm_cpu',
    recommendedProfile: 'fast',
    person,
    attribute,
    classifier,
    totalDownloadMb: Number((person.sizeMb + attribute.sizeMb + classifier.sizeMb).toFixed(2)),
  };
}

/** Bangun parameter jadwal untuk profil Cepat / Seimbang / Akurasi Penuh (tanpa reload model). */
export function getProfileScheduleConfig(
  profile: PerformanceProfile,
  isWasmOnly = false
): ProfileScheduleConfig {
  switch (profile) {
    case 'fast':
      return {
        profile: 'fast',
        label: 'Cepat (Hemat CPU)',
        stage0EveryNTicks: isWasmOnly ? 3 : 2,
        maxActivePersons: 2,
        stage1MaxCropsPerTick: 1,
        classifierIntervalMs: 1000,
        allowSinglePersonShortcut: true,
        singlePersonShortcutHeightRatio: 0.75,
        enableStationaryCooldown: true,
        stationaryIoUThreshold: 0.92,
        stationaryStage1CooldownMs: 650,
        stationaryClassifierMultiplier: 2,
        minTickIntervalMs: isWasmOnly ? 120 : 0,
      };
    case 'balanced':
      return {
        profile: 'balanced',
        label: 'Seimbang (Default)',
        stage0EveryNTicks: isWasmOnly ? 2 : 1,
        maxActivePersons: 3,
        stage1MaxCropsPerTick: isWasmOnly ? 1 : 2,
        classifierIntervalMs: 500,
        allowSinglePersonShortcut: true,
        singlePersonShortcutHeightRatio: 0.75,
        enableStationaryCooldown: true,
        stationaryIoUThreshold: 0.92,
        stationaryStage1CooldownMs: 400,
        stationaryClassifierMultiplier: 2,
        minTickIntervalMs: 0,
      };
    case 'accurate':
      return {
        profile: 'accurate',
        label: 'Akurasi Penuh (Setara TA)',
        stage0EveryNTicks: 1,
        maxActivePersons: Number.POSITIVE_INFINITY,
        stage1MaxCropsPerTick: Number.POSITIVE_INFINITY,
        classifierIntervalMs: 0,
        allowSinglePersonShortcut: false,
        singlePersonShortcutHeightRatio: 1.0,
        enableStationaryCooldown: false,
        stationaryIoUThreshold: 1.0,
        stationaryStage1CooldownMs: 0,
        stationaryClassifierMultiplier: 1,
        minTickIntervalMs: 0,
      };
  }
}

export function buildPerClassIdThresholds(
  perClassByName: Readonly<Record<string, number>> | null | undefined
): Record<number, number> | undefined {
  if (!perClassByName) return undefined;
  const out: Record<number, number> = {};
  for (const meta of ATTIRE_CLASSES) {
    const val = perClassByName[meta.name];
    if (val !== undefined) {
      out[meta.id] = val;
    }
  }
  return out;
}
