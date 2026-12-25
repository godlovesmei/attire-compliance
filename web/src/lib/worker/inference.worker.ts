/**
 * Dedicated Web Worker untuk seluruh pipeline Stage 0–3:
 * - Zero main-thread blocking + drop-frame backpressure (`isBusy`)
 * - Manajemen memori eksplisit (`bitmap.close()`, `tensor.dispose()`, reusable buffers)
 * - Fallback otomatis ke WASM multi-thread bila WebGPU `device.lost` terjadi saat sesi live
 */

import {
  CLASSIFIER_CONFIG,
  CLASS_ID_TO_NAME,
  DEFAULT_FUSION_CONFIG,
  DEFAULT_THRESHOLDS,
  HistoryEventTrigger,
  IoUTracker,
  PipelineScheduler,
  TemporalSmoother,
  associateAttributesToPersons,
  buildPerClassIdThresholds,
  computePersonCropRect,
  decodeYoloOutput,
  evaluateRules,
  fuseDecision,
  isFullBodyVisible,
  nmsDetections,
} from '../cv/index.js';
import type {
  CompliancePrediction,
  Detection,
  FusionMode,
  PerformanceProfile,
  TrackedPerson,
} from '../cv/types.js';
import {
  initializeSessionBundle,
  isWebGpuRuntimeError,
  releaseSessionBundle,
  runSessionFloat32,
  type OrtSessionBundle,
} from './ort-session.js';
import { WorkerPreprocessor, closeBitmap } from './preprocess.js';
import type {
  PersonFrameAnalysis,
  WorkerInitPayload,
  WorkerRequest,
  WorkerResponse,
} from './protocol.js';

const preprocessor = new WorkerPreprocessor();
const tracker = new IoUTracker();
const smoother = new TemporalSmoother(
  DEFAULT_FUSION_CONFIG.smoothingWindow,
  DEFAULT_FUSION_CONFIG.maxStaleFrames
);
const historyTrigger = new HistoryEventTrigger();
let scheduler = new PipelineScheduler('balanced', false);

let bundle: OrtSessionBundle | null = null;
let lastInitPayload: WorkerInitPayload | null = null;
let isBusy = false;
let isRecovering = false;
let deviceLostQueuedReason: string | null = null;

// Runtime configurable state
let confOverride: number | null = null;
let fusionMode: FusionMode = DEFAULT_FUSION_CONFIG.mode;
let selectedTrackId: number | null = null;
let activeProfile: PerformanceProfile = 'balanced';

const defaultPerClassIdThresholds = buildPerClassIdThresholds(DEFAULT_THRESHOLDS.perClass);

function post(msg: WorkerResponse): void {
  self.postMessage(msg);
}

async function recoverToWasmFallback(reason: string): Promise<void> {
  if (isRecovering || !lastInitPayload) return;
  if (bundle?.modelSet.tier === 'wasm_cpu') return;

  isRecovering = true;
  const previousTier = bundle?.modelSet.tier ?? 'webgpu_f16';
  try {
    await releaseSessionBundle(bundle);
    bundle = null;

    const { bundle: nextBundle } = await initializeSessionBundle({
      modelBaseUrl: lastInitPayload.modelBaseUrl,
      ortWasmPath: lastInitPayload.ortWasmPath,
      forceWasm: true,
      lowMemory: lastInitPayload.lowMemory,
      onProgress: (progress) => post({ type: 'PROGRESS', progress }),
    });
    bundle = nextBundle;
    activeProfile = nextBundle.modelSet.recommendedProfile;
    scheduler.setProfile(activeProfile, true);
    deviceLostQueuedReason = null;

    post({
      type: 'BACKEND_FALLBACK',
      reason,
      previousTier,
      newModelSet: nextBundle.modelSet,
      newProfile: activeProfile,
    });
  } catch (err) {
    post({
      type: 'ERROR',
      message: `Fallback ke WASM gagal: ${err instanceof Error ? err.message : String(err)}`,
      fatal: true,
    });
  } finally {
    isRecovering = false;
  }
}

async function handleInit(payload: WorkerInitPayload): Promise<void> {
  lastInitPayload = payload;
  deviceLostQueuedReason = null;
  await releaseSessionBundle(bundle);
  bundle = null;

  try {
    const { bundle: loaded, fallbackReason } = await initializeSessionBundle({
      modelBaseUrl: payload.modelBaseUrl,
      ortWasmPath: payload.ortWasmPath,
      forceWasm: payload.forceWasm,
      lowMemory: payload.lowMemory,
      onProgress: (progress) => post({ type: 'PROGRESS', progress }),
      onDeviceLost: (reason) => {
        // Jika sedang inferensi, antrekan recovery tepat setelah frame saat ini selesai
        if (isBusy) {
          deviceLostQueuedReason = reason;
        } else {
          void recoverToWasmFallback(reason);
        }
      },
    });
    bundle = loaded;
    activeProfile = loaded.modelSet.recommendedProfile;
    const isWasmOnly = loaded.modelSet.tier === 'wasm_cpu';
    scheduler = new PipelineScheduler(activeProfile, isWasmOnly);

    post({
      type: 'READY',
      capabilities: loaded.capabilities,
      adapterDesc: loaded.adapterDesc,
      modelSet: loaded.modelSet,
      wasmThreads: loaded.wasmThreads,
      profile: activeProfile,
    });

    if (fallbackReason) {
      post({
        type: 'BACKEND_FALLBACK',
        reason: fallbackReason,
        previousTier: 'webgpu_f16',
        newModelSet: loaded.modelSet,
        newProfile: activeProfile,
      });
    }
  } catch (err) {
    post({
      type: 'ERROR',
      message: `Inisialisasi model gagal: ${err instanceof Error ? err.message : String(err)}`,
      fatal: true,
    });
  }
}

async function runFramePipeline(
  frameId: number,
  bitmap: ImageBitmap,
  nowMs: number,
  track: boolean,
  forceAllStages: boolean,
  immediateHistory: boolean
): Promise<void> {
  if (!bundle) {
    post({ type: 'ERROR', message: 'Sesi ONNX belum siap.', fatal: false });
    return;
  }

  const tStart = performance.now();
  const frameWidth = bitmap.width;
  const frameHeight = bitmap.height;

  // Stage 0: YOLOv12n Person + IoUTracker (atau prediksi tracker saat Stage 0 di-skip)
  const t0 = performance.now();
  const shouldRunS0 = !track || scheduler.shouldRunStage0(tracker.getActiveTrackCount(), forceAllStages);
  let trackedPersons: TrackedPerson[] = [];

  if (shouldRunS0) {
    const pImgsz = bundle.modelSet.person.imgsz;
    const { buffer, transform } = preprocessor.preprocessFrameForYolo(bitmap, pImgsz, 'stage0_person');
    const out = await runSessionFloat32(bundle.personSession, buffer, [1, 3, pImgsz, pImgsz]);
    const decoded = decodeYoloOutput(out.data, out.dims, {
      frameWidth,
      frameHeight,
      transform,
      confThreshold: DEFAULT_THRESHOLDS.personConf,
      iouThreshold: DEFAULT_THRESHOLDS.iouNms,
      targetClassId: 0,
    });
    if (!decoded.finite) {
      throw new Error('Output Stage 0 mengandung NaN/Infinity.');
    }

    if (track) {
      trackedPersons = tracker.update(decoded.detections, frameWidth, frameHeight);
    } else {
      trackedPersons = decoded.detections
        .map((d, idx) => ({
          trackId: idx + 1,
          bbox: d.bbox,
          confidence: d.confidence,
          prevIoU: 0,
          predicted: false,
          ageTicks: 1,
          missedTicks: 0,
        }))
        .sort((a, b) => a.bbox[0] - b.bbox[0]);
    }
  } else {
    trackedPersons = tracker.predictOnly(frameWidth, frameHeight);
  }
  const personMs = performance.now() - t0;

  // Rencanakan jadwal Stage 1 (Round-Robin Per-Crop / Shortcut / Cooldown) & Stage 2 (Throttled)
  const plan = scheduler.planTick({
    persons: trackedPersons,
    frameWidth,
    frameHeight,
    nowMs,
    selectedTrackId,
    forceAllStages: forceAllStages || !track,
    runStage0Flag: shouldRunS0,
  });

  // Stage 1: YOLOv12n Attire 6 kelas (640x640)
  const t1 = performance.now();
  const activeConf = confOverride ?? DEFAULT_THRESHOLDS.attributeConfDefault;
  const perClsThr = confOverride !== null ? undefined : defaultPerClassIdThresholds;
  const aImgsz = bundle.modelSet.attribute.imgsz;

  const freshRawAttrs: Detection[] = [];
  const ranStage1Ids = new Set<number>();

  for (const task of plan.stage1Tasks) {
    const prep = task.useFullFrameShortcut
      ? preprocessor.preprocessFrameForYolo(bitmap, aImgsz, 'stage1_attr')
      : preprocessor.preprocessCropForYolo(bitmap, task.cropRect, aImgsz, 'stage1_attr');

    const out = await runSessionFloat32(bundle.attributeSession, prep.buffer, [1, 3, aImgsz, aImgsz]);
    const decoded = decodeYoloOutput(out.data, out.dims, {
      frameWidth: task.useFullFrameShortcut ? frameWidth : task.cropRect.width,
      frameHeight: task.useFullFrameShortcut ? frameHeight : task.cropRect.height,
      transform: prep.transform,
      confThreshold: activeConf,
      iouThreshold: DEFAULT_THRESHOLDS.iouNms,
      perClassThresholds: perClsThr,
      classIdToName: CLASS_ID_TO_NAME,
    });
    if (!decoded.finite) {
      throw new Error('Output Stage 1 mengandung NaN/Infinity.');
    }

    const ox = task.useFullFrameShortcut ? 0 : task.cropRect.x1;
    const oy = task.useFullFrameShortcut ? 0 : task.cropRect.y1;
    for (const det of decoded.detections) {
      freshRawAttrs.push({
        classId: det.classId,
        className: det.className,
        confidence: det.confidence,
        bbox: [det.bbox[0] + ox, det.bbox[1] + oy, det.bbox[2] + ox, det.bbox[3] + oy],
      });
    }
    ranStage1Ids.add(task.trackId);
  }

  const mergedFreshAttrs = nmsDetections(freshRawAttrs, DEFAULT_THRESHOLDS.iouNms);
  const { perPerson: freshPerPerson, unassigned: unassignedAttributes } =
    associateAttributesToPersons(
      plan.activePersons,
      mergedFreshAttrs,
      DEFAULT_THRESHOLDS.associationMinIoA
    );

  // Perbarui cache atribut untuk track yang baru dijalankan Stage 1
  for (const tid of ranStage1Ids) {
    scheduler.recordStage1Result(tid, freshPerPerson.get(tid) ?? [], nowMs);
  }
  const attributeMs = performance.now() - t1;

  // Stage 2: EfficientNetV2-S (224x224 Separable Lanczos-3 murni TS)
  const t2 = performance.now();
  const cImgsz = bundle.modelSet.classifier.imgsz;
  const stage2Set = new Set<number>(plan.stage2TrackIds);

  for (const person of plan.activePersons) {
    if (!stage2Set.has(person.trackId)) continue;
    const cropRect = computePersonCropRect(
      person.bbox,
      frameWidth,
      frameHeight,
      DEFAULT_FUSION_CONFIG.personPadRatio,
      8
    );
    const visible = isFullBodyVisible(
      person.bbox,
      frameHeight,
      DEFAULT_FUSION_CONFIG.bottomEdgeMarginPx
    );
    if (!cropRect) {
      scheduler.recordStage2Result(person.trackId, null, visible, nowMs);
      continue;
    }

    const chw = preprocessor.preprocessCropForClassifierLanczos(bitmap, cropRect, cImgsz, 'stage2_clf');
    const out = await runSessionFloat32(bundle.classifierSession, chw, [1, 3, cImgsz, cImgsz]);
    const pTidak = out.data[CLASSIFIER_CONFIG.idxTidakSesuai];
    const pSesuai = out.data[CLASSIFIER_CONFIG.idxSesuai];
    if (pTidak === undefined || pSesuai === undefined || !Number.isFinite(pTidak) || !Number.isFinite(pSesuai)) {
      throw new Error('Output Stage 2 EfficientNetV2-S mengandung NaN/Infinity.');
    }

    const pred: CompliancePrediction = {
      label: pSesuai >= pTidak ? 'sesuai' : 'tidak_sesuai',
      probSesuai: pSesuai,
      probTidakSesuai: pTidak,
    };
    scheduler.recordStage2Result(person.trackId, pred, visible, nowMs);
  }
  const classifierMs = performance.now() - t2;

  // Stage 3: Rule Engine + Decision Fusion + Temporal Smoothing + Event-Based History
  const t3 = performance.now();
  if (track) {
    smoother.stepFrame();
  }

  const analyses: PersonFrameAnalysis[] = [];
  for (const person of plan.activePersons) {
    const attrs = ranStage1Ids.has(person.trackId)
      ? (freshPerPerson.get(person.trackId) ?? [])
      : scheduler.getCachedAttributes(person.trackId);
    const pred = scheduler.getCachedPrediction(person.trackId);
    const visible = isFullBodyVisible(
      person.bbox,
      frameHeight,
      DEFAULT_FUSION_CONFIG.bottomEdgeMarginPx
    );

    const ruleEval = evaluateRules(
      attrs.map((a) => a.className),
      {
        fullBodyVisible: visible,
        almamaterOverridesTshirt: DEFAULT_FUSION_CONFIG.almamaterOverridesTshirt,
        allowIncomplete: track,
      }
    );

    const decision = fuseDecision(ruleEval, {
      probSesuai: pred ? pred.probSesuai : null,
      mode: fusionMode,
      classifierVetoThreshold: DEFAULT_FUSION_CONFIG.classifierVetoThreshold,
      fullBodyVisible: visible,
      allowIncomplete: track,
    });

    const smoothedStatus = track ? smoother.update(person.trackId, decision.status) : decision.status;
    if (track) {
      scheduler.recordSmoothedStatus(person.trackId, smoothedStatus);
    }

    analyses.push({
      trackId: person.trackId,
      bbox: person.bbox,
      confidence: person.confidence,
      predicted: person.predicted,
      fullBodyVisible: visible,
      status: smoothedStatus,
      rawStatus: decision.status,
      reason: decision.reason,
      probSesuai: decision.probSesuai,
      probTidakSesuai: decision.probTidakSesuai,
      activeViolations: decision.activeViolations,
      missingRequired: decision.missingRequired,
      attributes: attrs,
    });
  }

  const historyEvents = historyTrigger.evaluate(
    analyses.map((a) => ({
      trackId: a.trackId,
      status: a.status,
      reason: a.reason,
      probSesuai: a.probSesuai,
      probTidakSesuai: a.probTidakSesuai,
      attributes: a.attributes,
      bbox: a.bbox,
    })),
    nowMs,
    { immediate: immediateHistory || !track }
  );

  const fusionMs = performance.now() - t3;
  const totalMs = performance.now() - tStart;
  const fps = totalMs > 0 ? 1000 / totalMs : 0;

  post({
    type: 'FRAME_RESULT',
    result: {
      frameId,
      timestampMs: nowMs,
      frameWidth,
      frameHeight,
      persons: analyses,
      unassignedAttributes,
      historyEvents,
      timing: {
        personMs: Number(personMs.toFixed(2)),
        attributeMs: Number(attributeMs.toFixed(2)),
        classifierMs: Number(classifierMs.toFixed(2)),
        fusionMs: Number(fusionMs.toFixed(2)),
        totalMs: Number(totalMs.toFixed(2)),
        fps: Number(fps.toFixed(1)),
        stage0Skipped: !shouldRunS0,
        stage1CropsRun: plan.stage1Tasks.length,
        stage2CropsRun: plan.stage2TrackIds.length,
      },
      activeConf,
      profile: activeProfile,
      tier: bundle.modelSet.tier,
    },
  });
}

self.onmessage = async (event: MessageEvent<WorkerRequest>) => {
  const msg = event.data;

  switch (msg.type) {
    case 'INIT': {
      await handleInit(msg.payload);
      break;
    }

    case 'SET_CONFIG': {
      if (msg.payload.confOverride !== undefined) {
        confOverride = msg.payload.confOverride;
      }
      if (msg.payload.fusionMode !== undefined) {
        fusionMode = msg.payload.fusionMode;
      }
      if (msg.payload.selectedTrackId !== undefined) {
        selectedTrackId = msg.payload.selectedTrackId;
      }
      if (msg.payload.profile !== undefined) {
        activeProfile = msg.payload.profile;
        const isWasmOnly = bundle?.modelSet.tier === 'wasm_cpu';
        scheduler.setProfile(activeProfile, isWasmOnly);
      }
      break;
    }

    case 'RESET': {
      tracker.reset();
      smoother.reset();
      scheduler.reset();
      historyTrigger.reset();
      post({ type: 'RESET_ACK' });
      break;
    }

    case 'RELEASE': {
      await releaseSessionBundle(bundle);
      bundle = null;
      tracker.reset();
      smoother.reset();
      scheduler.reset();
      historyTrigger.reset();
      break;
    }

    case 'INFER_FRAME': {
      // Drop-frame backpressure: jika worker sibuk atau sedang recovery, langsung tutup bitmap!
      if (isBusy || isRecovering || !bundle) {
        closeBitmap(msg.bitmap);
        post({ type: 'FRAME_DROPPED', frameId: msg.frameId });
        break;
      }

      isBusy = true;
      try {
        await runFramePipeline(
          msg.frameId,
          msg.bitmap,
          msg.nowMs,
          msg.track,
          msg.forceAllStages,
          Boolean(msg.immediateHistory)
        );
      } catch (err) {
        if (bundle && bundle.modelSet.tier !== 'wasm_cpu' && isWebGpuRuntimeError(err)) {
          deviceLostQueuedReason = err instanceof Error ? err.message : String(err);
        } else {
          post({
            type: 'ERROR',
            message: err instanceof Error ? err.message : String(err),
            fatal: false,
          });
        }
      } finally {
        // Wajib bebaskan ImageBitmap di akhir setiap frame
        closeBitmap(msg.bitmap);
        isBusy = false;
      }

      if (deviceLostQueuedReason) {
        const reason = deviceLostQueuedReason;
        deviceLostQueuedReason = null;
        await recoverToWasmFallback(reason);
      }
      break;
    }
  }
};
