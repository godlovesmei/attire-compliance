/** Scheduler deterministik 3 profil performa: Round-Robin Per-Crop, Shortcut, & Cooldown. */

import { isFullBodyVisible } from './association.js';
import { DEFAULT_FUSION_CONFIG, getProfileScheduleConfig } from './config.js';
import { boxArea, computePersonCropRect } from './geometry.js';
import type {
  CompliancePrediction,
  ComplianceStatus,
  Detection,
  PerformanceProfile,
  ProfileScheduleConfig,
  Stage1PersonTask,
  TickSchedulePlan,
  TrackedPerson,
} from './types.js';

interface TrackCacheState {
  lastStage1Ms: number | null;
  cachedAttributes: Detection[];
  lastStage2Ms: number | null;
  cachedPrediction: CompliancePrediction | null;
  lastFullBodyVisible: boolean;
  lastSmoothedStatus: ComplianceStatus | null;
  stableStreak: number;
}

export interface PlanTickInput {
  readonly persons: readonly TrackedPerson[];
  readonly frameWidth: number;
  readonly frameHeight: number;
  readonly nowMs: number;
  readonly selectedTrackId?: number | null;
  /** True untuk mode Upload Gambar tunggal (paksa seluruh Stage 1 & 2 penuh). */
  readonly forceAllStages?: boolean;
  readonly runStage0Flag?: boolean;
}

/**
 * Mengatur kapan Stage 0, Stage 1 (per-crop 640x640), dan Stage 2 (EfficientNetV2-S)
 * dijalankan agar responsif di iGPU maupun CPU-only tanpa mengubah bobot model.
 */
export class PipelineScheduler {
  private profile: PerformanceProfile;
  private isWasmOnly: boolean;
  private config: ProfileScheduleConfig;
  private readonly personPadRatio: number;
  private readonly bottomEdgeMarginPx: number;
  private tickIndex = 0;
  private readonly cache = new Map<number, TrackCacheState>();

  constructor(
    profile: PerformanceProfile = 'balanced',
    isWasmOnly = false,
    options?: { readonly personPadRatio?: number; readonly bottomEdgeMarginPx?: number }
  ) {
    this.profile = profile;
    this.isWasmOnly = isWasmOnly;
    this.config = getProfileScheduleConfig(profile, isWasmOnly);
    this.personPadRatio = options?.personPadRatio ?? DEFAULT_FUSION_CONFIG.personPadRatio;
    this.bottomEdgeMarginPx =
      options?.bottomEdgeMarginPx ?? DEFAULT_FUSION_CONFIG.bottomEdgeMarginPx;
  }

  getProfile(): PerformanceProfile {
    return this.profile;
  }

  getConfig(): ProfileScheduleConfig {
    return this.config;
  }

  /** Ubah profil performa secara instan (0 ms reload model). */
  setProfile(profile: PerformanceProfile, isWasmOnly = this.isWasmOnly): void {
    this.profile = profile;
    this.isWasmOnly = isWasmOnly;
    this.config = getProfileScheduleConfig(profile, isWasmOnly);
  }

  /** Tentukan apakah Stage 0 (deteksi person) perlu dijalankan pada tick saat ini. */
  shouldRunStage0(activeTrackCount: number, forceAllStages = false): boolean {
    if (forceAllStages) return true;
    if (this.tickIndex === 0 || activeTrackCount === 0) return true;
    return this.tickIndex % this.config.stage0EveryNTicks === 0;
  }

  /** Susun rencana eksekusi Stage 1 (Round-Robin Per-Crop) & Stage 2 (Throttled) untuk 1 tick. */
  planTick(input: PlanTickInput): TickSchedulePlan {
    const {
      persons,
      frameWidth,
      frameHeight,
      nowMs,
      selectedTrackId = null,
      forceAllStages = false,
      runStage0Flag = true,
    } = input;

    const currentTick = this.tickIndex;
    this.tickIndex += 1;

    // 1. Pilih maksimum `maxActivePersons` mahasiswa terdekat (area bbox terbesar)
    const activePersons = this.selectActivePersons(
      persons,
      selectedTrackId,
      forceAllStages ? Number.POSITIVE_INFINITY : this.config.maxActivePersons
    );

    const activeIds = new Set(activePersons.map((p) => p.trackId));
    this.pruneTracks(activeIds);

    // 2. Rencanakan Stage 1 (per-crop 640x640, Round-Robin, Shortcut 1-orang, Stationary Cooldown)
    const useSingleShortcut =
      !forceAllStages &&
      this.config.allowSinglePersonShortcut &&
      activePersons.length === 1 &&
      frameHeight > 0 &&
      (() => {
        const p = activePersons[0];
        if (!p) return false;
        const relH = (p.bbox[3] - p.bbox[1]) / frameHeight;
        return relH >= this.config.singlePersonShortcutHeightRatio;
      })();

    const eligibleStage1: {
      person: TrackedPerson;
      task: Stage1PersonTask;
      priorityScore: number;
    }[] = [];
    const stage1ReusedTrackIds: number[] = [];

    for (const person of activePersons) {
      const state = this.getOrCreateState(person.trackId);
      const cropRect = useSingleShortcut
        ? { x1: 0, y1: 0, x2: frameWidth, y2: frameHeight, width: frameWidth, height: frameHeight }
        : computePersonCropRect(person.bbox, frameWidth, frameHeight, this.personPadRatio, 24);

      if (!cropRect) {
        stage1ReusedTrackIds.push(person.trackId);
        continue;
      }

      const stationaryAndStable = this.isStationaryAndStable(person, state);
      const cooledDown =
        !forceAllStages &&
        stationaryAndStable &&
        state.lastStage1Ms !== null &&
        nowMs - state.lastStage1Ms < this.config.stationaryStage1CooldownMs;

      if (cooledDown) {
        stage1ReusedTrackIds.push(person.trackId);
        continue;
      }

      // Urutan prioritas Round-Robin:
      // 1) track baru (lastStage1Ms === null) paling depan,
      // 2) lalu track dengan `lastStage1Ms` paling lama (paling lama menunggu giliran),
      // 3) tie-break sedikit mengutamakan `selectedTrackId`.
      const basePriority = state.lastStage1Ms ?? Number.NEGATIVE_INFINITY;
      const tieBias = selectedTrackId === person.trackId ? -0.5 : 0;
      eligibleStage1.push({
        person,
        task: {
          trackId: person.trackId,
          bbox: person.bbox,
          cropRect,
          useFullFrameShortcut: useSingleShortcut,
        },
        priorityScore: basePriority + tieBias,
      });
    }

    eligibleStage1.sort((a, b) => a.priorityScore - b.priorityScore);
    const maxCrops = forceAllStages
      ? eligibleStage1.length
      : Math.min(eligibleStage1.length, this.config.stage1MaxCropsPerTick);

    const stage1Tasks: Stage1PersonTask[] = [];
    for (let i = 0; i < eligibleStage1.length; i++) {
      const entry = eligibleStage1[i];
      if (!entry) continue;
      if (i < maxCrops) {
        stage1Tasks.push(entry.task);
      } else {
        stage1ReusedTrackIds.push(entry.person.trackId);
      }
    }

    // 3. Rencanakan Stage 2 (Throttled EfficientNetV2-S per trackId)
    const stage2TrackIds: number[] = [];
    const stage2ReusedTrackIds: number[] = [];

    for (const person of activePersons) {
      const state = this.getOrCreateState(person.trackId);
      const visible = isFullBodyVisible(person.bbox, frameHeight, this.bottomEdgeMarginPx);
      const becameFullyVisible = visible && !state.lastFullBodyVisible;
      const stationaryAndStable = this.isStationaryAndStable(person, state);
      const effectiveInterval = stationaryAndStable
        ? this.config.classifierIntervalMs * this.config.stationaryClassifierMultiplier
        : this.config.classifierIntervalMs;

      const mustRun =
        forceAllStages ||
        this.config.classifierIntervalMs <= 0 ||
        state.lastStage2Ms === null ||
        becameFullyVisible ||
        nowMs - state.lastStage2Ms >= effectiveInterval;

      if (mustRun) {
        stage2TrackIds.push(person.trackId);
      } else {
        stage2ReusedTrackIds.push(person.trackId);
      }
    }

    return {
      tickIndex: currentTick,
      runStage0: runStage0Flag,
      activePersons,
      stage1Tasks,
      stage1ReusedTrackIds,
      stage2TrackIds,
      stage2ReusedTrackIds,
    };
  }

  recordStage1Result(trackId: number, attributes: readonly Detection[], nowMs: number): void {
    const state = this.getOrCreateState(trackId);
    state.cachedAttributes = [...attributes];
    state.lastStage1Ms = nowMs;
  }

  recordStage2Result(
    trackId: number,
    prediction: CompliancePrediction | null,
    fullBodyVisible: boolean,
    nowMs: number
  ): void {
    const state = this.getOrCreateState(trackId);
    state.cachedPrediction = prediction;
    state.lastFullBodyVisible = fullBodyVisible;
    state.lastStage2Ms = nowMs;
  }

  recordSmoothedStatus(trackId: number, status: ComplianceStatus): void {
    const state = this.getOrCreateState(trackId);
    if (state.lastSmoothedStatus === status) {
      state.stableStreak += 1;
    } else {
      state.lastSmoothedStatus = status;
      state.stableStreak = 1;
    }
  }

  getCachedAttributes(trackId: number): readonly Detection[] {
    return this.cache.get(trackId)?.cachedAttributes ?? [];
  }

  getCachedPrediction(trackId: number): CompliancePrediction | null {
    return this.cache.get(trackId)?.cachedPrediction ?? null;
  }

  pruneTracks(activeTrackIds: ReadonlySet<number>): void {
    for (const tid of Array.from(this.cache.keys())) {
      if (!activeTrackIds.has(tid)) {
        this.cache.delete(tid);
      }
    }
  }

  reset(): void {
    this.tickIndex = 0;
    this.cache.clear();
  }

  private isStationaryAndStable(person: TrackedPerson, state: TrackCacheState): boolean {
    if (!this.config.enableStationaryCooldown) return false;
    return (
      person.prevIoU >= this.config.stationaryIoUThreshold &&
      state.stableStreak >= 3 &&
      state.lastSmoothedStatus !== null
    );
  }

  private selectActivePersons(
    persons: readonly TrackedPerson[],
    selectedTrackId: number | null,
    maxActive: number
  ): TrackedPerson[] {
    if (persons.length <= maxActive) {
      return [...persons];
    }
    const byPriority = [...persons].sort((a, b) => {
      if (selectedTrackId !== null) {
        if (a.trackId === selectedTrackId) return -1;
        if (b.trackId === selectedTrackId) return 1;
      }
      return boxArea(b.bbox) - boxArea(a.bbox);
    });
    const picked = byPriority.slice(0, maxActive);
    // Kembalikan urutan kiri-ke-kanan untuk konsistensi UI
    picked.sort((a, b) => a.bbox[0] - b.bbox[0]);
    return picked;
  }

  private getOrCreateState(trackId: number): TrackCacheState {
    let state = this.cache.get(trackId);
    if (!state) {
      state = {
        lastStage1Ms: null,
        cachedAttributes: [],
        lastStage2Ms: null,
        cachedPrediction: null,
        lastFullBodyVisible: false,
        lastSmoothedStatus: null,
        stableStreak: 0,
      };
      this.cache.set(trackId, state);
    }
    return state;
  }
}
