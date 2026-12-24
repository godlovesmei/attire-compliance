/** Unit test untuk IoUTracker, BBoxInterpolator, PipelineScheduler (3 profil), & HistoryEventTrigger. */

import { describe, expect, it } from 'vitest';

import {
  BBoxInterpolator,
  HistoryEventTrigger,
  IoUTracker,
  PipelineScheduler,
  selectRuntimeModelSet,
} from '../index.js';
import type { BBox, Detection, TrackedPerson } from '../types.js';

function makePerson(
  trackId: number,
  bbox: BBox,
  overrides: Partial<TrackedPerson> = {}
): TrackedPerson {
  return {
    trackId,
    bbox,
    confidence: 0.9,
    prevIoU: 0.8,
    predicted: false,
    ageTicks: 1,
    missedTicks: 0,
    ...overrides,
  };
}

describe('Gate 0 Locked 5-File Backend-Aware Model Selection', () => {
  it('memilih set WebGPU FP16 saat WebGPU + shader-f16 aktif (58.91 MB)', () => {
    const set = selectRuntimeModelSet({
      webgpuAvailable: true,
      shaderF16: true,
      crossOriginIsolated: true,
      hardwareConcurrency: 16,
    });
    expect(set.tier).toBe('webgpu_f16');
    expect(set.person.key).toBe('person_640');
    expect(set.person.backend).toBe('webgpu');
    expect(set.attribute.key).toBe('attribute_640');
    expect(set.attribute.backend).toBe('webgpu');
    expect(set.classifier.key).toBe('classifier_fp16');
    expect(set.classifier.backend).toBe('webgpu');
    expect(set.totalDownloadMb).toBeCloseTo(58.91, 2);
  });

  it('memilih set hybrid WebGPU + WASM INT8 saat WebGPU aktif tanpa shader-f16 (41.99 MB)', () => {
    const set = selectRuntimeModelSet({
      webgpuAvailable: true,
      shaderF16: false,
      crossOriginIsolated: true,
      hardwareConcurrency: 8,
    });
    expect(set.tier).toBe('webgpu_mixed_wasm_int8');
    expect(set.person.key).toBe('person_640');
    expect(set.person.backend).toBe('webgpu');
    expect(set.attribute.backend).toBe('webgpu');
    expect(set.classifier.key).toBe('classifier_int8');
    expect(set.classifier.backend).toBe('wasm');
    expect(set.totalDownloadMb).toBeCloseTo(41.99, 2);
  });

  it('memilih set WASM CPU-only (person_320 + attribute_640 + classifier_int8 = 41.87 MB)', () => {
    const set = selectRuntimeModelSet({
      webgpuAvailable: false,
      shaderF16: false,
      crossOriginIsolated: true,
      hardwareConcurrency: 4,
    });
    expect(set.tier).toBe('wasm_cpu');
    expect(set.recommendedProfile).toBe('fast');
    expect(set.person.key).toBe('person_320');
    expect(set.person.backend).toBe('wasm');
    expect(set.classifier.key).toBe('classifier_int8');
    expect(set.classifier.backend).toBe('wasm');
    expect(set.totalDownloadMb).toBeCloseTo(41.87, 2);
  });
});

describe('IoUTracker & BBoxInterpolator', () => {
  it('menjaga trackId stabil antar-frame, mengurutkan kiri-ke-kanan, & memprediksi saat Stage 0 di-skip', () => {
    const tracker = new IoUTracker({ minMatchIoU: 0.3, maxMissedTicks: 4, maxCoastTicks: 2 });

    // Frame 1: dua orang (kanan & kiri)
    const f1 = tracker.update(
      [
        { bbox: [400, 40, 560, 440], confidence: 0.92 },
        { bbox: [60, 50, 220, 450], confidence: 0.95 },
      ],
      640,
      480
    );
    expect(f1.length).toBe(2);
    expect(f1[0]!.bbox[0]).toBe(60); // urut kiri -> kanan
    const leftId = f1[0]!.trackId;
    const rightId = f1[1]!.trackId;

    // Frame 2: keduanya bergeser sedikit ke kanan (+10px)
    const f2 = tracker.update(
      [
        { bbox: [70, 50, 230, 450], confidence: 0.94 },
        { bbox: [410, 40, 570, 440], confidence: 0.91 },
      ],
      640,
      480
    );
    expect(f2.map((p) => p.trackId)).toEqual([leftId, rightId]);
    expect(f2[0]!.prevIoU).toBeGreaterThan(0.85);
    expect(f2[0]!.predicted).toBe(false);

    // Tick tanpa Stage 0: predictOnly tetap mengembalikan 2 orang dengan proyeksi gerak
    const pred = tracker.predictOnly(640, 480);
    expect(pred.map((p) => p.trackId)).toEqual([leftId, rightId]);
    expect(pred[0]!.predicted).toBe(true);
    expect(pred[0]!.bbox[0]).toBeGreaterThan(70);

    // Hilang melebihi maxMissedTicks -> terhapus bersih
    for (let i = 0; i < 6; i++) {
      tracker.update([], 640, 480);
    }
    expect(tracker.getActiveTrackCount()).toBe(0);
  });

  it('BBoxInterpolator memperhalus pergerakan box menuju target tanpa overshoot', () => {
    const interp = new BBoxInterpolator(50);
    interp.setTargets([{ trackId: 1, bbox: [0, 0, 100, 200], confidence: 0.9 }]);
    interp.setTargets([{ trackId: 1, bbox: [100, 0, 200, 200], confidence: 0.9 }]);

    const mid = interp.step(16.67).get(1)!;
    expect(mid[0]).toBeGreaterThan(0);
    expect(mid[0]).toBeLessThan(100);

    let last = mid;
    for (let i = 0; i < 30; i++) {
      last = interp.step(16.67).get(1)!;
    }
    expect(last[0]).toBeLessThanOrEqual(100);
    expect(last[0]).toBeCloseTo(100, 1);
  });
});

describe('PipelineScheduler (Round-Robin Per-Crop, Shortcut, Cooldown, & 3 Profil)', () => {
  it('Mode fast membatasi max 1 crop Stage 1/tick & memutar Round-Robin secara adil untuk semua orang aktif', () => {
    // 3 mahasiswa di kamera, pilih profil balanced di WASM (maxActive=3, maxCrops=1/tick)
    const scheduler = new PipelineScheduler('balanced', true);
    const persons: TrackedPerson[] = [
      makePerson(1, [20, 40, 180, 440], { prevIoU: 0.7 }),
      makePerson(2, [220, 40, 380, 440], { prevIoU: 0.7 }),
      makePerson(3, [420, 40, 580, 440], { prevIoU: 0.7 }),
    ];

    const visited: number[] = [];
    for (let t = 0; t < 3; t++) {
      const nowMs = 1000 + t * 200;
      const plan = scheduler.planTick({
        persons,
        frameWidth: 640,
        frameHeight: 480,
        nowMs,
      });
      expect(plan.stage1Tasks.length).toBe(1); // O(1) crop per tick!
      const chosenTid = plan.stage1Tasks[0]!.trackId;
      visited.push(chosenTid);
      scheduler.recordStage1Result(chosenTid, [], nowMs);
    }

    // Seluruh 3 mahasiswa wajib terlayani tepat sekali dalam <= 3 tick!
    expect(new Set(visited)).toEqual(new Set([1, 2, 3]));
  });

  it('Mode fast membatasi activePersons maks 2 orang terbesar sambil selalu menjaga selectedTrackId', () => {
    const scheduler = new PipelineScheduler('fast', true);
    const persons: TrackedPerson[] = [
      makePerson(1, [10, 40, 210, 440]), // besar (200x400)
      makePerson(2, [230, 40, 430, 440]), // besar (200x400)
      makePerson(3, [500, 200, 580, 400]), // kecil (80x200) tapi sedang dipilih user
    ];
    const plan = scheduler.planTick({
      persons,
      frameWidth: 640,
      frameHeight: 480,
      nowMs: 1000,
      selectedTrackId: 3,
    });
    expect(plan.activePersons.map((p) => p.trackId)).toContain(3);
    expect(plan.activePersons.length).toBe(2);
    expect(plan.stage1Tasks.length).toBe(1);
  });

  it('Mode accurate mengeksekusi seluruh crop Stage 1 & seluruh Stage 2 setiap tick tanpa shortcut/cooldown', () => {
    const scheduler = new PipelineScheduler('accurate', false);
    const persons: TrackedPerson[] = [
      makePerson(1, [20, 20, 200, 450], { prevIoU: 0.99 }),
      makePerson(2, [240, 20, 420, 450], { prevIoU: 0.99 }),
      makePerson(3, [440, 20, 620, 450], { prevIoU: 0.99 }),
    ];

    for (let t = 0; t < 4; t++) {
      const nowMs = 1000 + t * 50;
      const plan = scheduler.planTick({
        persons,
        frameWidth: 640,
        frameHeight: 480,
        nowMs,
      });
      expect(plan.stage1Tasks.length).toBe(3);
      expect(plan.stage1Tasks.every((task) => !task.useFullFrameShortcut)).toBe(true);
      expect(plan.stage2TrackIds).toEqual([1, 2, 3]);
      for (const p of persons) {
        scheduler.recordStage1Result(p.trackId, [], nowMs);
        scheduler.recordStage2Result(p.trackId, null, true, nowMs);
        scheduler.recordSmoothedStatus(p.trackId, 'SESUAI');
      }
    }
  });

  it('Adaptive single-person shortcut aktif hanya saat 1 orang mengisi >= 75% tinggi frame', () => {
    const scheduler = new PipelineScheduler('balanced', false);
    const bigSingle = [makePerson(1, [160, 20, 480, 440])]; // tinggi 420/480 = 87.5%
    const planBig = scheduler.planTick({
      persons: bigSingle,
      frameWidth: 640,
      frameHeight: 480,
      nowMs: 1000,
    });
    expect(planBig.stage1Tasks.length).toBe(1);
    expect(planBig.stage1Tasks[0]!.useFullFrameShortcut).toBe(true);

    const smallSingle = [makePerson(2, [240, 150, 360, 420])]; // tinggi 270/480 = 56.25%
    const planSmall = scheduler.planTick({
      persons: smallSingle,
      frameWidth: 640,
      frameHeight: 480,
      nowMs: 1100,
    });
    expect(planSmall.stage1Tasks.length).toBe(1);
    expect(planSmall.stage1Tasks[0]!.useFullFrameShortcut).toBe(false);
  });

  it('Stationary cooldown & Stage 2 throttling menghemat komputasi saat orang diam & status stabil', () => {
    const scheduler = new PipelineScheduler('fast', false);
    const p1 = [makePerson(1, [200, 100, 360, 440], { prevIoU: 0.96 })];

    // Tick 0: pertama kali muncul -> Stage 1 & Stage 2 wajib jalan
    const t0 = scheduler.planTick({ persons: p1, frameWidth: 640, frameHeight: 480, nowMs: 1000 });
    expect(t0.stage1Tasks.length).toBe(1);
    expect(t0.stage2TrackIds).toEqual([1]);
    scheduler.recordStage1Result(1, [], 1000);
    scheduler.recordStage2Result(1, { label: 'sesuai', probSesuai: 0.9, probTidakSesuai: 0.1 }, true, 1000);
    scheduler.recordSmoothedStatus(1, 'SESUAI');
    scheduler.recordSmoothedStatus(1, 'SESUAI');
    scheduler.recordSmoothedStatus(1, 'SESUAI');

    // Tick 1 (+200ms): stasioner & stabil -> Stage 1 dan Stage 2 di-reuse dari cache!
    const t1 = scheduler.planTick({ persons: p1, frameWidth: 640, frameHeight: 480, nowMs: 1200 });
    expect(t1.stage1Tasks.length).toBe(0);
    expect(t1.stage1ReusedTrackIds).toEqual([1]);
    expect(t1.stage2TrackIds).toEqual([]);
    expect(t1.stage2ReusedTrackIds).toEqual([1]);

    // Tick 2 (+2100ms, melewati cooldown 650ms & classifier 1000ms*2=2000ms) -> jalan lagi!
    const t2 = scheduler.planTick({ persons: p1, frameWidth: 640, frameHeight: 480, nowMs: 3100 });
    expect(t2.stage1Tasks.length).toBe(1);
    expect(t2.stage2TrackIds).toEqual([1]);
  });
});

describe('HistoryEventTrigger (Event-Based Logging Anti-Spam)', () => {
  const sampleAttrs: Detection[] = [
    { classId: 0, className: 'pakaian_berkerah', confidence: 0.9, bbox: [50, 80, 150, 200] },
  ];

  it('tidak memicu event duplikat saat status stabil bertahan lama & mencatat perubahan terverifikasi', () => {
    const trigger = new HistoryEventTrigger({
      minStableFrames: 3,
      minChangeConfirmFrames: 2,
      cooldownMs: 3000,
    });

    const obsSesuai = {
      trackId: 1,
      status: 'SESUAI' as const,
      reason: 'Sesuai etika berpakaian',
      probSesuai: 0.91,
      probTidakSesuai: 0.09,
      attributes: sampleAttrs,
      bbox: [20, 20, 200, 440] as BBox,
    };

    // Frame 1 & 2: belum mencapai minStableFrames=3 -> belum dicatat
    expect(trigger.evaluate([obsSesuai], 1000)).toHaveLength(0);
    expect(trigger.evaluate([obsSesuai], 1100)).toHaveLength(0);

    // Frame 3: stabil -> 1 event initial_stable
    const ev1 = trigger.evaluate([obsSesuai], 1200);
    expect(ev1).toHaveLength(1);
    expect(ev1[0]!.triggerType).toBe('initial_stable');
    expect(ev1[0]!.status).toBe('SESUAI');

    // 40 frame berikutnya tetap SESUAI -> 0 duplikat!
    for (let i = 0; i < 40; i++) {
      expect(trigger.evaluate([obsSesuai], 1300 + i * 100)).toHaveLength(0);
    }

    // 1 frame glitch TIDAK SESUAI lalu kembali SESUAI -> 0 event!
    const obsTidak = { ...obsSesuai, status: 'TIDAK SESUAI' as const, reason: 'Terdeteksi pelanggaran: Sandal' };
    expect(trigger.evaluate([obsTidak], 6000)).toHaveLength(0);
    expect(trigger.evaluate([obsSesuai], 6100)).toHaveLength(0);

    // 2 frame berturut-turut TIDAK SESUAI setelah melewati cooldown -> 1 event status_changed!
    expect(trigger.evaluate([obsTidak], 6200)).toHaveLength(0);
    const ev2 = trigger.evaluate([obsTidak], 6300);
    expect(ev2).toHaveLength(1);
    expect(ev2[0]!.triggerType).toBe('status_changed');
    expect(ev2[0]!.previousStatus).toBe('SESUAI');
    expect(ev2[0]!.status).toBe('TIDAK SESUAI');
  });

  it('menghormati cooldownMs pada transisi terlalu cepat dan mendukung immediate untuk Upload Gambar', () => {
    const trigger = new HistoryEventTrigger({
      minStableFrames: 1,
      minChangeConfirmFrames: 1,
      cooldownMs: 3000,
    });
    const base = {
      trackId: 7,
      status: 'SESUAI' as const,
      reason: 'OK',
      probSesuai: 0.9,
      probTidakSesuai: 0.1,
      attributes: sampleAttrs,
      bbox: [0, 0, 100, 200] as BBox,
    };

    expect(trigger.evaluate([base], 1000)).toHaveLength(1);
    // Berubah terlalu cepat (< 3000ms) -> ditahan cooldown
    expect(trigger.evaluate([{ ...base, status: 'TIDAK SESUAI' }], 2000)).toHaveLength(0);
    // Setelah cooldown terlewati -> dicatat
    expect(trigger.evaluate([{ ...base, status: 'TIDAK SESUAI' }], 4500)).toHaveLength(1);

    // Mode immediate (Upload Gambar) langsung mencatat tanpa menunggu streak/cooldown
    const imm = trigger.evaluate([base], 4600, { immediate: true });
    expect(imm).toHaveLength(1);
  });
});
