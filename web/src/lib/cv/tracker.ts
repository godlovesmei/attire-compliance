/** Tracker ringan berbasis IoU + prediksi kecepatan (SORT-lite) & interpolator overlay 60 FPS. */

import { boxIoU, lerpBBox } from './geometry.js';
import type { BBox, PersonBox, TrackedPerson } from './types.js';

export interface IoUTrackerOptions {
  /** Ambang minimum IoU untuk mencocokkan deteksi baru dengan track lama. */
  readonly minMatchIoU?: number;
  /** Jumlah maksimum tick hilang sebelum track dihapus. */
  readonly maxMissedTicks?: number;
  /** Jumlah maksimum tick coasting saat deteksi terlewat namun tetap ditampilkan. */
  readonly maxCoastTicks?: number;
  /** Redaman kecepatan pada prediksi antar-tick agar box tidak melayang keluar frame. */
  readonly velocityDamping?: number;
}

interface InternalTrack {
  readonly trackId: number;
  bbox: BBox;
  vx1: number;
  vy1: number;
  vx2: number;
  vy2: number;
  confidence: number;
  prevIoU: number;
  ageTicks: number;
  missedTicks: number;
  predicted: boolean;
}

function clampBBoxToFrame(bbox: BBox, frameWidth: number, frameHeight: number): BBox {
  const x1 = Math.max(0, Math.min(frameWidth - 1, bbox[0]));
  const y1 = Math.max(0, Math.min(frameHeight - 1, bbox[1]));
  const x2 = Math.max(x1 + 1, Math.min(frameWidth, bbox[2]));
  const y2 = Math.max(y1 + 1, Math.min(frameHeight, bbox[3]));
  return [x1, y1, x2, y2];
}

function projectTrackBBox(
  track: InternalTrack,
  frameWidth: number,
  frameHeight: number,
  damping: number
): BBox {
  const projected: BBox = [
    track.bbox[0] + track.vx1 * damping,
    track.bbox[1] + track.vy1 * damping,
    track.bbox[2] + track.vx2 * damping,
    track.bbox[3] + track.vy2 * damping,
  ];
  return clampBBoxToFrame(projected, frameWidth, frameHeight);
}

/**
 * Tracker multi-mahasiswa untuk kamera statis (jarak 1–3 m).
 * Menggantikan ByteTrack Ultralytics di sisi browser tanpa ketergantungan native.
 */
export class IoUTracker {
  private readonly minMatchIoU: number;
  private readonly maxMissedTicks: number;
  private readonly maxCoastTicks: number;
  private readonly velocityDamping: number;
  private nextTrackId = 1;
  private readonly tracks = new Map<number, InternalTrack>();

  constructor(options: IoUTrackerOptions = {}) {
    this.minMatchIoU = options.minMatchIoU ?? 0.3;
    this.maxMissedTicks = options.maxMissedTicks ?? 8;
    this.maxCoastTicks = options.maxCoastTicks ?? 2;
    this.velocityDamping = options.velocityDamping ?? 0.6;
  }

  /** Perbarui tracker dengan daftar box person baru dari Stage 0. */
  update(
    detections: readonly { readonly bbox: BBox; readonly confidence: number }[],
    frameWidth: number,
    frameHeight: number
  ): TrackedPerson[] {
    const existing = Array.from(this.tracks.values());
    const predictedBoxes = new Map<number, BBox>();
    for (const tr of existing) {
      predictedBoxes.set(
        tr.trackId,
        projectTrackBBox(tr, frameWidth, frameHeight, this.velocityDamping)
      );
    }

    // Bangun seluruh kandidat pasangan (track, deteksi) dengan IoU >= minMatchIoU
    const pairs: { trackId: number; detIdx: number; score: number }[] = [];
    for (const tr of existing) {
      const predBox = predictedBoxes.get(tr.trackId) ?? tr.bbox;
      for (let dIdx = 0; dIdx < detections.length; dIdx++) {
        const det = detections[dIdx];
        if (!det) continue;
        // Ambil maksimum IoU terhadap posisi prediksi maupun posisi terakhir (stabil saat berhenti mendadak)
        const score = Math.max(boxIoU(predBox, det.bbox), boxIoU(tr.bbox, det.bbox));
        if (score >= this.minMatchIoU) {
          pairs.push({ trackId: tr.trackId, detIdx: dIdx, score });
        }
      }
    }
    pairs.sort((a, b) => b.score - a.score);

    const matchedTracks = new Set<number>();
    const matchedDets = new Set<number>();

    for (const pair of pairs) {
      if (matchedTracks.has(pair.trackId) || matchedDets.has(pair.detIdx)) {
        continue;
      }
      const tr = this.tracks.get(pair.trackId);
      const det = detections[pair.detIdx];
      if (!tr || !det) continue;

      const prevBox = tr.bbox;
      const clamped = clampBBoxToFrame(det.bbox, frameWidth, frameHeight);
      const prevIoU = boxIoU(prevBox, clamped);

      // EMA kecepatan untuk memperhalus jitter deteksi
      const alpha = 0.5;
      tr.vx1 = alpha * (clamped[0] - prevBox[0]) + (1 - alpha) * tr.vx1;
      tr.vy1 = alpha * (clamped[1] - prevBox[1]) + (1 - alpha) * tr.vy1;
      tr.vx2 = alpha * (clamped[2] - prevBox[2]) + (1 - alpha) * tr.vx2;
      tr.vy2 = alpha * (clamped[3] - prevBox[3]) + (1 - alpha) * tr.vy2;
      tr.bbox = clamped;
      tr.confidence = det.confidence;
      tr.prevIoU = prevIoU;
      tr.ageTicks += 1;
      tr.missedTicks = 0;
      tr.predicted = false;

      matchedTracks.add(pair.trackId);
      matchedDets.add(pair.detIdx);
    }

    // Track tidak ter-match -> coasting atau dihapus jika terlalu lama hilang
    for (const tr of existing) {
      if (matchedTracks.has(tr.trackId)) continue;
      tr.missedTicks += 1;
      if (tr.missedTicks > this.maxMissedTicks) {
        this.tracks.delete(tr.trackId);
        continue;
      }
      const prevBox = tr.bbox;
      const nextBox = predictedBoxes.get(tr.trackId) ?? prevBox;
      tr.prevIoU = boxIoU(prevBox, nextBox);
      tr.bbox = nextBox;
      tr.vx1 *= this.velocityDamping;
      tr.vy1 *= this.velocityDamping;
      tr.vx2 *= this.velocityDamping;
      tr.vy2 *= this.velocityDamping;
      tr.predicted = true;
    }

    // Deteksi baru tanpa match -> buat track baru
    for (let dIdx = 0; dIdx < detections.length; dIdx++) {
      if (matchedDets.has(dIdx)) continue;
      const det = detections[dIdx];
      if (!det) continue;
      const tid = this.nextTrackId++;
      this.tracks.set(tid, {
        trackId: tid,
        bbox: clampBBoxToFrame(det.bbox, frameWidth, frameHeight),
        vx1: 0,
        vy1: 0,
        vx2: 0,
        vy2: 0,
        confidence: det.confidence,
        prevIoU: 0,
        ageTicks: 1,
        missedTicks: 0,
        predicted: false,
      });
    }

    return this.getVisibleTracks();
  }

  /**
   * Prediksi posisi track saat Stage 0 sengaja di-skip oleh scheduler (Mode Cepat/Seimbang).
   * Tidak menambah `missedTicks` agar track tidak kedaluwarsa secara keliru.
   */
  predictOnly(frameWidth: number, frameHeight: number): TrackedPerson[] {
    for (const tr of this.tracks.values()) {
      if (tr.missedTicks > this.maxCoastTicks) continue;
      const prevBox = tr.bbox;
      const nextBox = projectTrackBBox(tr, frameWidth, frameHeight, this.velocityDamping);
      tr.prevIoU = boxIoU(prevBox, nextBox);
      tr.bbox = nextBox;
      tr.vx1 *= this.velocityDamping;
      tr.vy1 *= this.velocityDamping;
      tr.vx2 *= this.velocityDamping;
      tr.vy2 *= this.velocityDamping;
      tr.ageTicks += 1;
      tr.predicted = true;
    }
    return this.getVisibleTracks();
  }

  getActiveTrackCount(): number {
    let count = 0;
    for (const tr of this.tracks.values()) {
      if (tr.missedTicks <= this.maxCoastTicks) {
        count += 1;
      }
    }
    return count;
  }

  reset(): void {
    this.nextTrackId = 1;
    this.tracks.clear();
  }

  private getVisibleTracks(): TrackedPerson[] {
    const out: TrackedPerson[] = [];
    for (const tr of this.tracks.values()) {
      if (tr.missedTicks > this.maxCoastTicks) continue;
      out.push({
        trackId: tr.trackId,
        bbox: tr.bbox,
        confidence: tr.confidence,
        prevIoU: tr.prevIoU,
        predicted: tr.predicted,
        ageTicks: tr.ageTicks,
        missedTicks: tr.missedTicks,
      });
    }
    // Urutkan kiri ke kanan agar identik dengan `_detect_persons` di `pipeline.py`
    out.sort((a, b) => a.bbox[0] - b.bbox[0]);
    return out;
  }
}

/** Interpolator bounding box 60 FPS agar overlay tetap halus saat AI berjalan 2–15 FPS. */
export class BBoxInterpolator {
  private readonly tauMs: number;
  private readonly current = new Map<number, BBox>();
  private readonly targets = new Map<number, BBox>();

  constructor(tauMs = 55) {
    this.tauMs = Math.max(1, tauMs);
  }

  setTargets(persons: readonly PersonBox[]): void {
    const activeIds = new Set<number>();
    for (const p of persons) {
      activeIds.add(p.trackId);
      this.targets.set(p.trackId, p.bbox);
      if (!this.current.has(p.trackId)) {
        this.current.set(p.trackId, p.bbox);
      }
    }
    for (const tid of Array.from(this.current.keys())) {
      if (!activeIds.has(tid)) {
        this.current.delete(tid);
        this.targets.delete(tid);
      }
    }
  }

  step(dtMs: number): Map<number, BBox> {
    const clampedDt = Math.max(0, Math.min(250, dtMs));
    const alpha = 1 - Math.exp(-clampedDt / this.tauMs);
    for (const [tid, target] of this.targets.entries()) {
      const cur = this.current.get(tid) ?? target;
      this.current.set(tid, lerpBBox(cur, target, alpha));
    }
    return new Map(this.current);
  }

  reset(): void {
    this.current.clear();
    this.targets.clear();
  }
}
