/** Smoothing temporal berbasis voting mayoritas per `trackId` (port 1:1 `smoothing.py`). */

import type { ComplianceStatus } from './types.js';

/** Haluskan keputusan kepatuhan per track selama jendela `windowSize` frame terakhir. */
export class TemporalSmoother {
  readonly windowSize: number;
  readonly maxStaleFrames: number;
  private frameCounter = 0;
  private readonly history = new Map<number, ComplianceStatus[]>();
  private readonly lastSeen = new Map<number, number>();

  constructor(windowSize = 15, maxStaleFrames = 90) {
    if (windowSize < 1) {
      throw new Error('windowSize harus >= 1');
    }
    this.windowSize = windowSize;
    this.maxStaleFrames = maxStaleFrames;
  }

  /** Majukan counter frame & bersihkan track yang sudah lama hilang. */
  stepFrame(): void {
    this.frameCounter += 1;
    const stale: number[] = [];
    for (const [tid, seenAt] of this.lastSeen.entries()) {
      if (this.frameCounter - seenAt > this.maxStaleFrames) {
        stale.push(tid);
      }
    }
    for (const tid of stale) {
      this.history.delete(tid);
      this.lastSeen.delete(tid);
    }
  }

  /** Tambahkan status terbaru untuk `trackId` dan kembalikan status mayoritas. */
  update(trackId: number, status: ComplianceStatus): ComplianceStatus {
    let hist = this.history.get(trackId);
    if (!hist) {
      hist = [];
      this.history.set(trackId, hist);
    }
    hist.push(status);
    if (hist.length > this.windowSize) {
      hist.shift();
    }
    this.lastSeen.set(trackId, this.frameCounter);

    const counts = new Map<ComplianceStatus, number>();
    let maxVotes = 0;
    for (const st of hist) {
      const next = (counts.get(st) ?? 0) + 1;
      counts.set(st, next);
      if (next > maxVotes) {
        maxVotes = next;
      }
    }

    const tied = new Set<ComplianceStatus>();
    for (const [st, cnt] of counts.entries()) {
      if (cnt === maxVotes) {
        tied.add(st);
      }
    }

    if (tied.has(status)) {
      return status;
    }
    // Jika seri tanpa melibatkan status terbaru, ambil yang paling akhir muncul
    for (let i = hist.length - 1; i >= 0; i--) {
      const prev = hist[i];
      if (prev !== undefined && tied.has(prev)) {
        return prev;
      }
    }
    return status;
  }

  /** Kembalikan jumlah sampel riwayat aktif untuk `trackId` (dipakai event-based history). */
  getHistoryLength(trackId: number): number {
    return this.history.get(trackId)?.length ?? 0;
  }

  /** Kosongkan seluruh riwayat track (dipanggil saat tombol Reset ditekan). */
  reset(): void {
    this.frameCounter = 0;
    this.history.clear();
    this.lastSeen.clear();
  }
}
