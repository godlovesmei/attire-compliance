/** Pencatatan Riwayat Deteksi berbasis Event (saat status stabil terbentuk atau berubah). */

import type { BBox, ComplianceStatus, Detection, HistoryEventCandidate } from './types.js';

export interface HistoryTriggerOptions {
  /** Jumlah tick berturut-turut dengan status sama sebelum event awal dicatat (mode live). */
  readonly minStableFrames?: number;
  /** Jumlah tick berturut-turut status baru sebelum event perubahan dicatat (anti-flicker). */
  readonly minChangeConfirmFrames?: number;
  /** Jeda minimum (ms) antar event pada `trackId` yang sama (anti-spam). */
  readonly cooldownMs?: number;
  /** Apakah status transien `BELUM LENGKAP` ikut dicatat otomatis (default false). */
  readonly includeIncomplete?: boolean;
  /** Hapus memori track yang tidak muncul selama >= `staleMs` (default 15.000 ms). */
  readonly staleMs?: number;
}

export interface TrackStatusObservation {
  readonly trackId: number;
  readonly status: ComplianceStatus;
  readonly reason: string;
  readonly probSesuai: number | null;
  readonly probTidakSesuai: number | null;
  readonly attributes: readonly Detection[];
  readonly bbox: BBox;
}

interface TrackHistoryState {
  lastLoggedStatus: ComplianceStatus | null;
  lastLoggedMs: number | null;
  pendingStatus: ComplianceStatus | null;
  pendingStreak: number;
  lastSeenMs: number;
}

/**
 * Mengubah aliran status per-frame menjadi event riwayat yang bersih & bebas spam,
 * selaras dengan keputusan arsitektur untuk IndexedDB (`Dexie.js`).
 */
export class HistoryEventTrigger {
  private readonly minStableFrames: number;
  private readonly minChangeConfirmFrames: number;
  private readonly cooldownMs: number;
  private readonly includeIncomplete: boolean;
  private readonly staleMs: number;
  private readonly states = new Map<number, TrackHistoryState>();

  constructor(options: HistoryTriggerOptions = {}) {
    this.minStableFrames = Math.max(1, options.minStableFrames ?? 3);
    this.minChangeConfirmFrames = Math.max(1, options.minChangeConfirmFrames ?? 2);
    this.cooldownMs = Math.max(0, options.cooldownMs ?? 3000);
    this.includeIncomplete = options.includeIncomplete ?? false;
    this.staleMs = Math.max(1000, options.staleMs ?? 15000);
  }

  /** Evaluasi observasi frame terbaru dan kembalikan daftar event yang layak disimpan ke DB. */
  evaluate(
    observations: readonly TrackStatusObservation[],
    nowMs: number,
    options?: { readonly immediate?: boolean }
  ): HistoryEventCandidate[] {
    const immediate = options?.immediate ?? false;
    const emitted: HistoryEventCandidate[] = [];

    for (const obs of observations) {
      if (!this.includeIncomplete && obs.status === 'BELUM LENGKAP') {
        const existing = this.states.get(obs.trackId);
        if (existing) {
          existing.lastSeenMs = nowMs;
          existing.pendingStatus = null;
          existing.pendingStreak = 0;
        }
        continue;
      }

      let state = this.states.get(obs.trackId);
      if (!state) {
        state = {
          lastLoggedStatus: null,
          lastLoggedMs: null,
          pendingStatus: null,
          pendingStreak: 0,
          lastSeenMs: nowMs,
        };
        this.states.set(obs.trackId, state);
      }
      state.lastSeenMs = nowMs;

      if (immediate) {
        const prev = state.lastLoggedStatus;
        state.lastLoggedStatus = obs.status;
        state.lastLoggedMs = nowMs;
        state.pendingStatus = null;
        state.pendingStreak = 0;
        emitted.push({
          trackId: obs.trackId,
          timestampMs: nowMs,
          triggerType: prev === null ? 'initial_stable' : 'status_changed',
          previousStatus: prev,
          status: obs.status,
          reason: obs.reason,
          probSesuai: obs.probSesuai,
          probTidakSesuai: obs.probTidakSesuai,
          attributes: [...obs.attributes],
          bbox: obs.bbox,
        });
        continue;
      }

      // Jika status sama dengan yang terakhir sudah dicatat -> tidak perlu catat ulang
      if (state.lastLoggedStatus === obs.status) {
        state.pendingStatus = null;
        state.pendingStreak = 0;
        continue;
      }

      // Akumulasi streak untuk status kandidat baru
      if (state.pendingStatus === obs.status) {
        state.pendingStreak += 1;
      } else {
        state.pendingStatus = obs.status;
        state.pendingStreak = 1;
      }

      const isInitial = state.lastLoggedStatus === null;
      const requiredStreak = isInitial ? this.minStableFrames : this.minChangeConfirmFrames;
      if (state.pendingStreak < requiredStreak) {
        continue;
      }

      if (!isInitial && state.lastLoggedMs !== null && nowMs - state.lastLoggedMs < this.cooldownMs) {
        continue;
      }

      const previousStatus = state.lastLoggedStatus;
      state.lastLoggedStatus = obs.status;
      state.lastLoggedMs = nowMs;
      state.pendingStatus = null;
      state.pendingStreak = 0;

      emitted.push({
        trackId: obs.trackId,
        timestampMs: nowMs,
        triggerType: isInitial ? 'initial_stable' : 'status_changed',
        previousStatus,
        status: obs.status,
        reason: obs.reason,
        probSesuai: obs.probSesuai,
        probTidakSesuai: obs.probTidakSesuai,
        attributes: [...obs.attributes],
        bbox: obs.bbox,
      });
    }

    // Bersihkan track lama yang sudah keluar dari kamera
    for (const [tid, st] of Array.from(this.states.entries())) {
      if (nowMs - st.lastSeenMs > this.staleMs) {
        this.states.delete(tid);
      }
    }

    return emitted;
  }

  reset(): void {
    this.states.clear();
  }
}
