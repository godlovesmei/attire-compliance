/** Helper format teks UI agar ramah dibaca pengguna kampus tanpa mengubah output CV/Worker/DB. */

import type { DetectionSourceMode, EventTriggerType } from '$lib/db/index.js';

/** Ubah teks alasan mentah dari pipeline menjadi kalimat yang natural bagi pengguna akhir. */
export function formatDisplayReason(reason: string): string {
  const trimmed = reason.trim();
  if (!trimmed) return '—';

  if (trimmed === 'Sesuai etika berpakaian (YOLOv12 + EfficientNetV2)') {
    return 'Seluruh aturan etika berpakaian terpenuhi.';
  }

  const vetoMatch = trimmed.match(
    /Ditolak klasifikasi visual EfficientNetV2 \(p_tidak = ([\d.]+)%\)/i
  );
  if (vetoMatch?.[1]) {
    return `Kerapian pakaian dinilai belum sesuai secara visual (${vetoMatch[1]}%).`;
  }

  const clsSesuai = trimmed.match(/Klasifikasi visual EfficientNetV2: Sesuai \(([\d.]+)%\)/i);
  if (clsSesuai?.[1]) {
    return `Pakaian dinilai sesuai secara visual (${clsSesuai[1]}%).`;
  }

  const clsTidak = trimmed.match(/Klasifikasi visual EfficientNetV2: Tidak Sesuai \(([\d.]+)%\)/i);
  if (clsTidak?.[1]) {
    return `Pakaian dinilai tidak sesuai secara visual (${clsTidak[1]}%).`;
  }

  if (trimmed.toLowerCase().includes('fallback ke rule engine')) {
    return 'Dinilai berdasarkan kelengkapan atribut pakaian.';
  }

  return trimmed;
}

export function formatSourceLabel(source: DetectionSourceMode): string {
  switch (source) {
    case 'webcam':
      return 'Kamera';
    case 'image':
      return 'Foto';
    case 'video':
      return 'Video';
  }
}

export function formatTriggerLabel(trigger: EventTriggerType): string {
  switch (trigger) {
    case 'initial_stable':
      return 'Otomatis';
    case 'status_changed':
      return 'Status berubah';
    case 'manual_capture':
      return 'Tangkapan manual';
  }
}
