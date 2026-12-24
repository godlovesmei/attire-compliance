/** Rule engine deterministik etika berpakaian mahasiswa Polibatam (port 1:1 `rules.py`). */

import type { RuleEvaluation } from './types.js';

export const DISPLAY_LABELS: Readonly<Record<string, string>> = {
  pakaian_berkerah: 'Pakaian Berkerah',
  jas_almamater: 'Jas Almamater',
  kaos_oblong: 'Kaos Oblong',
  bawahan_panjang: 'Bawahan Panjang',
  sepatu: 'Sepatu',
  sandal: 'Sandal',
};

export interface EvaluateRulesOptions {
  readonly fullBodyVisible?: boolean;
  readonly almamaterOverridesTshirt?: boolean;
  readonly allowIncomplete?: boolean;
}

/**
 * Evaluasi kepatuhan berdasarkan 6 kelas atribut terkunci (Opsi A: `bawahan_panjang`).
 *
 * Aturan terkunci:
 * - `sandal` selalu menjadi pelanggaran.
 * - `kaos_oblong` menjadi pelanggaran KECUALI tertutup `jas_almamater`
 *   (bila `almamaterOverridesTshirt=true`).
 * - Atribut wajib: (`pakaian_berkerah` ATAU `jas_almamater`) DAN `bawahan_panjang` DAN `sepatu`.
 */
export function evaluateRules(
  detectedClasses: Iterable<string>,
  options: EvaluateRulesOptions = {}
): RuleEvaluation {
  const {
    fullBodyVisible = true,
    almamaterOverridesTshirt = true,
    allowIncomplete = true,
  } = options;

  const attrs = new Set<string>(detectedClasses);

  const violations: string[] = [];
  if (attrs.has('sandal')) {
    violations.push('sandal');
  }
  if (attrs.has('kaos_oblong') && !(almamaterOverridesTshirt && attrs.has('jas_almamater'))) {
    violations.push('kaos_oblong');
  }

  const topOk = attrs.has('pakaian_berkerah') || attrs.has('jas_almamater');
  const bottomOk = attrs.has('bawahan_panjang');
  const footOk = attrs.has('sepatu');

  const missing: string[] = [];
  if (!topOk) {
    missing.push('atasan formal (pakaian berkerah / jas almamater)');
  }
  if (!bottomOk) {
    missing.push('bawahan panjang');
  }
  if (!footOk) {
    missing.push('sepatu');
  }

  if (violations.length > 0) {
    const names = violations.map((v) => DISPLAY_LABELS[v] ?? v).join(', ');
    return {
      status: 'TIDAK SESUAI',
      reason: `Terdeteksi pelanggaran: ${names}`,
      activeViolations: violations,
      missingRequired: missing,
      topOk,
      bottomOk,
      footOk,
    };
  }

  if (topOk && bottomOk && footOk) {
    return {
      status: 'SESUAI',
      reason: 'Seluruh atribut wajib terpenuhi',
      activeViolations: [],
      missingRequired: [],
      topOk: true,
      bottomOk: true,
      footOk: true,
    };
  }

  const missingStr = missing.join(', ');
  if (!fullBodyVisible && allowIncomplete) {
    return {
      status: 'BELUM LENGKAP',
      reason: `Tubuh belum terlihat utuh (belum terdeteksi: ${missingStr})`,
      activeViolations: [],
      missingRequired: missing,
      topOk,
      bottomOk,
      footOk,
    };
  }

  return {
    status: 'TIDAK SESUAI',
    reason: `Atribut wajib tidak terdeteksi: ${missingStr}`,
    activeViolations: [],
    missingRequired: missing,
    topOk,
    bottomOk,
    footOk,
  };
}
