/** Decision Fusion (Rule Engine + EfficientNetV2-S) beserta 3 mode ablation (port 1:1 `fusion.py`). */

import type { FusionDecision, FusionMode, RuleEvaluation } from './types.js';

export interface FuseDecisionOptions {
  readonly probSesuai: number | null;
  readonly mode?: FusionMode;
  readonly classifierVetoThreshold?: number;
  readonly fullBodyVisible?: boolean;
  readonly allowIncomplete?: boolean;
}

/**
 * Gabungkan hasil rule engine YOLOv12 dengan probabilitas EfficientNetV2-S.
 *
 * Mendukung 3 mode studi ablation:
 * - `fusion`: pelanggaran keras + veto visual EfficientNetV2 bila `p_tidak >= tau_veto`
 * - `rule_only`: murni keputusan rule engine YOLOv12
 * - `classifier_only`: murni keputusan probabilitas EfficientNetV2-S
 */
export function fuseDecision(
  ruleEval: RuleEvaluation,
  options: FuseDecisionOptions
): FusionDecision {
  const {
    probSesuai,
    mode = 'fusion',
    classifierVetoThreshold = 0.8,
    fullBodyVisible = true,
    allowIncomplete = true,
  } = options;

  const probTidak = probSesuai !== null ? 1.0 - probSesuai : null;

  if (mode === 'rule_only' || (mode === 'fusion' && probSesuai === null)) {
    return {
      status: ruleEval.status,
      reason: ruleEval.reason,
      mode,
      ruleStatus: ruleEval.status,
      probSesuai,
      probTidakSesuai: probTidak,
      activeViolations: ruleEval.activeViolations,
      missingRequired: ruleEval.missingRequired,
    };
  }

  if (mode === 'classifier_only') {
    if (!fullBodyVisible && allowIncomplete) {
      return {
        status: 'BELUM LENGKAP',
        reason: 'Tubuh belum terlihat utuh untuk klasifikasi visual',
        mode,
        ruleStatus: ruleEval.status,
        probSesuai,
        probTidakSesuai: probTidak,
        activeViolations: ruleEval.activeViolations,
        missingRequired: ruleEval.missingRequired,
      };
    }
    if (probSesuai === null || probTidak === null) {
      return {
        status: ruleEval.status,
        reason: 'Classifier belum tersedia; fallback ke rule engine',
        mode,
        ruleStatus: ruleEval.status,
        probSesuai: null,
        probTidakSesuai: null,
        activeViolations: ruleEval.activeViolations,
        missingRequired: ruleEval.missingRequired,
      };
    }
    if (probSesuai >= 0.5) {
      return {
        status: 'SESUAI',
        reason: `Klasifikasi visual EfficientNetV2: Sesuai (${(probSesuai * 100).toFixed(1)}%)`,
        mode,
        ruleStatus: ruleEval.status,
        probSesuai,
        probTidakSesuai: probTidak,
        activeViolations: ruleEval.activeViolations,
        missingRequired: ruleEval.missingRequired,
      };
    }
    return {
      status: 'TIDAK SESUAI',
      reason: `Klasifikasi visual EfficientNetV2: Tidak Sesuai (${(probTidak * 100).toFixed(1)}%)`,
      mode,
      ruleStatus: ruleEval.status,
      probSesuai,
      probTidakSesuai: probTidak,
      activeViolations: ruleEval.activeViolations,
      missingRequired: ruleEval.missingRequired,
    };
  }

  // Mode default: "fusion"
  if (ruleEval.activeViolations.length > 0) {
    return {
      status: 'TIDAK SESUAI',
      reason: ruleEval.reason,
      mode,
      ruleStatus: ruleEval.status,
      probSesuai,
      probTidakSesuai: probTidak,
      activeViolations: ruleEval.activeViolations,
      missingRequired: ruleEval.missingRequired,
    };
  }

  if (ruleEval.topOk && ruleEval.bottomOk && ruleEval.footOk) {
    if (probTidak !== null && probTidak >= classifierVetoThreshold) {
      return {
        status: 'TIDAK SESUAI',
        reason: `Ditolak klasifikasi visual EfficientNetV2 (p_tidak = ${(probTidak * 100).toFixed(1)}%)`,
        mode,
        ruleStatus: ruleEval.status,
        probSesuai,
        probTidakSesuai: probTidak,
        activeViolations: [],
        missingRequired: [],
      };
    }
    return {
      status: 'SESUAI',
      reason: 'Sesuai etika berpakaian (YOLOv12 + EfficientNetV2)',
      mode,
      ruleStatus: ruleEval.status,
      probSesuai,
      probTidakSesuai: probTidak,
      activeViolations: [],
      missingRequired: [],
    };
  }

  return {
    status: ruleEval.status,
    reason: ruleEval.reason,
    mode,
    ruleStatus: ruleEval.status,
    probSesuai,
    probTidakSesuai: probTidak,
    activeViolations: ruleEval.activeViolations,
    missingRequired: ruleEval.missingRequired,
  };
}
