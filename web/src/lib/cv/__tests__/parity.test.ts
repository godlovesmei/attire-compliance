/** Uji parity 1:1 antara modul TypeScript dan golden fixtures hasil pipeline Python. */

import { readFileSync } from 'node:fs';
import { dirname, resolve } from 'node:path';
import { fileURLToPath } from 'node:url';
import { describe, expect, it } from 'vitest';

import {
  ATTIRE_CLASSES,
  DEFAULT_FUSION_CONFIG,
  DEFAULT_THRESHOLDS,
  TemporalSmoother,
  associateAttributesToPersons,
  boxArea,
  boxIoU,
  clipBBox,
  decodeYoloOutput,
  evaluateRules,
  fuseDecision,
  intersectionArea,
  ioa,
  isFullBodyVisible,
  nmsDetections,
} from '../index.js';
import type { BBox, ComplianceStatus, Detection, FusionMode, PersonBox } from '../types.js';

const here = dirname(fileURLToPath(import.meta.url));
const fixturesPath = resolve(here, '../../../../../tests/fixtures/pipeline_parity_fixtures.json');
const fixtures = JSON.parse(readFileSync(fixturesPath, 'utf-8'));

describe('Python -> TypeScript Golden Parity Suite', () => {
  it('config 6 kelas, threshold, dan fusion cocok 100% dengan YAML Python', () => {
    expect(ATTIRE_CLASSES.map((c) => ({ id: c.id, name: c.name, display_name: c.displayName, role: c.role }))).toEqual(
      fixtures.config.classes
    );
    expect(DEFAULT_THRESHOLDS.personConf).toBe(fixtures.config.thresholds.person_conf);
    expect(DEFAULT_THRESHOLDS.attributeConfDefault).toBe(
      fixtures.config.thresholds.attribute_conf_default
    );
    expect(DEFAULT_THRESHOLDS.iouNms).toBe(fixtures.config.thresholds.iou_nms);
    expect(DEFAULT_THRESHOLDS.associationMinIoA).toBe(
      fixtures.config.thresholds.association_min_ioa
    );
    expect(DEFAULT_THRESHOLDS.perClass).toEqual(fixtures.config.thresholds.per_class);
    expect(DEFAULT_FUSION_CONFIG.mode).toBe(fixtures.config.fusion.mode);
    expect(DEFAULT_FUSION_CONFIG.classifierVetoThreshold).toBe(
      fixtures.config.fusion.classifier_veto_threshold
    );
    expect(DEFAULT_FUSION_CONFIG.almamaterOverridesTshirt).toBe(
      fixtures.config.fusion.almamater_overrides_tshirt
    );
    expect(DEFAULT_FUSION_CONFIG.smoothingWindow).toBe(fixtures.config.fusion.smoothing_window);
    expect(DEFAULT_FUSION_CONFIG.bottomEdgeMarginPx).toBe(
      fixtures.config.fusion.bottom_edge_margin_px
    );
    expect(DEFAULT_FUSION_CONFIG.personPadRatio).toBe(fixtures.config.fusion.person_pad_ratio);
  });

  it('geometry (boxArea, intersectionArea, boxIoU, ioa, clipBBox) identik dengan Python', () => {
    for (const tc of fixtures.geometry) {
      const a = tc.a as BBox;
      const b = tc.b as BBox;
      expect(boxArea(a)).toBeCloseTo(tc.expected.area_a, 6);
      expect(boxArea(b)).toBeCloseTo(tc.expected.area_b, 6);
      expect(intersectionArea(a, b)).toBeCloseTo(tc.expected.intersection, 6);
      expect(boxIoU(a, b)).toBeCloseTo(tc.expected.iou, 6);
      expect(ioa(a, b)).toBeCloseTo(tc.expected.ioa_a_in_b, 6);
    }

    for (const tc of fixtures.clip_bbox) {
      const got = clipBBox(tc.bbox as BBox, tc.img_w, tc.img_h, tc.min_px);
      expect(got).toEqual(tc.expected);
    }
  });

  it('nmsDetections menghasilkan urutan & penyaringan identik dengan nms_detections Python', () => {
    const input: Detection[] = fixtures.nms.input.map(
      (d: { class_id: number; class_name: string; confidence: number; bbox: BBox }) => ({
        classId: d.class_id,
        className: d.class_name,
        confidence: d.confidence,
        bbox: d.bbox,
      })
    );
    const out = nmsDetections(input, fixtures.nms.iou_threshold);
    expect(
      out.map((d) => ({
        class_id: d.classId,
        class_name: d.className,
        confidence: d.confidence,
        bbox: [...d.bbox],
      }))
    ).toEqual(fixtures.nms.expected);
  });

  it('decodeYoloOutput cocok 100% dengan decode_yolo_onnx_output Python termasuk deteksi NaN', () => {
    const tc = fixtures.yolo_decode;
    const perCls: Record<number, number> = {};
    for (const [k, v] of Object.entries(tc.per_class_thresholds)) {
      perCls[Number(k)] = Number(v);
    }

    const res = decodeYoloOutput(new Float32Array(tc.raw_flat), tc.dims, {
      frameWidth: tc.img_w,
      frameHeight: tc.img_h,
      transform: { scale: tc.scale, padX: tc.pad_x, padY: tc.pad_y },
      confThreshold: tc.conf_threshold,
      iouThreshold: tc.iou_threshold,
      perClassThresholds: perCls,
    });
    expect(res.finite).toBe(tc.expected_finite);
    expect(res.detections.length).toBe(tc.expected_boxes.length);
    for (let i = 0; i < tc.expected_boxes.length; i++) {
      const got = res.detections[i]!;
      const exp = tc.expected_boxes[i];
      expect(got.classId).toBe(exp.class_id);
      expect(got.confidence).toBeCloseTo(exp.confidence, 4);
      for (let c = 0; c < 4; c++) {
        expect(got.bbox[c]).toBeCloseTo(exp.bbox[c], 2);
      }
    }

    // Pastikan deteksi NaN mengembalikan finite: false & detections kosong
    const withNaN = new Float32Array(tc.raw_flat);
    withNaN[0] = Number.NaN;
    const nanRes = decodeYoloOutput(withNaN, tc.dims, {
      frameWidth: tc.img_w,
      frameHeight: tc.img_h,
      transform: { scale: tc.scale, padX: tc.pad_x, padY: tc.pad_y },
      confThreshold: tc.conf_threshold,
      iouThreshold: tc.iou_threshold,
    });
    expect(nanRes.finite).toBe(false);
    expect(nanRes.detections).toEqual([]);
  });

  it('associateAttributesToPersons & isFullBodyVisible identik dengan association.py', () => {
    const persons: PersonBox[] = fixtures.association.persons.map(
      (p: { track_id: number; bbox: BBox; confidence: number }) => ({
        trackId: p.track_id,
        bbox: p.bbox,
        confidence: p.confidence,
      })
    );
    const dets: Detection[] = fixtures.association.detections.map(
      (d: { class_id: number; class_name: string; confidence: number; bbox: BBox }) => ({
        classId: d.class_id,
        className: d.class_name,
        confidence: d.confidence,
        bbox: d.bbox,
      })
    );
    const { perPerson, unassigned } = associateAttributesToPersons(
      persons,
      dets,
      fixtures.association.min_ioa
    );

    const perPersonNames: Record<string, string[]> = {};
    for (const [tid, list] of perPerson.entries()) {
      perPersonNames[String(tid)] = list.map((d) => d.className);
    }
    expect(perPersonNames).toEqual(fixtures.association.expected_per_person);
    expect(unassigned.map((d) => d.className)).toEqual(fixtures.association.expected_unassigned);

    for (const vc of fixtures.association.visibility_cases) {
      expect(isFullBodyVisible(vc.bbox as BBox, vc.frame_height, vc.margin_px)).toBe(vc.expected);
    }
  });

  it('evaluateRules cocok 100% dengan seluruh kasus rules.py termasuk teks alasan', () => {
    for (const tc of fixtures.rules) {
      const got = evaluateRules(tc.classes, {
        fullBodyVisible: tc.full_body_visible,
        almamaterOverridesTshirt: tc.almamater_overrides_tshirt,
        allowIncomplete: tc.allow_incomplete,
      });
      expect(
        {
          status: got.status,
          reason: got.reason,
          active_violations: [...got.activeViolations],
          missing_required: [...got.missingRequired],
          top_ok: got.topOk,
          bottom_ok: got.bottomOk,
          foot_ok: got.footOk,
        },
        `Mismatch pada rule case: ${tc.name}`
      ).toEqual(tc.expected);
    }
  });

  it('fuseDecision cocok 100% dengan seluruh 3 mode ablation & batas veto fusion.py', () => {
    for (const tc of fixtures.fusion) {
      const rev = evaluateRules(tc.classes, {
        fullBodyVisible: tc.full_body_visible,
        almamaterOverridesTshirt: true,
        allowIncomplete: tc.allow_incomplete,
      });
      const dec = fuseDecision(rev, {
        probSesuai: tc.prob_sesuai,
        mode: tc.mode as FusionMode,
        classifierVetoThreshold: tc.classifier_veto_threshold,
        fullBodyVisible: tc.full_body_visible,
        allowIncomplete: tc.allow_incomplete,
      });
      expect(dec.status, `status mismatch: ${tc.name}`).toBe(tc.expected.status);
      expect(dec.reason, `reason mismatch: ${tc.name}`).toBe(tc.expected.reason);
      expect(dec.mode).toBe(tc.expected.mode);
      expect(dec.ruleStatus).toBe(tc.expected.rule_status);
      if (tc.expected.prob_sesuai === null) {
        expect(dec.probSesuai).toBeNull();
        expect(dec.probTidakSesuai).toBeNull();
      } else {
        expect(dec.probSesuai).toBeCloseTo(tc.expected.prob_sesuai, 6);
        expect(dec.probTidakSesuai).toBeCloseTo(tc.expected.prob_tidak_sesuai, 6);
      }
      expect([...dec.activeViolations]).toEqual(tc.expected.active_violations);
      expect([...dec.missingRequired]).toEqual(tc.expected.missing_required);
    }
  });

  it('TemporalSmoother cocok 100% termasuk tie-breaker terbaru, tie-breaker non-terbaru, & stale eviction', () => {
    for (const tc of fixtures.smoothing) {
      const smoother = new TemporalSmoother(tc.window_size, tc.max_stale_frames);
      const gotSteps: [number, ComplianceStatus][][] = [];
      for (const step of tc.steps) {
        smoother.stepFrame();
        const stepOut: [number, ComplianceStatus][] = [];
        for (const [tid, status] of step.updates as [number, ComplianceStatus][]) {
          stepOut.push([tid, smoother.update(tid, status)]);
        }
        gotSteps.push(stepOut);
      }
      expect(gotSteps, `Mismatch pada smoothing case: ${tc.name}`).toEqual(tc.expected_steps);
    }
  });
});
