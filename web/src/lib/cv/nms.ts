/** Decoder output YOLOv12 ONNX `[1, 4+C, N]` dan Class-wise NMS (port 1:1 dari Python). */

import { CLASS_ID_TO_NAME } from './config.js';
import { boxIoU, mapLetterboxBoxToFrame } from './geometry.js';
import type { Detection, LetterboxTransform } from './types.js';

export interface DecodeYoloOptions {
  readonly frameWidth: number;
  readonly frameHeight: number;
  readonly transform: Pick<LetterboxTransform, 'scale' | 'padX' | 'padY'>;
  readonly confThreshold: number;
  readonly iouThreshold?: number;
  /** Jika diisi (mis. 0 untuk COCO `person`), hanya men-decode kelas tersebut. */
  readonly targetClassId?: number | null;
  /** Override threshold per classId (mis. sepatu/sandal 0.40, lainnya 0.45). */
  readonly perClassThresholds?: Readonly<Record<number, number>>;
  /** Peta classId -> nama kelas (default: 6 kelas atribut pakaian). */
  readonly classIdToName?: Readonly<Record<number, string>>;
}

export interface DecodeYoloResult {
  readonly detections: Detection[];
  readonly finite: boolean;
}

/** Class-wise Non-Maximum Suppression identik dengan `nms_detections` Python. */
export function nmsDetections(
  detections: readonly Detection[],
  iouThreshold = 0.5
): Detection[] {
  const byClass = new Map<number, Detection[]>();
  for (const det of detections) {
    const bucket = byClass.get(det.classId);
    if (bucket) {
      bucket.push(det);
    } else {
      byClass.set(det.classId, [det]);
    }
  }

  const kept: Detection[] = [];
  for (const clsDets of byClass.values()) {
    const ordered = [...clsDets].sort((a, b) => b.confidence - a.confidence);
    const selected: Detection[] = [];
    for (const cand of ordered) {
      let overlaps = false;
      for (const prev of selected) {
        if (boxIoU(cand.bbox, prev.bbox) >= iouThreshold) {
          overlaps = true;
          break;
        }
      }
      if (!overlaps) {
        selected.push(cand);
      }
    }
    kept.push(...selected);
  }

  kept.sort((a, b) => b.confidence - a.confidence);
  return kept;
}

/** Decode tensor output Ultralytics YOLOv12 ONNX `[1, 4+C, N]` menjadi daftar `Detection`. */
export function decodeYoloOutput(
  rawData: Float32Array | readonly number[],
  dims: readonly number[],
  options: DecodeYoloOptions
): DecodeYoloResult {
  for (let i = 0; i < rawData.length; i++) {
    const val = rawData[i];
    if (val === undefined || !Number.isFinite(val)) {
      return { detections: [], finite: false };
    }
  }

  const channels = dims.length === 3 ? (dims[1] ?? 0) : (dims[0] ?? 0);
  const anchors = dims.length === 3 ? (dims[2] ?? 0) : (dims[1] ?? 0);
  const numClasses = channels - 4;
  if (numClasses <= 0 || anchors <= 0) {
    return { detections: [], finite: true };
  }

  const {
    frameWidth,
    frameHeight,
    transform,
    confThreshold,
    iouThreshold = 0.5,
    targetClassId = null,
    perClassThresholds,
    classIdToName = CLASS_ID_TO_NAME,
  } = options;

  let minConf = confThreshold;
  if (perClassThresholds) {
    for (const v of Object.values(perClassThresholds)) {
      if (v < minConf) minConf = v;
    }
  }

  const candidates: Detection[] = [];
  for (let a = 0; a < anchors; a++) {
    let bestCid = -1;
    let bestScore = -1;

    if (targetClassId !== null) {
      bestCid = targetClassId;
      bestScore = rawData[(4 + targetClassId) * anchors + a] ?? 0;
    } else {
      for (let c = 0; c < numClasses; c++) {
        const sc = rawData[(4 + c) * anchors + a] ?? 0;
        if (sc > bestScore) {
          bestScore = sc;
          bestCid = c;
        }
      }
    }

    if (bestCid < 0 || bestScore < minConf) {
      continue;
    }
    const threshold = perClassThresholds?.[bestCid] ?? confThreshold;
    if (bestScore < threshold) {
      continue;
    }

    const cx = rawData[0 * anchors + a] ?? 0;
    const cy = rawData[1 * anchors + a] ?? 0;
    const bw = rawData[2 * anchors + a] ?? 0;
    const bh = rawData[3 * anchors + a] ?? 0;

    const bbox = mapLetterboxBoxToFrame(cx, cy, bw, bh, frameWidth, frameHeight, transform);
    if (!bbox) {
      continue;
    }

    const className =
      targetClassId === 0 && !options.classIdToName
        ? 'person'
        : (classIdToName[bestCid] ?? `class_${bestCid}`);

    candidates.push({
      classId: bestCid,
      className,
      confidence: bestScore,
      bbox,
    });
  }

  return {
    detections: nmsDetections(candidates, iouThreshold),
    finite: true,
  };
}
