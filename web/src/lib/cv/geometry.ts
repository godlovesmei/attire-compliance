/** Utilitas geometri bounding box & transformasi letterbox (port 1:1 dari Python). */

import type { BBox, CropRect, LetterboxTransform } from './types.js';

export function clipBBox(
  bbox: BBox,
  imgWidth: number,
  imgHeight: number,
  minPx = 2.0
): BBox | null {
  const x1 = Math.max(0, Math.min(imgWidth, bbox[0]));
  const y1 = Math.max(0, Math.min(imgHeight, bbox[1]));
  const x2 = Math.max(0, Math.min(imgWidth, bbox[2]));
  const y2 = Math.max(0, Math.min(imgHeight, bbox[3]));
  if (x2 - x1 < minPx || y2 - y1 < minPx) {
    return null;
  }
  return [x1, y1, x2, y2];
}

export function boxArea(bbox: BBox): number {
  const w = Math.max(0, bbox[2] - bbox[0]);
  const h = Math.max(0, bbox[3] - bbox[1]);
  return w * h;
}

export function intersectionArea(a: BBox, b: BBox): number {
  const ix1 = Math.max(a[0], b[0]);
  const iy1 = Math.max(a[1], b[1]);
  const ix2 = Math.min(a[2], b[2]);
  const iy2 = Math.min(a[3], b[3]);
  if (ix2 <= ix1 || iy2 <= iy1) {
    return 0;
  }
  return (ix2 - ix1) * (iy2 - iy1);
}

export function boxIoU(a: BBox, b: BBox): number {
  const inter = intersectionArea(a, b);
  if (inter <= 0) {
    return 0;
  }
  const union = boxArea(a) + boxArea(b) - inter;
  return union > 0 ? inter / union : 0;
}

/** Intersection over Area terhadap box `inner` (identik dengan `geometry.ioa`). */
export function ioa(inner: BBox, container: BBox): number {
  const areaInner = boxArea(inner);
  if (areaInner <= 0) {
    return 0;
  }
  return intersectionArea(inner, container) / areaInner;
}

export function computeLetterboxTransform(
  srcWidth: number,
  srcHeight: number,
  imgsz: number
): LetterboxTransform {
  const safeW = Math.max(1, srcWidth);
  const safeH = Math.max(1, srcHeight);
  const scale = Math.min(imgsz / safeW, imgsz / safeH);
  const newWidth = Math.max(1, Math.round(safeW * scale));
  const newHeight = Math.max(1, Math.round(safeH * scale));
  const padX = Math.floor((imgsz - newWidth) / 2);
  const padY = Math.floor((imgsz - newHeight) / 2);
  return { imgsz, scale, newWidth, newHeight, padX, padY };
}

export function mapLetterboxBoxToFrame(
  cx: number,
  cy: number,
  bw: number,
  bh: number,
  frameWidth: number,
  frameHeight: number,
  transform: Pick<LetterboxTransform, 'scale' | 'padX' | 'padY'>
): BBox | null {
  const x1 = Math.max(0, Math.min(frameWidth, (cx - bw * 0.5 - transform.padX) / transform.scale));
  const y1 = Math.max(0, Math.min(frameHeight, (cy - bh * 0.5 - transform.padY) / transform.scale));
  const x2 = Math.max(0, Math.min(frameWidth, (cx + bw * 0.5 - transform.padX) / transform.scale));
  const y2 = Math.max(0, Math.min(frameHeight, (cy + bh * 0.5 - transform.padY) / transform.scale));
  if (x2 <= x1 || y2 <= y1) {
    return null;
  }
  return [x1, y1, x2, y2];
}

/** Hitung ROI crop person + padding proporsional (identik dengan `_detect_attributes` & `crop_person_with_padding`). */
export function computePersonCropRect(
  bbox: BBox,
  frameWidth: number,
  frameHeight: number,
  padRatio = 0.1,
  minSizePx = 24
): CropRect | null {
  const bw = Math.max(1, bbox[2] - bbox[0]);
  const bh = Math.max(1, bbox[3] - bbox[1]);
  const pw = bw * padRatio;
  const ph = bh * padRatio;
  const x1 = Math.max(0, Math.round(bbox[0] - pw));
  const y1 = Math.max(0, Math.round(bbox[1] - ph));
  const x2 = Math.min(frameWidth, Math.round(bbox[2] + pw));
  const y2 = Math.min(frameHeight, Math.round(bbox[3] + ph));
  const width = x2 - x1;
  const height = y2 - y1;
  if (width < minSizePx || height < minSizePx) {
    return null;
  }
  return { x1, y1, x2, y2, width, height };
}

/** Interpolasi linier dua bounding box untuk kehalusan overlay 60 FPS. */
export function lerpBBox(from: BBox, to: BBox, alpha: number): BBox {
  const t = Math.max(0, Math.min(1, alpha));
  return [
    from[0] + (to[0] - from[0]) * t,
    from[1] + (to[1] - from[1]) * t,
    from[2] + (to[2] - from[2]) * t,
    from[3] + (to[3] - from[3]) * t,
  ];
}
