/**
 * Kalkulasi geometri area render aktual `object-fit: contain` untuk overlay canvas 60 FPS.
 * Menjamin bounding box menempel presisi pada video/gambar rasio landscape, portrait, maupun saat resize.
 */

import type { BBox } from './types.js';

export interface ContainViewportRect {
  readonly offsetX: number;
  readonly offsetY: number;
  readonly renderWidth: number;
  readonly renderHeight: number;
  readonly scaleX: number;
  readonly scaleY: number;
}

/** Hitung posisi & ukuran aktual media `mediaWidth x mediaHeight` di dalam kontainer `object-fit: contain`. */
export function computeContainRect(
  containerWidth: number,
  containerHeight: number,
  mediaWidth: number,
  mediaHeight: number
): ContainViewportRect | null {
  if (containerWidth <= 0 || containerHeight <= 0 || mediaWidth <= 0 || mediaHeight <= 0) {
    return null;
  }

  const containerAspect = containerWidth / containerHeight;
  const mediaAspect = mediaWidth / mediaHeight;

  let renderWidth: number;
  let renderHeight: number;

  if (mediaAspect > containerAspect) {
    // Media lebih lebar -> letterbox atas/bawah
    renderWidth = containerWidth;
    renderHeight = containerWidth / mediaAspect;
  } else {
    // Media lebih tinggi (portrait) -> pillarbox kiri/kanan
    renderHeight = containerHeight;
    renderWidth = containerHeight * mediaAspect;
  }

  const offsetX = (containerWidth - renderWidth) * 0.5;
  const offsetY = (containerHeight - renderHeight) * 0.5;

  return {
    offsetX,
    offsetY,
    renderWidth,
    renderHeight,
    scaleX: renderWidth / mediaWidth,
    scaleY: renderHeight / mediaHeight,
  };
}

/** Petakan bounding box koordinat frame asli `[x1, y1, x2, y2]` ke piksel CSS overlay canvas. */
export function mapBBoxToViewport(bbox: BBox, rect: ContainViewportRect): BBox {
  return [
    rect.offsetX + bbox[0] * rect.scaleX,
    rect.offsetY + bbox[1] * rect.scaleY,
    rect.offsetX + bbox[2] * rect.scaleX,
    rect.offsetY + bbox[3] * rect.scaleY,
  ];
}
