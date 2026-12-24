/**
 * Preprocessing citra off-main-thread menggunakan reusable `OffscreenCanvas`,
 * pre-allocated `Float32Array`, dan Separable Lanczos-3 untuk Stage 2 (224x224).
 */

import { computeLetterboxTransform } from '../cv/geometry.js';
import type { CropRect, LetterboxTransform } from '../cv/types.js';
import { letterboxRgbaLanczos3ToChw } from './lanczos.js';

interface CanvasSlot {
  canvas: OffscreenCanvas;
  ctx: OffscreenCanvasRenderingContext2D;
}

/** Pool buffer & OffscreenCanvas yang digunakan ulang di Web Worker untuk mencegah GC stutter. */
export class WorkerPreprocessor {
  private readonly squareCanvases = new Map<number, CanvasSlot>();
  private readonly chwBuffers = new Map<string, Float32Array>();
  private cropCanvas: OffscreenCanvas | null = null;
  private cropCtx: OffscreenCanvasRenderingContext2D | null = null;
  private readonly lanczosScratch = { buf: new Float32Array(0) };

  /** Ambil buffer Float32Array pre-allocated untuk kunci stage tertentu (zero per-frame alloc). */
  getChwBuffer(key: string, imgsz: number): Float32Array {
    const needed = 3 * imgsz * imgsz;
    const existing = this.chwBuffers.get(key);
    if (existing && existing.length === needed) {
      return existing;
    }
    const created = new Float32Array(needed);
    this.chwBuffers.set(key, created);
    return created;
  }

  /** Letterbox seluruh `ImageBitmap` -> buffer pre-allocated NCHW `[1, 3, imgsz, imgsz]` `[0, 1]`. */
  preprocessFrameForYolo(
    bitmap: ImageBitmap,
    imgsz: number,
    bufferKey: string,
    fillByte = 114
  ): { readonly buffer: Float32Array; readonly transform: LetterboxTransform } {
    const slot = this.getSquareCanvas(imgsz);
    const transform = computeLetterboxTransform(bitmap.width, bitmap.height, imgsz);

    slot.ctx.imageSmoothingEnabled = true;
    slot.ctx.imageSmoothingQuality = 'high';
    slot.ctx.fillStyle = `rgb(${fillByte},${fillByte},${fillByte})`;
    slot.ctx.fillRect(0, 0, imgsz, imgsz);
    slot.ctx.drawImage(
      bitmap,
      0,
      0,
      bitmap.width,
      bitmap.height,
      transform.padX,
      transform.padY,
      transform.newWidth,
      transform.newHeight
    );

    const rgba = slot.ctx.getImageData(0, 0, imgsz, imgsz).data;
    const out = this.getChwBuffer(bufferKey, imgsz);
    rgbaToChwFloat32(rgba, imgsz, out);
    return { buffer: out, transform };
  }

  /** Letterbox ROI crop person dari `ImageBitmap` -> buffer pre-allocated untuk Stage 1 (640x640). */
  preprocessCropForYolo(
    bitmap: ImageBitmap,
    cropRect: CropRect,
    imgsz: number,
    bufferKey = 'stage1_attr',
    fillByte = 114
  ): { readonly buffer: Float32Array; readonly transform: LetterboxTransform } {
    const slot = this.getSquareCanvas(imgsz);
    const transform = computeLetterboxTransform(cropRect.width, cropRect.height, imgsz);

    slot.ctx.imageSmoothingEnabled = true;
    slot.ctx.imageSmoothingQuality = 'high';
    slot.ctx.fillStyle = `rgb(${fillByte},${fillByte},${fillByte})`;
    slot.ctx.fillRect(0, 0, imgsz, imgsz);
    slot.ctx.drawImage(
      bitmap,
      cropRect.x1,
      cropRect.y1,
      cropRect.width,
      cropRect.height,
      transform.padX,
      transform.padY,
      transform.newWidth,
      transform.newHeight
    );

    const rgba = slot.ctx.getImageData(0, 0, imgsz, imgsz).data;
    const out = this.getChwBuffer(bufferKey, imgsz);
    rgbaToChwFloat32(rgba, imgsz, out);
    return { buffer: out, transform };
  }

  /**
   * Ekstrak crop person mentah lalu jalankan Separable Lanczos-3 murni TS ke `[1, 3, 224, 224]`.
   * Menghilangkan deviasi aliasing Canvas2D bilinear terhadap `PIL.Image.Resampling.LANCZOS`.
   */
  preprocessCropForClassifierLanczos(
    bitmap: ImageBitmap,
    cropRect: CropRect,
    imgsz = 224,
    bufferKey = 'stage2_clf',
    fillByte = 114
  ): Float32Array {
    const cw = Math.max(1, cropRect.width);
    const ch = Math.max(1, cropRect.height);

    if (!this.cropCanvas || !this.cropCtx) {
      this.cropCanvas = new OffscreenCanvas(cw, ch);
      const ctx = this.cropCanvas.getContext('2d', { willReadFrequently: true });
      if (!ctx) throw new Error('Gagal membuat OffscreenCanvas 2D context untuk crop classifier.');
      this.cropCtx = ctx;
    } else if (this.cropCanvas.width !== cw || this.cropCanvas.height !== ch) {
      this.cropCanvas.width = cw;
      this.cropCanvas.height = ch;
    }

    // Salin piksel 1:1 tanpa scaling Canvas2D, lalu biarkan Lanczos-3 melakukan resampling presisi
    this.cropCtx.drawImage(bitmap, cropRect.x1, cropRect.y1, cw, ch, 0, 0, cw, ch);
    const rgba = this.cropCtx.getImageData(0, 0, cw, ch).data;

    const out = this.getChwBuffer(bufferKey, imgsz);
    letterboxRgbaLanczos3ToChw(rgba, cw, ch, imgsz, out, fillByte, this.lanczosScratch);
    return out;
  }

  private getSquareCanvas(imgsz: number): CanvasSlot {
    const existing = this.squareCanvases.get(imgsz);
    if (existing) return existing;

    const canvas = new OffscreenCanvas(imgsz, imgsz);
    const ctx = canvas.getContext('2d', { willReadFrequently: true });
    if (!ctx) {
      throw new Error(`Gagal membuat OffscreenCanvas 2D (${imgsz}x${imgsz}).`);
    }
    const slot: CanvasSlot = { canvas, ctx };
    this.squareCanvases.set(imgsz, slot);
    return slot;
  }
}

export function rgbaToChwFloat32(
  rgba: Uint8ClampedArray | Uint8Array,
  imgsz: number,
  outChw: Float32Array
): void {
  const area = imgsz * imgsz;
  const gOffset = area;
  const bOffset = area * 2;
  const inv255 = 1.0 / 255.0;
  for (let i = 0, p = 0; i < area; i++, p += 4) {
    outChw[i] = (rgba[p] ?? 0) * inv255;
    outChw[gOffset + i] = (rgba[p + 1] ?? 0) * inv255;
    outChw[bOffset + i] = (rgba[p + 2] ?? 0) * inv255;
  }
}

/** Tutup `ImageBitmap` secara aman agar memori GPU/browser tidak bocor. */
export function closeBitmap(bitmap: ImageBitmap | null | undefined): void {
  if (!bitmap) return;
  try {
    bitmap.close();
  } catch {
    // Abaikan jika bitmap sudah ditutup sebelumnya
  }
}
