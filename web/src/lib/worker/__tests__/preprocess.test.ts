/** Unit test untuk Separable Lanczos-3 resizer (anti-aliasing, letterbox padding, & buffer reuse). */

import { describe, expect, it } from 'vitest';

import { letterboxRgbaLanczos3ToChw } from '../lanczos.js';

function makeCheckerboardRgba(width: number, height: number): Uint8ClampedArray {
  const data = new Uint8ClampedArray(width * height * 4);
  for (let y = 0; y < height; y++) {
    for (let x = 0; x < width; x++) {
      // Pola frekuensi tinggi 2px (sangat rentan aliasing saat downscale 4.4x dengan bilinear!)
      const bright = ((Math.floor(x / 2) + Math.floor(y / 2)) % 2) === 0 ? 255 : 0;
      const idx = (y * width + x) * 4;
      data[idx] = bright;
      data[idx + 1] = bright;
      data[idx + 2] = bright;
      data[idx + 3] = 255;
    }
  }
  return data;
}

describe('Separable Lanczos-3 Resizer (Stage 2 224x224)', () => {
  it('menjaga rasio aspek portrait, padding tepat (114/255), dan nilai piksel warna solid', () => {
    const srcW = 100;
    const srcH = 250;
    const rgba = new Uint8ClampedArray(srcW * srcH * 4);
    for (let i = 0; i < rgba.length; i += 4) {
      rgba[i] = 200;
      rgba[i + 1] = 100;
      rgba[i + 2] = 50;
      rgba[i + 3] = 255;
    }

    const out = new Float32Array(3 * 224 * 224);
    const info = letterboxRgbaLanczos3ToChw(rgba, srcW, srcH, 224, out, 114);

    // 100x250 -> scale = 224/250 = 0.896 -> 90x224, padX = (224-90)//2 = 67, padY = 0
    expect(info.newWidth).toBe(90);
    expect(info.newHeight).toBe(224);
    expect(info.padX).toBe(67);
    expect(info.padY).toBe(0);

    const area = 224 * 224;
    // Tepi kiri (x=0, y=112) harus tepat 114/255
    const padPos = 112 * 224 + 0;
    expect(out[padPos]).toBeCloseTo(114 / 255, 5);
    expect(out[area + padPos]).toBeCloseTo(114 / 255, 5);
    expect(out[2 * area + padPos]).toBeCloseTo(114 / 255, 5);

    // Pusat gambar (x=112, y=112) harus tepat RGB (200, 100, 50) / 255
    const midPos = 112 * 224 + 112;
    expect(out[midPos]).toBeCloseTo(200 / 255, 4);
    expect(out[area + midPos]).toBeCloseTo(100 / 255, 4);
    expect(out[2 * area + midPos]).toBeCloseTo(50 / 255, 4);
  });

  it('mencegah spatial aliasing berat pada downscale 4.4x (380x989 -> 86x224) dibanding sampling bilinear tunggal', () => {
    const srcW = 380;
    const srcH = 989;
    const checker = makeCheckerboardRgba(srcW, srcH);

    const scratch = { buf: new Float32Array(0) };
    const out = new Float32Array(3 * 224 * 224);
    const info = letterboxRgbaLanczos3ToChw(checker, srcW, srcH, 224, out, 114, scratch);

    expect(info.newWidth).toBe(86);
    expect(info.newHeight).toBe(224);

    // Karena checkerboard 50% putih (1.0) & 50% hitam (0.0), resizer anti-aliased sejati
    // harus mengonvergensikan interior ke rata-rata ~0.50 dengan varians sangat kecil!
    let sum = 0;
    let sqDiffSum = 0;
    let count = 0;
    for (let y = 10; y < 214; y++) {
      for (let x = info.padX + 8; x < info.padX + info.newWidth - 8; x++) {
        const v = out[y * 224 + x]!;
        expect(Number.isFinite(v)).toBe(true);
        expect(v).toBeGreaterThanOrEqual(0);
        expect(v).toBeLessThanOrEqual(1);
        sum += v;
        sqDiffSum += (v - 0.5) * (v - 0.5);
        count += 1;
      }
    }
    const mean = sum / count;
    const std = Math.sqrt(sqDiffSum / count);

    expect(mean).toBeCloseTo(0.5, 2);
    // Bilinear 1-pass pada pola ini memiliki std > 0.30 (aliasing parah); Lanczos-3 harus < 0.08!
    expect(std).toBeLessThan(0.08);

    // Pastikan scratch buffer benar-benar di-reuse (tidak realokasi) pada panggilan ke-2
    const scratchLenBefore = scratch.buf.length;
    letterboxRgbaLanczos3ToChw(checker, srcW, srcH, 224, out, 114, scratch);
    expect(scratch.buf.length).toBe(scratchLenBefore);
  });
});
