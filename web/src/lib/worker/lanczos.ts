/**
 * Resizer Separable Lanczos-3 (a = 3) murni TypeScript untuk crop Stage 2 (224x224).
 *
 * Meniru kernel anti-aliasing `PIL.Image.Resampling.LANCZOS`:
 * - Pusat piksel `(i + 0.5) * (src / dst) - 0.5`
 * - Support adaptif saat downscaling: `support = 3 * max(1, src / dst)`
 * - 2-pass separable (Horizontal -> Float32 intermediate -> Vertical -> CHW Float32 `[0, 1]`)
 * - Menjamin parity konsisten lintas Chrome, Firefox, & Safari tanpa aliasing Canvas2D bilinear.
 */

const LANCZOS_A = 3;

function sinc(x: number): number {
  if (x === 0) return 1.0;
  const px = Math.PI * x;
  return Math.sin(px) / px;
}

function lanczos3Weight(x: number): number {
  const ax = Math.abs(x);
  if (ax >= LANCZOS_A) return 0;
  return sinc(ax) * sinc(ax / LANCZOS_A);
}

interface ResampleAxisTable {
  readonly starts: Int32Array;
  readonly counts: Int32Array;
  readonly weights: Float32Array;
  readonly offsets: Int32Array;
}

function buildAxisTable(srcLen: number, dstLen: number): ResampleAxisTable {
  const scale = srcLen / dstLen;
  const filterScale = Math.max(1.0, scale);
  const support = LANCZOS_A * filterScale;
  const maxTaps = Math.ceil(support * 2) + 2;

  const starts = new Int32Array(dstLen);
  const counts = new Int32Array(dstLen);
  const offsets = new Int32Array(dstLen);
  const weights = new Float32Array(dstLen * maxTaps);

  let cursor = 0;
  for (let dst = 0; dst < dstLen; dst++) {
    const center = (dst + 0.5) * scale - 0.5;
    const left = Math.max(0, Math.floor(center - support + 0.5));
    const right = Math.min(srcLen - 1, Math.ceil(center + support - 0.5));

    starts[dst] = left;
    offsets[dst] = cursor;

    let weightSum = 0;
    const startCursor = cursor;
    for (let src = left; src <= right; src++) {
      const w = lanczos3Weight((src - center) / filterScale);
      weights[cursor++] = w;
      weightSum += w;
    }

    const tapCount = cursor - startCursor;
    counts[dst] = tapCount;

    if (weightSum !== 0) {
      const inv = 1.0 / weightSum;
      for (let k = startCursor; k < cursor; k++) {
        weights[k] = (weights[k] ?? 0) * inv;
      }
    } else if (tapCount > 0) {
      weights[startCursor] = 1.0;
    }
  }

  return { starts, counts, weights, offsets };
}

function clamp01(v: number): number {
  if (v <= 0) return 0;
  if (v >= 1) return 1;
  return v;
}

/**
 * Resize RGBA `srcWidth x srcHeight` -> letterbox `targetSize x targetSize`
 * ke dalam buffer `outChw` (`[1, 3, targetSize, targetSize]`, float32 `[0, 1]`).
 *
 * Menerima `scratchBuffer` opsional agar bebas alokasi berulang di dalam Web Worker.
 */
export function letterboxRgbaLanczos3ToChw(
  srcRgba: Uint8ClampedArray | Uint8Array,
  srcWidth: number,
  srcHeight: number,
  targetSize: number,
  outChw: Float32Array,
  fillByte = 114,
  scratchRef?: { buf: Float32Array }
): { readonly newWidth: number; readonly newHeight: number; readonly padX: number; readonly padY: number } {
  const area = targetSize * targetSize;
  const fillNorm = fillByte / 255.0;
  outChw.fill(fillNorm);

  if (srcWidth <= 0 || srcHeight <= 0) {
    return { newWidth: 0, newHeight: 0, padX: 0, padY: 0 };
  }

  const scale = Math.min(targetSize / srcWidth, targetSize / srcHeight);
  const newWidth = Math.max(1, Math.round(srcWidth * scale));
  const newHeight = Math.max(1, Math.round(srcHeight * scale));
  const padX = Math.floor((targetSize - newWidth) / 2);
  const padY = Math.floor((targetSize - newHeight) / 2);

  // Alokasi / reuse buffer intermediate RGB (newWidth * srcHeight * 3)
  const neededScratch = newWidth * srcHeight * 3;
  let horizBuf: Float32Array;
  if (scratchRef) {
    if (scratchRef.buf.length < neededScratch) {
      scratchRef.buf = new Float32Array(neededScratch);
    }
    horizBuf = scratchRef.buf;
  } else {
    horizBuf = new Float32Array(neededScratch);
  }

  const xTable = buildAxisTable(srcWidth, newWidth);
  const yTable = buildAxisTable(srcHeight, newHeight);

  // Pass 1: Horizontal resample (RGBA byte -> Float32 RGB [0, 1])
  const inv255 = 1.0 / 255.0;
  for (let y = 0; y < srcHeight; y++) {
    const srcRowOffset = y * srcWidth * 4;
    const dstRowOffset = y * newWidth * 3;

    for (let dx = 0; dx < newWidth; dx++) {
      const startX = xTable.starts[dx] ?? 0;
      const count = xTable.counts[dx] ?? 0;
      const wOff = xTable.offsets[dx] ?? 0;

      let r = 0;
      let g = 0;
      let b = 0;
      for (let k = 0; k < count; k++) {
        const w = xTable.weights[wOff + k] ?? 0;
        const p = srcRowOffset + (startX + k) * 4;
        r += (srcRgba[p] ?? 0) * w;
        g += (srcRgba[p + 1] ?? 0) * w;
        b += (srcRgba[p + 2] ?? 0) * w;
      }

      const outIdx = dstRowOffset + dx * 3;
      horizBuf[outIdx] = r * inv255;
      horizBuf[outIdx + 1] = g * inv255;
      horizBuf[outIdx + 2] = b * inv255;
    }
  }

  // Pass 2: Vertical resample langsung ke target CHW letterbox [R..., G..., B...]
  const gBase = area;
  const bBase = area * 2;

  for (let dy = 0; dy < newHeight; dy++) {
    const startY = yTable.starts[dy] ?? 0;
    const count = yTable.counts[dy] ?? 0;
    const wOff = yTable.offsets[dy] ?? 0;
    const outRowStart = (padY + dy) * targetSize + padX;

    for (let dx = 0; dx < newWidth; dx++) {
      let r = 0;
      let g = 0;
      let b = 0;
      for (let k = 0; k < count; k++) {
        const w = yTable.weights[wOff + k] ?? 0;
        const hIdx = ((startY + k) * newWidth + dx) * 3;
        r += (horizBuf[hIdx] ?? 0) * w;
        g += (horizBuf[hIdx + 1] ?? 0) * w;
        b += (horizBuf[hIdx + 2] ?? 0) * w;
      }

      const dstPos = outRowStart + dx;
      outChw[dstPos] = clamp01(r);
      outChw[gBase + dstPos] = clamp01(g);
      outChw[bBase + dstPos] = clamp01(b);
    }
  }

  return { newWidth, newHeight, padX, padY };
}
