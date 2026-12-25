/** Unit test kalkulasi koordinat `object-fit: contain` (landscape, portrait, resize). */

import { describe, expect, it } from 'vitest';

import { computeContainRect, mapBBoxToViewport } from '../viewport.js';

describe('computeContainRect & mapBBoxToViewport (object-fit: contain)', () => {
  it('menghitung pillarbox presisi untuk video/gambar portrait di dalam stage landscape', () => {
    // Container 1000x600 (16:9.6), media portrait 720x960 (3:4)
    const rect = computeContainRect(1000, 600, 720, 960);
    expect(rect).not.toBeNull();
    expect(rect!.renderHeight).toBeCloseTo(600, 4);
    expect(rect!.renderWidth).toBeCloseTo(450, 4);
    expect(rect!.offsetX).toBeCloseTo(275, 4);
    expect(rect!.offsetY).toBeCloseTo(0, 4);

    // Box di sudut kiri-atas media [0, 0, 720, 960] -> harus tepat mengisi [275, 0, 725, 600]
    const mapped = mapBBoxToViewport([0, 0, 720, 960], rect!);
    expect(mapped[0]).toBeCloseTo(275, 4);
    expect(mapped[1]).toBeCloseTo(0, 4);
    expect(mapped[2]).toBeCloseTo(725, 4);
    expect(mapped[3]).toBeCloseTo(600, 4);
  });

  it('menghitung letterbox presisi untuk video landscape 16:9 di dalam stage kotak/sempit', () => {
    // Container 640x640, media landscape 1280x720 (16:9)
    const rect = computeContainRect(640, 640, 1280, 720);
    expect(rect).not.toBeNull();
    expect(rect!.renderWidth).toBeCloseTo(640, 4);
    expect(rect!.renderHeight).toBeCloseTo(360, 4);
    expect(rect!.offsetX).toBeCloseTo(0, 4);
    expect(rect!.offsetY).toBeCloseTo(140, 4);

    const mapped = mapBBoxToViewport([128, 72, 640, 360], rect!);
    expect(mapped[0]).toBeCloseTo(64, 4);
    expect(mapped[1]).toBeCloseTo(140 + 36, 4);
    expect(mapped[2]).toBeCloseTo(320, 4);
    expect(mapped[3]).toBeCloseTo(140 + 180, 4);
  });

  it('mengembalikan null dengan aman untuk dimensi nol atau negatif', () => {
    expect(computeContainRect(0, 400, 640, 480)).toBeNull();
    expect(computeContainRect(640, 480, 0, 480)).toBeNull();
  });
});
