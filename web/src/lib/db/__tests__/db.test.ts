/** Integration tests Dexie IndexedDB: auto-pruning thumbnail (count & 15MB), FIFO events, Dashboard stats, & CSV/JSON export. */

import 'fake-indexeddb/auto';
import { afterEach, describe, expect, it } from 'vitest';

import {
  AttireDatabase,
  computeDashboardStats,
  queryDetectionEvents,
  saveDetectionEvent,
  serializeEventsToCsv,
  serializeEventsToJson,
  type DetectionEventRecord,
} from '../index.js';

let testCounter = 0;
const openedDbs: AttireDatabase[] = [];

function createTestDb(): AttireDatabase {
  const instance = new AttireDatabase(`attire-test-db-${Date.now()}-${++testCounter}`);
  openedDbs.push(instance);
  return instance;
}

function makeBaseEvent(
  ts: number,
  overrides: Partial<Omit<DetectionEventRecord, 'id' | 'hasThumbnail'>> = {}
): Omit<DetectionEventRecord, 'id' | 'hasThumbnail'> {
  return {
    timestamp: ts,
    isoTime: new Date(ts).toISOString(),
    trackId: 1,
    source: 'webcam',
    triggerType: 'initial_stable',
    status: 'SESUAI',
    previousStatus: null,
    reason: 'Sesuai etika berpakaian (YOLOv12 + EfficientNetV2)',
    probSesuai: 0.91,
    probTidakSesuai: 0.09,
    attributes: [
      { className: 'pakaian_berkerah', confidence: 0.88 },
      { className: 'bawahan_panjang', confidence: 0.9 },
      { className: 'sepatu', confidence: 0.85 },
    ],
    activeViolations: [],
    missingRequired: [],
    totalMs: 220,
    fps: 4.5,
    ...overrides,
  };
}

function makeFakeJpegBlob(sizeBytes: number): Blob {
  return new Blob([new Uint8Array(sizeBytes)], { type: 'image/jpeg' });
}

afterEach(async () => {
  while (openedDbs.length > 0) {
    const inst = openedDbs.pop();
    if (inst) {
      await inst.delete();
    }
  }
});

describe('Dexie IndexedDB Storage & Auto-Pruning Guardrails', () => {
  it('memangkas thumbnail tertua saat > 200 gambar TANPA menghapus metadata di tabel events', async () => {
    const testDb = createTestDb();
    const baseTs = 1_700_000_000_000;

    // Masukkan 205 event dengan thumbnail kecil (1 KB)
    for (let i = 0; i < 205; i++) {
      await saveDetectionEvent(
        makeBaseEvent(baseTs + i * 1000, { trackId: (i % 5) + 1 }),
        { blob: makeFakeJpegBlob(1024), width: 320, height: 180 },
        { database: testDb }
      );
    }

    // Metadata events tetap utuh 205, namun thumbnails dipangkas ke maks 200!
    expect(await testDb.events.count()).toBe(205);
    expect(await testDb.thumbnails.count()).toBe(200);

    // 5 event tertua harus ditandai hasThumbnail = false, sedangkan yang terbaru = true
    const oldest = await testDb.events.orderBy('timestamp').limit(5).toArray();
    expect(oldest.every((e) => e.hasThumbnail === false)).toBe(true);
    const newest = await testDb.events.orderBy('timestamp').reverse().limit(5).toArray();
    expect(newest.every((e) => e.hasThumbnail === true)).toBe(true);
  });

  it('memangkas thumbnail tertua saat total ukuran > 15 MB sambil menjaga seluruh events tetap utuh', async () => {
    const testDb = createTestDb();
    const baseTs = 1_700_000_000_000;
    const fourMb = 4 * 1024 * 1024;

    // 5 thumbnail x 4 MB = 20 MB (> batas 15 MB) -> harus tersisa maks 3 thumbnail (12 MB <= 15 MB)
    for (let i = 0; i < 5; i++) {
      await saveDetectionEvent(
        makeBaseEvent(baseTs + i * 1000),
        { blob: makeFakeJpegBlob(fourMb), width: 320, height: 180 },
        { database: testDb }
      );
    }

    expect(await testDb.events.count()).toBe(5);
    expect(await testDb.thumbnails.count()).toBe(3);

    const remainingThumbs = await testDb.thumbnails.toArray();
    const totalBytes = remainingThumbs.reduce((sum, t) => sum + t.sizeBytes, 0);
    expect(totalBytes).toBeLessThanOrEqual(15 * 1024 * 1024);
  });

  it('memangkas tabel events secara FIFO saat melewati maxEvents beserta thumbnail terkait', async () => {
    const testDb = createTestDb();
    const baseTs = 1_700_000_000_000;

    for (let i = 0; i < 15; i++) {
      await saveDetectionEvent(
        makeBaseEvent(baseTs + i * 1000, { trackId: i + 1 }),
        { blob: makeFakeJpegBlob(512), width: 320, height: 180 },
        { database: testDb, limits: { maxEvents: 10, maxThumbnails: 10 } }
      );
    }

    expect(await testDb.events.count()).toBe(10);
    expect(await testDb.thumbnails.count()).toBe(10);

    const remaining = await testDb.events.orderBy('timestamp').toArray();
    // 5 entri pertama (trackId 1..5) harus sudah terhapus FIFO, tersisa trackId 6..15
    expect(remaining[0]?.trackId).toBe(6);
    expect(remaining[remaining.length - 1]?.trackId).toBe(15);
  });

  it('menghitung agregasi Dashboard, mendukung filter/search Riwayat, serta ekspor CSV/JSON valid', async () => {
    const testDb = createTestDb();
    const now = Date.now();

    await saveDetectionEvent(
      makeBaseEvent(now - 3000, {
        status: 'SESUAI',
        reason: 'Sesuai etika berpakaian',
      }),
      null,
      { database: testDb }
    );
    await saveDetectionEvent(
      makeBaseEvent(now - 2000, {
        status: 'TIDAK SESUAI',
        reason: 'Terdeteksi pelanggaran: Sandal, Kaos Oblong',
        activeViolations: ['sandal', 'kaos_oblong'],
        attributes: [{ className: 'sandal', confidence: 0.78 }],
        probSesuai: 0.12,
        probTidakSesuai: 0.88,
      }),
      null,
      { database: testDb }
    );
    await saveDetectionEvent(
      makeBaseEvent(now - 1000, {
        status: 'TIDAK SESUAI',
        reason: 'Ditolak klasifikasi visual EfficientNetV2 (p_tidak = 85.0%)',
        activeViolations: [],
        probSesuai: 0.15,
        probTidakSesuai: 0.85,
      }),
      null,
      { database: testDb }
    );

    const all = await queryDetectionEvents({}, testDb);
    expect(all.length).toBe(3);

    const onlyViol = await queryDetectionEvents({ status: 'TIDAK SESUAI', search: 'sandal' }, testDb);
    expect(onlyViol.length).toBe(1);
    expect(onlyViol[0]?.activeViolations).toContain('sandal');

    const stats = computeDashboardStats(all, 'all', now);
    expect(stats.totalChecks).toBe(3);
    expect(stats.sesuaiCount).toBe(1);
    expect(stats.tidakSesuaiCount).toBe(2);
    expect(stats.complianceRate).toBeCloseTo(33.3, 1);
    expect(stats.violationBreakdown.sandal).toBe(1);
    expect(stats.violationBreakdown.kaosOblong).toBe(1);
    expect(stats.violationBreakdown.classifierVeto).toBe(1);

    // Cek CSV RFC-4180 escaping (koma di dalam kolom reason wajib diapit tanda kutip)
    const csv = serializeEventsToCsv(all);
    expect(csv).toContain('"Terdeteksi pelanggaran: Sandal, Kaos Oblong"');
    expect(csv.trim().split('\n').length).toBe(4); // header + 3 baris

    // Cek JSON valid & lengkap
    const parsedJson = JSON.parse(serializeEventsToJson(all));
    expect(parsedJson.total_records).toBe(3);
    expect(parsedJson.records).toHaveLength(3);
  });
});
