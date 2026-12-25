/**
 * Penyimpanan lokal persisten berbasis IndexedDB (`Dexie.js`) — 100% client-side:
 * - Tabel `events`: metadata riwayat deteksi (auto-prune FIFO maks 2.000 entri)
 * - Tabel `thumbnails`: gambar JPEG terkompresi (max 320px, q=0.70; auto-prune > 200 gambar
 *   atau > 15 MB TANPA menghapus metadata statistik di `events`)
 * - Helper agregasi Dashboard & exporter CSV/JSON murni di browser
 */

import Dexie, { type EntityTable } from 'dexie';

import type { ComplianceStatus } from '../cv/types.js';

export type DetectionSourceMode = 'webcam' | 'image' | 'video';
export type EventTriggerType = 'initial_stable' | 'status_changed' | 'manual_capture';

export interface StoredAttributeItem {
  readonly className: string;
  readonly confidence: number;
}

export interface DetectionEventRecord {
  id?: number;
  timestamp: number;
  isoTime: string;
  trackId: number;
  source: DetectionSourceMode;
  triggerType: EventTriggerType;
  status: ComplianceStatus;
  previousStatus: ComplianceStatus | null;
  reason: string;
  probSesuai: number | null;
  probTidakSesuai: number | null;
  attributes: StoredAttributeItem[];
  activeViolations: string[];
  missingRequired: string[];
  totalMs: number;
  fps: number;
  hasThumbnail: boolean;
}

export interface ThumbnailRecord {
  eventId: number;
  createdAt: number;
  sizeBytes: number;
  mimeType: string;
  width: number;
  height: number;
  blob: Blob;
}

export interface StoragePruningLimits {
  readonly maxEvents: number;
  readonly maxThumbnails: number;
  readonly maxThumbnailTotalBytes: number;
}

export const DEFAULT_PRUNING_LIMITS: StoragePruningLimits = {
  maxEvents: 2000,
  maxThumbnails: 200,
  maxThumbnailTotalBytes: 15 * 1024 * 1024, // 15 MB
};

export interface PruneReport {
  readonly prunedEvents: number;
  readonly prunedThumbnails: number;
  readonly remainingEvents: number;
  readonly remainingThumbnails: number;
  readonly remainingThumbnailBytes: number;
}

export type DashboardTimeRange = 'today' | '7d' | 'all';

export interface DashboardStats {
  readonly totalChecks: number;
  readonly sesuaiCount: number;
  readonly tidakSesuaiCount: number;
  readonly belumLengkapCount: number;
  readonly complianceRate: number;
  readonly avgFps: number;
  readonly avgTotalMs: number;
  readonly violationBreakdown: {
    readonly sandal: number;
    readonly kaosOblong: number;
    readonly missingRequired: number;
    readonly classifierVeto: number;
  };
  readonly attributeDetectionCounts: Readonly<Record<string, number>>;
  readonly dailyTrend: readonly {
    readonly date: string;
    readonly sesuai: number;
    readonly tidakSesuai: number;
    readonly belumLengkap: number;
  }[];
  readonly recentViolations: readonly DetectionEventRecord[];
}

export interface EventQueryFilter {
  readonly status?: ComplianceStatus | 'ALL';
  readonly search?: string;
  readonly source?: DetectionSourceMode | 'ALL';
  readonly limit?: number;
  readonly offset?: number;
}

export class AttireDatabase extends Dexie {
  events!: EntityTable<DetectionEventRecord, 'id'>;
  thumbnails!: EntityTable<ThumbnailRecord, 'eventId'>;

  constructor(name = 'attire-compliance-db') {
    super(name);
    this.version(1).stores({
      events: '++id, timestamp, status, trackId, source, triggerType',
      thumbnails: 'eventId, createdAt, sizeBytes',
    });
  }
}

export const db = new AttireDatabase();

/** Simpan 1 event deteksi (dan thumbnail JPEG opsional) lalu jalankan auto-pruning. */
export async function saveDetectionEvent(
  record: Omit<DetectionEventRecord, 'id' | 'hasThumbnail'>,
  thumbnail?: { readonly blob: Blob; readonly width: number; readonly height: number } | null,
  options?: { readonly database?: AttireDatabase; readonly limits?: Partial<StoragePruningLimits> }
): Promise<{ readonly eventId: number; readonly prune: PruneReport }> {
  const targetDb = options?.database ?? db;
  const limits: StoragePruningLimits = { ...DEFAULT_PRUNING_LIMITS, ...options?.limits };
  const hasThumbnail = Boolean(thumbnail && thumbnail.blob.size > 0);

  const eventId = await targetDb.transaction('rw', targetDb.events, targetDb.thumbnails, async () => {
    const id = await targetDb.events.add({
      ...record,
      hasThumbnail,
    });
    if (typeof id !== 'number') {
      throw new Error('Gagal mendapatkan ID event IndexedDB.');
    }
    if (hasThumbnail && thumbnail) {
      await targetDb.thumbnails.put({
        eventId: id,
        createdAt: record.timestamp,
        sizeBytes: thumbnail.blob.size,
        mimeType: thumbnail.blob.type || 'image/jpeg',
        width: thumbnail.width,
        height: thumbnail.height,
        blob: thumbnail.blob,
      });
    }
    return id;
  });

  const prune = await autoPruneStorage(targetDb, limits);
  return { eventId, prune };
}

/**
 * Auto-pruning guardrail:
 * 1) Pangkas `events` FIFO bila > `maxEvents` (2.000) beserta thumbnail terkaitnya.
 * 2) Pangkas `thumbnails` tertua bila jumlah > `maxThumbnails` (200) atau total byte > `15 MB`
 *    sambil MENJAGA seluruh metadata `events` tetap utuh agar statistik Dashboard akurat.
 */
export async function autoPruneStorage(
  targetDb: AttireDatabase = db,
  limits: StoragePruningLimits = DEFAULT_PRUNING_LIMITS
): Promise<PruneReport> {
  return await targetDb.transaction('rw', targetDb.events, targetDb.thumbnails, async () => {
    let prunedEvents = 0;
    let prunedThumbnails = 0;

    // 1. Batasi tabel events (FIFO berdasar timestamp lalu id)
    const totalEvents = await targetDb.events.count();
    if (totalEvents > limits.maxEvents) {
      const excess = totalEvents - limits.maxEvents;
      const oldestEvents = await targetDb.events.orderBy('timestamp').limit(excess).toArray();
      const idsToDelete = oldestEvents
        .map((e) => e.id)
        .filter((id): id is number => typeof id === 'number');
      if (idsToDelete.length > 0) {
        await targetDb.events.bulkDelete(idsToDelete);
        await targetDb.thumbnails.bulkDelete(idsToDelete);
        prunedEvents = idsToDelete.length;
      }
    }

    // 2. Batasi tabel thumbnails (jumlah <= maxThumbnails DAN total bytes <= maxThumbnailTotalBytes)
    const thumbs = await targetDb.thumbnails.orderBy('createdAt').toArray();
    let totalBytes = 0;
    for (const t of thumbs) {
      totalBytes += t.sizeBytes;
    }

    const thumbIdsToDelete: number[] = [];
    let remainingCount = thumbs.length;
    for (const t of thumbs) {
      if (
        remainingCount <= limits.maxThumbnails &&
        totalBytes <= limits.maxThumbnailTotalBytes
      ) {
        break;
      }
      thumbIdsToDelete.push(t.eventId);
      remainingCount -= 1;
      totalBytes -= t.sizeBytes;
    }

    if (thumbIdsToDelete.length > 0) {
      await targetDb.thumbnails.bulkDelete(thumbIdsToDelete);
      // Tandai hasThumbnail = false tanpa menghapus baris events!
      for (const eid of thumbIdsToDelete) {
        await targetDb.events.update(eid, { hasThumbnail: false });
      }
      prunedThumbnails = thumbIdsToDelete.length;
    }

    const remainingEvents = await targetDb.events.count();
    return {
      prunedEvents,
      prunedThumbnails,
      remainingEvents,
      remainingThumbnails: remainingCount,
      remainingThumbnailBytes: Math.max(0, totalBytes),
    };
  });
}

/** Query Riwayat Deteksi dengan filter status, sumber, dan pencarian teks alasan/atribut. */
export async function queryDetectionEvents(
  filter: EventQueryFilter = {},
  targetDb: AttireDatabase = db
): Promise<DetectionEventRecord[]> {
  const { status = 'ALL', search = '', source = 'ALL', limit = 100, offset = 0 } = filter;
  const q = search.trim().toLowerCase();

  let rows = await targetDb.events.orderBy('timestamp').reverse().toArray();
  if (status !== 'ALL') {
    rows = rows.filter((r) => r.status === status);
  }
  if (source !== 'ALL') {
    rows = rows.filter((r) => r.source === source);
  }
  if (q.length > 0) {
    rows = rows.filter((r) => {
      const attrText = r.attributes.map((a) => a.className).join(' ');
      return (
        r.reason.toLowerCase().includes(q) ||
        r.status.toLowerCase().includes(q) ||
        attrText.toLowerCase().includes(q) ||
        `#${r.trackId}`.includes(q)
      );
    });
  }

  return rows.slice(offset, offset + limit);
}

export async function getThumbnailRecord(
  eventId: number,
  targetDb: AttireDatabase = db
): Promise<ThumbnailRecord | undefined> {
  return await targetDb.thumbnails.get(eventId);
}

export async function deleteDetectionEvent(
  eventId: number,
  targetDb: AttireDatabase = db
): Promise<void> {
  await targetDb.transaction('rw', targetDb.events, targetDb.thumbnails, async () => {
    await targetDb.events.delete(eventId);
    await targetDb.thumbnails.delete(eventId);
  });
}

export async function clearAllDetectionHistory(targetDb: AttireDatabase = db): Promise<void> {
  await targetDb.transaction('rw', targetDb.events, targetDb.thumbnails, async () => {
    await targetDb.events.clear();
    await targetDb.thumbnails.clear();
  });
}

/** Hitung statistik agregasi Dashboard dari tabel `events`. */
export function computeDashboardStats(
  events: readonly DetectionEventRecord[],
  range: DashboardTimeRange = 'all',
  nowMs = Date.now()
): DashboardStats {
  const startOfToday = new Date(nowMs);
  startOfToday.setHours(0, 0, 0, 0);
  const cutoff =
    range === 'today'
      ? startOfToday.getTime()
      : range === '7d'
        ? nowMs - 7 * 24 * 60 * 60 * 1000
        : 0;

  const filtered = cutoff > 0 ? events.filter((e) => e.timestamp >= cutoff) : events;

  let sesuaiCount = 0;
  let tidakSesuaiCount = 0;
  let belumLengkapCount = 0;
  let fpsSum = 0;
  let msSum = 0;
  let sandal = 0;
  let kaosOblong = 0;
  let missingRequired = 0;
  let classifierVeto = 0;

  const attrCounts: Record<string, number> = {
    pakaian_berkerah: 0,
    jas_almamater: 0,
    kaos_oblong: 0,
    bawahan_panjang: 0,
    sepatu: 0,
    sandal: 0,
  };

  const trendMap = new Map<string, { sesuai: number; tidakSesuai: number; belumLengkap: number }>();

  for (const e of filtered) {
    if (e.status === 'SESUAI') sesuaiCount += 1;
    else if (e.status === 'TIDAK SESUAI') tidakSesuaiCount += 1;
    else belumLengkapCount += 1;

    fpsSum += e.fps;
    msSum += e.totalMs;

    if (e.activeViolations.includes('sandal')) sandal += 1;
    if (e.activeViolations.includes('kaos_oblong')) kaosOblong += 1;
    if (e.status === 'TIDAK SESUAI' && e.activeViolations.length === 0) {
      if (e.reason.toLowerCase().includes('efficientnetv2')) {
        classifierVeto += 1;
      } else if (e.missingRequired.length > 0) {
        missingRequired += 1;
      }
    }

    const seenInEvent = new Set<string>();
    for (const attr of e.attributes) {
      if (!seenInEvent.has(attr.className)) {
        seenInEvent.add(attr.className);
        attrCounts[attr.className] = (attrCounts[attr.className] ?? 0) + 1;
      }
    }

    const dayKey = new Date(e.timestamp).toISOString().slice(0, 10);
    const bucket = trendMap.get(dayKey) ?? { sesuai: 0, tidakSesuai: 0, belumLengkap: 0 };
    if (e.status === 'SESUAI') bucket.sesuai += 1;
    else if (e.status === 'TIDAK SESUAI') bucket.tidakSesuai += 1;
    else bucket.belumLengkap += 1;
    trendMap.set(dayKey, bucket);
  }

  const totalChecks = filtered.length;
  const decided = sesuaiCount + tidakSesuaiCount;
  const complianceRate = decided > 0 ? Number(((sesuaiCount / decided) * 100).toFixed(1)) : 0;

  const dailyTrend = Array.from(trendMap.entries())
    .sort(([a], [b]) => a.localeCompare(b))
    .map(([date, counts]) => ({ date, ...counts }));

  const recentViolations = [...filtered]
    .filter((e) => e.status === 'TIDAK SESUAI')
    .sort((a, b) => b.timestamp - a.timestamp)
    .slice(0, 8);

  return {
    totalChecks,
    sesuaiCount,
    tidakSesuaiCount,
    belumLengkapCount,
    complianceRate,
    avgFps: totalChecks > 0 ? Number((fpsSum / totalChecks).toFixed(1)) : 0,
    avgTotalMs: totalChecks > 0 ? Number((msSum / totalChecks).toFixed(1)) : 0,
    violationBreakdown: {
      sandal,
      kaosOblong,
      missingRequired,
      classifierVeto,
    },
    attributeDetectionCounts: attrCounts,
    dailyTrend,
    recentViolations,
  };
}

export async function getDashboardStats(
  range: DashboardTimeRange = 'all',
  targetDb: AttireDatabase = db
): Promise<DashboardStats> {
  const all = await targetDb.events.toArray();
  return computeDashboardStats(all, range);
}

/** Kompres sumber visual menjadi thumbnail JPEG ringan (max lebar 320px, kualitas 0.70). */
export async function createCompressedThumbnailBlob(
  source: HTMLVideoElement | HTMLImageElement | HTMLCanvasElement | ImageBitmap,
  maxWidth = 320,
  quality = 0.7
): Promise<{ readonly blob: Blob; readonly width: number; readonly height: number } | null> {
  const srcW =
    source instanceof HTMLVideoElement
      ? source.videoWidth
      : source instanceof HTMLImageElement
        ? source.naturalWidth
        : source.width;
  const srcH =
    source instanceof HTMLVideoElement
      ? source.videoHeight
      : source instanceof HTMLImageElement
        ? source.naturalHeight
        : source.height;
  if (!srcW || !srcH) return null;

  const scale = Math.min(1, maxWidth / srcW);
  const dstW = Math.max(1, Math.round(srcW * scale));
  const dstH = Math.max(1, Math.round(srcH * scale));

  const canvas = document.createElement('canvas');
  canvas.width = dstW;
  canvas.height = dstH;
  const ctx = canvas.getContext('2d');
  if (!ctx) return null;

  ctx.imageSmoothingEnabled = true;
  ctx.imageSmoothingQuality = 'high';
  ctx.drawImage(source, 0, 0, dstW, dstH);

  const blob = await new Promise<Blob | null>((resolve) =>
    canvas.toBlob((b) => resolve(b), 'image/jpeg', quality)
  );
  if (!blob) return null;
  return { blob, width: dstW, height: dstH };
}

function escapeCsvCell(value: string | number | null | undefined): string {
  if (value === null || value === undefined) return '';
  const text = String(value);
  if (/[",\r\n]/.test(text)) {
    return `"${text.replaceAll('"', '""')}"`;
  }
  return text;
}

/** Ekspor riwayat deteksi ke format CSV RFC-4180 (100% client-side, tanpa backend). */
export function serializeEventsToCsv(events: readonly DetectionEventRecord[]): string {
  const headers = [
    'timestamp',
    'track_id',
    'source',
    'trigger_type',
    'status',
    'reason',
    'prob_sesuai',
    'attributes',
    'total_ms',
    'fps',
  ];
  const lines = [headers.join(',')];
  for (const e of events) {
    const attrsStr = e.attributes.map((a) => `${a.className}:${a.confidence.toFixed(2)}`).join(';');
    const row = [
      e.isoTime,
      e.trackId,
      e.source,
      e.triggerType,
      e.status,
      e.reason,
      e.probSesuai !== null ? e.probSesuai.toFixed(4) : '',
      attrsStr,
      e.totalMs.toFixed(1),
      e.fps.toFixed(1),
    ];
    lines.push(row.map(escapeCsvCell).join(','));
  }
  return lines.join('\n') + '\n';
}

/** Ekspor riwayat deteksi ke format JSON terstruktur (100% client-side). */
export function serializeEventsToJson(events: readonly DetectionEventRecord[]): string {
  return JSON.stringify(
    {
      exported_at: new Date().toISOString(),
      total_records: events.length,
      records: events,
    },
    null,
    2
  );
}

/** Picu unduhan berkas lokal di browser tanpa server. */
export function triggerClientDownload(content: string | Blob, filename: string, mimeType: string): void {
  const blob = content instanceof Blob ? content : new Blob([content], { type: mimeType });
  const url = URL.createObjectURL(blob);
  const a = document.createElement('a');
  a.href = url;
  a.download = filename;
  a.click();
  URL.revokeObjectURL(url);
}
