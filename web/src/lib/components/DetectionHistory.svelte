<script lang="ts">
  import { onDestroy } from 'svelte';
  import { liveQuery } from 'dexie';
  import { Download, Eye, Search, Trash2, X } from 'lucide-svelte';

  import { ATTIRE_CLASSES } from '$lib/cv/config.js';
  import type { ComplianceStatus } from '$lib/cv/types.js';
  import {
    clearAllDetectionHistory,
    db,
    deleteDetectionEvent,
    getThumbnailRecord,
    serializeEventsToCsv,
    serializeEventsToJson,
    triggerClientDownload,
    type DetectionEventRecord,
  } from '$lib/db/index.js';

  const CLASS_LABELS: Readonly<Record<string, string>> = Object.fromEntries(
    ATTIRE_CLASSES.map((c) => [c.name, c.displayName])
  );

  let allEvents = $state<DetectionEventRecord[]>([]);
  let statusFilter = $state<ComplianceStatus | 'ALL'>('ALL');
  let searchQuery = $state('');
  let confirmClearOpen = $state(false);
  let visibleLimit = $state(40);

  // Modal Preview Thumbnail dengan wajib URL.revokeObjectURL
  let previewEvent = $state<DetectionEventRecord | null>(null);
  let previewUrl = $state<string | null>(null);
  let previewDims = $state<{ width: number; height: number; sizeKb: number } | null>(null);
  let previewLoading = $state(false);
  let previewError = $state<string | null>(null);

  function revokePreviewUrl(): void {
    if (previewUrl) {
      URL.revokeObjectURL(previewUrl);
      previewUrl = null;
    }
  }

  function closePreviewModal(): void {
    revokePreviewUrl();
    previewEvent = null;
    previewDims = null;
    previewError = null;
    previewLoading = false;
  }

  async function openPreviewModal(record: DetectionEventRecord): Promise<void> {
    if (typeof record.id !== 'number') return;
    revokePreviewUrl();
    previewEvent = record;
    previewDims = null;
    previewError = null;
    previewLoading = true;

    try {
      const thumb = await getThumbnailRecord(record.id);
      // Pastikan modal masih membuka record yang sama
      if (previewEvent?.id !== record.id) return;
      if (!thumb) {
        previewError =
          'Thumbnail sudah dipangkas otomatis oleh batas penyimpanan lokal (metadata tetap tersimpan).';
        previewLoading = false;
        return;
      }
      previewUrl = URL.createObjectURL(thumb.blob);
      previewDims = {
        width: thumb.width,
        height: thumb.height,
        sizeKb: Math.max(1, Math.round(thumb.sizeBytes / 1024)),
      };
    } catch (err) {
      previewError = err instanceof Error ? err.message : 'Gagal memuat thumbnail.';
    } finally {
      previewLoading = false;
    }
  }

  // Cleanup wajib ObjectURL saat komponen di-unmount
  onDestroy(() => {
    revokePreviewUrl();
  });

  // Langganan reaktif Dexie liveQuery dengan wajib cleanup unsubscribe()
  $effect(() => {
    const sub = liveQuery(() => db.events.orderBy('timestamp').reverse().toArray()).subscribe({
      next: (rows) => {
        allEvents = rows;
      },
    });
    return () => {
      sub.unsubscribe();
    };
  });

  // Tutup modal dengan tombol Escape
  $effect(() => {
    if (!previewEvent) return;
    const onKeyDown = (ev: KeyboardEvent) => {
      if (ev.key === 'Escape') {
        closePreviewModal();
      }
    };
    window.addEventListener('keydown', onKeyDown);
    return () => {
      window.removeEventListener('keydown', onKeyDown);
    };
  });

  let counts = $derived.by(() => {
    let sesuai = 0;
    let tidak = 0;
    let belum = 0;
    for (const e of allEvents) {
      if (e.status === 'SESUAI') sesuai += 1;
      else if (e.status === 'TIDAK SESUAI') tidak += 1;
      else belum += 1;
    }
    return { all: allEvents.length, sesuai, tidak, belum };
  });

  let filteredEvents = $derived.by(() => {
    const q = searchQuery.trim().toLowerCase();
    return allEvents.filter((row) => {
      if (statusFilter !== 'ALL' && row.status !== statusFilter) return false;
      if (q.length === 0) return true;
      const attrNames = row.attributes
        .map((a) => `${a.className} ${CLASS_LABELS[a.className] ?? ''}`)
        .join(' ')
        .toLowerCase();
      return (
        row.reason.toLowerCase().includes(q) ||
        row.status.toLowerCase().includes(q) ||
        attrNames.includes(q) ||
        `#${row.trackId}`.includes(q) ||
        row.source.toLowerCase().includes(q)
      );
    });
  });

  let displayedEvents = $derived(filteredEvents.slice(0, visibleLimit));

  const filterButtons: readonly { value: ComplianceStatus | 'ALL'; label: string }[] = [
    { value: 'ALL', label: 'Semua' },
    { value: 'SESUAI', label: 'Sesuai' },
    { value: 'TIDAK SESUAI', label: 'Tidak Sesuai' },
    { value: 'BELUM LENGKAP', label: 'Belum Lengkap' },
  ];

  function countForFilter(val: ComplianceStatus | 'ALL'): number {
    if (val === 'ALL') return counts.all;
    if (val === 'SESUAI') return counts.sesuai;
    if (val === 'TIDAK SESUAI') return counts.tidak;
    return counts.belum;
  }

  function handleExportCsv(): void {
    const stamp = new Date().toISOString().slice(0, 19).replaceAll(':', '-');
    const csv = serializeEventsToCsv(filteredEvents);
    triggerClientDownload(csv, `riwayat-deteksi-etika-${stamp}.csv`, 'text/csv;charset=utf-8');
  }

  function handleExportJson(): void {
    const stamp = new Date().toISOString().slice(0, 19).replaceAll(':', '-');
    const json = serializeEventsToJson(filteredEvents);
    triggerClientDownload(
      json,
      `riwayat-deteksi-etika-${stamp}.json`,
      'application/json;charset=utf-8'
    );
  }

  async function handleDeleteOne(id: number | undefined): Promise<void> {
    if (typeof id !== 'number') return;
    if (previewEvent?.id === id) {
      closePreviewModal();
    }
    await deleteDetectionEvent(id);
  }

  async function handleClearAll(): Promise<void> {
    closePreviewModal();
    await clearAllDetectionHistory();
    confirmClearOpen = false;
  }

  function formatTime(ts: number): string {
    return new Intl.DateTimeFormat('id-ID', {
      day: '2-digit',
      month: 'short',
      hour: '2-digit',
      minute: '2-digit',
      second: '2-digit',
    }).format(new Date(ts));
  }

  function formatTrigger(t: DetectionEventRecord['triggerType']): string {
    switch (t) {
      case 'initial_stable':
        return 'Stabil Awal';
      case 'status_changed':
        return 'Status Berubah';
      case 'manual_capture':
        return 'Capture Manual';
    }
  }

  function formatSource(s: DetectionEventRecord['source']): string {
    switch (s) {
      case 'webcam':
        return 'Webcam';
      case 'image':
        return 'Gambar';
      case 'video':
        return 'Video';
    }
  }

  function formatAttributes(row: DetectionEventRecord): string {
    if (row.attributes.length === 0) return '—';
    return row.attributes
      .map((a) => `${CLASS_LABELS[a.className] ?? a.className} (${Math.round(a.confidence * 100)}%)`)
      .join(', ');
  }
</script>

<section id="riwayat" class="utility-card history-card" aria-label="Riwayat Deteksi Terintegrasi">
  <div class="history-head">
    <div>
      <h2 class="section-title">Riwayat Deteksi</h2>
      <p class="section-subtitle">
        Pencatatan event-based otomatis (stabil / berubah per <code>track_id</code>) &amp; Capture
        Manual. Disimpan lokal di IndexedDB browser.
      </p>
    </div>

    <div class="export-actions">
      <button
        type="button"
        class="btn-pearl-capsule"
        onclick={handleExportCsv}
        disabled={filteredEvents.length === 0}
      >
        <Download size={14} strokeWidth={2} />
        <span>Export CSV</span>
      </button>
      <button
        type="button"
        class="btn-pearl-capsule"
        onclick={handleExportJson}
        disabled={filteredEvents.length === 0}
      >
        <Download size={14} strokeWidth={2} />
        <span>Export JSON</span>
      </button>

      {#if !confirmClearOpen}
        <button
          type="button"
          class="btn-pearl-capsule"
          onclick={() => (confirmClearOpen = true)}
          disabled={allEvents.length === 0}
        >
          <Trash2 size={14} strokeWidth={2} />
          <span>Reset Riwayat</span>
        </button>
      {:else}
        <div class="confirm-inline" role="group" aria-label="Konfirmasi hapus semua riwayat">
          <span class="confirm-text">Hapus semua?</span>
          <button type="button" class="btn-dark-utility btn-xs" onclick={handleClearAll}>
            Ya, Hapus
          </button>
          <button
            type="button"
            class="btn-pearl-capsule btn-xs"
            onclick={() => (confirmClearOpen = false)}
          >
            Batal
          </button>
        </div>
      {/if}
    </div>
  </div>

  <!-- Filter status + pencarian teks -->
  <div class="toolbar">
    <div class="filter-pills" role="group" aria-label="Filter status deteksi">
      {#each filterButtons as btn (btn.value)}
        <button
          type="button"
          class={['filter-btn', { active: statusFilter === btn.value }]}
          aria-pressed={statusFilter === btn.value}
          onclick={() => {
            statusFilter = btn.value;
            visibleLimit = 40;
          }}
        >
          <span>{btn.label}</span>
          <span class="filter-count">{countForFilter(btn.value)}</span>
        </button>
      {/each}
    </div>

    <label class="search-pill">
      <Search size={15} strokeWidth={1.9} />
      <input
        type="search"
        bind:value={searchQuery}
        placeholder="Cari alasan, atribut (sandal, almamater), atau #ID…"
        class="search-input"
      />
    </label>
  </div>

  {#if displayedEvents.length > 0}
    <div class="table-scroll">
      <table class="history-table">
        <thead>
          <tr>
            <th>Waktu</th>
            <th>ID</th>
            <th>Sumber &amp; Pemicu</th>
            <th>Status</th>
            <th>Alasan &amp; Atribut Terdeteksi</th>
            <th>Prob. Sesuai</th>
            <th>Aksi</th>
          </tr>
        </thead>
        <tbody>
          {#each displayedEvents as row (row.id ?? `${row.timestamp}-${row.trackId}`)}
            <tr>
              <td class="mono nowrap">{formatTime(row.timestamp)}</td>
              <td class="mono nowrap">#{row.trackId}</td>
              <td class="nowrap">
                <div class="source-col">
                  <span class="meta-pill">{formatSource(row.source)}</span>
                  <span class="trigger-sub">{formatTrigger(row.triggerType)}</span>
                </div>
              </td>
              <td class="nowrap">
                <span
                  class={[
                    'meta-pill',
                    {
                      accent: row.status === 'SESUAI',
                      dark: row.status === 'TIDAK SESUAI',
                    },
                  ]}
                >
                  {row.status}
                </span>
              </td>
              <td class="reason-col">
                <p class="row-reason">{row.reason}</p>
                <p class="row-attrs">{formatAttributes(row)}</p>
              </td>
              <td class="mono nowrap">
                {row.probSesuai !== null ? `${(row.probSesuai * 100).toFixed(1)}%` : '—'}
              </td>
              <td class="nowrap">
                <div class="row-actions">
                  <button
                    type="button"
                    class="icon-action-btn"
                    onclick={() => openPreviewModal(row)}
                    disabled={!row.hasThumbnail}
                    title={row.hasThumbnail
                      ? 'Lihat pratinjau thumbnail'
                      : 'Thumbnail tidak tersedia'}
                    aria-label="Lihat thumbnail deteksi"
                  >
                    <Eye size={15} strokeWidth={1.9} />
                  </button>
                  <button
                    type="button"
                    class="icon-action-btn"
                    onclick={() => handleDeleteOne(row.id)}
                    title="Hapus entri ini"
                    aria-label="Hapus entri riwayat"
                  >
                    <Trash2 size={15} strokeWidth={1.9} />
                  </button>
                </div>
              </td>
            </tr>
          {/each}
        </tbody>
      </table>
    </div>

    {#if filteredEvents.length > visibleLimit}
      <div class="load-more-row">
        <button
          type="button"
          class="btn-secondary-pill btn-compact"
          onclick={() => (visibleLimit += 40)}
        >
          Muat Lebih Banyak ({filteredEvents.length - visibleLimit} tersisa)
        </button>
      </div>
    {/if}
  {:else}
    <div class="empty-history">
      <p class="empty-title">
        {allEvents.length === 0
          ? 'Belum ada riwayat deteksi tercatat'
          : 'Tidak ada entri yang cocok dengan filter'}
      </p>
      <p class="empty-desc">
        {allEvents.length === 0
          ? 'Event akan tercatat otomatis ketika status mahasiswa stabil/berubah, atau saat Anda menekan tombol Capture Manual.'
          : 'Ubah filter status atau bersihkan kata kunci pencarian untuk melihat entri lainnya.'}
      </p>
    </div>
  {/if}
</section>

<!-- Modal Preview Thumbnail (wajib URL.revokeObjectURL saat tutup / unmount) -->
{#if previewEvent}
  <div class="modal-backdrop" role="presentation" onclick={closePreviewModal}>
    <div
      class="modal-card"
      role="dialog"
      aria-modal="true"
      aria-label="Pratinjau Thumbnail Riwayat Deteksi"
      tabindex="-1"
      onclick={(ev) => ev.stopPropagation()}
      onkeydown={(ev) => {
        if (ev.key === 'Escape') closePreviewModal();
      }}
    >
      <div class="modal-head">
        <div>
          <h3 class="modal-title">
            Mahasiswa #{previewEvent.trackId} · {previewEvent.status}
          </h3>
          <p class="modal-sub">
            {formatTime(previewEvent.timestamp)} · {formatSource(previewEvent.source)} ·
            {formatTrigger(previewEvent.triggerType)}
          </p>
        </div>
        <button
          type="button"
          class="icon-action-btn"
          aria-label="Tutup pratinjau"
          onclick={closePreviewModal}
        >
          <X size={18} strokeWidth={2} />
        </button>
      </div>

      <div class="modal-image-box">
        {#if previewLoading}
          <p class="modal-note">Memuat thumbnail dari IndexedDB…</p>
        {:else if previewUrl}
          <img
            src={previewUrl}
            alt={`Thumbnail mahasiswa #${previewEvent.trackId}`}
            class="modal-img"
          />
        {:else}
          <p class="modal-note">{previewError ?? 'Thumbnail tidak tersedia.'}</p>
        {/if}
      </div>

      <div class="modal-meta">
        <p class="modal-reason">{previewEvent.reason}</p>
        <p class="modal-attrs">
          <strong>Atribut:</strong>
          {formatAttributes(previewEvent)}
        </p>
        {#if previewDims}
          <p class="modal-dims">
            JPEG terkompresi: {previewDims.width}×{previewDims.height} px · {previewDims.sizeKb} KB
          </p>
        {/if}
      </div>
    </div>
  </div>
{/if}

<style>
  .history-card {
    display: flex;
    flex-direction: column;
    gap: 16px;
  }

  .history-head {
    display: flex;
    align-items: flex-start;
    justify-content: space-between;
    gap: var(--space-md);
    flex-wrap: wrap;
  }

  .section-title {
    margin: 0;
    font-family: var(--font-display);
    font-size: 20px;
    font-weight: 600;
    line-height: 1.22;
    letter-spacing: -0.26px;
    color: var(--color-ink);
  }

  .section-subtitle {
    margin: 4px 0 0;
    font-size: 13px;
    line-height: 1.4;
    color: var(--color-ink-muted-48);
  }

  .export-actions {
    display: flex;
    align-items: center;
    gap: 8px;
    flex-wrap: wrap;
  }

  .confirm-inline {
    display: inline-flex;
    align-items: center;
    gap: 6px;
    padding: 4px 8px;
    border-radius: var(--rounded-md);
    background-color: var(--color-canvas-parchment);
    border: 1px solid var(--color-hairline);
  }

  .confirm-text {
    font-size: 12px;
    font-weight: 600;
    color: var(--color-ink);
  }

  .btn-xs {
    padding: 5px 10px;
    min-height: 30px;
    font-size: 12px;
  }

  .toolbar {
    display: flex;
    align-items: center;
    justify-content: space-between;
    gap: 12px;
    flex-wrap: wrap;
  }

  .filter-pills {
    display: flex;
    align-items: center;
    gap: 6px;
    flex-wrap: wrap;
  }

  .filter-btn {
    border: 1px solid var(--color-hairline);
    background-color: var(--color-surface-pearl);
    color: var(--color-ink-muted-80);
    border-radius: var(--rounded-pill);
    padding: 6px 12px;
    font-family: var(--font-text);
    font-size: 12px;
    font-weight: 400;
    cursor: pointer;
    display: inline-flex;
    align-items: center;
    gap: 6px;
    transition: background-color 0.14s ease, color 0.14s ease, transform 0.12s ease;
  }

  .filter-btn:active {
    transform: scale(0.95);
  }

  .filter-btn.active {
    background-color: var(--color-primary);
    border-color: var(--color-primary);
    color: var(--color-on-primary);
    font-weight: 600;
  }

  .filter-count {
    font-variant-numeric: tabular-nums;
    opacity: 0.85;
  }

  .search-pill {
    flex: 1 1 260px;
    max-width: 380px;
    display: inline-flex;
    align-items: center;
    gap: 8px;
    padding: 7px 14px;
    border-radius: var(--rounded-pill);
    background-color: var(--color-canvas-parchment);
    border: 1px solid var(--color-hairline);
    color: var(--color-ink-muted-48);
  }

  .search-input {
    border: 0;
    background: transparent;
    width: 100%;
    font-family: var(--font-text);
    font-size: 13px;
    color: var(--color-ink);
  }

  .search-input:focus {
    outline: none;
  }

  .table-scroll {
    overflow-x: auto;
  }

  .history-table {
    width: 100%;
    border-collapse: collapse;
    font-size: 13px;
    letter-spacing: -0.15px;
  }

  .history-table th {
    text-align: left;
    padding: 10px 10px;
    font-size: 12px;
    font-weight: 600;
    color: var(--color-ink-muted-48);
    border-bottom: 1px solid var(--color-hairline);
    white-space: nowrap;
  }

  .history-table td {
    padding: 11px 10px;
    border-bottom: 1px solid var(--color-divider-soft);
    vertical-align: top;
    color: var(--color-ink);
  }

  .history-table tbody tr:last-child td {
    border-bottom: 0;
  }

  .mono {
    font-variant-numeric: tabular-nums;
  }

  .nowrap {
    white-space: nowrap;
  }

  .source-col {
    display: flex;
    flex-direction: column;
    align-items: flex-start;
    gap: 4px;
  }

  .trigger-sub {
    font-size: 11px;
    color: var(--color-ink-muted-48);
  }

  .reason-col {
    min-width: 240px;
  }

  .row-reason {
    margin: 0;
    font-size: 13px;
    color: var(--color-ink);
  }

  .row-attrs {
    margin: 3px 0 0;
    font-size: 11px;
    color: var(--color-ink-muted-48);
  }

  .row-actions {
    display: inline-flex;
    align-items: center;
    gap: 6px;
  }

  .icon-action-btn {
    width: 32px;
    height: 32px;
    border-radius: var(--rounded-sm);
    border: 1px solid var(--color-hairline);
    background-color: var(--color-surface-pearl);
    color: var(--color-ink);
    display: inline-flex;
    align-items: center;
    justify-content: center;
    cursor: pointer;
    transition: background-color 0.14s ease, transform 0.12s ease;
  }

  .icon-action-btn:hover:not(:disabled) {
    background-color: var(--color-canvas-parchment);
  }

  .icon-action-btn:active:not(:disabled) {
    transform: scale(0.95);
  }

  .load-more-row {
    display: flex;
    justify-content: center;
  }

  .empty-history {
    padding: var(--space-xl) var(--space-lg);
    border-radius: var(--rounded-md);
    background-color: var(--color-surface-pearl);
    border: 1px solid var(--color-divider-soft);
    text-align: center;
  }

  .empty-title {
    margin: 0;
    font-size: 15px;
    font-weight: 600;
    color: var(--color-ink);
  }

  .empty-desc {
    margin: 6px auto 0;
    max-width: 460px;
    font-size: 13px;
    line-height: 1.45;
    color: var(--color-ink-muted-48);
  }

  /* Modal Preview */
  .modal-backdrop {
    position: fixed;
    inset: 0;
    z-index: 90;
    background-color: rgba(0, 0, 0, 0.56);
    display: flex;
    align-items: center;
    justify-content: center;
    padding: var(--space-lg);
  }

  .modal-card {
    width: 100%;
    max-width: 520px;
    background-color: var(--color-canvas);
    border: 1px solid var(--color-hairline);
    border-radius: var(--rounded-lg);
    padding: 20px;
    display: flex;
    flex-direction: column;
    gap: 14px;
  }

  .modal-head {
    display: flex;
    align-items: flex-start;
    justify-content: space-between;
    gap: 12px;
  }

  .modal-title {
    margin: 0;
    font-family: var(--font-display);
    font-size: 18px;
    font-weight: 600;
    color: var(--color-ink);
  }

  .modal-sub {
    margin: 4px 0 0;
    font-size: 12px;
    color: var(--color-ink-muted-48);
  }

  .modal-image-box {
    background-color: var(--color-surface-black);
    border-radius: var(--rounded-md);
    min-height: 220px;
    max-height: 360px;
    overflow: hidden;
    display: flex;
    align-items: center;
    justify-content: center;
  }

  .modal-img {
    max-width: 100%;
    max-height: 360px;
    object-fit: contain;
    display: block;
  }

  .modal-note {
    margin: 0;
    padding: var(--space-lg);
    font-size: 13px;
    color: var(--color-body-muted);
    text-align: center;
  }

  .modal-meta {
    display: flex;
    flex-direction: column;
    gap: 6px;
  }

  .modal-reason {
    margin: 0;
    font-size: 14px;
    font-weight: 600;
    color: var(--color-ink);
  }

  .modal-attrs {
    margin: 0;
    font-size: 12px;
    line-height: 1.45;
    color: var(--color-ink-muted-80);
  }

  .modal-dims {
    margin: 0;
    font-size: 11px;
    color: var(--color-ink-muted-48);
    font-variant-numeric: tabular-nums;
  }
</style>
