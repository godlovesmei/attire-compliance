<script lang="ts">
  import { liveQuery } from 'dexie';
  import {
    Activity,
    AlertTriangle,
    ArrowRight,
    CheckCircle2,
    Cpu,
    Gauge,
    ShieldCheck,
  } from 'lucide-svelte';

  import DashboardCharts from '$lib/components/DashboardCharts.svelte';
  import { ATTIRE_CLASSES } from '$lib/cv/config.js';
  import {
    computeDashboardStats,
    db,
    type DashboardTimeRange,
    type DetectionEventRecord,
  } from '$lib/db/index.js';
  import { engineStore } from '$lib/stores/engine.svelte.js';

  const CLASS_LABELS: Readonly<Record<string, string>> = Object.fromEntries(
    ATTIRE_CLASSES.map((c) => [c.name, c.displayName])
  );

  let selectedRange = $state<DashboardTimeRange>('all');
  let allEvents = $state<DetectionEventRecord[]>([]);
  let dbReady = $state(false);
  let dbError = $state<string | null>(null);

  // Langganan reaktif Dexie liveQuery dengan wajib cleanup unsubscribe()
  $effect(() => {
    const subscription = liveQuery(() => db.events.toArray()).subscribe({
      next: (rows) => {
        allEvents = rows;
        dbReady = true;
        dbError = null;
      },
      error: (err) => {
        dbError = err instanceof Error ? err.message : 'Gagal membaca IndexedDB lokal.';
        dbReady = true;
      },
    });

    return () => {
      subscription.unsubscribe();
    };
  });

  let stats = $derived(computeDashboardStats(allEvents, selectedRange));

  let topViolationLabel = $derived.by(() => {
    const vb = stats.violationBreakdown;
    const entries: { label: string; count: number }[] = [
      { label: 'Sandal', count: vb.sandal },
      { label: 'Kaos Oblong', count: vb.kaosOblong },
      { label: 'Atribut Wajib Kurang', count: vb.missingRequired },
      { label: 'Veto EfficientNetV2', count: vb.classifierVeto },
    ];
    entries.sort((a, b) => b.count - a.count);
    const first = entries[0];
    if (!first || first.count === 0) return 'Belum ada pelanggaran';
    return `Terbanyak: ${first.label} (${first.count})`;
  });

  const rangeOptions: readonly { value: DashboardTimeRange; label: string }[] = [
    { value: 'today', label: 'Hari Ini' },
    { value: '7d', label: '7 Hari' },
    { value: 'all', label: 'Semua' },
  ];

  function formatTime(ts: number): string {
    return new Intl.DateTimeFormat('id-ID', {
      day: '2-digit',
      month: 'short',
      hour: '2-digit',
      minute: '2-digit',
      second: '2-digit',
    }).format(new Date(ts));
  }

  function formatSource(source: DetectionEventRecord['source']): string {
    switch (source) {
      case 'webcam':
        return 'Webcam';
      case 'image':
        return 'Gambar';
      case 'video':
        return 'Video';
    }
  }

  function formatAttrList(record: DetectionEventRecord): string {
    if (record.activeViolations.length > 0) {
      return record.activeViolations.map((name) => CLASS_LABELS[name] ?? name).join(', ');
    }
    if (record.missingRequired.length > 0) {
      return `Kurang: ${record.missingRequired.join(', ')}`;
    }
    if (record.attributes.length === 0) return '—';
    return record.attributes
      .slice(0, 3)
      .map((a) => CLASS_LABELS[a.className] ?? a.className)
      .join(', ');
  }
</script>

<svelte:head>
  <title>Dashboard — Sistem Deteksi Etika Berpakaian Mahasiswa</title>
</svelte:head>

<div class="page-wrap">
  <!-- Header Halaman + Filter Rentang Waktu + Aksi Cepat -->
  <header class="page-header">
    <div class="header-copy">
      <p class="eyebrow">Ringkasan Operasional · 100% Lokal Browser</p>
      <h1 class="page-title">Dashboard Kepatuhan</h1>
      <p class="page-desc">
        Statistik pemeriksaan etika berpakaian mahasiswa secara real-time dari riwayat deteksi
        IndexedDB tanpa server eksternal.
      </p>
    </div>

    <div class="header-actions">
      <div class="range-pills" role="group" aria-label="Filter rentang waktu">
        {#each rangeOptions as opt (opt.value)}
          <button
            type="button"
            class={['range-btn', { active: selectedRange === opt.value }]}
            aria-pressed={selectedRange === opt.value}
            onclick={() => (selectedRange = opt.value)}
          >
            {opt.label}
          </button>
        {/each}
      </div>

      <a href="/monitoring" class="btn-primary btn-compact">
        <Activity size={16} strokeWidth={2} />
        <span>Live Monitoring</span>
      </a>
    </div>
  </header>

  {#if dbError}
    <div class="utility-card error-banner" role="alert">
      <strong>Gagal memuat riwayat lokal:</strong>
      <span>{dbError}</span>
    </div>
  {/if}

  <!-- 4 KPI Utility Cards -->
  <section class="kpi-grid" aria-label="Indikator Utama Kepatuhan">
    <article class="utility-card kpi-card">
      <div class="kpi-top">
        <span class="kpi-label">Total Pemeriksaan</span>
        <span class="kpi-icon"><ShieldCheck size={18} strokeWidth={1.9} /></span>
      </div>
      <strong class="kpi-value">{dbReady ? stats.totalChecks : '—'}</strong>
      <p class="kpi-sub">
        {stats.sesuaiCount} sesuai · {stats.belumLengkapCount} belum lengkap
      </p>
    </article>

    <article class="utility-card kpi-card">
      <div class="kpi-top">
        <span class="kpi-label">Persentase Sesuai</span>
        <span class="kpi-icon accent"><CheckCircle2 size={18} strokeWidth={1.9} /></span>
      </div>
      <strong class="kpi-value accent">
        {dbReady ? `${stats.complianceRate.toFixed(1)}%` : '—'}
      </strong>
      <div class="kpi-bar-track" aria-hidden="true">
        <div
          class="kpi-bar-fill"
          style="width: {Math.max(0, Math.min(100, stats.complianceRate))}%"
        ></div>
      </div>
    </article>

    <article class="utility-card kpi-card">
      <div class="kpi-top">
        <span class="kpi-label">Total Pelanggaran</span>
        <span class="kpi-icon"><AlertTriangle size={18} strokeWidth={1.9} /></span>
      </div>
      <strong class="kpi-value">{dbReady ? stats.tidakSesuaiCount : '—'}</strong>
      <p class="kpi-sub">{topViolationLabel}</p>
    </article>

    <article class="utility-card kpi-card">
      <div class="kpi-top">
        <span class="kpi-label">Rata-rata Performa</span>
        <span class="kpi-icon"><Gauge size={18} strokeWidth={1.9} /></span>
      </div>
      <strong class="kpi-value">
        {#if stats.totalChecks > 0}
          {stats.avgFps.toFixed(1)} <span class="kpi-unit">FPS</span>
        {:else if engineStore.lastResult}
          {engineStore.lastResult.timing.fps.toFixed(1)} <span class="kpi-unit">FPS</span>
        {:else}
          0.0 <span class="kpi-unit">FPS</span>
        {/if}
      </strong>
      <p class="kpi-sub">
        {#if stats.totalChecks > 0}
          Latensi rata-rata {stats.avgTotalMs.toFixed(0)} ms / tick
        {:else if engineStore.lastResult}
          Tick terakhir {engineStore.lastResult.timing.totalMs.toFixed(0)} ms
        {:else}
          Menunggu sesi deteksi aktif
        {/if}
      </p>
    </article>
  </section>

  <!-- Status Akselerasi Perangkat & Aksi Cepat -->
  <section class="utility-card runtime-strip" aria-label="Status Akselerasi Perangkat">
    <div class="runtime-info">
      <div class="runtime-badge-row">
        <span class={['meta-pill', { accent: engineStore.status === 'ready' }]}>
          <Cpu size={13} strokeWidth={2} />
          <span>{engineStore.runtimeBadge}</span>
        </span>
        <span class="meta-pill">
          {engineStore.status === 'ready'
            ? 'Worker Siap'
            : engineStore.status === 'loading'
              ? `Memuat ${engineStore.overallProgress}%`
              : engineStore.status === 'error'
                ? 'Error Runtime'
                : 'Inisialisasi'}
        </span>
        {#if engineStore.modelSet}
          <span class="meta-pill">{engineStore.modelSet.totalDownloadMb.toFixed(1)} MB ONNX</span>
        {/if}
      </div>
      <p class="runtime-desc">
        Perangkat: <strong>{engineStore.adapterDesc}</strong> ·
        {#if engineStore.capabilities}
          {engineStore.capabilities.crossOriginIsolated
            ? `SharedArrayBuffer aktif (${engineStore.wasmThreads} thread WASM)`
            : 'Mode single-thread (COOP/COEP belum aktif)'}
        {:else}
          Mengecek kapabilitas WebGPU &amp; WASM…
        {/if}
      </p>
    </div>

    <div class="runtime-cta">
      <a href="/tentang" class="btn-pearl-capsule">Diagnostik Sistem</a>
      <a href="/monitoring" class="btn-secondary-pill btn-compact">
        <span>Buka Kamera</span>
        <ArrowRight size={15} strokeWidth={2} />
      </a>
    </div>
  </section>

  <!-- Grafik Self-Hosted Chart.js -->
  <DashboardCharts {stats} />

  <!-- Tabel Ringkas Pelanggaran Terbaru -->
  <section class="utility-card table-card" aria-label="Riwayat Pelanggaran Terbaru">
    <div class="table-head">
      <div>
        <h2 class="section-title">Pelanggaran Terbaru</h2>
        <p class="section-subtitle">
          Menampilkan maksimal 8 kejadian <strong>TIDAK SESUAI</strong> terbaru pada rentang waktu
          aktif.
        </p>
      </div>
      <a href="/monitoring#riwayat" class="link-action">
        <span>Lihat Semua Riwayat</span>
        <ArrowRight size={15} strokeWidth={2} />
      </a>
    </div>

    {#if stats.recentViolations.length > 0}
      <div class="table-scroll">
        <table class="data-table">
          <thead>
            <tr>
              <th>Waktu</th>
              <th>ID</th>
              <th>Sumber</th>
              <th>Alasan Evaluasi</th>
              <th>Temuan Utama</th>
              <th>Prob. Sesuai</th>
            </tr>
          </thead>
          <tbody>
            {#each stats.recentViolations as row (row.id ?? row.timestamp)}
              <tr>
                <td class="mono-cell">{formatTime(row.timestamp)}</td>
                <td class="mono-cell">#{row.trackId}</td>
                <td><span class="meta-pill">{formatSource(row.source)}</span></td>
                <td class="reason-cell">{row.reason}</td>
                <td>{formatAttrList(row)}</td>
                <td class="mono-cell">
                  {row.probSesuai !== null ? `${(row.probSesuai * 100).toFixed(1)}%` : '—'}
                </td>
              </tr>
            {/each}
          </tbody>
        </table>
      </div>
    {:else}
      <div class="empty-table">
        <p class="empty-table-title">Tidak ada pelanggaran pada rentang waktu ini</p>
        <p class="empty-table-desc">
          Jalankan Live Monitoring melalui Webcam, Upload Gambar, atau Upload Video untuk mencatat
          kejadian etika berpakaian secara otomatis.
        </p>
        <a href="/monitoring" class="btn-primary btn-compact">Mulai Pemeriksaan</a>
      </div>
    {/if}
  </section>
</div>

<style>
  .page-wrap {
    width: 100%;
    max-width: 1240px;
    margin: 0 auto;
    padding: var(--space-xl) var(--space-lg) var(--space-xxl);
    display: flex;
    flex-direction: column;
    gap: var(--space-lg);
  }

  .page-header {
    display: flex;
    align-items: flex-end;
    justify-content: space-between;
    gap: var(--space-lg);
    flex-wrap: wrap;
  }

  .header-copy {
    max-width: 640px;
  }

  .eyebrow {
    margin: 0 0 6px;
    font-size: 12px;
    font-weight: 600;
    letter-spacing: 0.02em;
    color: var(--color-primary);
    text-transform: uppercase;
  }

  .page-title {
    margin: 0;
    font-family: var(--font-display);
    font-size: clamp(28px, 3vw, 38px);
    font-weight: 600;
    line-height: 1.1;
    letter-spacing: -0.6px;
    color: var(--color-ink);
  }

  .page-desc {
    margin: 8px 0 0;
    font-size: 15px;
    font-weight: 400;
    line-height: 1.44;
    letter-spacing: -0.22px;
    color: var(--color-ink-muted-80);
  }

  .header-actions {
    display: flex;
    align-items: center;
    gap: var(--space-sm);
    flex-wrap: wrap;
  }

  .range-pills {
    display: inline-flex;
    background-color: var(--color-canvas);
    border: 1px solid var(--color-hairline);
    border-radius: var(--rounded-pill);
    padding: 3px;
    gap: 2px;
  }

  .range-btn {
    border: 0;
    background: transparent;
    color: var(--color-ink-muted-80);
    border-radius: var(--rounded-pill);
    padding: 6px 14px;
    font-family: var(--font-text);
    font-size: 13px;
    font-weight: 400;
    letter-spacing: -0.16px;
    cursor: pointer;
    transition: background-color 0.14s ease, color 0.14s ease, transform 0.12s ease;
  }

  .range-btn:active {
    transform: scale(0.95);
  }

  .range-btn.active {
    background-color: var(--color-ink);
    color: var(--color-on-dark);
    font-weight: 600;
  }

  .error-banner {
    display: flex;
    align-items: center;
    gap: var(--space-xs);
    font-size: 14px;
    border-color: var(--color-ink);
  }

  /* 4 KPI Utility Cards */
  .kpi-grid {
    display: grid;
    grid-template-columns: repeat(4, minmax(0, 1fr));
    gap: var(--space-md);
  }

  .kpi-card {
    padding: 20px;
    display: flex;
    flex-direction: column;
    gap: 10px;
  }

  .kpi-top {
    display: flex;
    align-items: center;
    justify-content: space-between;
    gap: var(--space-xs);
  }

  .kpi-label {
    font-size: 13px;
    font-weight: 600;
    letter-spacing: -0.14px;
    color: var(--color-ink-muted-48);
  }

  .kpi-icon {
    width: 32px;
    height: 32px;
    border-radius: var(--rounded-sm);
    background-color: var(--color-canvas-parchment);
    color: var(--color-ink);
    display: inline-flex;
    align-items: center;
    justify-content: center;
  }

  .kpi-icon.accent {
    background-color: var(--color-primary);
    color: var(--color-on-primary);
  }

  .kpi-value {
    font-family: var(--font-display);
    font-size: 32px;
    font-weight: 600;
    line-height: 1.08;
    letter-spacing: -0.6px;
    color: var(--color-ink);
    font-variant-numeric: tabular-nums;
  }

  .kpi-value.accent {
    color: var(--color-primary);
  }

  .kpi-unit {
    font-size: 16px;
    font-weight: 400;
    color: var(--color-ink-muted-48);
  }

  .kpi-sub {
    margin: 0;
    font-size: 12px;
    font-weight: 400;
    line-height: 1.35;
    letter-spacing: -0.12px;
    color: var(--color-ink-muted-48);
  }

  .kpi-bar-track {
    height: 6px;
    width: 100%;
    border-radius: var(--rounded-pill);
    background-color: var(--color-canvas-parchment);
    overflow: hidden;
    margin-top: 2px;
  }

  .kpi-bar-fill {
    height: 100%;
    border-radius: var(--rounded-pill);
    background-color: var(--color-primary);
    transition: width 0.25s ease;
  }

  /* Runtime Strip */
  .runtime-strip {
    padding: 18px 22px;
    display: flex;
    align-items: center;
    justify-content: space-between;
    gap: var(--space-md);
    flex-wrap: wrap;
  }

  .runtime-info {
    display: flex;
    flex-direction: column;
    gap: 8px;
    min-width: 0;
  }

  .runtime-badge-row {
    display: flex;
    align-items: center;
    gap: 8px;
    flex-wrap: wrap;
  }

  .runtime-desc {
    margin: 0;
    font-size: 13px;
    line-height: 1.4;
    letter-spacing: -0.16px;
    color: var(--color-ink-muted-80);
  }

  .runtime-cta {
    display: flex;
    align-items: center;
    gap: 10px;
    flex-wrap: wrap;
  }

  /* Table Card */
  .table-card {
    display: flex;
    flex-direction: column;
    gap: var(--space-md);
  }

  .table-head {
    display: flex;
    align-items: flex-start;
    justify-content: space-between;
    gap: var(--space-sm);
    flex-wrap: wrap;
  }

  .section-title {
    margin: 0;
    font-family: var(--font-display);
    font-size: 19px;
    font-weight: 600;
    line-height: 1.24;
    letter-spacing: -0.25px;
    color: var(--color-ink);
  }

  .section-subtitle {
    margin: 4px 0 0;
    font-size: 13px;
    color: var(--color-ink-muted-48);
  }

  .link-action {
    display: inline-flex;
    align-items: center;
    gap: 6px;
    color: var(--color-primary);
    text-decoration: none;
    font-size: 14px;
    font-weight: 600;
    letter-spacing: -0.2px;
  }

  .link-action:hover {
    text-decoration: underline;
  }

  .table-scroll {
    overflow-x: auto;
  }

  .data-table {
    width: 100%;
    border-collapse: collapse;
    font-size: 13px;
    letter-spacing: -0.15px;
  }

  .data-table th {
    text-align: left;
    padding: 10px 12px;
    font-size: 12px;
    font-weight: 600;
    color: var(--color-ink-muted-48);
    border-bottom: 1px solid var(--color-hairline);
    white-space: nowrap;
  }

  .data-table td {
    padding: 12px;
    border-bottom: 1px solid var(--color-divider-soft);
    color: var(--color-ink);
    vertical-align: top;
  }

  .data-table tbody tr:last-child td {
    border-bottom: 0;
  }

  .mono-cell {
    font-variant-numeric: tabular-nums;
    white-space: nowrap;
  }

  .reason-cell {
    min-width: 240px;
    color: var(--color-ink-muted-80);
  }

  .empty-table {
    padding: var(--space-xl) var(--space-lg);
    border-radius: var(--rounded-md);
    background-color: var(--color-surface-pearl);
    border: 1px solid var(--color-divider-soft);
    text-align: center;
    display: flex;
    flex-direction: column;
    align-items: center;
    gap: 10px;
  }

  .empty-table-title {
    margin: 0;
    font-size: 16px;
    font-weight: 600;
    color: var(--color-ink);
  }

  .empty-table-desc {
    margin: 0;
    max-width: 440px;
    font-size: 13px;
    line-height: 1.45;
    color: var(--color-ink-muted-48);
  }

  @media (max-width: 1068px) {
    .kpi-grid {
      grid-template-columns: repeat(2, minmax(0, 1fr));
    }
  }

  @media (max-width: 640px) {
    .page-wrap {
      padding: var(--space-lg) var(--space-md) var(--space-xl);
    }

    .kpi-grid {
      grid-template-columns: 1fr;
    }
  }
</style>
