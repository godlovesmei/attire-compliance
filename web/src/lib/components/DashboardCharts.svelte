<script lang="ts">
  import {
    ArcElement,
    BarController,
    BarElement,
    CategoryScale,
    Chart,
    DoughnutController,
    LinearScale,
    Tooltip,
  } from 'chart.js';

  import { ATTIRE_CLASSES } from '$lib/cv/config.js';
  import type { DashboardStats } from '$lib/db/index.js';

  Chart.register(
    DoughnutController,
    ArcElement,
    BarController,
    BarElement,
    CategoryScale,
    LinearScale,
    Tooltip
  );

  interface Props {
    stats: DashboardStats;
  }

  let { stats }: Props = $props();

  let barMode = $state<'violations' | 'attributes'>('violations');
  let doughnutCanvas = $state<HTMLCanvasElement | null>(null);
  let barCanvas = $state<HTMLCanvasElement | null>(null);

  const fontStack =
    '"SF Pro Text", -apple-system, BlinkMacSystemFont, "Inter Variable", system-ui, sans-serif';

  let doughnutData = $derived([
    stats.sesuaiCount,
    stats.tidakSesuaiCount,
    stats.belumLengkapCount,
  ]);

  let hasComplianceData = $derived(stats.totalChecks > 0);

  let barDataset = $derived.by(() => {
    if (barMode === 'violations') {
      return {
        labels: ['Sandal', 'Kaos Oblong', 'Atribut Wajib Kurang', 'Veto EfficientNetV2'],
        values: [
          stats.violationBreakdown.sandal,
          stats.violationBreakdown.kaosOblong,
          stats.violationBreakdown.missingRequired,
          stats.violationBreakdown.classifierVeto,
        ],
        colors: ['#1d1d1f', '#333333', '#7a7a7a', '#0066cc'],
      };
    }

    return {
      labels: ATTIRE_CLASSES.map((c) => c.displayName),
      values: ATTIRE_CLASSES.map((c) => stats.attributeDetectionCounts[c.name] ?? 0),
      colors: ATTIRE_CLASSES.map((c) => (c.role === 'violation' ? '#1d1d1f' : '#0066cc')),
    };
  });

  let hasBarData = $derived(barDataset.values.some((v) => v > 0));

  function formatPct(count: number, total: number): string {
    if (total <= 0) return '0%';
    return `${Math.round((count / total) * 100)}%`;
  }

  // Siklus hidup Chart Doughnut (dengan cleanup chart.destroy())
  $effect(() => {
    const canvas = doughnutCanvas;
    const dataValues = doughnutData;
    if (!canvas || !hasComplianceData) return;

    const chart = new Chart(canvas, {
      type: 'doughnut',
      data: {
        labels: ['Sesuai', 'Tidak Sesuai', 'Belum Lengkap'],
        datasets: [
          {
            data: [...dataValues],
            backgroundColor: ['#0066cc', '#1d1d1f', '#cccccc'],
            borderColor: '#ffffff',
            borderWidth: 2,
            hoverOffset: 4,
          },
        ],
      },
      options: {
        responsive: true,
        maintainAspectRatio: false,
        cutout: '68%',
        animation: { duration: 260 },
        plugins: {
          legend: { display: false },
          tooltip: {
            backgroundColor: '#1d1d1f',
            titleColor: '#ffffff',
            bodyColor: '#ffffff',
            padding: 10,
            cornerRadius: 8,
            titleFont: { family: fontStack, size: 12, weight: 600 },
            bodyFont: { family: fontStack, size: 12, weight: 400 },
          },
        },
      },
    });

    return () => {
      chart.destroy();
    };
  });

  // Siklus hidup Chart Bar Horizontal (dengan cleanup chart.destroy())
  $effect(() => {
    const canvas = barCanvas;
    const ds = barDataset;
    if (!canvas || !hasBarData) return;

    const chart = new Chart(canvas, {
      type: 'bar',
      data: {
        labels: [...ds.labels],
        datasets: [
          {
            label: 'Jumlah Event',
            data: [...ds.values],
            backgroundColor: [...ds.colors],
            borderRadius: 6,
            maxBarThickness: 26,
          },
        ],
      },
      options: {
        indexAxis: 'y',
        responsive: true,
        maintainAspectRatio: false,
        animation: { duration: 260 },
        scales: {
          x: {
            beginAtZero: true,
            ticks: {
              precision: 0,
              color: '#7a7a7a',
              font: { family: fontStack, size: 12 },
            },
            grid: { color: '#f0f0f0' },
            border: { display: false },
          },
          y: {
            ticks: {
              color: '#1d1d1f',
              font: { family: fontStack, size: 12, weight: 600 },
            },
            grid: { display: false },
            border: { display: false },
          },
        },
        plugins: {
          legend: { display: false },
          tooltip: {
            backgroundColor: '#1d1d1f',
            titleColor: '#ffffff',
            bodyColor: '#ffffff',
            padding: 10,
            cornerRadius: 8,
            titleFont: { family: fontStack, size: 12, weight: 600 },
            bodyFont: { family: fontStack, size: 12, weight: 400 },
          },
        },
      },
    });

    return () => {
      chart.destroy();
    };
  });
</script>

<section class="charts-grid" aria-label="Visualisasi Kepatuhan & Atribut">
  <!-- Card 1: Rasio Kepatuhan (Doughnut) -->
  <article class="utility-card chart-card">
    <div class="card-head">
      <div>
        <h2 class="card-title">Rasio Kepatuhan Berpakaian</h2>
        <p class="card-subtitle">Proporsi status evaluasi dari seluruh event tercatat.</p>
      </div>
      <span class="meta-pill">{stats.totalChecks} event</span>
    </div>

    {#if hasComplianceData}
      <div class="doughnut-layout">
        <div class="doughnut-wrap">
          <canvas bind:this={doughnutCanvas} aria-label="Grafik donat rasio kepatuhan"></canvas>
          <div class="doughnut-center" aria-hidden="true">
            <strong class="center-value">{stats.complianceRate.toFixed(1)}%</strong>
            <span class="center-label">Sesuai</span>
          </div>
        </div>

        <ul class="legend-list">
          <li class="legend-item">
            <span class="legend-swatch swatch-primary"></span>
            <span class="legend-name">Sesuai</span>
            <strong class="legend-val">
              {stats.sesuaiCount}
              <span class="legend-pct">({formatPct(stats.sesuaiCount, stats.totalChecks)})</span>
            </strong>
          </li>
          <li class="legend-item">
            <span class="legend-swatch swatch-ink"></span>
            <span class="legend-name">Tidak Sesuai</span>
            <strong class="legend-val">
              {stats.tidakSesuaiCount}
              <span class="legend-pct">
                ({formatPct(stats.tidakSesuaiCount, stats.totalChecks)})
              </span>
            </strong>
          </li>
          <li class="legend-item">
            <span class="legend-swatch swatch-muted"></span>
            <span class="legend-name">Belum Lengkap</span>
            <strong class="legend-val">
              {stats.belumLengkapCount}
              <span class="legend-pct">
                ({formatPct(stats.belumLengkapCount, stats.totalChecks)})
              </span>
            </strong>
          </li>
        </ul>
      </div>
    {:else}
      <div class="empty-chart">
        <p class="empty-title">Belum ada data pemeriksaan</p>
        <p class="empty-desc">
          Mulai sesi di Live Monitoring atau gunakan Capture Manual untuk mengisi grafik rasio kepatuhan.
        </p>
      </div>
    {/if}
  </article>

  <!-- Card 2: Frekuensi Pelanggaran / 6 Atribut YOLOv12 -->
  <article class="utility-card chart-card">
    <div class="card-head">
      <div>
        <h2 class="card-title">
          {barMode === 'violations' ? 'Frekuensi Penyebab Pelanggaran' : 'Deteksi 6 Atribut YOLOv12'}
        </h2>
        <p class="card-subtitle">
          {barMode === 'violations'
            ? 'Rincian pemicu status TIDAK SESUAI pada rentang terpilih.'
            : 'Kemunculan kelas atribut pada event deteksi tersimpan.'}
        </p>
      </div>

      <div class="segment-group" role="tablist" aria-label="Mode grafik batang">
        <button
          type="button"
          role="tab"
          aria-selected={barMode === 'violations'}
          class={['segment-btn', { active: barMode === 'violations' }]}
          onclick={() => (barMode = 'violations')}
        >
          Pelanggaran
        </button>
        <button
          type="button"
          role="tab"
          aria-selected={barMode === 'attributes'}
          class={['segment-btn', { active: barMode === 'attributes' }]}
          onclick={() => (barMode = 'attributes')}
        >
          6 Atribut
        </button>
      </div>
    </div>

    {#if hasBarData}
      <div class="bar-wrap">
        <canvas bind:this={barCanvas} aria-label="Grafik batang frekuensi"></canvas>
      </div>
    {:else}
      <div class="empty-chart">
        <p class="empty-title">
          {barMode === 'violations' ? 'Belum ada pelanggaran tercatat' : 'Belum ada atribut terdeteksi'}
        </p>
        <p class="empty-desc">
          Grafik diperbarui secara otomatis setiap kali event baru tersimpan ke IndexedDB lokal.
        </p>
      </div>
    {/if}
  </article>
</section>

<style>
  .charts-grid {
    display: grid;
    grid-template-columns: repeat(2, minmax(0, 1fr));
    gap: var(--space-lg);
  }

  .chart-card {
    display: flex;
    flex-direction: column;
    gap: var(--space-lg);
  }

  .card-head {
    display: flex;
    align-items: flex-start;
    justify-content: space-between;
    gap: var(--space-sm);
    flex-wrap: wrap;
  }

  .card-title {
    margin: 0;
    font-family: var(--font-display);
    font-size: 19px;
    font-weight: 600;
    line-height: 1.24;
    letter-spacing: -0.25px;
    color: var(--color-ink);
  }

  .card-subtitle {
    margin: 4px 0 0;
    font-size: 13px;
    font-weight: 400;
    line-height: 1.38;
    letter-spacing: -0.16px;
    color: var(--color-ink-muted-48);
  }

  .segment-group {
    display: inline-flex;
    background-color: var(--color-canvas-parchment);
    border: 1px solid var(--color-hairline);
    border-radius: var(--rounded-pill);
    padding: 3px;
    gap: 2px;
  }

  .segment-btn {
    border: 0;
    background: transparent;
    color: var(--color-ink-muted-80);
    border-radius: var(--rounded-pill);
    padding: 5px 12px;
    font-family: var(--font-text);
    font-size: 12px;
    font-weight: 400;
    letter-spacing: -0.12px;
    cursor: pointer;
    transition: background-color 0.14s ease, color 0.14s ease, transform 0.12s ease;
  }

  .segment-btn:active {
    transform: scale(0.95);
  }

  .segment-btn.active {
    background-color: var(--color-primary);
    color: var(--color-on-primary);
    font-weight: 600;
  }

  .doughnut-layout {
    display: grid;
    grid-template-columns: 190px 1fr;
    align-items: center;
    gap: var(--space-lg);
  }

  .doughnut-wrap {
    position: relative;
    width: 190px;
    height: 190px;
    margin: 0 auto;
  }

  .doughnut-center {
    position: absolute;
    inset: 0;
    display: flex;
    flex-direction: column;
    align-items: center;
    justify-content: center;
    pointer-events: none;
  }

  .center-value {
    font-family: var(--font-display);
    font-size: 24px;
    font-weight: 600;
    line-height: 1.1;
    letter-spacing: -0.4px;
    color: var(--color-ink);
    font-variant-numeric: tabular-nums;
  }

  .center-label {
    margin-top: 2px;
    font-size: 12px;
    font-weight: 400;
    color: var(--color-ink-muted-48);
  }

  .legend-list {
    list-style: none;
    margin: 0;
    padding: 0;
    display: flex;
    flex-direction: column;
    gap: 12px;
  }

  .legend-item {
    display: flex;
    align-items: center;
    gap: 10px;
    font-size: 14px;
    letter-spacing: -0.2px;
  }

  .legend-swatch {
    width: 10px;
    height: 10px;
    border-radius: var(--rounded-full);
    flex-shrink: 0;
  }

  .swatch-primary {
    background-color: var(--color-primary);
  }

  .swatch-ink {
    background-color: var(--color-ink);
  }

  .swatch-muted {
    background-color: var(--color-body-muted);
  }

  .legend-name {
    color: var(--color-ink-muted-80);
    flex: 1 1 auto;
  }

  .legend-val {
    font-weight: 600;
    color: var(--color-ink);
    font-variant-numeric: tabular-nums;
  }

  .legend-pct {
    font-weight: 400;
    color: var(--color-ink-muted-48);
    font-size: 12px;
  }

  .bar-wrap {
    position: relative;
    height: 220px;
    width: 100%;
  }

  .empty-chart {
    min-height: 196px;
    border-radius: var(--rounded-md);
    background-color: var(--color-surface-pearl);
    border: 1px solid var(--color-divider-soft);
    display: flex;
    flex-direction: column;
    align-items: center;
    justify-content: center;
    text-align: center;
    padding: var(--space-lg);
    gap: 6px;
  }

  .empty-title {
    margin: 0;
    font-size: 15px;
    font-weight: 600;
    color: var(--color-ink);
  }

  .empty-desc {
    margin: 0;
    max-width: 340px;
    font-size: 13px;
    line-height: 1.43;
    color: var(--color-ink-muted-48);
  }

  @media (max-width: 1068px) {
    .charts-grid {
      grid-template-columns: 1fr;
    }
  }

  @media (max-width: 560px) {
    .doughnut-layout {
      grid-template-columns: 1fr;
    }
  }
</style>
