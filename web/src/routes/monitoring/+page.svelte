<script lang="ts">
  import { engineStore } from '$lib/stores/engine.svelte.js';
</script>

<section class="page-wrap">
  <header class="page-head">
    <h1>Live Monitoring &amp; Riwayat Deteksi</h1>
    <p class="page-sub">
      Fondasi Phase 2A aktif · Viewport decoupled 60 FPS, inspector 6 atribut, &amp; tabel Riwayat Deteksi lengkap akan dibangun di Phase 2B.
    </p>
  </header>

  <div class="utility-card status-summary">
    <div class="summary-row">
      <span class="meta-pill accent">{engineStore.runtimeBadge}</span>
      <span class="meta-pill">Progres Model: {engineStore.overallProgress}%</span>
      <span class="meta-pill">Confidence: {engineStore.confThreshold.toFixed(2)}</span>
    </div>
    <p class="detail">
      Singleton Web Worker aktif ({engineStore.adapterDesc}). Stream kamera dilepas otomatis saat keluar dari halaman ini.
    </p>
  </div>
</section>

<style>
  .page-wrap {
    max-width: 1120px;
    width: 100%;
    margin: 0 auto;
    padding: var(--space-xl) var(--space-lg);
    display: flex;
    flex-direction: column;
    gap: var(--space-lg);
  }
  .page-head h1 {
    margin: 0 0 6px;
    font-family: var(--font-display);
    font-size: 34px;
    font-weight: 600;
    letter-spacing: -0.374px;
    line-height: 1.15;
  }
  .page-sub {
    margin: 0;
    font-size: 14px;
    color: var(--color-ink-muted-48);
  }
  .status-summary {
    display: flex;
    flex-direction: column;
    gap: var(--space-md);
  }
  .summary-row {
    display: flex;
    flex-wrap: wrap;
    gap: var(--space-xs);
  }
  .detail {
    margin: 0;
    font-size: 15px;
    color: var(--color-ink-muted-80);
  }
</style>
