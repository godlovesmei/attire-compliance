<script lang="ts">
  import { engineStore } from '$lib/stores/engine.svelte.js';
</script>

<section class="page-wrap">
  <header class="page-head">
    <h1>Dashboard</h1>
    <p class="page-sub">
      Fondasi Phase 2A aktif · Halaman KPI &amp; grafik statistik IndexedDB lengkap akan dibangun di Phase 2B.
    </p>
  </header>

  <div class="utility-card status-summary">
    <div class="summary-row">
      <span class="meta-pill accent">{engineStore.runtimeBadge}</span>
      <span class="meta-pill">Status: {engineStore.status}</span>
      <span class="meta-pill">Profil: {engineStore.profile}</span>
    </div>
    <p class="detail">
      Perangkat terdeteksi: <strong>{engineStore.adapterDesc}</strong>. Sesi Web Worker ONNX tetap hangat saat berpindah antar rute.
    </p>
    <div>
      <a href="/monitoring" class="btn-primary btn-compact">Buka Live Monitoring</a>
    </div>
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
