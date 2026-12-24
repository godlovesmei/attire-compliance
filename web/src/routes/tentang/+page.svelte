<script lang="ts">
  import { engineStore } from '$lib/stores/engine.svelte.js';
</script>

<section class="page-wrap">
  <header class="page-head">
    <h1>Tentang Sistem</h1>
    <p class="page-sub">
      Fondasi Phase 2A aktif · Dokumentasi arsitektur Hybrid YOLOv12 + EfficientNetV2-S, metrik Bab 4, &amp; diagnostik perangkat akan dibangun di Phase 2B.
    </p>
  </header>

  <div class="utility-card status-summary">
    <div class="summary-row">
      <span class="meta-pill accent">{engineStore.runtimeBadge}</span>
      <span class="meta-pill">WASM Threads: {engineStore.wasmThreads}</span>
      <span class="meta-pill">Status: {engineStore.status}</span>
    </div>
    <p class="detail">
      Sistem Deteksi Etika Berpakaian Mahasiswa · Politeknik Negeri Batam · 100% Inferensi Client-Side.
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
