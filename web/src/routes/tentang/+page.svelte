<script lang="ts">
  import { onMount } from 'svelte';
  import {
    CheckCircle2,
    Cpu,
    Database,
    HardDrive,
    Layers,
    RefreshCw,
    ShieldCheck,
    SlidersHorizontal,
    Trash2,
  } from 'lucide-svelte';

  import { ATTIRE_CLASSES, DEFAULT_FUSION_CONFIG, DEFAULT_THRESHOLDS } from '$lib/cv/config.js';
  import { DEFAULT_PRUNING_LIMITS, db } from '$lib/db/index.js';
  import { engineStore } from '$lib/stores/engine.svelte.js';

  const MODEL_CACHE_NAME = 'attire-onnx-models-v1';

  interface CacheDiagnostics {
    supported: boolean;
    entryCount: number;
    totalBytes: number;
    files: string[];
  }

  interface StorageDiagnostics {
    eventCount: number;
    thumbnailCount: number;
    thumbnailBytes: number;
    quotaUsageBytes: number | null;
    quotaTotalBytes: number | null;
  }

  let cacheDiag = $state<CacheDiagnostics>({
    supported: false,
    entryCount: 0,
    totalBytes: 0,
    files: [],
  });

  let storageDiag = $state<StorageDiagnostics>({
    eventCount: 0,
    thumbnailCount: 0,
    thumbnailBytes: 0,
    quotaUsageBytes: null,
    quotaTotalBytes: null,
  });

  let diagLoading = $state(true);
  let sharedArrayBufferReady = $state(false);
  let confirmClearCache = $state(false);
  let cacheNotice = $state<string | null>(null);

  const pipelineStages = [
    {
      stage: 'Stage 0',
      title: 'Deteksi Person & IoU Tracker',
      model: 'YOLOv12n (COCO person)',
      detail:
        'Mendeteksi mahasiswa (640×640 di WebGPU atau 320×320 di WASM CPU) lalu melacak track_id ringan antar-frame tanpa ByteTrack native.',
    },
    {
      stage: 'Stage 1',
      title: 'Deteksi 6 Atribut Per-Crop',
      model: 'YOLOv12n Attire v1 (640×640)',
      detail:
        'Menjalankan deteksi 6 kelas pakaian pada crop tiap mahasiswa agar atribut kecil (sepatu/sandal) tetap akurat, dioptimalkan dengan Round-Robin O(1), shortcut 1-orang, & stationary cooldown.',
    },
    {
      stage: 'Stage 2',
      title: 'Klasifikasi Utuh EfficientNetV2-S',
      model: 'EfficientNetV2-S v1 (224×224)',
      detail:
        'Mengevaluasi kerapian keseluruhan tubuh menggunakan resizer Separable Lanczos-3 murni TypeScript (FP16 di WebGPU atau INT8 di WASM 4T).',
    },
    {
      stage: 'Stage 3',
      title: 'Rule Engine, Fusion & Smoothing',
      model: 'Deterministik TypeScript (0 ms)',
      detail:
        'Menggabungkan aturan Polibatam + veto EfficientNetV2-S (τ = 0,80), majority voting 15-frame untuk meredam kedipan, serta pencatatan riwayat berbasis event.',
    },
  ] as const;

  const ablationRows = [
    {
      mode: 'Hybrid Fusion (Aktif)',
      accuracy: '90,61%',
      recallTidak: '97,57%',
      macroF1: '0,7955',
      note: 'Menjaga recall pelanggaran maksimum dengan konfirmasi visual utuh',
    },
    {
      mode: 'Rule-Only (YOLOv12)',
      accuracy: '91,13%',
      recallTidak: '97,57%',
      macroF1: '0,8098',
      note: 'Berbasis keberadaan atribut wajib & larangan langsung',
    },
    {
      mode: 'Classifier-Only (EffNetV2-S)',
      accuracy: '88,40%',
      recallTidak: '91,28%',
      macroF1: '0,7982',
      note: 'Klasifikasi biner end-to-end tanpa daftar atribut per bagian',
    },
  ] as const;

  function formatMb(bytes: number): string {
    return `${(bytes / (1024 * 1024)).toFixed(2)} MB`;
  }

  function roleLabel(role: (typeof ATTIRE_CLASSES)[number]['role']): string {
    switch (role) {
      case 'required_top':
        return 'Atasan Wajib';
      case 'required_bottom':
        return 'Bawahan Wajib';
      case 'required_foot':
        return 'Alas Kaki Wajib';
      case 'violation':
        return 'Pelanggaran Langsung';
    }
  }

  async function refreshDiagnostics(): Promise<void> {
    diagLoading = true;
    sharedArrayBufferReady = typeof SharedArrayBuffer !== 'undefined';

    // 1. Inspeksi Cache API untuk berkas .onnx
    if (typeof caches !== 'undefined') {
      try {
        const cache = await caches.open(MODEL_CACHE_NAME);
        const keys = await cache.keys();
        let totalBytes = 0;
        const files: string[] = [];

        for (const req of keys) {
          const urlParts = req.url.split('/');
          const fname = urlParts[urlParts.length - 1] ?? req.url;
          files.push(fname);
          const resp = await cache.match(req);
          if (resp) {
            const cl = Number(resp.headers.get('content-length') ?? 0);
            if (cl > 0) {
              totalBytes += cl;
            } else {
              const buf = await resp.arrayBuffer();
              totalBytes += buf.byteLength;
            }
          }
        }

        cacheDiag = {
          supported: true,
          entryCount: keys.length,
          totalBytes,
          files,
        };
      } catch {
        cacheDiag = { supported: false, entryCount: 0, totalBytes: 0, files: [] };
      }
    }

    // 2. Inspeksi IndexedDB (events + thumbnails) & Storage Estimate
    try {
      const [eventCount, thumbs] = await Promise.all([
        db.events.count(),
        db.thumbnails.toArray(),
      ]);
      let thumbnailBytes = 0;
      for (const t of thumbs) {
        thumbnailBytes += t.sizeBytes;
      }

      let quotaUsageBytes: number | null = null;
      let quotaTotalBytes: number | null = null;
      if (navigator.storage?.estimate) {
        const est = await navigator.storage.estimate();
        quotaUsageBytes = est.usage ?? null;
        quotaTotalBytes = est.quota ?? null;
      }

      storageDiag = {
        eventCount,
        thumbnailCount: thumbs.length,
        thumbnailBytes,
        quotaUsageBytes,
        quotaTotalBytes,
      };
    } catch {
      // Abaikan jika IndexedDB tidak tersedia
    }

    diagLoading = false;
  }

  async function handleClearModelCache(): Promise<void> {
    if (typeof caches !== 'undefined') {
      await caches.delete(MODEL_CACHE_NAME);
      confirmClearCache = false;
      cacheNotice =
        'Cache bobot .onnx dibersihkan. Model saat ini tetap berjalan di memori hingga halaman dimuat ulang.';
      await refreshDiagnostics();
    }
  }

  onMount(() => {
    void refreshDiagnostics();
  });
</script>

<svelte:head>
  <title>Tentang Sistem — Sistem Deteksi Etika Berpakaian Mahasiswa</title>
</svelte:head>

<div class="page-wrap">
  <!-- Header -->
  <header class="page-header">
    <p class="eyebrow">Dokumentasi Teknis &amp; Diagnostik Perangkat</p>
    <h1 class="page-title">Tentang Sistem</h1>
    <p class="page-desc">
      Sistem Deteksi Etika Berpakaian Mahasiswa berbasis arsitektur Hybrid
      <strong>YOLOv12 + EfficientNetV2-S</strong> yang berjalan 100% secara lokal di browser
      (WebGPU / WASM Multi-Thread) tanpa mengirim rekaman video ke server eksternal.
    </p>
  </header>

  <!-- Panel Diagnostik Browser & Perangkat (Live) -->
  <section class="utility-card diag-section" aria-label="Diagnostik Browser dan Perangkat">
    <div class="section-head">
      <div>
        <h2 class="section-title">
          <Cpu size={18} strokeWidth={2} />
          <span>Diagnostik Runtime &amp; Perangkat</span>
        </h2>
        <p class="section-subtitle">
          Status akselerasi perangkat keras, isolasi cross-origin, cache model ONNX, dan
          penyimpanan IndexedDB lokal.
        </p>
      </div>

      <button
        type="button"
        class="btn-pearl-capsule"
        onclick={() => void refreshDiagnostics()}
        disabled={diagLoading}
      >
        <RefreshCw size={14} strokeWidth={2} />
        <span>Segarkan</span>
      </button>
    </div>

    <div class="diag-grid">
      <div class="diag-tile">
        <span class="diag-label">Mode Akselerasi Aktif</span>
        <strong class="diag-val accent">{engineStore.runtimeBadge}</strong>
        <span class="diag-sub">{engineStore.adapterDesc}</span>
      </div>

      <div class="diag-tile">
        <span class="diag-label">WebGPU &amp; shader-f16</span>
        <strong class="diag-val">
          {engineStore.capabilities?.webgpuAvailable ? 'WebGPU Aktif' : 'CPU / WASM Only'}
        </strong>
        <span class="diag-sub">
          shader-f16: {engineStore.capabilities?.shaderF16 ? 'Didukung (FP16)' : 'Tidak / Fallback INT8'}
        </span>
      </div>

      <div class="diag-tile">
        <span class="diag-label">Isolasi COOP / COEP</span>
        <strong class="diag-val">
          {engineStore.capabilities?.crossOriginIsolated ? 'crossOriginIsolated: Ya' : 'Nonaktif'}
        </strong>
        <span class="diag-sub">
          SharedArrayBuffer: {sharedArrayBufferReady ? 'Tersedia' : 'Tidak'} ·
          {engineStore.wasmThreads} thread WASM ({engineStore.capabilities?.hardwareConcurrency ?? '—'}
          core)
        </span>
      </div>

      <div class="diag-tile">
        <span class="diag-label">Profil Performa Aktif</span>
        <strong class="diag-val">{engineStore.profile.toUpperCase()}</strong>
        <span class="diag-sub">
          Confidence: {engineStore.confThreshold.toFixed(2)} · Fusion: {engineStore.fusionMode}
        </span>
      </div>
    </div>

    <!-- Daftar 3 Model ONNX Aktif -->
    {#if engineStore.modelSet}
      <div class="models-box">
        <h3 class="sub-heading">
          <Layers size={15} strokeWidth={2} />
          <span>Set 3 Bobot ONNX Aktif (Total {engineStore.modelSet.totalDownloadMb.toFixed(2)} MB)</span>
        </h3>
        <div class="models-list">
          {#each [
            { stage: 'Stage 0 · Person', m: engineStore.modelSet.person },
            { stage: 'Stage 1 · 6 Atribut', m: engineStore.modelSet.attribute },
            { stage: 'Stage 2 · Classifier', m: engineStore.modelSet.classifier },
          ] as row (row.stage)}
            <div class="model-row">
              <div class="model-left">
                <span class="model-stage">{row.stage}</span>
                <code class="model-file">{row.m.file}</code>
              </div>
              <div class="model-tags">
                <span class="meta-pill">{row.m.imgsz}×{row.m.imgsz}</span>
                <span class={['meta-pill', { accent: row.m.backend === 'webgpu' }]}>
                  {row.m.backend.toUpperCase()}
                </span>
                <span class="meta-pill">{row.m.sizeMb.toFixed(2)} MB</span>
              </div>
            </div>
          {/each}
        </div>
      </div>
    {/if}

    <!-- Status Cache API + IndexedDB -->
    <div class="storage-grid">
      <div class="storage-card">
        <div class="storage-top">
          <span class="sub-heading">
            <HardDrive size={15} strokeWidth={2} />
            <span>Cache API ({MODEL_CACHE_NAME})</span>
          </span>
          <span class="meta-pill">{cacheDiag.entryCount} berkas</span>
        </div>
        <p class="storage-metric">{formatMb(cacheDiag.totalBytes)}</p>
        <p class="diag-sub">
          {#if cacheDiag.files.length > 0}
            Tersimpan: {cacheDiag.files.join(', ')}
          {:else if cacheDiag.supported}
            Belum ada berkas ONNX di Cache API (kunjungan pertama atau mode privat).
          {:else}
            Cache API tidak tersedia di konteks browser ini.
          {/if}
        </p>

        {#if cacheDiag.entryCount > 0}
          <div class="cache-actions">
            {#if !confirmClearCache}
              <button
                type="button"
                class="btn-pearl-capsule btn-xs"
                onclick={() => (confirmClearCache = true)}
              >
                <Trash2 size={13} strokeWidth={2} />
                <span>Bersihkan Cache ONNX</span>
              </button>
            {:else}
              <button type="button" class="btn-dark-utility btn-xs" onclick={handleClearModelCache}>
                Ya, Hapus Cache
              </button>
              <button
                type="button"
                class="btn-pearl-capsule btn-xs"
                onclick={() => (confirmClearCache = false)}
              >
                Batal
              </button>
            {/if}
          </div>
        {/if}

        {#if cacheNotice}
          <p class="notice-text">{cacheNotice}</p>
        {/if}
      </div>

      <div class="storage-card">
        <div class="storage-top">
          <span class="sub-heading">
            <Database size={15} strokeWidth={2} />
            <span>IndexedDB Lokal (Dexie.js)</span>
          </span>
          <span class="meta-pill">{storageDiag.eventCount} / {DEFAULT_PRUNING_LIMITS.maxEvents} event</span>
        </div>
        <p class="storage-metric">{formatMb(storageDiag.thumbnailBytes)}</p>
        <p class="diag-sub">
          Thumbnail JPEG aktif: <strong>{storageDiag.thumbnailCount}</strong> /
          {DEFAULT_PRUNING_LIMITS.maxThumbnails} (batas auto-pruning 15 MB tanpa menghapus metadata
          statistik).
        </p>
        {#if storageDiag.quotaUsageBytes !== null && storageDiag.quotaTotalBytes !== null}
          <p class="diag-sub">
            Total kuota origin browser: {formatMb(storageDiag.quotaUsageBytes)} terpakai dari
            {formatMb(storageDiag.quotaTotalBytes)}.
          </p>
        {/if}
      </div>
    </div>
  </section>

  <!-- Arsitektur Hybrid Stage 0 - Stage 3 -->
  <section class="utility-card block-section" aria-label="Arsitektur Hybrid YOLOv12 dan EfficientNetV2-S">
    <div class="section-head">
      <div>
        <h2 class="section-title">
          <SlidersHorizontal size={18} strokeWidth={2} />
          <span>Arsitektur Hybrid Pipeline (Stage 0–3)</span>
        </h2>
        <p class="section-subtitle">
          Dirancang agar metodologi Tugas Akhir tetap terjaga 100% sekaligus responsif di laptop
          iGPU maupun non-GPU.
        </p>
      </div>
    </div>

    <div class="stages-grid">
      {#each pipelineStages as st (st.stage)}
        <article class="stage-card">
          <div class="stage-head">
            <span class="meta-pill accent">{st.stage}</span>
            <span class="stage-model">{st.model}</span>
          </div>
          <h3 class="stage-title">{st.title}</h3>
          <p class="stage-desc">{st.detail}</p>
        </article>
      {/each}
    </div>
  </section>

  <!-- 6 Kelas Atribut & Aturan Etika Berpakaian Polibatam -->
  <section class="utility-card block-section" aria-label="Aturan Etika Berpakaian Polibatam">
    <div class="section-head">
      <div>
        <h2 class="section-title">
          <ShieldCheck size={18} strokeWidth={2} />
          <span>6 Kelas Atribut &amp; Aturan Etika Berpakaian Polibatam</span>
        </h2>
        <p class="section-subtitle">
          Konfigurasi aturan deterministik yang dievaluasi pada Stage 3 secara identik dengan
          pipeline Python.
        </p>
      </div>
    </div>

    <div class="rules-layout">
      <div class="table-scroll">
        <table class="spec-table">
          <thead>
            <tr>
              <th>ID</th>
              <th>Kelas Atribut</th>
              <th>Peran Aturan</th>
              <th>Default Conf</th>
            </tr>
          </thead>
          <tbody>
            {#each ATTIRE_CLASSES as cls (cls.id)}
              <tr>
                <td class="mono">{cls.id}</td>
                <td>
                  <strong>{cls.displayName}</strong>
                  <div class="code-sub"><code>{cls.name}</code></div>
                </td>
                <td>
                  <span class={['meta-pill', { dark: cls.role === 'violation' }]}>
                    {roleLabel(cls.role)}
                  </span>
                </td>
                <td class="mono">{DEFAULT_THRESHOLDS.perClass[cls.name].toFixed(2)}</td>
              </tr>
            {/each}
          </tbody>
        </table>
      </div>

      <div class="rules-summary">
        <h3 class="sub-heading">
          <CheckCircle2 size={15} strokeWidth={2} />
          <span>Ringkasan Logika Evaluasi</span>
        </h3>
        <ul class="bullet-list">
          <li>
            <strong>Atribut Wajib Lengkap:</strong> minimal 1 atasan
            (<code>pakaian_berkerah</code> atau <code>jas_almamater</code>),
            <code>bawahan_panjang</code>, dan <code>sepatu</code>.
          </li>
          <li>
            <strong>Pelanggaran Langsung:</strong> keberadaan <code>sandal</code> atau
            <code>kaos_oblong</code> langsung menetapkan status <strong>TIDAK SESUAI</strong>.
          </li>
          <li>
            <strong>Pengecualian Almamater:</strong> apabila <code>jas_almamater</code> terdeteksi
            bersama <code>kaos_oblong</code> (dalaman), kaos tidak dihitung sebagai pelanggaran.
          </li>
          <li>
            <strong>Veto EfficientNetV2-S:</strong> apabila aturan menghasilkan <code>SESUAI</code>
            namun probabilitas <code>tidak_sesuai</code> ≥
            {DEFAULT_FUSION_CONFIG.classifierVetoThreshold.toFixed(2)}, status diturunkan menjadi
            <strong>TIDAK SESUAI</strong>.
          </li>
          <li>
            <strong>Validasi Tubuh Penuh:</strong> pada mode stream live, jika tepi bawah kotak
            mahasiswa terpotong (&lt; {DEFAULT_FUSION_CONFIG.bottomEdgeMarginPx} px dari tepi frame)
            dan sepatu belum terlihat, status ditandai <strong>BELUM LENGKAP</strong>.
          </li>
        </ul>
      </div>
    </div>
  </section>

  <!-- Ringkasan Evaluasi Model v1 (Bab 4) & Batasan Pengujian -->
  <section class="utility-card block-section" aria-label="Metrik Evaluasi Model v1">
    <div class="section-head">
      <div>
        <h2 class="section-title">Ringkasan Metrik Evaluasi Model v1 (Bab 4)</h2>
        <p class="section-subtitle">
          Hasil pengujian pada test set evaluasi Tugas Akhir serta paritas ekspor ONNX (Phase 0).
        </p>
      </div>
    </div>

    <div class="metrics-grid">
      <div class="metric-box">
        <span class="diag-label">Stage 1 · YOLOv12n Attire v1</span>
        <strong class="metric-big accent">mAP@50 65,31%</strong>
        <p class="diag-sub">
          1.199 gambar uji (3.108 kotak) · Precision 65,20% · Recall 62,48% · mAP@50-95 49,04%.
          Subset lokal Polibatam <code>jas_almamater</code> AP@50 <strong>83,92%</strong> (Recall
          90,0%). Paritas ONNX mAP@50 65,29% (Δ −0,02%).
        </p>
      </div>

      <div class="metric-box">
        <span class="diag-label">Stage 2 · EfficientNetV2-S v1</span>
        <strong class="metric-big accent">ROC-AUC 0,8808</strong>
        <p class="diag-sub">
          458 crop uji · Akurasi Test <strong>85,37%</strong> (Val 89,36%) · Macro-F1 0,7865 ·
          Recall <code>tidak_sesuai</code> <strong>89,50%</strong>. Paritas ONNX FP16 100%
          agreement (maks |Δp| = 0,0022); INT8 Akurasi 87,99%, ROC-AUC 0,8709.
        </p>
      </div>

      <div class="metric-box">
        <span class="diag-label">End-to-End Hybrid Fusion</span>
        <strong class="metric-big accent">90,61% Akurasi</strong>
        <p class="diag-sub">
          Dievaluasi pada 586 subjek GT · Recall <code>tidak_sesuai</code>
          <strong>97,57%</strong> · Macro-F1 0,7955.
        </p>
      </div>
    </div>

    <div class="table-scroll">
      <table class="spec-table">
        <thead>
          <tr>
            <th>Skenario Ablasi (586 GT)</th>
            <th>Akurasi</th>
            <th>Recall Tidak Sesuai</th>
            <th>Macro-F1</th>
            <th>Catatan</th>
          </tr>
        </thead>
        <tbody>
          {#each ablationRows as row (row.mode)}
            <tr>
              <td><strong>{row.mode}</strong></td>
              <td class="mono">{row.accuracy}</td>
              <td class="mono">{row.recallTidak}</td>
              <td class="mono">{row.macroF1}</td>
              <td>{row.note}</td>
            </tr>
          {/each}
        </tbody>
      </table>
    </div>

    <div class="constraints-grid">
      <div class="constraint-card">
        <h3 class="sub-heading">Batasan Pengujian &amp; Kondisi Optimal</h3>
        <ul class="bullet-list">
          <li><strong>Jarak Kamera–Subjek:</strong> 1 hingga 3 meter agar seluruh tubuh (kepala sampai alas kaki) masuk penuh ke dalam frame.</li>
          <li><strong>Pencahayaan Lingkungan:</strong> 300–1.000 lux merata (hindari backlight kuat di belakang mahasiswa).</li>
          <li><strong>Posisi Kamera:</strong> kamera statis setinggi dada/pinggang, menghadap langsung ke subjek.</li>
        </ul>
      </div>

      <div class="constraint-card">
        <h3 class="sub-heading">Tim Pengembang Tugas Akhir</h3>
        <ul class="bullet-list">
          <li><strong>Delon Salomo Sitorus</strong> (NIM 4242301092) — Deteksi Atribut Pakaian YOLOv12.</li>
          <li><strong>Lucky Gultom</strong> (NIM 4242301093) — Klasifikasi Kepatuhan EfficientNetV2-S.</li>
          <li>Program Studi Teknologi Rekayasa Elektronika · <strong>Politeknik Negeri Batam</strong>.</li>
        </ul>
      </div>
    </div>
  </section>
</div>

<style>
  .page-wrap {
    width: 100%;
    max-width: 1200px;
    margin: 0 auto;
    padding: var(--space-xl) var(--space-lg) var(--space-xxl);
    display: flex;
    flex-direction: column;
    gap: var(--space-lg);
  }

  .page-header {
    max-width: 780px;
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
    line-height: 1.48;
    letter-spacing: -0.22px;
    color: var(--color-ink-muted-80);
  }

  .diag-section,
  .block-section {
    display: flex;
    flex-direction: column;
    gap: 18px;
  }

  .section-head {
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
    line-height: 1.24;
    letter-spacing: -0.26px;
    color: var(--color-ink);
    display: inline-flex;
    align-items: center;
    gap: 8px;
  }

  .section-subtitle {
    margin: 4px 0 0;
    font-size: 13px;
    line-height: 1.42;
    color: var(--color-ink-muted-48);
  }

  .sub-heading {
    margin: 0;
    font-family: var(--font-display);
    font-size: 15px;
    font-weight: 600;
    color: var(--color-ink);
    display: inline-flex;
    align-items: center;
    gap: 6px;
  }

  .diag-grid {
    display: grid;
    grid-template-columns: repeat(4, minmax(0, 1fr));
    gap: 12px;
  }

  .diag-tile {
    padding: 14px;
    border-radius: var(--rounded-md);
    background-color: var(--color-canvas-parchment);
    display: flex;
    flex-direction: column;
    gap: 5px;
  }

  .diag-label {
    font-size: 11px;
    font-weight: 600;
    text-transform: uppercase;
    letter-spacing: 0.02em;
    color: var(--color-ink-muted-48);
  }

  .diag-val {
    font-family: var(--font-display);
    font-size: 17px;
    font-weight: 600;
    line-height: 1.2;
    color: var(--color-ink);
  }

  .diag-val.accent,
  .metric-big.accent {
    color: var(--color-primary);
  }

  .diag-sub {
    margin: 0;
    font-size: 12px;
    line-height: 1.42;
    color: var(--color-ink-muted-80);
  }

  .models-box {
    padding: 16px;
    border-radius: var(--rounded-md);
    background-color: var(--color-surface-pearl);
    border: 1px solid var(--color-divider-soft);
    display: flex;
    flex-direction: column;
    gap: 12px;
  }

  .models-list {
    display: flex;
    flex-direction: column;
    gap: 8px;
  }

  .model-row {
    display: flex;
    align-items: center;
    justify-content: space-between;
    gap: 10px;
    flex-wrap: wrap;
    padding: 10px 12px;
    border-radius: var(--rounded-sm);
    background-color: var(--color-canvas);
    border: 1px solid var(--color-hairline);
  }

  .model-left {
    display: flex;
    flex-direction: column;
    gap: 2px;
  }

  .model-stage {
    font-size: 12px;
    font-weight: 600;
    color: var(--color-ink);
  }

  .model-file {
    font-size: 12px;
    color: var(--color-ink-muted-48);
  }

  .model-tags {
    display: flex;
    align-items: center;
    gap: 6px;
    flex-wrap: wrap;
  }

  .storage-grid {
    display: grid;
    grid-template-columns: repeat(2, minmax(0, 1fr));
    gap: 14px;
  }

  .storage-card {
    padding: 16px;
    border-radius: var(--rounded-md);
    background-color: var(--color-surface-pearl);
    border: 1px solid var(--color-divider-soft);
    display: flex;
    flex-direction: column;
    gap: 8px;
  }

  .storage-top {
    display: flex;
    align-items: center;
    justify-content: space-between;
    gap: 8px;
    flex-wrap: wrap;
  }

  .storage-metric {
    margin: 2px 0 0;
    font-family: var(--font-display);
    font-size: 24px;
    font-weight: 600;
    color: var(--color-ink);
    font-variant-numeric: tabular-nums;
  }

  .cache-actions {
    display: flex;
    align-items: center;
    gap: 8px;
    margin-top: 4px;
    flex-wrap: wrap;
  }

  .btn-xs {
    padding: 6px 12px;
    min-height: 32px;
    font-size: 12px;
  }

  .notice-text {
    margin: 4px 0 0;
    font-size: 12px;
    font-weight: 600;
    color: var(--color-primary);
  }

  /* Stages */
  .stages-grid {
    display: grid;
    grid-template-columns: repeat(2, minmax(0, 1fr));
    gap: 14px;
  }

  .stage-card {
    padding: 16px;
    border-radius: var(--rounded-md);
    background-color: var(--color-surface-pearl);
    border: 1px solid var(--color-divider-soft);
    display: flex;
    flex-direction: column;
    gap: 8px;
  }

  .stage-head {
    display: flex;
    align-items: center;
    justify-content: space-between;
    gap: 8px;
    flex-wrap: wrap;
  }

  .stage-model {
    font-size: 12px;
    font-weight: 600;
    color: var(--color-ink-muted-48);
  }

  .stage-title {
    margin: 0;
    font-family: var(--font-display);
    font-size: 16px;
    font-weight: 600;
    color: var(--color-ink);
  }

  .stage-desc {
    margin: 0;
    font-size: 13px;
    line-height: 1.48;
    color: var(--color-ink-muted-80);
  }

  /* Rules */
  .rules-layout {
    display: grid;
    grid-template-columns: minmax(0, 1.15fr) minmax(0, 1fr);
    gap: var(--space-lg);
    align-items: start;
  }

  .rules-summary {
    padding: 16px;
    border-radius: var(--rounded-md);
    background-color: var(--color-canvas-parchment);
    display: flex;
    flex-direction: column;
    gap: 10px;
  }

  .bullet-list {
    margin: 0;
    padding-left: 18px;
    display: flex;
    flex-direction: column;
    gap: 8px;
    font-size: 13px;
    line-height: 1.48;
    color: var(--color-ink-muted-80);
  }

  .table-scroll {
    overflow-x: auto;
  }

  .spec-table {
    width: 100%;
    border-collapse: collapse;
    font-size: 13px;
  }

  .spec-table th {
    text-align: left;
    padding: 10px;
    font-size: 12px;
    font-weight: 600;
    color: var(--color-ink-muted-48);
    border-bottom: 1px solid var(--color-hairline);
    white-space: nowrap;
  }

  .spec-table td {
    padding: 10px;
    border-bottom: 1px solid var(--color-divider-soft);
    color: var(--color-ink);
    vertical-align: top;
  }

  .spec-table tbody tr:last-child td {
    border-bottom: 0;
  }

  .code-sub {
    font-size: 11px;
    color: var(--color-ink-muted-48);
    margin-top: 2px;
  }

  .mono {
    font-variant-numeric: tabular-nums;
    white-space: nowrap;
  }

  /* Metrics & Constraints */
  .metrics-grid {
    display: grid;
    grid-template-columns: repeat(3, minmax(0, 1fr));
    gap: 14px;
  }

  .metric-box {
    padding: 16px;
    border-radius: var(--rounded-md);
    background-color: var(--color-canvas-parchment);
    display: flex;
    flex-direction: column;
    gap: 6px;
  }

  .metric-big {
    font-family: var(--font-display);
    font-size: 24px;
    font-weight: 600;
    line-height: 1.15;
    letter-spacing: -0.4px;
    font-variant-numeric: tabular-nums;
  }

  .constraints-grid {
    display: grid;
    grid-template-columns: repeat(2, minmax(0, 1fr));
    gap: 14px;
  }

  .constraint-card {
    padding: 16px;
    border-radius: var(--rounded-md);
    background-color: var(--color-surface-pearl);
    border: 1px solid var(--color-divider-soft);
    display: flex;
    flex-direction: column;
    gap: 10px;
  }

  @media (max-width: 1068px) {
    .diag-grid,
    .metrics-grid {
      grid-template-columns: repeat(2, minmax(0, 1fr));
    }

    .rules-layout,
    .storage-grid,
    .constraints-grid {
      grid-template-columns: 1fr;
    }
  }

  @media (max-width: 640px) {
    .page-wrap {
      padding: var(--space-lg) var(--space-md) var(--space-xl);
    }

    .diag-grid,
    .stages-grid,
    .metrics-grid {
      grid-template-columns: 1fr;
    }
  }
</style>
