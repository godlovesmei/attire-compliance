<script lang="ts">
  import { onMount } from 'svelte';
  import {
    CheckCircle2,
    ChevronDown,
    Cpu,
    Database,
    HardDrive,
    Layers,
    RefreshCw,
    ShieldCheck,
    SlidersHorizontal,
    Trash2,
  } from 'lucide-svelte';

  import { DEFAULT_FUSION_CONFIG } from '$lib/cv/config.js';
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

  let techInfoOpen = $state(false);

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

  let diagLoading = $state(false);
  let sharedArrayBufferReady = $state(false);
  let crossOriginIsolatedReady = $state(false);
  let confirmClearCache = $state(false);
  let cacheNotice = $state<string | null>(null);

  const workflowSteps = [
    {
      step: '01',
      model: 'YOLOv12',
      title: 'Deteksi Mahasiswa',
      detail:
        'Mengenali posisi mahasiswa di dalam tangkapan kamera, foto, atau video serta mengikuti pergerakannya secara stabil antar-frame.',
    },
    {
      step: '02',
      model: 'YOLOv12',
      title: 'Identifikasi 6 Atribut Pakaian',
      detail:
        'Memeriksa area tubuh tiap mahasiswa secara terfokus agar atribut berukuran kecil seperti sepatu dan sandal tetap terbaca jelas.',
    },
    {
      step: '03',
      model: 'EfficientNetV2-S',
      title: 'Penilaian Kerapian Menyeluruh',
      detail:
        'Mengevaluasi tampilan pakaian secara utuh untuk menangkap ketidaksesuaian visual yang mungkin tidak terlihat dari pemeriksaan atribut satuan.',
    },
    {
      step: '04',
      model: 'Aturan Polibatam',
      title: 'Penentuan Status Kepatuhan',
      detail:
        'Menggabungkan temuan atribut, penilaian visual, serta penyaringan stabilitas agar status Sesuai, Tidak Sesuai, atau Belum Lengkap tidak mudah berubah-ubah.',
    },
  ] as const;

  const dressCodeClasses = [
    {
      name: 'Pakaian Berkerah',
      category: 'Wajib (Atasan)',
      violation: false,
      note: 'Kemeja, kaus polo, atau seragam berkerah.',
    },
    {
      name: 'Jas Almamater',
      category: 'Wajib (Atasan)',
      violation: false,
      note: 'Memenuhi syarat atasan sekaligus menutupi kaos dalaman.',
    },
    {
      name: 'Bawahan Panjang',
      category: 'Wajib (Bawahan)',
      violation: false,
      note: 'Celana panjang atau rok panjang sesuai ketentuan kampus.',
    },
    {
      name: 'Sepatu',
      category: 'Wajib (Alas Kaki)',
      violation: false,
      note: 'Sepatu tertutup untuk kegiatan akademik.',
    },
    {
      name: 'Kaos Oblong',
      category: 'Pelanggaran',
      violation: true,
      note: 'Tidak diperbolehkan kecuali tertutup jas almamater.',
    },
    {
      name: 'Sandal',
      category: 'Pelanggaran',
      violation: true,
      note: 'Selalu dinilai tidak sesuai di lingkungan kampus.',
    },
  ] as const;

  const comparisonRows = [
    {
      mode: 'Gabungan Aturan + Visual (Aktif)',
      accuracy: '90,61%',
      recallTidak: '97,57%',
      macroF1: '0,7955',
      note: 'Menjaga kepekaan deteksi pelanggaran dengan konfirmasi tampilan menyeluruh',
    },
    {
      mode: 'Aturan Atribut Saja (YOLOv12)',
      accuracy: '91,13%',
      recallTidak: '97,57%',
      macroF1: '0,8098',
      note: 'Menilai berdasarkan kelengkapan atribut wajib dan atribut larangan',
    },
    {
      mode: 'Visual Menyeluruh Saja (EfficientNetV2-S)',
      accuracy: '88,40%',
      recallTidak: '91,28%',
      macroF1: '0,7982',
      note: 'Klasifikasi langsung tanpa rincian atribut per bagian pakaian',
    },
  ] as const;

  let activeModelRows = $derived.by(() => {
    const set = engineStore.modelSet;
    if (!set) return [];
    return [
      { label: 'Deteksi Orang', model: set.person },
      { label: 'Deteksi 6 Atribut', model: set.attribute },
      { label: 'Klasifikasi Visual', model: set.classifier },
    ];
  });

  function formatMb(bytes: number): string {
    return `${(bytes / (1024 * 1024)).toFixed(2)} MB`;
  }

  function formatProfileLabel(profile: typeof engineStore.profile): string {
    switch (profile) {
      case 'fast':
        return 'Cepat';
      case 'balanced':
        return 'Seimbang';
      case 'accurate':
        return 'Akurat';
    }
  }

  async function refreshDiagnostics(): Promise<void> {
    diagLoading = true;
    sharedArrayBufferReady = typeof SharedArrayBuffer !== 'undefined';
    crossOriginIsolatedReady = Boolean(globalThis.crossOriginIsolated);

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

  function toggleTechInfo(): void {
    techInfoOpen = !techInfoOpen;
    if (techInfoOpen) {
      void refreshDiagnostics();
    }
  }

  async function handleClearModelCache(): Promise<void> {
    if (typeof caches !== 'undefined') {
      await caches.delete(MODEL_CACHE_NAME);
      confirmClearCache = false;
      cacheNotice =
        'Cache model telah dibersihkan. Model yang aktif tetap berjalan hingga halaman dimuat ulang.';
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
    <h1 class="page-title">Tentang Sistem</h1>
    <p class="page-desc">
      Sistem deteksi etika berpakaian mahasiswa Politeknik Negeri Batam yang memadukan deteksi
      atribut pakaian (<strong>YOLOv12</strong>) dan penilaian kerapian visual menyeluruh
      (<strong>EfficientNetV2-S</strong>). Seluruh analisis berjalan langsung di perangkat
      pengguna sehingga privasi kamera dan media tetap terjaga.
    </p>
  </header>

  <!-- Cara Kerja Sistem -->
  <section class="utility-card block-section" aria-label="Cara Kerja Sistem">
    <div class="section-head">
      <div>
        <h2 class="section-title">
          <SlidersHorizontal size={18} strokeWidth={2} />
          <span>Cara Kerja Sistem</span>
        </h2>
        <p class="section-subtitle">
          Empat langkah pemeriksaan otomatis untuk menilai kepatuhan berpakaian secara real-time.
        </p>
      </div>
    </div>

    <div class="steps-grid">
      {#each workflowSteps as item (item.step)}
        <article class="step-card">
          <div class="step-head">
            <span class="meta-pill accent">{item.step}</span>
            <span class="step-model">{item.model}</span>
          </div>
          <h3 class="step-title">{item.title}</h3>
          <p class="step-desc">{item.detail}</p>
        </article>
      {/each}
    </div>
  </section>

  <!-- Aturan Etika Berpakaian Polibatam -->
  <section class="utility-card block-section" aria-label="Aturan Etika Berpakaian Polibatam">
    <div class="section-head">
      <div>
        <h2 class="section-title">
          <ShieldCheck size={18} strokeWidth={2} />
          <span>Aturan Etika Berpakaian Polibatam</span>
        </h2>
        <p class="section-subtitle">
          Enam atribut pakaian yang diperiksa beserta ketentuan penetapan status kepatuhan.
        </p>
      </div>
    </div>

    <div class="rules-layout">
      <div class="table-scroll">
        <table class="spec-table">
          <thead>
            <tr>
              <th>Atribut</th>
              <th>Kategori</th>
              <th>Keterangan</th>
            </tr>
          </thead>
          <tbody>
            {#each dressCodeClasses as cls (cls.name)}
              <tr>
                <td><strong>{cls.name}</strong></td>
                <td>
                  <span class={['meta-pill', { dark: cls.violation }]}>
                    {cls.category}
                  </span>
                </td>
                <td class="muted-cell">{cls.note}</td>
              </tr>
            {/each}
          </tbody>
        </table>
      </div>

      <div class="rules-summary">
        <h3 class="sub-heading">
          <CheckCircle2 size={15} strokeWidth={2} />
          <span>Ketentuan Penilaian</span>
        </h3>
        <ul class="bullet-list">
          <li>
            <strong>Kelengkapan Wajib:</strong> mahasiswa harus mengenakan atasan formal (pakaian
            berkerah atau jas almamater), bawahan panjang, dan sepatu.
          </li>
          <li>
            <strong>Pelanggaran Langsung:</strong> penggunaan sandal atau kaos oblong langsung
            menetapkan status <strong>Tidak Sesuai</strong>.
          </li>
          <li>
            <strong>Pengecualian Jas Almamater:</strong> kaos oblong yang dikenakan sebagai dalaman
            di balik jas almamater tidak dihitung sebagai pelanggaran.
          </li>
          <li>
            <strong>Konfirmasi Visual Menyeluruh:</strong> jika atribut wajib lengkap tetapi
            EfficientNetV2-S menilai tampilan tidak sesuai dengan keyakinan ≥
            {Math.round(DEFAULT_FUSION_CONFIG.classifierVetoThreshold * 100)}%, status ditetapkan
            <strong>Tidak Sesuai</strong>.
          </li>
          <li>
            <strong>Kelengkapan Tangkapan Tubuh:</strong> pada pemantauan kamera langsung, jika
            bagian bawah tubuh terpotong bingkai kamera dan sepatu belum terlihat, status ditandai
            <strong>Belum Lengkap</strong>.
          </li>
        </ul>
      </div>
    </div>
  </section>

  <!-- Ringkasan Hasil Evaluasi Model & Kondisi Pengujian -->
  <section class="utility-card block-section" aria-label="Hasil Evaluasi Model">
    <div class="section-head">
      <div>
        <h2 class="section-title">Hasil Evaluasi Model</h2>
        <p class="section-subtitle">
          Ringkasan performa deteksi dan klasifikasi pada data uji penelitian.
        </p>
      </div>
    </div>

    <div class="metrics-grid">
      <div class="metric-box">
        <span class="metric-label">Deteksi Atribut · YOLOv12</span>
        <strong class="metric-big accent">65,31% mAP@50</strong>
        <p class="metric-sub">
          Diuji pada 1.199 gambar (3.108 objek) dengan Precision 65,20% dan Recall 62,48%. Pada
          sampel lokal Polibatam, deteksi Jas Almamater mencapai AP@50 <strong>83,92%</strong>
          (Recall 90,0%).
        </p>
      </div>

      <div class="metric-box">
        <span class="metric-label">Klasifikasi Visual · EfficientNetV2-S</span>
        <strong class="metric-big accent">0,8808 ROC-AUC</strong>
        <p class="metric-sub">
          Diuji pada 458 sampel tubuh mahasiswa dengan akurasi <strong>85,37%</strong>, Macro-F1
          0,7865, dan Recall pelanggaran <strong>89,50%</strong>.
        </p>
      </div>

      <div class="metric-box">
        <span class="metric-label">Sistem Gabungan (Aktif)</span>
        <strong class="metric-big accent">90,61% Akurasi</strong>
        <p class="metric-sub">
          Dievaluasi menyeluruh pada 586 sampel mahasiswa dengan Recall pelanggaran
          <strong>97,57%</strong> dan Macro-F1 0,7955.
        </p>
      </div>
    </div>

    <div class="table-scroll">
      <table class="spec-table">
        <thead>
          <tr>
            <th>Pendekatan</th>
            <th>Akurasi</th>
            <th>Recall Pelanggaran</th>
            <th>Macro-F1</th>
            <th>Ringkasan</th>
          </tr>
        </thead>
        <tbody>
          {#each comparisonRows as row (row.mode)}
            <tr>
              <td><strong>{row.mode}</strong></td>
              <td class="mono">{row.accuracy}</td>
              <td class="mono">{row.recallTidak}</td>
              <td class="mono">{row.macroF1}</td>
              <td class="muted-cell">{row.note}</td>
            </tr>
          {/each}
        </tbody>
      </table>
    </div>

    <div class="constraints-grid">
      <div class="constraint-card">
        <h3 class="sub-heading">Kondisi Pengujian yang Disarankan</h3>
        <ul class="bullet-list">
          <li>
            <strong>Jarak Kamera:</strong> 1 hingga 3 meter agar seluruh tubuh dari kepala sampai
            alas kaki masuk penuh ke dalam tampilan.
          </li>
          <li>
            <strong>Pencahayaan:</strong> terang dan merata (sekitar 300–1.000 lux), hindari cahaya
            kuat langsung dari belakang mahasiswa.
          </li>
          <li>
            <strong>Posisi Kamera:</strong> dipasang stabil setinggi dada atau pinggang dan
            menghadap lurus ke arah subjek.
          </li>
        </ul>
      </div>

      <div class="constraint-card">
        <h3 class="sub-heading">Tim Pengembang</h3>
        <ul class="bullet-list">
          <li>
            <strong>Delon Salomo Sitorus</strong> (NIM 4242301092) — Deteksi Atribut Pakaian
            (YOLOv12).
          </li>
          <li>
            <strong>Lucky Gultom</strong> (NIM 4242301093) — Klasifikasi Kepatuhan
            (EfficientNetV2-S).
          </li>
          <li>
            Program Studi Teknologi Rekayasa Elektronika ·
            <strong>Politeknik Negeri Batam</strong>.
          </li>
        </ul>
      </div>
    </div>
  </section>

  <!-- Accordion Tertutup Default: Informasi Teknis & Perangkat -->
  <section class="utility-card accordion-card" aria-label="Informasi Teknis dan Perangkat">
    <button
      type="button"
      class="accordion-trigger"
      aria-expanded={techInfoOpen}
      aria-controls="tech-diagnostics-panel"
      onclick={toggleTechInfo}
    >
      <div class="accordion-head-copy">
        <span class="accordion-title">
          <Cpu size={17} strokeWidth={2} />
          <span>Informasi Teknis &amp; Perangkat</span>
        </span>
        <span class="accordion-subtitle">
          Detail akselerasi WebGPU/WASM, isolasi browser, cache model, dan penyimpanan lokal.
        </span>
      </div>

      <div class="accordion-right">
        {#if engineStore.status === 'ready'}
          <span class="meta-pill">{engineStore.runtimeBadge}</span>
        {/if}
        <span class={['accordion-chevron', { open: techInfoOpen }]} aria-hidden="true">
          <ChevronDown size={18} strokeWidth={2} />
        </span>
      </div>
    </button>

    {#if techInfoOpen}
      <div id="tech-diagnostics-panel" class="accordion-body">
        <div class="diag-toolbar">
          <span class="diag-toolbar-note">Status perangkat keras dan penyimpanan browser saat ini.</span>
          <button
            type="button"
            class="btn-pearl-capsule btn-xs"
            onclick={() => void refreshDiagnostics()}
            disabled={diagLoading}
          >
            <RefreshCw size={13} strokeWidth={2} />
            <span>Segarkan</span>
          </button>
        </div>

        <div class="diag-grid">
          <div class="diag-tile">
            <span class="metric-label">Mode Akselerasi</span>
            <strong class="diag-val accent">{engineStore.runtimeBadge}</strong>
            <span class="metric-sub">
              {engineStore.status === 'idle'
                ? 'Model otomatis dimuat saat membuka Live Monitoring'
                : engineStore.adapterDesc}
            </span>
          </div>

          <div class="diag-tile">
            <span class="metric-label">WebGPU &amp; shader-f16</span>
            <strong class="diag-val">
              {#if engineStore.capabilities}
                {engineStore.capabilities.webgpuAvailable ? 'WebGPU Aktif' : 'CPU / WASM'}
              {:else}
                Belum diperiksa
              {/if}
            </strong>
            <span class="metric-sub">
              {#if engineStore.capabilities}
                shader-f16: {engineStore.capabilities.shaderF16 ? 'Didukung (FP16)' : 'Tidak (INT8)'}
              {:else}
                Terdeteksi saat Live Monitoring dibuka
              {/if}
            </span>
          </div>

          <div class="diag-tile">
            <span class="metric-label">Isolasi COOP / COEP</span>
            <strong class="diag-val">
              {(engineStore.capabilities?.crossOriginIsolated ?? crossOriginIsolatedReady)
                ? 'Aktif'
                : 'Nonaktif'}
            </strong>
            <span class="metric-sub">
              SharedArrayBuffer: {sharedArrayBufferReady ? 'Tersedia' : 'Tidak'} ·
              {engineStore.capabilities
                ? `${engineStore.wasmThreads} thread WASM (${engineStore.capabilities.hardwareConcurrency} core)`
                : 'Siap untuk multithreading'}
            </span>
          </div>

          <div class="diag-tile">
            <span class="metric-label">Pengaturan Aktif</span>
            <strong class="diag-val">{formatProfileLabel(engineStore.profile)}</strong>
            <span class="metric-sub">
              Batas keyakinan: {Math.round(engineStore.confThreshold * 100)}%
            </span>
          </div>
        </div>

        {#if engineStore.modelSet}
          <div class="models-box">
            <h3 class="sub-heading">
              <Layers size={15} strokeWidth={2} />
              <span>
                Bobot Model Aktif (Total {engineStore.modelSet.totalDownloadMb.toFixed(2)} MB)
              </span>
            </h3>
            <div class="models-list">
              {#each activeModelRows as row (row.label)}
                <div class="model-row">
                  <div class="model-left">
                    <span class="model-stage">{row.label}</span>
                    <code class="model-file">{row.model.file}</code>
                  </div>
                  <div class="model-tags">
                    <span class="meta-pill">{row.model.imgsz}×{row.model.imgsz}</span>
                    <span class={['meta-pill', { accent: row.model.backend === 'webgpu' }]}>
                      {row.model.backend.toUpperCase()}
                    </span>
                    <span class="meta-pill">{row.model.sizeMb.toFixed(2)} MB</span>
                  </div>
                </div>
              {/each}
            </div>
          </div>
        {/if}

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
            <p class="metric-sub">
              {#if cacheDiag.files.length > 0}
                Tersimpan: {cacheDiag.files.join(', ')}
              {:else if cacheDiag.supported}
                Belum ada berkas model di Cache API.
              {:else}
                Cache API tidak tersedia di browser ini.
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
                    <span>Bersihkan Cache Model</span>
                  </button>
                {:else}
                  <button
                    type="button"
                    class="btn-dark-utility btn-xs"
                    onclick={handleClearModelCache}
                  >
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
                <span>Penyimpanan Riwayat (IndexedDB)</span>
              </span>
              <span class="meta-pill">
                {storageDiag.eventCount} / {DEFAULT_PRUNING_LIMITS.maxEvents} data
              </span>
            </div>
            <p class="storage-metric">{formatMb(storageDiag.thumbnailBytes)}</p>
            <p class="metric-sub">
              Foto tangkapan tersimpan: <strong>{storageDiag.thumbnailCount}</strong> /
              {DEFAULT_PRUNING_LIMITS.maxThumbnails} (pembersihan otomatis di atas 15 MB tanpa
              menghapus statistik).
            </p>
            {#if storageDiag.quotaUsageBytes !== null && storageDiag.quotaTotalBytes !== null}
              <p class="metric-sub">
                Kuota penyimpanan browser: {formatMb(storageDiag.quotaUsageBytes)} terpakai dari
                {formatMb(storageDiag.quotaTotalBytes)}.
              </p>
            {/if}
          </div>
        </div>
      </div>
    {/if}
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

  /* Cara Kerja Steps */
  .steps-grid {
    display: grid;
    grid-template-columns: repeat(2, minmax(0, 1fr));
    gap: 14px;
  }

  .step-card {
    padding: 16px;
    border-radius: var(--rounded-md);
    background-color: var(--color-surface-pearl);
    border: 1px solid var(--color-divider-soft);
    display: flex;
    flex-direction: column;
    gap: 8px;
  }

  .step-head {
    display: flex;
    align-items: center;
    justify-content: space-between;
    gap: 8px;
    flex-wrap: wrap;
  }

  .step-model {
    font-size: 12px;
    font-weight: 600;
    color: var(--color-ink-muted-48);
  }

  .step-title {
    margin: 0;
    font-family: var(--font-display);
    font-size: 16px;
    font-weight: 600;
    color: var(--color-ink);
  }

  .step-desc {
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

  .muted-cell {
    color: var(--color-ink-muted-80);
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

  .metric-label {
    font-size: 11px;
    font-weight: 600;
    text-transform: uppercase;
    letter-spacing: 0.02em;
    color: var(--color-ink-muted-48);
  }

  .metric-big {
    font-family: var(--font-display);
    font-size: 24px;
    font-weight: 600;
    line-height: 1.15;
    letter-spacing: -0.4px;
    font-variant-numeric: tabular-nums;
  }

  .metric-big.accent,
  .diag-val.accent {
    color: var(--color-primary);
  }

  .metric-sub {
    margin: 0;
    font-size: 12px;
    line-height: 1.44;
    color: var(--color-ink-muted-80);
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

  /* Collapsible Accordion: Informasi Teknis & Perangkat */
  .accordion-card {
    padding: 0;
    overflow: hidden;
  }

  .accordion-trigger {
    width: 100%;
    border: 0;
    background: transparent;
    padding: 20px var(--space-lg);
    text-align: left;
    cursor: pointer;
    display: flex;
    align-items: center;
    justify-content: space-between;
    gap: var(--space-md);
    transition: background-color 0.14s ease;
  }

  .accordion-trigger:hover {
    background-color: var(--color-surface-pearl);
  }

  .accordion-head-copy {
    display: flex;
    flex-direction: column;
    gap: 4px;
    min-width: 0;
  }

  .accordion-title {
    font-family: var(--font-display);
    font-size: 17px;
    font-weight: 600;
    line-height: 1.25;
    letter-spacing: -0.22px;
    color: var(--color-ink);
    display: inline-flex;
    align-items: center;
    gap: 8px;
  }

  .accordion-subtitle {
    font-size: 13px;
    font-weight: 400;
    line-height: 1.4;
    color: var(--color-ink-muted-48);
  }

  .accordion-right {
    display: inline-flex;
    align-items: center;
    gap: 10px;
    flex-shrink: 0;
  }

  .accordion-chevron {
    width: 30px;
    height: 30px;
    border-radius: var(--rounded-full);
    background-color: var(--color-canvas-parchment);
    color: var(--color-ink-muted-80);
    display: inline-flex;
    align-items: center;
    justify-content: center;
    transition: transform 0.18s ease;
  }

  .accordion-chevron.open {
    transform: rotate(180deg);
  }

  .accordion-body {
    border-top: 1px solid var(--color-divider-soft);
    padding: 18px var(--space-lg) var(--space-lg);
    display: flex;
    flex-direction: column;
    gap: 16px;
  }

  .diag-toolbar {
    display: flex;
    align-items: center;
    justify-content: space-between;
    gap: var(--space-sm);
    flex-wrap: wrap;
  }

  .diag-toolbar-note {
    font-size: 13px;
    color: var(--color-ink-muted-48);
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

  .diag-val {
    font-family: var(--font-display);
    font-size: 17px;
    font-weight: 600;
    line-height: 1.2;
    color: var(--color-ink);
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
    .steps-grid,
    .metrics-grid {
      grid-template-columns: 1fr;
    }

    .accordion-trigger {
      padding: 16px;
    }

    .accordion-body {
      padding: 16px;
    }
  }
</style>
