<script lang="ts">
  import { onDestroy, onMount } from 'svelte';
  import {
    Camera,
    Film,
    Image as ImageIcon,
    Play,
    RotateCcw,
    Sliders,
    Square,
    Upload,
    Video,
    Zap,
  } from 'lucide-svelte';

  import DetectionHistory from '$lib/components/DetectionHistory.svelte';
  import InspectorPanel from '$lib/components/InspectorPanel.svelte';
  import MediaStage, { type MediaMode } from '$lib/components/MediaStage.svelte';
  import { getProfileScheduleConfig } from '$lib/cv/config.js';
  import type { PerformanceProfile } from '$lib/cv/types.js';
  import { saveDetectionEvent } from '$lib/db/index.js';
  import { engineStore } from '$lib/stores/engine.svelte.js';
  import type { WorkerFrameResult } from '$lib/worker/protocol.js';

  let mode = $state<MediaMode>('webcam');
  let isRunning = $state(false);
  let statusMessage = $state<string | null>(null);
  let toastMessage = $state<string | null>(null);
  let toastTimer: ReturnType<typeof setTimeout> | null = null;

  let videoEl = $state<HTMLVideoElement | null>(null);
  let imageEl = $state<HTMLImageElement | null>(null);
  let stageRef = $state<MediaStage | null>(null);

  let imageSrc = $state<string | null>(null);
  let videoSrc = $state<string | null>(null);
  let uploadedFileName = $state<string | null>(null);

  let latestResult = $state<WorkerFrameResult | null>(null);

  // State internal loop frame-pump
  let pumpRafId = 0;
  let inFlight = false;
  let lastSendMs = 0;
  let lastInFlightSinceMs = 0;
  let pendingImageAnalyze = false;

  const profileOptions: readonly { value: PerformanceProfile; label: string; hint: string }[] = [
    { value: 'fast', label: 'Cepat', hint: 'Lebih ringan untuk perangkat standar' },
    { value: 'balanced', label: 'Seimbang', hint: 'Rekomendasi untuk penggunaan harian' },
    { value: 'accurate', label: 'Akurat', hint: 'Memeriksa setiap detail secara penuh' },
  ];

  function showToast(msg: string): void {
    toastMessage = msg;
    if (toastTimer) clearTimeout(toastTimer);
    toastTimer = setTimeout(() => {
      toastMessage = null;
      toastTimer = null;
    }, 3200);
  }

  function revokeImageUrl(): void {
    if (imageSrc) {
      URL.revokeObjectURL(imageSrc);
      imageSrc = null;
    }
  }

  function revokeVideoUrl(): void {
    if (videoSrc) {
      URL.revokeObjectURL(videoSrc);
      videoSrc = null;
    }
  }

  function stopPumpLoop(): void {
    if (pumpRafId) {
      cancelAnimationFrame(pumpRafId);
      pumpRafId = 0;
    }
    inFlight = false;
  }

  function stopActiveSession(): void {
    stopPumpLoop();
    isRunning = false;
    if (mode === 'webcam') {
      engineStore.releaseCameraStream();
      if (videoEl) {
        videoEl.srcObject = null;
      }
    } else if (mode === 'video' && videoEl) {
      videoEl.pause();
    }
  }

  function handleReset(): void {
    stopActiveSession();
    latestResult = null;
    statusMessage = null;
    engineStore.resetSession();
    if (mode === 'video' && videoEl) {
      videoEl.currentTime = 0;
    }
    showToast('Sesi pemeriksaan telah direset.');
  }

  function switchMode(nextMode: MediaMode): void {
    if (nextMode === mode) return;
    stopActiveSession();
    engineStore.releaseCameraStream();
    latestResult = null;
    statusMessage = null;
    uploadedFileName = null;
    pendingImageAnalyze = false;
    engineStore.resetSession();
    mode = nextMode;
  }

  // Pump frame non-blocking ke Web Worker (menghormati minTickIntervalMs & backpressure)
  function schedulePump(): void {
    if (!isRunning) return;

    pumpRafId = requestAnimationFrame(async () => {
      if (!isRunning) return;

      const now = performance.now();
      const isWasmOnly = engineStore.modelSet?.tier === 'wasm_cpu';
      const minInterval = getProfileScheduleConfig(engineStore.profile, isWasmOnly).minTickIntervalMs;

      // Safety guard: bebaskan flag inFlight bila frame tertahan terlalu lama (mis. fallback recovery)
      if (inFlight && now - lastInFlightSinceMs > 6000) {
        inFlight = false;
      }

      const currentVideo = videoEl;
      const videoReady =
        currentVideo !== null &&
        currentVideo.readyState >= 2 &&
        currentVideo.videoWidth > 0 &&
        currentVideo.videoHeight > 0 &&
        !currentVideo.paused &&
        !currentVideo.ended;

      if (
        engineStore.status === 'ready' &&
        videoReady &&
        currentVideo &&
        !inFlight &&
        now - lastSendMs >= minInterval
      ) {
        try {
          const bitmap = await createImageBitmap(currentVideo);
          if (!isRunning) {
            bitmap.close();
            return;
          }
          inFlight = true;
          lastSendMs = performance.now();
          lastInFlightSinceMs = lastSendMs;
          const seq = engineStore.sendFrame(bitmap, {
            nowMs: Date.now(),
            track: true,
            forceAllStages: false,
            immediateHistory: false,
          });
          if (seq === null) {
            inFlight = false;
          }
        } catch {
          inFlight = false;
        }
      }

      if (isRunning) {
        schedulePump();
      }
    });
  }

  async function startWebcam(): Promise<void> {
    if (engineStore.status !== 'ready') {
      statusMessage = 'Model sedang disiapkan. Mohon tunggu hingga status siap.';
      return;
    }
    if (!navigator.mediaDevices?.getUserMedia) {
      statusMessage = 'Browser ini tidak mendukung akses kamera.';
      return;
    }

    statusMessage = 'Meminta izin kamera…';
    try {
      const stream = await navigator.mediaDevices.getUserMedia({
        video: {
          facingMode: 'user',
          width: { ideal: 1280 },
          height: { ideal: 720 },
        },
        audio: false,
      });

      engineStore.registerCameraStream(stream);
      engineStore.resetSession();
      latestResult = null;
      isRunning = true;
      statusMessage = null;

      if (videoEl) {
        videoEl.srcObject = stream;
        await videoEl.play();
      }
      schedulePump();
    } catch {
      engineStore.releaseCameraStream();
      isRunning = false;
      statusMessage =
        'Kamera tidak dapat diakses. Pastikan izin kamera di browser sudah aktif dan perangkat terhubung.';
    }
  }

  async function startVideoDetection(): Promise<void> {
    if (engineStore.status !== 'ready') {
      statusMessage = 'Model sedang disiapkan. Mohon tunggu hingga status siap.';
      return;
    }
    if (!videoSrc || !videoEl) {
      statusMessage = 'Pilih file video terlebih dahulu.';
      return;
    }

    try {
      engineStore.resetSession();
      latestResult = null;
      statusMessage = null;
      if (videoEl.ended) {
        videoEl.currentTime = 0;
      }
      await videoEl.play();
      isRunning = true;
      schedulePump();
    } catch {
      isRunning = false;
      statusMessage = 'Video tidak dapat diputar. Coba gunakan format MP4 atau WebM.';
    }
  }

  async function runSingleImageInference(): Promise<void> {
    if (engineStore.status !== 'ready') {
      pendingImageAnalyze = true;
      statusMessage = 'Foto siap — pemeriksaan akan dimulai otomatis setelah model selesai dimuat.';
      return;
    }
    if (!imageEl || imageEl.naturalWidth <= 0) return;

    pendingImageAnalyze = false;
    statusMessage = null;
    engineStore.resetSession();

    try {
      const bitmap = await createImageBitmap(imageEl);
      inFlight = true;
      lastInFlightSinceMs = performance.now();
      const seq = engineStore.sendFrame(bitmap, {
        nowMs: Date.now(),
        track: false,
        forceAllStages: true,
        immediateHistory: true,
      });
      if (seq === null) {
        inFlight = false;
      }
    } catch {
      inFlight = false;
      statusMessage = 'Foto gagal diproses. Coba pilih file gambar lain.';
    }
  }

  async function handleStart(): Promise<void> {
    if (mode === 'webcam') {
      await startWebcam();
    } else if (mode === 'video') {
      await startVideoDetection();
    } else {
      await runSingleImageInference();
    }
  }

  function handleFileChange(event: Event): void {
    const input = event.currentTarget as HTMLInputElement;
    const file = input.files?.[0];
    if (!file) return;

    stopActiveSession();
    latestResult = null;
    uploadedFileName = file.name;
    statusMessage = null;

    if (mode === 'image') {
      revokeImageUrl();
      imageSrc = URL.createObjectURL(file);
    } else if (mode === 'video') {
      revokeVideoUrl();
      videoSrc = URL.createObjectURL(file);
    }
    input.value = '';
  }

  async function handleCaptureManual(): Promise<void> {
    const thumb = await stageRef?.captureThumbnail();
    const nowMs = Date.now();
    const persons = latestResult?.persons ?? [];
    const targetPerson =
      (engineStore.selectedTrackId !== null
        ? persons.find((p) => p.trackId === engineStore.selectedTrackId)
        : null) ??
      persons[0] ??
      null;

    await saveDetectionEvent(
      {
        timestamp: nowMs,
        isoTime: new Date(nowMs).toISOString(),
        trackId: targetPerson?.trackId ?? 0,
        source: mode,
        triggerType: 'manual_capture',
        status: targetPerson?.status ?? 'BELUM LENGKAP',
        previousStatus: null,
        reason:
          targetPerson?.reason ??
          'Tangkapan manual disimpan saat belum ada orang yang terdeteksi.',
        probSesuai: targetPerson?.probSesuai ?? null,
        probTidakSesuai: targetPerson?.probTidakSesuai ?? null,
        attributes: targetPerson
          ? targetPerson.attributes.map((a) => ({
              className: a.className,
              confidence: a.confidence,
            }))
          : [],
        activeViolations: targetPerson ? [...targetPerson.activeViolations] : [],
        missingRequired: targetPerson ? [...targetPerson.missingRequired] : [],
        totalMs: latestResult?.timing.totalMs ?? 0,
        fps: latestResult?.timing.fps ?? 0,
      },
      thumb ?? null
    );

    showToast('Hasil pemeriksaan disimpan ke riwayat.');
  }

  // Simpan event otomatis dari worker ke IndexedDB (termasuk thumbnail JPEG terkompresi)
  async function persistWorkerHistoryEvents(result: WorkerFrameResult): Promise<void> {
    if (result.historyEvents.length === 0) return;

    const thumb = await stageRef?.captureThumbnail();
    const personById = new Map(result.persons.map((p) => [p.trackId, p]));

    for (const ev of result.historyEvents) {
      const person = personById.get(ev.trackId);
      await saveDetectionEvent(
        {
          timestamp: ev.timestampMs,
          isoTime: new Date(ev.timestampMs).toISOString(),
          trackId: ev.trackId,
          source: mode,
          triggerType: ev.triggerType,
          status: ev.status,
          previousStatus: ev.previousStatus,
          reason: ev.reason,
          probSesuai: ev.probSesuai,
          probTidakSesuai: ev.probTidakSesuai,
          attributes: ev.attributes.map((a) => ({
            className: a.className,
            confidence: a.confidence,
          })),
          activeViolations: person ? [...person.activeViolations] : [],
          missingRequired: person ? [...person.missingRequired] : [],
          totalMs: result.timing.totalMs,
          fps: result.timing.fps,
        },
        thumb ?? null
      );
    }
  }

  // Langganan hasil frame dari singleton engineStore (cleanup saat unmount)
  $effect(() => {
    const unsubscribe = engineStore.subscribeFrameResults((res) => {
      inFlight = false;
      latestResult = res;
      if (res.historyEvents.length > 0) {
        void persistWorkerHistoryEvents(res);
      }
    });
    return () => {
      unsubscribe();
    };
  });

  // Jalankan analisis gambar tertunda segera setelah worker selesai memuat model
  $effect(() => {
    if (engineStore.status === 'ready' && pendingImageAnalyze && mode === 'image' && imageEl) {
      void runSingleImageInference();
    }
  });

  // Lazy init Web Worker & sesi ONNX tepat 1 kali saat pengguna masuk /monitoring (idempotent)
  onMount(() => {
    engineStore.initOnce();
  });

  // Cleanup wajib saat meninggalkan halaman /monitoring
  onDestroy(() => {
    stopPumpLoop();
    engineStore.releaseCameraStream();
    revokeImageUrl();
    revokeVideoUrl();
    if (toastTimer) clearTimeout(toastTimer);
  });

  let canCapture = $derived(
    (mode === 'webcam' && isRunning) ||
      (mode === 'image' && Boolean(imageSrc)) ||
      (mode === 'video' && Boolean(videoSrc))
  );

  let canStart = $derived(
    engineStore.status === 'ready' &&
      !isRunning &&
      (mode === 'webcam' ||
        (mode === 'image' && Boolean(imageSrc)) ||
        (mode === 'video' && Boolean(videoSrc)))
  );

  let startButtonLabel = $derived(
    mode === 'image' ? 'Periksa Foto' : mode === 'video' ? 'Mulai Analisis' : 'Mulai Kamera'
  );
</script>

<svelte:head>
  <title>Live Monitoring — Sistem Deteksi Etika Berpakaian Mahasiswa</title>
</svelte:head>

<div class="monitoring-page">
  <!-- Frosted Sub-Nav Bar: 3 Mode Input + Kontrol Sesi -->
  <header class="frosted-subnav">
    <div class="subnav-inner">
      <div class="mode-tabs" role="tablist" aria-label="Pilih sumber pemeriksaan">
        <button
          type="button"
          role="tab"
          aria-selected={mode === 'webcam'}
          class={['mode-tab', { active: mode === 'webcam' }]}
          onclick={() => switchMode('webcam')}
        >
          <Video size={15} strokeWidth={2} />
          <span>Kamera</span>
        </button>
        <button
          type="button"
          role="tab"
          aria-selected={mode === 'image'}
          class={['mode-tab', { active: mode === 'image' }]}
          onclick={() => switchMode('image')}
        >
          <ImageIcon size={15} strokeWidth={2} />
          <span>Unggah Foto</span>
        </button>
        <button
          type="button"
          role="tab"
          aria-selected={mode === 'video'}
          class={['mode-tab', { active: mode === 'video' }]}
          onclick={() => switchMode('video')}
        >
          <Film size={15} strokeWidth={2} />
          <span>Unggah Video</span>
        </button>
      </div>

      <div class="session-controls">
        {#if !isRunning}
          <button
            type="button"
            class="btn-primary btn-compact"
            onclick={handleStart}
            disabled={!canStart}
          >
            <Play size={15} strokeWidth={2} />
            <span>{startButtonLabel}</span>
          </button>
        {:else}
          <button type="button" class="btn-dark-utility" onclick={stopActiveSession}>
            <Square size={14} strokeWidth={2} />
            <span>Berhenti</span>
          </button>
        {/if}

        <button
          type="button"
          class="btn-secondary-pill btn-compact"
          onclick={handleCaptureManual}
          disabled={!canCapture}
          title="Simpan tampilan saat ini ke riwayat"
        >
          <Camera size={15} strokeWidth={2} />
          <span>Simpan Hasil</span>
        </button>

        <button
          type="button"
          class="btn-pearl-capsule"
          onclick={handleReset}
          title="Ulangi sesi pemeriksaan"
        >
          <RotateCcw size={14} strokeWidth={2} />
          <span>Reset</span>
        </button>
      </div>
    </div>
  </header>

  <div class="page-body">
    {#if engineStore.status === 'error'}
      <div class="utility-card error-notice" role="alert">
        <span>Model gagal dimuat. Periksa koneksi internet lalu coba kembali.</span>
        <button
          type="button"
          class="btn-secondary-pill btn-compact"
          onclick={() => engineStore.initOnce()}
        >
          Coba Lagi
        </button>
      </div>
    {/if}

    <!-- Control Dock: Upload (jika foto/video) + Mode Performa + Batas Keyakinan -->
    <section class="utility-card studio-dock" aria-label="Pengaturan Pemeriksaan">
      {#if mode === 'image' || mode === 'video'}
        <div class="dock-group upload-group">
          <label class="btn-secondary-pill btn-compact upload-label">
            <Upload size={15} strokeWidth={2} />
            <span>{mode === 'image' ? 'Pilih Foto' : 'Pilih Video'}</span>
            <input
              id="media-upload-input"
              name="media-upload"
              type="file"
              accept={mode === 'image' ? 'image/*' : 'video/*'}
              class="sr-only"
              onchange={handleFileChange}
            />
          </label>
          <span class="file-name">
            {uploadedFileName ??
              (mode === 'image' ? 'Belum ada foto dipilih' : 'Belum ada video dipilih')}
          </span>
        </div>
      {/if}

      <div class="dock-group">
        <span class="dock-label">
          <Zap size={14} strokeWidth={2} />
          <span>Mode Performa</span>
        </span>
        <div class="profile-pills" role="group" aria-label="Pilih mode performa">
          {#each profileOptions as opt (opt.value)}
            <button
              type="button"
              class={['profile-btn', { active: engineStore.profile === opt.value }]}
              aria-pressed={engineStore.profile === opt.value}
              title={opt.hint}
              onclick={() => engineStore.setProfile(opt.value)}
            >
              {opt.label}
            </button>
          {/each}
        </div>
      </div>

      <div class="dock-group slider-group">
        <label
          class="dock-label"
          for="conf-slider"
          title="Semakin tinggi nilainya, deteksi atribut semakin selektif"
        >
          <Sliders size={14} strokeWidth={2} />
          <span>Batas Keyakinan</span>
          <strong class="conf-val">{Math.round(engineStore.confThreshold * 100)}%</strong>
        </label>
        <input
          id="conf-slider"
          name="confidence-threshold"
          type="range"
          min="0.15"
          max="0.90"
          step="0.05"
          value={engineStore.confThreshold}
          oninput={(ev) => {
            const val = Number((ev.currentTarget as HTMLInputElement).value);
            engineStore.setConfThreshold(val);
            if (mode === 'image' && imageSrc && engineStore.status === 'ready') {
              void runSingleImageInference();
            }
          }}
          class="conf-range"
        />
      </div>
    </section>

    <!-- Workspace 2 Kolom: Dark Stage 60 FPS + Panel Hasil -->
    <section class="studio-grid" aria-label="Tampilan Kamera dan Hasil Pemeriksaan">
      <MediaStage
        bind:this={stageRef}
        bind:videoEl
        bind:imageEl
        {mode}
        {isRunning}
        engineReady={engineStore.status === 'ready'}
        engineProgress={engineStore.overallProgress}
        {imageSrc}
        {videoSrc}
        result={latestResult}
        selectedTrackId={engineStore.selectedTrackId}
        {canCapture}
        {statusMessage}
        onCaptureManual={handleCaptureManual}
        onVideoEnded={() => {
          stopPumpLoop();
          isRunning = false;
        }}
        onImageLoaded={() => {
          if (mode === 'image') {
            void runSingleImageInference();
          }
        }}
      />

      <InspectorPanel
        result={latestResult}
        selectedTrackId={engineStore.selectedTrackId}
        onSelectTrack={(tid) => engineStore.setSelectedTrackId(tid)}
      />
    </section>

    <!-- Panel Riwayat Deteksi Terintegrasi -->
    <DetectionHistory />
  </div>
</div>

{#if toastMessage}
  <div class="toast-banner" role="status" aria-live="polite">
    <span>{toastMessage}</span>
  </div>
{/if}

<style>
  .monitoring-page {
    display: flex;
    flex-direction: column;
    min-height: 100%;
  }

  .frosted-subnav {
    position: sticky;
    top: 0;
    z-index: 30;
    background-color: var(--surface-frosted);
    backdrop-filter: saturate(180%) blur(20px);
    -webkit-backdrop-filter: saturate(180%) blur(20px);
    border-bottom: 1px solid var(--border-frosted);
    padding: 10px var(--space-lg);
  }

  .subnav-inner {
    max-width: 1320px;
    margin: 0 auto;
    display: flex;
    align-items: center;
    justify-content: space-between;
    gap: 12px;
    flex-wrap: wrap;
  }

  .mode-tabs {
    display: inline-flex;
    align-items: center;
    background-color: var(--color-canvas);
    border: 1px solid var(--color-hairline);
    border-radius: var(--rounded-pill);
    padding: 3px;
    gap: 3px;
  }

  .mode-tab {
    border: 0;
    background: transparent;
    color: var(--color-ink-muted-80);
    border-radius: var(--rounded-pill);
    padding: 7px 14px;
    font-family: var(--font-text);
    font-size: 13px;
    font-weight: 400;
    letter-spacing: -0.18px;
    display: inline-flex;
    align-items: center;
    gap: 6px;
    cursor: pointer;
    transition: background-color 0.14s ease, color 0.14s ease, transform 0.12s ease;
  }

  .mode-tab:active {
    transform: scale(0.95);
  }

  .mode-tab.active {
    background-color: var(--color-ink);
    color: var(--color-on-dark);
    font-weight: 600;
  }

  .session-controls {
    display: flex;
    align-items: center;
    gap: 8px;
    flex-wrap: wrap;
  }

  .page-body {
    width: 100%;
    max-width: 1320px;
    margin: 0 auto;
    padding: var(--space-lg) var(--space-lg) var(--space-xxl);
    display: flex;
    flex-direction: column;
    gap: var(--space-lg);
  }

  /* Studio Dock */
  .error-notice {
    padding: 14px 18px;
    border-color: var(--color-ink);
    display: flex;
    align-items: center;
    justify-content: space-between;
    gap: 12px;
    flex-wrap: wrap;
    font-size: 14px;
    color: var(--color-ink);
  }

  .studio-dock {
    padding: 14px 18px;
    display: flex;
    align-items: center;
    justify-content: space-between;
    gap: 16px;
    flex-wrap: wrap;
  }

  .dock-group {
    display: flex;
    align-items: center;
    gap: 10px;
    flex-wrap: wrap;
  }

  .upload-group {
    flex: 1 1 220px;
  }

  .upload-label {
    cursor: pointer;
  }

  .sr-only {
    position: absolute;
    width: 1px;
    height: 1px;
    padding: 0;
    margin: -1px;
    overflow: hidden;
    clip: rect(0, 0, 0, 0);
    border: 0;
  }

  .file-name {
    font-size: 13px;
    color: var(--color-ink-muted-48);
    max-width: 240px;
    overflow: hidden;
    text-overflow: ellipsis;
    white-space: nowrap;
  }

  .dock-label {
    display: inline-flex;
    align-items: center;
    gap: 6px;
    font-size: 13px;
    font-weight: 600;
    letter-spacing: -0.16px;
    color: var(--color-ink);
  }

  .profile-pills {
    display: inline-flex;
    background-color: var(--color-canvas-parchment);
    border: 1px solid var(--color-hairline);
    border-radius: var(--rounded-pill);
    padding: 3px;
    gap: 2px;
  }

  .profile-btn {
    border: 0;
    background: transparent;
    color: var(--color-ink-muted-80);
    border-radius: var(--rounded-pill);
    padding: 5px 12px;
    font-family: var(--font-text);
    font-size: 12px;
    font-weight: 400;
    cursor: pointer;
    transition: background-color 0.14s ease, color 0.14s ease, transform 0.12s ease;
  }

  .profile-btn:active {
    transform: scale(0.95);
  }

  .profile-btn.active {
    background-color: var(--color-primary);
    color: var(--color-on-primary);
    font-weight: 600;
  }

  .slider-group {
    min-width: 240px;
  }

  .conf-val {
    color: var(--color-primary);
    font-variant-numeric: tabular-nums;
  }

  .conf-range {
    width: 120px;
    accent-color: var(--color-primary);
    cursor: pointer;
  }

  /* 2-Column Studio Grid */
  .studio-grid {
    display: grid;
    grid-template-columns: minmax(0, 1.55fr) minmax(300px, 0.95fr);
    gap: var(--space-lg);
    align-items: start;
  }

  @media (max-width: 1068px) {
    .studio-grid {
      grid-template-columns: 1fr;
    }
  }

  @media (max-width: 833px) {
    .frosted-subnav {
      top: 52px;
      padding: 10px var(--space-md);
    }

    .page-body {
      padding: var(--space-md) var(--space-md) var(--space-xl);
    }
  }
</style>
