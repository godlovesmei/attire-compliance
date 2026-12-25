<script lang="ts">
  import { Camera, Film, Image as ImageIcon, Video } from 'lucide-svelte';

  import { ATTIRE_CLASSES } from '$lib/cv/config.js';
  import { BBoxInterpolator } from '$lib/cv/tracker.js';
  import { computeContainRect, mapBBoxToViewport } from '$lib/cv/viewport.js';
  import { createCompressedThumbnailBlob } from '$lib/db/index.js';
  import type { BBox, ComplianceStatus } from '$lib/cv/types.js';
  import type { PersonFrameAnalysis, WorkerFrameResult } from '$lib/worker/protocol.js';

  export type MediaMode = 'webcam' | 'image' | 'video';

  interface Props {
    mode: MediaMode;
    isRunning: boolean;
    engineReady: boolean;
    engineProgress: number;
    imageSrc: string | null;
    videoSrc: string | null;
    result: WorkerFrameResult | null;
    selectedTrackId: number | null;
    canCapture: boolean;
    statusMessage: string | null;
    videoEl?: HTMLVideoElement | null;
    imageEl?: HTMLImageElement | null;
    onCaptureManual: () => void;
    onVideoEnded?: () => void;
    onImageLoaded?: () => void;
  }

  let {
    mode,
    isRunning,
    engineReady,
    engineProgress,
    imageSrc,
    videoSrc,
    result,
    selectedTrackId,
    canCapture,
    statusMessage,
    videoEl = $bindable<HTMLVideoElement | null>(null),
    imageEl = $bindable<HTMLImageElement | null>(null),
    onCaptureManual,
    onVideoEnded,
    onImageLoaded,
  }: Props = $props();

  const CLASS_LABELS: Readonly<Record<string, string>> = Object.fromEntries(
    ATTIRE_CLASSES.map((c) => [c.name, c.displayName])
  );
  const VIOLATION_SET = new Set<string>(['kaos_oblong', 'sandal']);

  let frameBoxEl = $state<HTMLDivElement | null>(null);
  let overlayCanvas = $state<HTMLCanvasElement | null>(null);
  let containerW = $state(0);
  let containerH = $state(0);

  const interpolator = new BBoxInterpolator(55);

  /** Ekspor thumbnail JPEG terkompresi (max 320px, q=0.70) dari media aktif di stage. */
  export async function captureThumbnail(): Promise<{
    readonly blob: Blob;
    readonly width: number;
    readonly height: number;
  } | null> {
    if (mode === 'image' && imageEl && imageEl.naturalWidth > 0) {
      return await createCompressedThumbnailBlob(imageEl, 320, 0.7);
    }
    if ((mode === 'webcam' || mode === 'video') && videoEl && videoEl.videoWidth > 0) {
      return await createCompressedThumbnailBlob(videoEl, 320, 0.7);
    }
    return null;
  }

  // Pantau dimensi aktual frame container (window resize maupun collapse/expand sidebar)
  $effect(() => {
    const el = frameBoxEl;
    if (!el) return;

    const updateSize = () => {
      const rect = el.getBoundingClientRect();
      containerW = rect.width;
      containerH = rect.height;
    };
    updateSize();

    const observer = new ResizeObserver(() => updateSize());
    observer.observe(el);

    return () => {
      observer.disconnect();
    };
  });

  // Perbarui target interpolasi setiap kali frame result baru tiba dari Web Worker
  $effect(() => {
    const r = result;
    if (!r || r.persons.length === 0) {
      interpolator.reset();
      return;
    }
    interpolator.setTargets(
      r.persons.map((p) => ({
        trackId: p.trackId,
        bbox: p.bbox,
        confidence: p.confidence,
      }))
    );
  });

  function statusStrokeColor(status: ComplianceStatus): string {
    switch (status) {
      case 'SESUAI':
        return '#2997ff';
      case 'TIDAK SESUAI':
        return '#ff453a';
      case 'BELUM LENGKAP':
        return '#d2d2d7';
    }
  }

  function statusPillBg(status: ComplianceStatus): string {
    switch (status) {
      case 'SESUAI':
        return '#0066cc';
      case 'TIDAK SESUAI':
        return '#d70015';
      case 'BELUM LENGKAP':
        return 'rgba(29, 29, 31, 0.88)';
    }
  }

  function drawRoundedRect(
    ctx: CanvasRenderingContext2D,
    x: number,
    y: number,
    w: number,
    h: number,
    r: number
  ): void {
    const radius = Math.min(r, w / 2, h / 2);
    ctx.beginPath();
    ctx.moveTo(x + radius, y);
    ctx.arcTo(x + w, y, x + w, y + h, radius);
    ctx.arcTo(x + w, y + h, x, y + h, radius);
    ctx.arcTo(x, y + h, x, y, radius);
    ctx.arcTo(x, y, x + w, y, radius);
    ctx.closePath();
  }

  function drawOverlayFrame(
    ctx: CanvasRenderingContext2D,
    width: number,
    height: number,
    frameResult: WorkerFrameResult | null,
    smoothedBoxes: Map<number, BBox>,
    activeTrackId: number | null
  ): void {
    ctx.clearRect(0, 0, width, height);
    if (!frameResult || width <= 0 || height <= 0) return;

    // Ambil dimensi intrinsik media aktual agar object-fit: contain selalu presisi
    let mediaW = frameResult.frameWidth;
    let mediaH = frameResult.frameHeight;
    if (mode === 'image' && imageEl && imageEl.naturalWidth > 0) {
      mediaW = imageEl.naturalWidth;
      mediaH = imageEl.naturalHeight;
    } else if ((mode === 'webcam' || mode === 'video') && videoEl && videoEl.videoWidth > 0) {
      mediaW = videoEl.videoWidth;
      mediaH = videoEl.videoHeight;
    }

    const contain = computeContainRect(width, height, mediaW, mediaH);
    if (!contain) return;

    // Skala bila resolusi media tampil berbeda dari resolusi bitmap yang dikirim
    const normScaleX = frameResult.frameWidth > 0 ? mediaW / frameResult.frameWidth : 1;
    const normScaleY = frameResult.frameHeight > 0 ? mediaH / frameResult.frameHeight : 1;

    const toViewport = (bbox: BBox): BBox =>
      mapBBoxToViewport(
        [
          bbox[0] * normScaleX,
          bbox[1] * normScaleY,
          bbox[2] * normScaleX,
          bbox[3] * normScaleY,
        ],
        contain
      );

    // 1. Gambar atribut sub-box YOLOv12 terlebih dahulu (di bawah label utama)
    ctx.save();
    ctx.font =
      '600 11px "SF Pro Text", -apple-system, BlinkMacSystemFont, "Inter Variable", system-ui, sans-serif';
    ctx.textBaseline = 'middle';

    const drawAttrList = (person: PersonFrameAnalysis) => {
      for (const attr of person.attributes) {
        const [ax1, ay1, ax2, ay2] = toViewport(attr.bbox);
        const aw = Math.max(1, ax2 - ax1);
        const ah = Math.max(1, ay2 - ay1);
        const isViolation = VIOLATION_SET.has(attr.className);
        const color = isViolation ? '#ff453a' : '#2997ff';

        ctx.strokeStyle = color;
        ctx.lineWidth = 1.5;
        ctx.setLineDash(isViolation ? [] : [4, 3]);
        drawRoundedRect(ctx, ax1, ay1, aw, ah, 4);
        ctx.stroke();
        ctx.setLineDash([]);

        const label = `${CLASS_LABELS[attr.className] ?? attr.className} ${Math.round(attr.confidence * 100)}%`;
        const textW = ctx.measureText(label).width;
        const tagW = textW + 10;
        const tagH = 18;
        const tagX = Math.max(contain.offsetX, Math.min(ax1, contain.offsetX + contain.renderWidth - tagW));
        const tagY = Math.max(contain.offsetY, ay1 - tagH - 2);

        ctx.fillStyle = isViolation ? 'rgba(215, 0, 21, 0.88)' : 'rgba(29, 29, 31, 0.82)';
        drawRoundedRect(ctx, tagX, tagY, tagW, tagH, 4);
        ctx.fill();

        ctx.fillStyle = '#ffffff';
        ctx.fillText(label, tagX + 5, tagY + tagH / 2 + 0.5);
      }
    };

    for (const person of frameResult.persons) {
      drawAttrList(person);
    }
    ctx.restore();

    // 2. Gambar bounding box mahasiswa (60 FPS interpolated) + badge status akhir
    ctx.save();
    ctx.font =
      '600 12px "SF Pro Text", -apple-system, BlinkMacSystemFont, "Inter Variable", system-ui, sans-serif';
    ctx.textBaseline = 'middle';

    const effectiveSelected = activeTrackId ?? frameResult.persons[0]?.trackId ?? null;

    for (const person of frameResult.persons) {
      const rawBox = smoothedBoxes.get(person.trackId) ?? person.bbox;
      const [x1, y1, x2, y2] = toViewport(rawBox);
      const bw = Math.max(2, x2 - x1);
      const bh = Math.max(2, y2 - y1);
      const isSelected = effectiveSelected === person.trackId;
      const stroke = statusStrokeColor(person.status);

      // Bingkai utama
      ctx.strokeStyle = stroke;
      ctx.lineWidth = isSelected ? 2.8 : 2;
      ctx.setLineDash(person.status === 'BELUM LENGKAP' ? [7, 5] : []);
      drawRoundedRect(ctx, x1, y1, bw, bh, 8);
      ctx.stroke();
      ctx.setLineDash([]);

      // Pill badge di atas bounding box
      const probText =
        person.probSesuai !== null ? ` · ${Math.round(person.probSesuai * 100)}%` : '';
      const badgeText = `#${person.trackId} ${person.status}${probText}`;
      const pillW = ctx.measureText(badgeText).width + 16;
      const pillH = 24;
      const pillX = Math.max(
        contain.offsetX + 2,
        Math.min(x1, contain.offsetX + contain.renderWidth - pillW - 2)
      );
      const pillY = y1 - pillH - 6 >= contain.offsetY ? y1 - pillH - 6 : y1 + 6;

      ctx.fillStyle = statusPillBg(person.status);
      drawRoundedRect(ctx, pillX, pillY, pillW, pillH, 999);
      ctx.fill();

      if (isSelected) {
        ctx.strokeStyle = 'rgba(255, 255, 255, 0.72)';
        ctx.lineWidth = 1;
        ctx.stroke();
      }

      ctx.fillStyle = '#ffffff';
      ctx.fillText(badgeText, pillX + 8, pillY + pillH / 2 + 0.5);
    }
    ctx.restore();
  }

  // Loop overlay decoupled 60 FPS (tetap halus saat inference worker berjalan 2-15 FPS)
  $effect(() => {
    const canvas = overlayCanvas;
    const width = containerW;
    const height = containerH;
    const currentResult = result;
    const currentSelected = selectedTrackId;

    if (!canvas || width <= 0 || height <= 0) return;

    const dpr = Math.min(window.devicePixelRatio || 1, 2);
    const pixelW = Math.max(1, Math.round(width * dpr));
    const pixelH = Math.max(1, Math.round(height * dpr));
    if (canvas.width !== pixelW || canvas.height !== pixelH) {
      canvas.width = pixelW;
      canvas.height = pixelH;
    }

    const ctx = canvas.getContext('2d');
    if (!ctx) return;

    if (!currentResult) {
      ctx.setTransform(dpr, 0, 0, dpr, 0, 0);
      ctx.clearRect(0, 0, width, height);
      return;
    }

    // Mode gambar statis: cukup 1 kali render presisi tanpa memutar rAF terus-menerus
    if (mode === 'image') {
      ctx.setTransform(dpr, 0, 0, dpr, 0, 0);
      const directMap = new Map<number, BBox>(
        currentResult.persons.map((p) => [p.trackId, p.bbox])
      );
      drawOverlayFrame(ctx, width, height, currentResult, directMap, currentSelected);
      return;
    }

    let rafId = 0;
    let lastTs = performance.now();

    const tick = (now: number) => {
      const dt = now - lastTs;
      lastTs = now;

      ctx.setTransform(dpr, 0, 0, dpr, 0, 0);
      const smoothed = interpolator.step(dt);
      drawOverlayFrame(ctx, width, height, currentResult, smoothed, currentSelected);
      rafId = requestAnimationFrame(tick);
    };

    rafId = requestAnimationFrame(tick);
    return () => {
      cancelAnimationFrame(rafId);
    };
  });

  let hasVisualMedia = $derived(
    (mode === 'webcam' && isRunning) ||
      (mode === 'image' && Boolean(imageSrc)) ||
      (mode === 'video' && Boolean(videoSrc))
  );
</script>

<div class="stage-tile">
  <!-- Header HUD gelap di atas panggung kamera -->
  <div class="stage-hud-top">
    <div class="hud-left">
      <span class={['live-badge', { active: isRunning }]}>
        <span class="live-dot" aria-hidden="true"></span>
        <span>
          {#if !engineReady}
            Memuat AI {engineProgress}%
          {:else if isRunning}
            {mode === 'webcam' ? 'LIVE WEBCAM' : 'ANALISIS VIDEO'}
          {:else if mode === 'image' && result}
            GAMBAR DIANALISIS
          {:else}
            SIAGA
          {/if}
        </span>
      </span>

      {#if result}
        <span class="hud-chip">
          {result.timing.fps.toFixed(1)} FPS · {result.timing.totalMs.toFixed(0)} ms
        </span>
        <span class="hud-chip">
          {result.persons.length} subjek
        </span>
      {/if}
    </div>

    <div class="hud-right">
      <button
        type="button"
        class="btn-icon-circular capture-btn"
        onclick={onCaptureManual}
        disabled={!canCapture}
        title="Capture Manual ke Riwayat Deteksi"
        aria-label="Capture Manual ke Riwayat Deteksi"
      >
        <Camera size={19} strokeWidth={2} />
      </button>
    </div>
  </div>

  <!-- Bingkai media hitam murni (#000000) dengan 1-satunya product shadow di DESIGN.md -->
  <div class="media-frame" bind:this={frameBoxEl}>
    {#if mode === 'webcam' || mode === 'video'}
      <video
        bind:this={videoEl}
        src={mode === 'video' ? (videoSrc ?? undefined) : undefined}
        class={['media-element', { hidden: !hasVisualMedia }]}
        autoplay={mode === 'webcam'}
        playsinline
        muted
        controls={mode === 'video' && Boolean(videoSrc)}
        onended={onVideoEnded}
      ></video>
    {:else if imageSrc}
      <img
        bind:this={imageEl}
        src={imageSrc}
        alt="Pratinjau gambar pemeriksaan etika berpakaian"
        class="media-element"
        onload={onImageLoaded}
      />
    {/if}

    <!-- Overlay Canvas 60 FPS presisi object-fit: contain -->
    <canvas bind:this={overlayCanvas} class="overlay-canvas" aria-hidden="true"></canvas>

    {#if !hasVisualMedia}
      <div class="stage-placeholder">
        <div class="placeholder-icon" aria-hidden="true">
          {#if mode === 'webcam'}
            <Video size={28} strokeWidth={1.7} />
          {:else if mode === 'image'}
            <ImageIcon size={28} strokeWidth={1.7} />
          {:else}
            <Film size={28} strokeWidth={1.7} />
          {/if}
        </div>
        <h3 class="placeholder-title">
          {#if mode === 'webcam'}
            Kamera Siap Diaktifkan
          {:else if mode === 'image'}
            Pilih Foto Mahasiswa untuk Diperiksa
          {:else}
            Unggah Video untuk Analisis Real-Time
          {/if}
        </h3>
        <p class="placeholder-desc">
          {#if statusMessage}
            {statusMessage}
          {:else if mode === 'webcam'}
            Tekan <strong>Mulai Deteksi</strong> pada bilah kontrol. Posisikan tubuh penuh pada
            jarak 1–3 meter dengan pencahayaan memadai.
          {:else if mode === 'image'}
            Mendukung JPG, PNG, atau WebP. Sistem akan menjalankan Stage 0–3 penuh (YOLOv12 +
            EfficientNetV2-S) secara lokal di browser.
          {:else}
            Mendukung MP4 atau WebM. Bounding box dihaluskan pada 60 FPS di atas pemutaran video
            native.
          {/if}
        </p>
      </div>
    {/if}
  </div>
</div>

<style>
  .stage-tile {
    background-color: var(--color-surface-tile-1);
    border-radius: var(--rounded-lg);
    padding: 16px;
    display: flex;
    flex-direction: column;
    gap: 12px;
    color: var(--color-body-on-dark);
  }

  .stage-hud-top {
    display: flex;
    align-items: center;
    justify-content: space-between;
    gap: var(--space-sm);
    flex-wrap: wrap;
  }

  .hud-left,
  .hud-right {
    display: flex;
    align-items: center;
    gap: 8px;
    flex-wrap: wrap;
  }

  .live-badge {
    display: inline-flex;
    align-items: center;
    gap: 7px;
    padding: 5px 12px;
    border-radius: var(--rounded-pill);
    background-color: var(--color-surface-tile-3);
    border: 1px solid var(--border-on-dark);
    font-size: 12px;
    font-weight: 600;
    letter-spacing: 0.02em;
    color: var(--color-body-muted);
  }

  .live-badge.active {
    background-color: var(--color-primary);
    border-color: var(--color-primary);
    color: var(--color-on-primary);
  }

  .live-dot {
    width: 7px;
    height: 7px;
    border-radius: var(--rounded-full);
    background-color: currentColor;
  }

  .hud-chip {
    display: inline-flex;
    align-items: center;
    padding: 5px 11px;
    border-radius: var(--rounded-pill);
    background-color: var(--color-surface-tile-2);
    border: 1px solid var(--border-on-dark);
    font-size: 12px;
    font-weight: 400;
    color: var(--color-body-on-dark);
    font-variant-numeric: tabular-nums;
  }

  .capture-btn {
    width: 38px;
    height: 38px;
  }

  .media-frame {
    position: relative;
    width: 100%;
    aspect-ratio: 16 / 10;
    min-height: 320px;
    max-height: 620px;
    background-color: var(--color-surface-black);
    border-radius: var(--rounded-md);
    overflow: hidden;
    box-shadow: var(--shadow-product);
    display: flex;
    align-items: center;
    justify-content: center;
  }

  .media-element {
    width: 100%;
    height: 100%;
    object-fit: contain;
    display: block;
    background-color: var(--color-surface-black);
  }

  .media-element.hidden {
    opacity: 0;
    pointer-events: none;
  }

  .overlay-canvas {
    position: absolute;
    inset: 0;
    width: 100%;
    height: 100%;
    pointer-events: none;
  }

  .stage-placeholder {
    position: absolute;
    inset: 0;
    padding: var(--space-xl);
    display: flex;
    flex-direction: column;
    align-items: center;
    justify-content: center;
    text-align: center;
    gap: 10px;
    background-color: rgba(0, 0, 0, 0.72);
  }

  .placeholder-icon {
    width: 56px;
    height: 56px;
    border-radius: var(--rounded-full);
    background-color: var(--color-surface-tile-2);
    border: 1px solid var(--border-on-dark);
    color: var(--color-primary-on-dark);
    display: inline-flex;
    align-items: center;
    justify-content: center;
  }

  .placeholder-title {
    margin: 2px 0 0;
    font-family: var(--font-display);
    font-size: 20px;
    font-weight: 600;
    line-height: 1.2;
    letter-spacing: -0.25px;
    color: var(--color-on-dark);
  }

  .placeholder-desc {
    margin: 0;
    max-width: 440px;
    font-size: 14px;
    line-height: 1.45;
    letter-spacing: -0.18px;
    color: var(--color-body-muted);
  }

  @media (max-width: 640px) {
    .stage-tile {
      padding: 12px;
    }

    .media-frame {
      min-height: 240px;
      aspect-ratio: 4 / 3;
    }
  }
</style>
