<script lang="ts">
  import { AlertTriangle, Check, CheckCircle2, Clock, Minus, ShieldAlert, User } from 'lucide-svelte';

  import { ATTIRE_CLASSES, DEFAULT_FUSION_CONFIG } from '$lib/cv/config.js';
  import type { AttributeClassName, ComplianceStatus } from '$lib/cv/types.js';
  import type { PersonFrameAnalysis, WorkerFrameResult } from '$lib/worker/protocol.js';
  import { engineStore } from '$lib/stores/engine.svelte.js';

  interface Props {
    result: WorkerFrameResult | null;
    selectedTrackId: number | null;
    onSelectTrack: (trackId: number | null) => void;
  }

  let { result, selectedTrackId, onSelectTrack }: Props = $props();

  let persons = $derived(result?.persons ?? []);

  let activePerson = $derived.by<PersonFrameAnalysis | null>(() => {
    if (persons.length === 0) return null;
    if (selectedTrackId !== null) {
      const found = persons.find((p) => p.trackId === selectedTrackId);
      if (found) return found;
    }
    return persons[0] ?? null;
  });

  // Item checklist 6 atribut YOLOv12 (precomputed untuk Svelte 5 tanpa {@const})
  let attributeItems = $derived.by(() => {
    const bestConf: Record<string, number> = {};
    if (activePerson) {
      for (const det of activePerson.attributes) {
        const prev = bestConf[det.className] ?? 0;
        if (det.confidence > prev) {
          bestConf[det.className] = det.confidence;
        }
      }
    }
    return ATTIRE_CLASSES.map((cls) => {
      const conf = bestConf[cls.name];
      const isDetected = conf !== undefined;
      const isViolation = cls.role === 'violation';
      return {
        id: cls.id,
        name: cls.name,
        displayName: cls.displayName,
        roleLabel: roleBadge(cls.name),
        confPct: isDetected ? Math.round(conf * 100) : 0,
        isDetected,
        isViolation,
      };
    });
  });

  let probSesuaiPct = $derived(
    activePerson && activePerson.probSesuai !== null
      ? Math.round(activePerson.probSesuai * 1000) / 10
      : null
  );
  let probTidakPct = $derived(
    activePerson && activePerson.probTidakSesuai !== null
      ? Math.round(activePerson.probTidakSesuai * 1000) / 10
      : null
  );

  function statusClass(status: ComplianceStatus | null): string {
    if (status === 'SESUAI') return 'status-sesuai';
    if (status === 'TIDAK SESUAI') return 'status-tidak';
    return 'status-incomplete';
  }

  function handleTrackSelect(event: Event): void {
    const target = event.currentTarget as HTMLSelectElement;
    const raw = target.value;
    onSelectTrack(raw ? Number(raw) : null);
  }

  function roleBadge(name: AttributeClassName): string {
    if (name === 'kaos_oblong' || name === 'sandal') return 'Pelanggaran';
    return 'Wajib';
  }
</script>

<aside class="inspector-stack" aria-label="Inspector Evaluasi Real-Time">
  <!-- Card 1: Status Akhir & Pemilih Mahasiswa -->
  <section class="utility-card inspector-card">
    <div class="card-top">
      <h2 class="card-heading">Evaluasi Kepatuhan</h2>
      {#if persons.length > 0}
        <label class="track-select-wrap">
          <User size={13} strokeWidth={2} />
          <select
            class="track-select"
            aria-label="Pilih mahasiswa yang diinspeksi"
            value={activePerson ? String(activePerson.trackId) : ''}
            onchange={handleTrackSelect}
          >
            {#each persons as p (p.trackId)}
              <option value={String(p.trackId)}>
                Mahasiswa #{p.trackId} ({p.status})
              </option>
            {/each}
          </select>
        </label>
      {:else}
        <span class="meta-pill">0 subjek</span>
      {/if}
    </div>

    {#if activePerson}
      <div class={['verdict-banner', statusClass(activePerson.status)]}>
        <div class="verdict-head">
          <span class="verdict-icon" aria-hidden="true">
            {#if activePerson.status === 'SESUAI'}
              <CheckCircle2 size={20} strokeWidth={2} />
            {:else if activePerson.status === 'TIDAK SESUAI'}
              <ShieldAlert size={20} strokeWidth={2} />
            {:else}
              <AlertTriangle size={20} strokeWidth={2} />
            {/if}
          </span>
          <strong class="verdict-label">{activePerson.status}</strong>
        </div>

        <div class="verdict-meta">
          <span class="verdict-chip">
            {activePerson.fullBodyVisible ? 'Tubuh Utuh' : 'Terpotong Tepi Bawah'}
          </span>
          {#if activePerson.predicted}
            <span class="verdict-chip">Prediksi Tracker</span>
          {/if}
        </div>
      </div>

      <p class="reason-text">{activePerson.reason}</p>
    {:else}
      <div class="empty-verdict">
        <strong>Menunggu Deteksi Subjek</strong>
        <p>
          Aktifkan webcam atau unggah gambar/video untuk melihat status evaluasi mahasiswa secara
          real-time.
        </p>
      </div>
    {/if}
  </section>

  <!-- Card 2: Probabilitas EfficientNetV2-S -->
  <section class="utility-card inspector-card">
    <div class="card-top">
      <h2 class="card-heading">Probabilitas EfficientNetV2-S</h2>
      <span class="meta-pill">Veto τ={DEFAULT_FUSION_CONFIG.classifierVetoThreshold.toFixed(2)}</span>
    </div>

    {#if probSesuaiPct !== null && probTidakPct !== null}
      <div class="prob-rows">
        <div class="prob-item">
          <div class="prob-labels">
            <span>Sesuai</span>
            <strong class="mono accent">{probSesuaiPct.toFixed(1)}%</strong>
          </div>
          <div class="prob-track">
            <div class="prob-fill primary" style="width: {probSesuaiPct}%"></div>
          </div>
        </div>

        <div class="prob-item">
          <div class="prob-labels">
            <span>Tidak Sesuai</span>
            <strong class="mono">{probTidakPct.toFixed(1)}%</strong>
          </div>
          <div class="prob-track">
            <div class="prob-fill dark" style="width: {probTidakPct}%"></div>
          </div>
        </div>
      </div>
    {:else}
      <p class="muted-note">Belum ada skor probabilitas Stage 2 untuk subjek aktif.</p>
    {/if}
  </section>

  <!-- Card 3: Checklist 6 Atribut YOLOv12 (Grid 2x3) -->
  <section class="utility-card inspector-card">
    <div class="card-top">
      <h2 class="card-heading">6 Atribut YOLOv12</h2>
      {#if result}
        <span class="meta-pill">Conf ≥ {result.activeConf.toFixed(2)}</span>
      {/if}
    </div>

    <div class="attr-grid">
      {#each attributeItems as item (item.id)}
        <div
          class={[
            'attr-tile',
            {
              detected: item.isDetected && !item.isViolation,
              violated: item.isDetected && item.isViolation,
            },
          ]}
        >
          <div class="attr-top">
            <span class="attr-name">{item.displayName}</span>
            <span class="attr-state-icon" aria-hidden="true">
              {#if item.isDetected && item.isViolation}
                <AlertTriangle size={13} strokeWidth={2.2} />
              {:else if item.isDetected}
                <Check size={13} strokeWidth={2.4} />
              {:else}
                <Minus size={13} strokeWidth={2} />
              {/if}
            </span>
          </div>

          <div class="attr-bottom">
            <span class="attr-role">{item.roleLabel}</span>
            <strong class="attr-conf mono">
              {item.isDetected ? `${item.confPct}%` : '—'}
            </strong>
          </div>

          <div class="attr-bar-track" aria-hidden="true">
            <div
              class={['attr-bar-fill', { violation: item.isViolation }]}
              style="width: {item.confPct}%"
            ></div>
          </div>
        </div>
      {/each}
    </div>
  </section>

  <!-- Card 4: Breakdown Timing per Stage -->
  <section class="utility-card inspector-card">
    <div class="card-top">
      <h2 class="card-heading">
        <Clock size={15} strokeWidth={2} />
        <span>Latensi Pipeline</span>
      </h2>
      {#if result}
        <span class="meta-pill accent">{result.timing.totalMs.toFixed(0)} ms</span>
      {/if}
    </div>

    {#if result}
      <div class="timing-grid">
        <div class="timing-cell">
          <span class="timing-label">Person (S0)</span>
          <strong class="timing-val mono">{result.timing.personMs.toFixed(1)} ms</strong>
        </div>
        <div class="timing-cell">
          <span class="timing-label">Atribut (S1)</span>
          <strong class="timing-val mono">{result.timing.attributeMs.toFixed(1)} ms</strong>
        </div>
        <div class="timing-cell">
          <span class="timing-label">EffNet (S2)</span>
          <strong class="timing-val mono">{result.timing.classifierMs.toFixed(1)} ms</strong>
        </div>
        <div class="timing-cell">
          <span class="timing-label">Fusion (S3)</span>
          <strong class="timing-val mono">{result.timing.fusionMs.toFixed(2)} ms</strong>
        </div>
      </div>

      <div class="timing-footer">
        <span>{result.timing.stage0Skipped ? 'S0 Skip (Tracker)' : 'S0 Aktif'}</span>
        <span>·</span>
        <span>S1: {result.timing.stage1CropsRun} crop</span>
        <span>·</span>
        <span>S2: {result.timing.stage2CropsRun} crop</span>
        <span>·</span>
        <span>Drop: {engineStore.droppedFrames}</span>
      </div>
    {:else}
      <p class="muted-note">Person · Atribut · EffNet · Fusion akan muncul saat deteksi berjalan.</p>
    {/if}
  </section>
</aside>

<style>
  .inspector-stack {
    display: flex;
    flex-direction: column;
    gap: 14px;
    min-width: 0;
  }

  .inspector-card {
    padding: 16px 18px;
    display: flex;
    flex-direction: column;
    gap: 12px;
  }

  .card-top {
    display: flex;
    align-items: center;
    justify-content: space-between;
    gap: 8px;
    flex-wrap: wrap;
  }

  .card-heading {
    margin: 0;
    font-family: var(--font-display);
    font-size: 15px;
    font-weight: 600;
    line-height: 1.25;
    letter-spacing: -0.2px;
    color: var(--color-ink);
    display: inline-flex;
    align-items: center;
    gap: 6px;
  }

  .track-select-wrap {
    display: inline-flex;
    align-items: center;
    gap: 6px;
    padding: 4px 10px;
    border-radius: var(--rounded-pill);
    background-color: var(--color-canvas-parchment);
    border: 1px solid var(--color-hairline);
    color: var(--color-ink);
  }

  .track-select {
    border: 0;
    background: transparent;
    font-family: var(--font-text);
    font-size: 12px;
    font-weight: 600;
    color: var(--color-ink);
    cursor: pointer;
  }

  .verdict-banner {
    border-radius: var(--rounded-md);
    padding: 13px 14px;
    display: flex;
    flex-direction: column;
    gap: 8px;
  }

  .verdict-banner.status-sesuai {
    background-color: var(--color-primary);
    color: var(--color-on-primary);
  }

  .verdict-banner.status-tidak {
    background-color: var(--color-ink);
    color: var(--color-on-dark);
  }

  .verdict-banner.status-incomplete {
    background-color: var(--color-canvas-parchment);
    border: 1px solid var(--color-hairline);
    color: var(--color-ink);
  }

  .verdict-head {
    display: flex;
    align-items: center;
    gap: 8px;
  }

  .verdict-icon {
    display: inline-flex;
  }

  .verdict-label {
    font-family: var(--font-display);
    font-size: 18px;
    font-weight: 600;
    letter-spacing: -0.25px;
  }

  .verdict-meta {
    display: flex;
    align-items: center;
    gap: 6px;
    flex-wrap: wrap;
  }

  .verdict-chip {
    font-size: 11px;
    font-weight: 600;
    padding: 3px 8px;
    border-radius: var(--rounded-pill);
    background-color: rgba(255, 255, 255, 0.16);
  }

  .verdict-banner.status-incomplete .verdict-chip {
    background-color: var(--color-canvas);
    border: 1px solid var(--color-hairline);
    color: var(--color-ink-muted-80);
  }

  .reason-text {
    margin: 0;
    font-size: 13px;
    line-height: 1.44;
    letter-spacing: -0.16px;
    color: var(--color-ink-muted-80);
  }

  .empty-verdict {
    padding: 14px;
    border-radius: var(--rounded-md);
    background-color: var(--color-surface-pearl);
    border: 1px solid var(--color-divider-soft);
    display: flex;
    flex-direction: column;
    gap: 4px;
  }

  .empty-verdict strong {
    font-size: 14px;
    font-weight: 600;
    color: var(--color-ink);
  }

  .empty-verdict p {
    margin: 0;
    font-size: 12px;
    line-height: 1.4;
    color: var(--color-ink-muted-48);
  }

  /* Probabilities */
  .prob-rows {
    display: flex;
    flex-direction: column;
    gap: 10px;
  }

  .prob-item {
    display: flex;
    flex-direction: column;
    gap: 5px;
  }

  .prob-labels {
    display: flex;
    align-items: center;
    justify-content: space-between;
    font-size: 13px;
    color: var(--color-ink-muted-80);
  }

  .mono {
    font-variant-numeric: tabular-nums;
  }

  .accent {
    color: var(--color-primary);
  }

  .prob-track {
    height: 7px;
    border-radius: var(--rounded-pill);
    background-color: var(--color-canvas-parchment);
    overflow: hidden;
  }

  .prob-fill {
    height: 100%;
    border-radius: var(--rounded-pill);
    transition: width 0.2s ease;
  }

  .prob-fill.primary {
    background-color: var(--color-primary);
  }

  .prob-fill.dark {
    background-color: var(--color-ink);
  }

  /* Checklist 2x3 */
  .attr-grid {
    display: grid;
    grid-template-columns: repeat(2, minmax(0, 1fr));
    gap: 8px;
  }

  .attr-tile {
    padding: 10px;
    border-radius: var(--rounded-sm);
    background-color: var(--color-surface-pearl);
    border: 1px solid var(--color-divider-soft);
    display: flex;
    flex-direction: column;
    gap: 6px;
  }

  .attr-tile.detected {
    background-color: var(--color-canvas);
    border-color: var(--color-primary);
  }

  .attr-tile.violated {
    background-color: var(--color-ink);
    border-color: var(--color-ink);
    color: var(--color-on-dark);
  }

  .attr-top {
    display: flex;
    align-items: flex-start;
    justify-content: space-between;
    gap: 4px;
  }

  .attr-name {
    font-size: 12px;
    font-weight: 600;
    line-height: 1.25;
    letter-spacing: -0.14px;
  }

  .attr-state-icon {
    display: inline-flex;
    color: var(--color-ink-muted-48);
    flex-shrink: 0;
  }

  .attr-tile.detected .attr-state-icon {
    color: var(--color-primary);
  }

  .attr-tile.violated .attr-state-icon {
    color: var(--color-on-dark);
  }

  .attr-bottom {
    display: flex;
    align-items: center;
    justify-content: space-between;
    font-size: 11px;
  }

  .attr-role {
    color: var(--color-ink-muted-48);
  }

  .attr-tile.violated .attr-role {
    color: var(--color-body-muted);
  }

  .attr-conf {
    font-weight: 600;
  }

  .attr-bar-track {
    height: 4px;
    border-radius: var(--rounded-pill);
    background-color: var(--color-hairline);
    overflow: hidden;
  }

  .attr-tile.violated .attr-bar-track {
    background-color: rgba(255, 255, 255, 0.22);
  }

  .attr-bar-fill {
    height: 100%;
    border-radius: var(--rounded-pill);
    background-color: var(--color-primary);
    transition: width 0.2s ease;
  }

  .attr-bar-fill.violation {
    background-color: var(--color-on-dark);
  }

  /* Timing */
  .timing-grid {
    display: grid;
    grid-template-columns: repeat(2, minmax(0, 1fr));
    gap: 8px;
  }

  .timing-cell {
    padding: 8px 10px;
    border-radius: var(--rounded-sm);
    background-color: var(--color-canvas-parchment);
    display: flex;
    flex-direction: column;
    gap: 2px;
  }

  .timing-label {
    font-size: 11px;
    color: var(--color-ink-muted-48);
  }

  .timing-val {
    font-size: 13px;
    font-weight: 600;
    color: var(--color-ink);
  }

  .timing-footer {
    display: flex;
    align-items: center;
    gap: 6px;
    flex-wrap: wrap;
    font-size: 11px;
    color: var(--color-ink-muted-48);
    font-variant-numeric: tabular-nums;
  }

  .muted-note {
    margin: 0;
    font-size: 12px;
    line-height: 1.4;
    color: var(--color-ink-muted-48);
  }
</style>
