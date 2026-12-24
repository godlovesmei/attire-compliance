<script lang="ts">
  import '@fontsource-variable/inter';
  import '$lib/styles/tokens.css';
  import '$lib/styles/components.css';

  import { onMount } from 'svelte';
  import { page } from '$app/state';
  import { X } from 'lucide-svelte';

  import Sidebar from '$lib/components/Sidebar.svelte';
  import { engineStore } from '$lib/stores/engine.svelte.js';

  let { children } = $props();

  let sidebarCollapsed = $state(false);
  let mobileMenuOpen = $state(false);

  onMount(() => {
    // Inisialisasi Web Worker & sesi ONNX tepat 1 kali di root layout
    engineStore.initOnce();
  });

  // Pastikan stream kamera dilepas bersih setiap kali pengguna meninggalkan /monitoring
  $effect(() => {
    const path = page.url.pathname;
    if (!path.startsWith('/monitoring') && engineStore.cameraActive) {
      engineStore.releaseCameraStream();
    }
  });
</script>

<div class="app-shell">
  <Sidebar
    collapsed={sidebarCollapsed}
    mobileOpen={mobileMenuOpen}
    onToggleCollapse={() => (sidebarCollapsed = !sidebarCollapsed)}
    onOpenMobile={() => (mobileMenuOpen = true)}
    onCloseMobile={() => (mobileMenuOpen = false)}
  />

  <main class="app-content">
    {@render children()}
  </main>
</div>

{#if engineStore.fallbackNotice}
  <div class="toast-banner" role="status" aria-live="polite">
    <span>{engineStore.fallbackNotice}</span>
    <button
      type="button"
      class="toast-close"
      aria-label="Tutup pemberitahuan"
      onclick={() => engineStore.dismissFallbackNotice()}
    >
      <X size={16} strokeWidth={2} />
    </button>
  </div>
{/if}

<style>
  .app-shell {
    min-height: 100vh;
    display: flex;
    background-color: var(--color-canvas-parchment);
  }

  .app-content {
    flex: 1 1 auto;
    min-width: 0;
    min-height: 100vh;
    display: flex;
    flex-direction: column;
  }

  .toast-close {
    border: 0;
    background: transparent;
    color: var(--color-ink-muted-80);
    cursor: pointer;
    padding: 2px;
    display: inline-flex;
    flex-shrink: 0;
  }

  @media (max-width: 833px) {
    .app-shell {
      flex-direction: column;
    }

    .app-content {
      min-height: calc(100vh - 52px);
    }
  }
</style>
