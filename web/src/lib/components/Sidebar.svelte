<script lang="ts">
  import { page } from '$app/state';
  import {
    Activity,
    Info,
    LayoutDashboard,
    Menu,
    PanelLeftClose,
    PanelLeftOpen,
    Shirt,
    X,
  } from 'lucide-svelte';

  import { engineStore } from '$lib/stores/engine.svelte.js';

  interface Props {
    collapsed: boolean;
    mobileOpen: boolean;
    onToggleCollapse: () => void;
    onCloseMobile: () => void;
    onOpenMobile: () => void;
  }

  let { collapsed, mobileOpen, onToggleCollapse, onCloseMobile, onOpenMobile }: Props = $props();

  const navItems = [
    { href: '/dashboard', label: 'Dashboard', icon: LayoutDashboard },
    { href: '/monitoring', label: 'Live Monitoring', icon: Activity },
    { href: '/tentang', label: 'Tentang Sistem', icon: Info },
  ] as const;

  let currentPath = $derived(page.url.pathname);

  let statusCopy = $derived.by(() => {
    switch (engineStore.status) {
      case 'ready':
        return {
          title: 'Siap digunakan',
          hint: 'Deteksi aktif di perangkat',
          tooltip: 'Siap digunakan',
        };
      case 'loading':
        return {
          title: 'Memuat model…',
          hint: 'Disiapkan sekali di browser',
          tooltip: `Memuat model (${engineStore.overallProgress}%)`,
        };
      case 'error':
        return {
          title: 'Gagal memuat model',
          hint: 'Buka Live Monitoring untuk coba lagi',
          tooltip: 'Gagal memuat model',
        };
      default:
        return {
          title: 'Siap dimulai',
          hint: 'Model dimuat di Live Monitoring',
          tooltip: 'Model dimuat saat membuka Live Monitoring',
        };
    }
  });

  function isNavActive(href: string): boolean {
    return currentPath === href || currentPath.startsWith(`${href}/`);
  }
</script>

<!-- Mobile Top Bar (hanya muncul pada layar <= 833px) -->
<header class="mobile-bar">
  <button
    type="button"
    class="mobile-menu-btn"
    aria-label="Tampilkan menu"
    onclick={onOpenMobile}
  >
    <Menu size={20} strokeWidth={1.8} />
  </button>
  <div class="mobile-brand">
    <span class="mobile-brand-text">Sistem Deteksi Etika Berpakaian Mahasiswa</span>
    <span class="brand-icon-wrap" aria-hidden="true">
      <Shirt size={17} strokeWidth={1.9} />
    </span>
  </div>
</header>

{#if mobileOpen}
  <button
    type="button"
    class="drawer-backdrop"
    aria-label="Sembunyikan menu"
    onclick={onCloseMobile}
  ></button>
{/if}

<aside
  class={['sidebar', { collapsed, 'mobile-open': mobileOpen }]}
  aria-label="Navigasi Utama"
>
  <!-- Header: tulisan persis "Sistem Deteksi Etika Berpakaian Mahasiswa" + ikon pakaian di kanan + tombol collapse ikon minimalis -->
  <div class="sidebar-header">
    <a href="/dashboard" class="brand-link" onclick={onCloseMobile}>
      {#if !collapsed}
        <span class="brand-title">Sistem Deteksi Etika Berpakaian Mahasiswa</span>
      {/if}
      <span
        class="brand-icon-badge"
        aria-hidden="true"
        title="Sistem Deteksi Etika Berpakaian Mahasiswa"
      >
        <Shirt size={18} strokeWidth={1.9} />
      </span>
    </a>

    <button
      type="button"
      class="collapse-icon-btn"
      onclick={onToggleCollapse}
      aria-label={collapsed ? 'Tampilkan menu' : 'Sembunyikan menu'}
      title={collapsed ? 'Tampilkan menu' : 'Sembunyikan menu'}
    >
      {#if collapsed}
        <PanelLeftOpen size={17} strokeWidth={1.85} />
      {:else}
        <PanelLeftClose size={17} strokeWidth={1.85} />
      {/if}
    </button>

    <button
      type="button"
      class="mobile-close-btn"
      aria-label="Sembunyikan menu"
      onclick={onCloseMobile}
    >
      <X size={18} strokeWidth={2} />
    </button>
  </div>

  <!-- Daftar 3 Menu Utama -->
  <nav class="sidebar-nav" aria-label="Menu Sistem">
    {#each navItems as item (item.href)}
      <a
        href={item.href}
        class={['nav-item', { active: isNavActive(item.href) }]}
        aria-current={isNavActive(item.href) ? 'page' : undefined}
        title={collapsed ? item.label : undefined}
        onclick={onCloseMobile}
      >
        <span class="nav-icon" aria-hidden="true">
          <item.icon size={19} strokeWidth={isNavActive(item.href) ? 2.1 : 1.75} />
        </span>
        {#if !collapsed}
          <span class="nav-label">{item.label}</span>
        {/if}
      </a>
    {/each}
  </nav>

  <!-- Footer Status Sistem (bahasa manusiawi & ringkas) -->
  <div class="sidebar-footer">
    {#if !collapsed}
      <div class="status-card">
        <div class="status-top">
          <span class="status-title-row">
            <span
              class={[
                'status-dot',
                {
                  ready: engineStore.status === 'ready',
                  loading: engineStore.status === 'loading',
                  error: engineStore.status === 'error',
                },
              ]}
              aria-hidden="true"
            ></span>
            <span class="status-title">{statusCopy.title}</span>
          </span>

          {#if engineStore.status === 'loading'}
            <strong class="status-pct">{engineStore.overallProgress}%</strong>
          {/if}
        </div>

        {#if engineStore.status === 'loading'}
          <div class="progress-track">
            <div class="progress-fill" style="width: {engineStore.overallProgress}%"></div>
          </div>
        {/if}

        <p class={['status-hint', { 'error-text': engineStore.status === 'error' }]}>
          {statusCopy.hint}
        </p>
      </div>
    {:else}
      <div class="collapsed-status" title={statusCopy.tooltip} aria-label={statusCopy.tooltip}>
        <span
          class={[
            'status-dot',
            {
              ready: engineStore.status === 'ready',
              loading: engineStore.status === 'loading',
              error: engineStore.status === 'error',
            },
          ]}
        ></span>
      </div>
    {/if}
  </div>
</aside>

<style>
  .mobile-bar {
    display: none;
  }

  .drawer-backdrop {
    display: none;
  }

  .sidebar {
    position: sticky;
    top: 0;
    height: 100vh;
    width: var(--sidebar-width);
    flex: 0 0 var(--sidebar-width);
    background-color: var(--color-canvas);
    border-right: 1px solid var(--color-hairline);
    display: flex;
    flex-direction: column;
    transition: width 0.2s ease, flex-basis 0.2s ease;
    z-index: 50;
  }

  .sidebar.collapsed {
    width: var(--sidebar-collapsed-width);
    flex-basis: var(--sidebar-collapsed-width);
  }

  .sidebar-header {
    padding: 18px 12px 16px 16px;
    border-bottom: 1px solid var(--color-divider-soft);
    display: flex;
    align-items: center;
    justify-content: space-between;
    gap: 8px;
  }

  .sidebar.collapsed .sidebar-header {
    padding: 16px 12px 14px;
    flex-direction: column;
    justify-content: center;
    gap: 10px;
  }

  .brand-link {
    display: flex;
    align-items: center;
    gap: 9px;
    text-decoration: none;
    color: var(--color-ink);
    flex: 1 1 auto;
    min-width: 0;
  }

  .sidebar.collapsed .brand-link {
    flex: 0 0 auto;
    justify-content: center;
  }

  .brand-title {
    font-family: var(--font-display);
    font-size: 13.5px;
    font-weight: 600;
    line-height: 1.26;
    letter-spacing: -0.22px;
    color: var(--color-ink);
  }

  .brand-icon-badge {
    flex: 0 0 34px;
    width: 34px;
    height: 34px;
    border-radius: var(--rounded-md);
    background-color: var(--color-primary);
    color: var(--color-on-primary);
    display: inline-flex;
    align-items: center;
    justify-content: center;
  }

  .collapse-icon-btn {
    flex: 0 0 30px;
    width: 30px;
    height: 30px;
    border: 0;
    border-radius: var(--rounded-sm);
    background-color: transparent;
    color: var(--color-ink-muted-48);
    display: inline-flex;
    align-items: center;
    justify-content: center;
    cursor: pointer;
    transition: background-color 0.14s ease, color 0.14s ease, transform 0.12s ease;
  }

  .collapse-icon-btn:hover {
    background-color: var(--color-canvas-parchment);
    color: var(--color-ink);
  }

  .collapse-icon-btn:active {
    transform: scale(0.95);
  }

  .sidebar.collapsed .collapse-icon-btn {
    width: 34px;
    height: 34px;
  }

  .mobile-close-btn {
    display: none;
  }

  .sidebar-nav {
    flex: 1 1 auto;
    padding: 14px 12px;
    display: flex;
    flex-direction: column;
    gap: 6px;
    overflow-y: auto;
  }

  .nav-item {
    display: flex;
    align-items: center;
    gap: 12px;
    padding: 11px 14px;
    border-radius: var(--rounded-md);
    text-decoration: none;
    color: var(--color-ink-muted-80);
    font-size: 14px;
    font-weight: 400;
    line-height: 1.29;
    letter-spacing: -0.224px;
    transition: background-color 0.14s ease, color 0.14s ease, transform 0.12s ease;
  }

  .sidebar.collapsed .nav-item {
    justify-content: center;
    padding: 11px 0;
  }

  .nav-item:hover {
    background-color: var(--color-canvas-parchment);
    color: var(--color-ink);
  }

  .nav-item:active {
    transform: scale(0.97);
  }

  .nav-item.active {
    background-color: var(--color-primary);
    color: var(--color-on-primary);
    font-weight: 600;
  }

  .nav-icon {
    display: inline-flex;
    align-items: center;
    justify-content: center;
    flex-shrink: 0;
  }

  .nav-label {
    white-space: nowrap;
    overflow: hidden;
    text-overflow: ellipsis;
  }

  .sidebar-footer {
    padding: 12px 12px 16px;
    border-top: 1px solid var(--color-divider-soft);
    display: flex;
    flex-direction: column;
  }

  .status-card {
    background-color: var(--color-canvas-parchment);
    border-radius: var(--rounded-md);
    padding: 11px 12px;
    display: flex;
    flex-direction: column;
    gap: 6px;
  }

  .status-top {
    display: flex;
    align-items: center;
    justify-content: space-between;
    gap: var(--space-xs);
  }

  .status-title-row {
    display: inline-flex;
    align-items: center;
    gap: 8px;
    min-width: 0;
  }

  .status-title {
    font-size: 13px;
    font-weight: 600;
    letter-spacing: -0.16px;
    color: var(--color-ink);
  }

  .status-dot {
    width: 8px;
    height: 8px;
    border-radius: var(--rounded-full);
    background-color: var(--color-ink-muted-48);
    flex-shrink: 0;
  }

  .status-dot.ready {
    background-color: var(--color-primary);
  }

  .status-dot.loading {
    background-color: var(--color-primary-on-dark);
  }

  .status-dot.error {
    background-color: var(--color-ink);
  }

  .status-pct {
    font-size: 12px;
    font-weight: 600;
    color: var(--color-primary);
    font-variant-numeric: tabular-nums;
  }

  .progress-track {
    height: 5px;
    border-radius: var(--rounded-pill);
    background-color: var(--color-hairline);
    overflow: hidden;
  }

  .progress-fill {
    height: 100%;
    border-radius: var(--rounded-pill);
    background-color: var(--color-primary);
    transition: width 0.2s ease;
  }

  .status-hint {
    margin: 0;
    font-size: 12px;
    font-weight: 400;
    line-height: 1.32;
    letter-spacing: -0.12px;
    color: var(--color-ink-muted-48);
  }

  .status-hint.error-text {
    color: var(--color-ink);
    font-weight: 600;
  }

  .collapsed-status {
    display: flex;
    justify-content: center;
    padding: 8px 0;
  }

  @media (max-width: 833px) {
    .mobile-bar {
      position: sticky;
      top: 0;
      z-index: 45;
      height: 52px;
      padding: 0 var(--space-md);
      background-color: var(--surface-frosted);
      backdrop-filter: saturate(180%) blur(20px);
      -webkit-backdrop-filter: saturate(180%) blur(20px);
      border-bottom: 1px solid var(--border-frosted);
      display: flex;
      align-items: center;
      gap: var(--space-sm);
    }

    .mobile-menu-btn {
      width: 38px;
      height: 38px;
      border: 1px solid var(--color-hairline);
      border-radius: var(--rounded-sm);
      background-color: var(--color-canvas);
      color: var(--color-ink);
      display: inline-flex;
      align-items: center;
      justify-content: center;
      cursor: pointer;
    }

    .mobile-brand {
      display: flex;
      align-items: center;
      gap: 8px;
      min-width: 0;
    }

    .mobile-brand-text {
      font-family: var(--font-display);
      font-size: 14px;
      font-weight: 600;
      letter-spacing: -0.2px;
      white-space: nowrap;
      overflow: hidden;
      text-overflow: ellipsis;
    }

    .brand-icon-wrap {
      width: 28px;
      height: 28px;
      border-radius: var(--rounded-sm);
      background-color: var(--color-primary);
      color: var(--color-on-primary);
      display: inline-flex;
      align-items: center;
      justify-content: center;
      flex-shrink: 0;
    }

    .drawer-backdrop {
      display: block;
      position: fixed;
      inset: 0;
      border: 0;
      background-color: rgba(0, 0, 0, 0.36);
      z-index: 55;
    }

    .sidebar {
      position: fixed;
      top: 0;
      left: 0;
      width: var(--sidebar-width);
      transform: translateX(-100%);
      transition: transform 0.22s ease;
      z-index: 60;
    }

    .sidebar.mobile-open {
      transform: translateX(0);
    }

    .sidebar.collapsed {
      width: var(--sidebar-width);
    }

    .sidebar.collapsed .sidebar-header {
      flex-direction: row;
      justify-content: space-between;
      padding: 18px 12px 16px 16px;
    }

    .collapse-icon-btn {
      display: none;
    }

    .mobile-close-btn {
      display: inline-flex;
      align-items: center;
      justify-content: center;
      width: 32px;
      height: 32px;
      border: 1px solid var(--color-hairline);
      border-radius: var(--rounded-sm);
      background-color: var(--color-surface-pearl);
      color: var(--color-ink);
      cursor: pointer;
      flex-shrink: 0;
    }
  }
</style>
