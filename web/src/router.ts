import { onMounted, onUnmounted, shallowRef } from 'vue'

// 顶栏页面与 hash 路由：`#/reports`、`#/library`、`#/data`、`#/paper` 直达，刷新停在当前页，前进后退可用。
// 2026-12-19 Web 平台收敛为面向 CLI 产物的轻量报告查看器：默认落到「报告」页，
// 旧的 `#/research` 与 `#/backtest`（含因子库「送去回测」`#/backtest?entry=`）仍保留直达兼容。
export const PAGES = [
  { id: 'reports', label: '报告' },
  { id: 'library', label: '因子库' },
  { id: 'data', label: '数据' },
  { id: 'paper', label: '模拟盘' },
] as const
export type Page = (typeof PAGES)[number]['id'] | 'research' | 'cb' | 'settings'
const KNOWN = new Set<string>([...PAGES.map(p => p.id), 'research', 'cb', 'settings'])

export function pageFromHash(hash: string): Page {
  const name = hash.replace(/^#\/?/, '').split(/[/?]/)[0]
  if (name === 'backtest') return 'research'
  return (KNOWN.has(name) ? name : 'reports') as Page
}

export function usePage() {
  const page = shallowRef<Page>(pageFromHash(location.hash))
  const sync = () => { page.value = pageFromHash(location.hash) }
  function navigate(value: Page) { if (pageFromHash(location.hash) !== value || !location.hash) location.hash = '/' + value }
  onMounted(() => window.addEventListener('hashchange', sync))
  onUnmounted(() => window.removeEventListener('hashchange', sync))
  return { page, navigate }
}
