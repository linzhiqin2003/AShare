export type ReportKind = 'factor' | 'compare' | 'backtest'

export interface ReportAlert {
  level: 'warn' | 'info'
  title: string
  detail: string
}

export interface ReportItem {
  id: string
  kind: ReportKind
  title: string
  subtitle: string
  created_at: string
  expression: string | null
  entries: string[]
  tags: string[]
  metrics: Record<string, number | string | null | undefined>
  alerts: ReportAlert[]
  has_html: boolean
  has_png: boolean
  has_data: boolean
  html_bytes?: number
  png_bytes?: number
}

export interface ReportListResponse {
  items: ReportItem[]
  total: number
  counts: Record<ReportKind | 'all', number>
}

export const REPORT_KINDS: ReadonlyArray<{ id: ReportKind | 'all'; label: string }> = [
  { id: 'all', label: '全部' },
  { id: 'factor', label: '因子' },
  { id: 'compare', label: '对比' },
  { id: 'backtest', label: '回测' },
]

export function kindLabel(kind: ReportKind): string {
  if (kind === 'factor') return '因子'
  if (kind === 'compare') return '对比'
  return '回测'
}

export function reportIdFromHash(hash: string): string | null {
  const query = hash.split('?')[1]
  if (!query) return null
  const id = new URLSearchParams(query).get('id')
  return id && /^[A-Za-z0-9][A-Za-z0-9._-]{0,79}$/.test(id) && !id.includes('..') ? id : null
}

export function headlineMetric(item: ReportItem): { label: string; value: string; tone: 'up' | 'down' | 'muted' } {
  const m = item.metrics ?? {}
  const sharpe = typeof m.sharpe === 'number' && Number.isFinite(m.sharpe) ? m.sharpe : null
  if (sharpe !== null) {
    const label = item.kind === 'compare' ? '组合夏普' : '夏普'
    return {
      label,
      value: sharpe.toFixed(2),
      tone: sharpe > 0 ? 'up' : sharpe < 0 ? 'down' : 'muted',
    }
  }
  const annual =
    typeof m.annual_return === 'number' && Number.isFinite(m.annual_return)
      ? m.annual_return
      : typeof m.return === 'number' && Number.isFinite(m.return)
        ? m.return
        : null
  if (annual !== null) {
    return {
      label: '年化',
      value: `${annual >= 0 ? '+' : ''}${(annual * 100).toFixed(1)}%`,
      tone: annual > 0 ? 'up' : annual < 0 ? 'down' : 'muted',
    }
  }
  return { label: '', value: '—', tone: 'muted' }
}

export function formatStamp(iso: string | null | undefined): string {
  if (!iso) return '—'
  const match = iso.match(/^(\d{4}-\d{2}-\d{2})T(\d{2}:\d{2})/)
  return match ? `${match[1]} ${match[2]}` : iso.slice(0, 16)
}
