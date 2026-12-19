import { flushPromises, mount } from '@vue/test-utils'
import { afterEach, describe, expect, it, vi } from 'vitest'
import ReportsPage from './ReportsPage.vue'
import { formatStamp, headlineMetric, reportIdFromHash, type ReportItem } from '../reports'

const SAMPLE: ReportItem[] = [
  {
    id: 'factor-20261219-130000-aa11bb',
    kind: 'factor',
    title: '换手波动率',
    subtitle: 'TOP1800 · 行业中性',
    created_at: '2026-12-19T13:00:00+08:00',
    expression: '-ts_std(turnover, 20)',
    entries: ['e1'],
    tags: [],
    metrics: { sharpe: 2.15, return: 0.19 },
    alerts: [{ level: 'warn', title: '换手偏高', detail: '示例' }],
    has_html: true,
    has_png: true,
    has_data: true,
  },
  {
    id: 'compare-20261219-125500-cc22dd',
    kind: 'compare',
    title: '双因子对比',
    subtitle: '2 个因子 · 样本内对比',
    created_at: '2026-12-19T12:55:00+08:00',
    expression: null,
    entries: ['e1', 'e2'],
    tags: [],
    metrics: { sharpe: 2.42, count: 2 },
    alerts: [],
    has_html: true,
    has_png: false,
    has_data: true,
  },
]

function mockServer(initial: ReportItem[]) {
  let rows = [...initial]
  const calls: Array<{ method: string; url: string }> = []
  vi.stubGlobal('fetch', vi.fn(async (url: string, init?: RequestInit) => {
    const method = init?.method ?? 'GET'
    calls.push({ method, url })
    if (method === 'DELETE' && url.startsWith('/api/reports/')) {
      const id = decodeURIComponent(url.slice('/api/reports/'.length))
      rows = rows.filter(item => item.id !== id)
      return new Response(JSON.stringify({ deleted: id }), { status: 200 })
    }
    if (url.startsWith('/api/reports')) {
      const params = new URLSearchParams(url.split('?')[1] ?? '')
      const kind = params.get('kind')
      const counts = {
        all: rows.length,
        factor: rows.filter(r => r.kind === 'factor').length,
        compare: rows.filter(r => r.kind === 'compare').length,
        backtest: rows.filter(r => r.kind === 'backtest').length,
      }
      const filtered = kind ? rows.filter(r => r.kind === kind) : rows
      return new Response(JSON.stringify({ items: filtered, total: filtered.length, counts }), { status: 200 })
    }
    return new Response(JSON.stringify({ message: '未找到' }), { status: 404 })
  }))
  return calls
}

afterEach(() => {
  vi.unstubAllGlobals()
  history.replaceState(null, '', '#/')
})

describe('报告纯函数', () => {
  it('解析深链编号并拒绝非法路径', () => {
    expect(reportIdFromHash('#/reports?id=factor-20261219-abc')).toBe('factor-20261219-abc')
    expect(reportIdFromHash('#/reports?id=../etc')).toBeNull()
    expect(reportIdFromHash('#/reports')).toBeNull()
  })

  it('格式化主指标与时间戳', () => {
    expect(headlineMetric(SAMPLE[0])).toEqual({ label: '夏普', value: '2.15', tone: 'up' })
    expect(headlineMetric(SAMPLE[1])).toEqual({ label: '组合夏普', value: '2.42', tone: 'up' })
    expect(formatStamp('2026-12-19T13:05:00+08:00')).toBe('2026-12-19 13:05')
  })
})

describe('ReportsPage 报告查看器', () => {
  it('空状态展示 CLI 生成指令，无报错', async () => {
    mockServer([])
    const wrapper = mount(ReportsPage)
    await flushPromises()
    expect(wrapper.text()).toContain('ashare report factor')
    expect(wrapper.text()).toContain('ashare report compare')
    expect(wrapper.find('iframe').exists()).toBe(false)
    wrapper.unmount()
  })

  it('默认加载首份交互报告，可切换静态图、筛选类型并删除报告', async () => {
    const calls = mockServer(SAMPLE)
    const wrapper = mount(ReportsPage)
    await flushPromises()

    const iframe = wrapper.find('iframe.report-frame')
    expect(iframe.exists()).toBe(true)
    expect(iframe.attributes('src')).toContain(`/api/reports/${SAMPLE[0].id}/html`)

    // 切换到静态图
    const pngBtn = wrapper.findAll('button.mode-btn').find(b => b.text().includes('静态图'))
    expect(pngBtn).toBeDefined()
    await pngBtn!.trigger('click')
    expect(wrapper.find('.png-stage img').attributes('src')).toContain(`/api/reports/${SAMPLE[0].id}/png`)

    // 选中无 PNG 的对比报告，自动回到 HTML 视图
    const rows = wrapper.findAll('button.report-row')
    expect(rows).toHaveLength(2)
    await rows[1].trigger('click')
    expect(wrapper.find('iframe.report-frame').attributes('src')).toContain(`/api/reports/${SAMPLE[1].id}/html`)
    expect(wrapper.findAll('button.mode-btn')).toHaveLength(0)

    // 按类型筛选
    const factorTab = wrapper.findAll('[role="tab"]').find(t => t.text().includes('因子'))!
    await factorTab.trigger('click')
    await flushPromises()
    expect(calls.some(c => c.url.includes('kind=factor'))).toBe(true)
    expect(wrapper.findAll('button.report-row')).toHaveLength(1)

    // 删除报告
    await wrapper.find('button[aria-label="删除此报告"]').trigger('click')
    await flushPromises()
    expect(calls.some(c => c.method === 'DELETE' && c.url.includes(SAMPLE[0].id))).toBe(true)
    wrapper.unmount()
  })
})
