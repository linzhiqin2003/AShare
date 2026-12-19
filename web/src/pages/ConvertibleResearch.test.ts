import { mount, flushPromises } from '@vue/test-utils'
import { afterEach, describe, expect, it, vi } from 'vitest'
import { pageFromHash } from '../router'
import ConvertibleResearch from './ConvertibleResearch.vue'

const catalog = {
  defaults: {
    start:'20200102', end:'20241231', groups:2, neutralize:[], rebalance:'week',
    horizons:[1,5], capital:1e7, min_size:1e8, min_amount:1e6, min_days:30,
    max_carry:5, commission:0.0001, slippage:0.0005, tax:0.2, rate:0.02, dividend:0, vol_window:20,
  },
  fields:{ conversion_premium:'转股溢价率' }, exposures:{ equity:'股性' },
}
const group = {
  nav:[1,1.12,1.01], final_nav:1.01, annual_return:.1, max_drawdown:.09,
  annual_turnover:3, annual_cost_ratio:.02,
}
const trial = {
  expression:'-conversion_premium', id:'a', coverage:.93, group_days:2, warning:null,
  groups:[group,group], benchmark:group,
  ic:{ '1':{ mean:.028, pearson:{mean:.015}, icir:.32, holm_p:.008,t:3,days:33 } },
}
const report = {
  items:[trial,{ ...trial, expression:'call_progress',id:'b',groups:[],benchmark:null,warning:'无法分组' }],
  dates:['20240102','20240103','20240104'], pool_median:150, rebalance_days:2,
  warnings:['价格条件仅作参考'], labels:{'1':{delayed:13}},
}
afterEach(() => vi.unstubAllGlobals())

describe('转债因子检验', () => {
  it('发送转债配置和表达式，展示净值、同池基准与 IC，切换候选时清除旧图', async () => {
    expect(pageFromHash('#/cb')).toBe('cb')
    const fetch = vi.fn().mockResolvedValueOnce(Response.json(catalog)).mockResolvedValueOnce(Response.json(report))
    vi.stubGlobal('fetch',fetch)
    const w = mount(ConvertibleResearch)
    await flushPromises()
    expect(fetch.mock.calls[0][0]).toBe('/api/cb/fields')
    await w.get('textarea').setValue('-conversion_premium\n call_progress')
    await w.get('input[value=equity]').setValue(true)
    await w.get('form').trigger('submit')
    await flushPromises()
    const [url,options] = fetch.mock.calls[1]
    expect(url).toBe('/api/cb/research')
    expect(JSON.parse(options.body)).toMatchObject({
      expressions:['-conversion_premium','call_progress'],
      config:{ start:'2020-01-02',end:'2024-12-31',neutralize:['equity'],horizons:[1,5] },
    })
    expect(w.getComponent({name:'ResultChart'}).props('raw')).toBe(true)
    expect(w.findAll('.return-line')).toHaveLength(3)
    expect(w.get('[data-kind=benchmark]').attributes('stroke-dasharray')).toBeTruthy()
    expect(w.get('[aria-label=分组表现]').text()).toContain('1.010')
    expect(w.get('[aria-label=持有期检验]').text()).toContain('0.0280')
    expect(w.text()).toContain('价格条件仅作参考')
    await w.get('[aria-label=检验结果]').setValue('1')
    expect(w.text()).toContain('无法分组')
    expect(w.find('.return-line').exists()).toBe(false)
    await w.get('textarea').setValue('double_low')
    expect(w.find('[aria-label=持有期检验]').exists()).toBe(false)
    w.unmount()
  })
  it('字段加载可重试，服务端的参数错误保留在当前表单', async () => {
    const fetch = vi.fn().mockRejectedValueOnce(new Error()).mockResolvedValueOnce(Response.json(catalog))
      .mockResolvedValueOnce(Response.json({message:'单批最多展开 8 个候选'},{status:422}))
    vi.stubGlobal('fetch',fetch)
    const w = mount(ConvertibleResearch)
    await flushPromises()
    expect(w.get('[role=alert]').text()).toContain('连接失败')
    await w.get('button').trigger('click')
    await flushPromises()
    await w.get('form').trigger('submit')
    await flushPromises()
    expect(w.get('[role=alert]').text()).toContain('单批最多')
    expect(w.get('button[type=submit]').attributes('disabled')).toBeUndefined()
    w.unmount()
  })
})
