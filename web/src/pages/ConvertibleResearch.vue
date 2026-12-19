<script setup lang="ts">
import { computed, onMounted, onUnmounted, ref, shallowRef } from 'vue'
import { ArrowLeft, ChartNoAxesCombined, LoaderCircle, Play } from 'lucide-vue-next'
import { api, friendly } from '../api'
import { BENCHMARK_COLOR, fmt, groupColor } from '../chart'
import ResultChart from '../components/ResultChart.vue'
import type { ChartData } from '../types'

interface Options {
  start: string; end: string; groups: number; rebalance: string
  neutralize: string[]; min_size: number; min_amount: number; min_days: number
  conversion_only: boolean; include_eb: boolean; max_carry: number
  commission: number; slippage: number; tax: number; capital: number
  vol_window: number; rate: number; dividend: number; horizons: number[]
}
interface Catalog { defaults: Options; fields: Record<string,string>; exposures: Record<string,string> }
interface Portfolio {
  nav: number[]; final_nav: number; annual_return: number; max_drawdown: number
  annual_turnover: number; annual_cost_ratio: number; excess_annual_return?: number
}
interface IC {
  mean: number | null; icir: number | null; t: number | null; holm_p: number | null; days: number
  warning: string | null
  pearson: { mean:number | null }
}
interface Trial {
  expression: string; id: string; coverage: number; group_days: number; warning: string | null
  ic: Record<string,IC>; groups: Portfolio[]; benchmark: Portfolio | null
}
interface Report {
  dates: string[]; items: Trial[]; pool_median: number; warnings: string[]; rebalance_days: number
  labels: Record<string,{blocked_buy:number;unresolved:number;redeemed:number;delayed:number}>
}
const catalog = shallowRef<Catalog>()
const config = ref<Options>()
const source = ref('-conversion_premium')
const horizons = ref('')
const report = shallowRef<Report>()
const error = ref('')
const busy = ref(false)
const selected = ref(0)
const active = computed(() => report.value?.items[selected.value])
const rows = computed(() => {
  const item = active.value
  if (!item?.benchmark) return []
  return [
    ...item.groups.map((group,i) => ({ ...group, name:'第 '+(i+1)+' 组', color:groupColor(i), id:String(i), benchmark:false })),
    { ...item.benchmark, name:'同池等权', color:BENCHMARK_COLOR, id:'benchmark', benchmark:true },
  ]
})
const chart = computed<ChartData>(() => ({
  dates: report.value?.dates ?? [],
  lines: rows.value.map(({ id, name, color, nav, benchmark }) => ({ id, name, color, values:nav, benchmark })),
}))
const iso = (day: string) => day.slice(0,4)+'-'+day.slice(4,6)+'-'+day.slice(6)
const controller = new AbortController()
async function load() {
  error.value = ''
  try {
    const data = await api<Catalog>('/cb/fields',{signal:controller.signal})
    catalog.value = data
    const d = data.defaults
    config.value = { ...d, start:iso(d.start), end:iso(d.end) }
    horizons.value = d.horizons.join(',')
  } catch (e) { error.value = friendly(e).message }
}
onMounted(load)
onUnmounted(() => controller.abort())

async function run() {
  if (busy.value || !config.value) return
  selected.value = 0
  report.value = undefined
  error.value = ''
  const periods = horizons.value.split(/[,，]/).map(Number)
  if (!periods.every(n => Number.isInteger(n) && n > 0 && n <= 252)) {
    error.value = '持有期须为 1 至 252 的整数，用逗号分隔'
    return
  }
  busy.value = true
  try {
    report.value = await api<Report>('/cb/research', {
      method:'POST',signal:controller.signal,
      body:JSON.stringify({ expressions:source.value.split(/\r?\n/).map(s => s.trim()).filter(Boolean),
        config:{ ...config.value, horizons: periods } }),
    })
  } catch (e) { error.value = friendly(e).message }
  finally { busy.value = false }
}
</script>

<template>
  <main class="cb-workspace">
    <section class="panel controls">
      <header class="panel-header"><b>可转债研究</b><a class="push" href="#/research"><ArrowLeft :size="13" />股票研究</a></header>
      <form v-if="config && catalog" @submit.prevent="run" @input="report = undefined">
        <fieldset :disabled="busy">
          <label for="cb-source">因子表达式<span class="push muted">高分优先</span></label>
          <textarea id="cb-source" v-model="source" class="mono" rows="3" required spellcheck="false"
            @keydown.meta.enter.prevent="run" @keydown.ctrl.enter.prevent="run" />
          <p class="hint">每行一个表达式，最多展开 8 组。可用窗口模板 <code>ts_mean(close,[5,20])</code></p>
          <details><summary>可用字段 · {{ Object.keys(catalog.fields).length }}</summary>
            <div v-for="(text,name) in catalog.fields" :key="name" class="field"><code>{{ name }}</code>{{ text }}</div>
          </details>
          <h3>样本与调仓</h3>
          <label>开始日期<input v-model="config.start" type="date" min="2016-01-01" :max="config.end" required /></label>
          <label>结束日期<input v-model="config.end" type="date" :min="config.start" max="2024-12-31" required /></label>
          <label>持有期（交易日）<input v-model="horizons" required /></label>
          <label>调仓频率<select v-model="config.rebalance"><option value="day">每日</option><option value="week">每周</option><option value="month">每月</option></select></label>
          <label>分组数<input v-model.number="config.groups" type="number" min="2" max="10" required /></label>
          <h3>截面中性化</h3>
          <label v-for="(text,key) in catalog.exposures" :key="key" class="choice"><input v-model="config.neutralize" type="checkbox" :value="key" />{{ text }}</label>
          <details><summary>券池与交易成本</summary>
            <label>最低成交额（元）<input v-model.number="config.min_amount" type="number" min="0" required /></label>
            <label>最低剩余面值（元）<input v-model.number="config.min_size" type="number" min="0" required /></label>
            <label>剩余天数大于<input v-model.number="config.min_days" type="number" min="0" required /></label>
            <label class="choice"><input v-model="config.include_eb" type="checkbox" />纳入可交换债</label>
            <label class="choice"><input v-model="config.conversion_only" type="checkbox" />仅限转股期内</label>
            <label>初始资金（元）<input v-model.number="config.capital" type="number" min="1" required /></label>
            <label>单边佣金率<input v-model.number="config.commission" type="number" min="0" step="any" required /></label>
            <label>单边滑点率<input v-model.number="config.slippage" type="number" min="0" step="any" required /></label>
            <label>票息税率<input v-model.number="config.tax" type="number" min="0" max="1" step="any" required /></label>
            <label>标签最多顺延（天）<input v-model.number="config.max_carry" type="number" min="0" max="60" required /></label>
          </details>
          <details><summary>转股权估值假设</summary>
            <label>年化无风险利率<input v-model.number="config.rate" type="number" step="any" required /></label>
            <label>年化股息率<input v-model.number="config.dividend" type="number" min="0" step="any" required /></label>
            <label>波动率窗口（天）<input v-model.number="config.vol_window" type="number" min="2" max="252" required /></label>
          </details>
        </fieldset>
        <div class="submit"><button type="submit" class="button primary" :disabled="busy || !source.trim()">
          <LoaderCircle v-if="busy" class="spinning" :size="14" /><Play v-else :size="14" />{{ busy ? '检验中…' : '运行样本内检验' }}
        </button></div>
      </form>
      <button v-else-if="error" class="button" @click="load">重新加载字段</button>
    </section>
    <section class="panel output" :aria-busy="busy" aria-label="转债检验结果">
      <div v-if="error" class="error-banner" role="alert">{{ error }}</div>
      <template v-else-if="report && active">
        <header class="result-head">
          <select v-model.number="selected" aria-label="检验结果">
            <option v-for="(item,i) in report.items" :key="item.id" :value="i">{{ item.expression }}</option>
          </select>
          <span>覆盖率 {{ fmt(active.coverage,true,1) }}</span><span>每日券数中位数 {{ report.pool_median }}</span>
          <span>有效调仓 {{ active.group_days }} / {{ report.rebalance_days }}</span>
        </header>
        <div class="content">
          <p v-if="active.warning" class="warning">{{ active.warning }}</p>
          <template v-if="rows.length">
            <h3>扣费后净值 <span>第 1 组得分最高 · 同池等权为基准</span></h3>
            <div class="nav-chart"><ResultChart :data="chart" raw /></div>
            <div class="table-wrap"><table aria-label="分组表现">
              <thead><tr><th>组合</th><th>期末净值</th><th>年化收益</th><th>年化超额</th><th>最大回撤</th><th>年化换手</th><th>年化成本</th></tr></thead>
              <tbody><tr v-for="row in rows" :key="row.id">
                <th><i :style="{borderColor:row.color,borderStyle:row.benchmark?'dashed':'solid'}" />{{ row.name }}</th>
                <td>{{ fmt(row.final_nav,false,3) }}</td><td>{{ fmt(row.annual_return,true) }}</td>
                <td>{{ fmt(row.excess_annual_return,true) }}</td><td>{{ fmt(-row.max_drawdown,true) }}</td>
                <td>{{ fmt(row.annual_turnover,true,0) }}</td><td>{{ fmt(row.annual_cost_ratio,true) }}</td>
              </tr></tbody>
            </table></div>
          </template>
          <h3>预测能力 <span>税后含息 · 未扣交易费</span></h3>
          <div class="table-wrap"><table aria-label="持有期检验">
            <thead><tr><th>持有期</th><th>IC</th><th>Rank IC</th><th>Rank ICIR</th><th>t 值</th><th>Holm p</th><th>有效天数</th><th>顺延笔数</th></tr></thead>
            <tbody><tr v-for="(test,h) in active.ic" :key="h"><th>{{ h }} 日</th>
              <td>{{ fmt(test.pearson.mean,false,4) }}</td><td>{{ fmt(test.mean,false,4) }}</td>
              <td>{{ fmt(test.icir,false,3) }}</td><td>{{ fmt(test.t) }}</td><td>{{ fmt(test.holm_p,false,4) }}</td>
              <td>{{ test.days }}</td><td>{{ report.labels[h].delayed }}</td></tr></tbody>
          </table></div>
          <template v-for="(test,h) in active.ic" :key="'note-'+h">
            <p v-if="test.warning" class="warning">{{ h }} 日 · {{ test.warning }}</p>
          </template>
          <p v-for="note in report.warnings" :key="note" class="warning">{{ note }}</p>
        </div>
      </template>
      <div v-else class="placeholder" role="status">
        <LoaderCircle v-if="busy" class="spinning" :size="25" /><ChartNoAxesCombined v-else :size="32" :stroke-width="1.3" />
        <b>{{ busy ? '正在计算含息收益与分组净值' : '转债因子检验' }}</b>
        <span>次日开盘成交，公告实施赎回后尝试退出。</span>
        <span>支持多个持有期和同池扣费比较。</span>
      </div>
    </section>
  </main>
</template>

<style scoped>
.cb-workspace{height:100%;display:grid;grid-template-columns:minmax(290px,315px) minmax(0,1fr);padding:8px;gap:8px;font-size:12px;color:var(--ink2)}
.controls,.output{min-width:0;min-height:0;display:flex;flex-direction:column}
header a{display:flex;align-items:center;gap:4px;text-decoration:none;color:var(--accent);font-size:12px}
form{display:flex;flex-direction:column;overflow:hidden;flex:1}
fieldset{margin:0;padding:12px 14px;min-width:0;overflow:auto;border:0;flex:1}
label{display:flex;gap:6px;align-items:center;justify-content:space-between;min-height:31px}
input:not([type=checkbox]),textarea,select{background:var(--panel);border:1px solid var(--line);border-radius:4px;color:var(--ink);padding:4px 6px;min-width:0;width:49%;font:12px var(--mono)}
input:focus,textarea:focus,select:focus{border-color:var(--ink2);outline:none}
select{font-family:inherit}
textarea{resize:vertical;width:100%;min-height:68px;line-height:1.55}
.choice{justify-content:flex-start;cursor:pointer;min-height:25px}
.choice input{margin:0;accent-color:var(--accent)}
.hint,.warning{margin:5px 0 9px;line-height:1.65}
.hint code,.field code{font:11.5px var(--mono);color:var(--ink)}
summary{cursor:pointer;color:var(--ink);padding:8px 0}
details{border-top:1px solid var(--grid);margin-top:8px}
.field{display:flex;justify-content:space-between;gap:6px;padding:4px 0;line-height:1.45;text-align:right}
h3{display:flex;align-items:baseline;gap:12px;margin:13px 0 6px;padding-bottom:6px;border-bottom:1px solid var(--line);font-size:12px;font-weight:500;color:var(--ink)}
h3 span{color:var(--ink2);font-weight:400;font-size:11px}
.submit{padding:10px;background:var(--chrome);border-top:1px solid var(--line)}
.submit button{width:100%;height:30px}
.result-head{display:flex;flex-wrap:wrap;align-items:center;gap:7px 16px;padding:8px 12px;background:var(--chrome);border-bottom:1px solid var(--line)}
.result-head select{width:min(100%,310px);margin-right:auto;font-family:var(--mono)}
.content{overflow:auto;flex:1;padding:0 14px 14px}
.nav-chart{height:clamp(274px,35vh,480px);margin-bottom:8px}
.table-wrap{overflow-x:auto}
table{width:100%;border-collapse:collapse;white-space:nowrap}
td,th{text-align:right;padding:6px 9px;border-bottom:1px solid var(--grid);font-variant-numeric:tabular-nums}
th:first-child{text-align:left;padding-left:4px}
th{font-weight:400}
td{font-family:var(--mono);color:var(--ink)}
tbody tr:hover,tbody tr:first-child{background:var(--shade)}
tbody i{display:inline-block;width:14px;border-width:2px 0 0;margin:0 6px 3px 0}
.warning{color:var(--warn)}
.placeholder{margin:auto;display:grid;gap:5px;justify-items:center;text-align:center;padding:24px;line-height:1.6}
.placeholder b{font-size:14px;color:var(--ink);font-weight:500}
@media(max-width:800px){
  .cb-workspace{display:flex;flex-direction:column;overflow:auto}
  .controls,.output{flex:none}
  .output{min-height:180px}
  form,fieldset,.content{overflow:visible}
  .submit{position:sticky;bottom:0}
  .content{min-width:0;width:100%;flex:auto}
  .result-head select{width:100%}
}
</style>
