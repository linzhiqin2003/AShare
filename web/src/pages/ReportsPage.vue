<script setup lang="ts">
import { computed, onMounted, onUnmounted, ref, watch } from 'vue'
import {
  AlertTriangle,
  ExternalLink,
  FileBarChart2,
  FileCode2,
  GitCompareArrows,
  Image as ImageIcon,
  PanelLeftClose,
  PanelLeftOpen,
  RefreshCw,
  Search,
  Terminal,
  Trash2,
  TrendingUp,
} from 'lucide-vue-next'
import { api, friendly } from '../api'
import {
  formatStamp,
  headlineMetric,
  kindLabel,
  REPORT_KINDS,
  reportIdFromHash,
  type ReportItem,
  type ReportKind,
  type ReportListResponse,
} from '../reports'

const items = ref<ReportItem[]>([])
const counts = ref<Record<ReportKind | 'all', number>>({ all: 0, factor: 0, compare: 0, backtest: 0 })
const selectedKind = ref<ReportKind | 'all'>('all')
const query = ref('')
const activeId = ref<string | null>(reportIdFromHash(location.hash))
const viewMode = ref<'html' | 'png'>('html')
const railOpen = ref(true)
const loading = ref(false)
const deleting = ref(false)
const error = ref('')
const refreshTick = ref(0)

let searchTimer: ReturnType<typeof setTimeout> | undefined
let controller: AbortController | null = null

const active = computed(() => items.value.find(item => item.id === activeId.value) ?? null)
const htmlUrl = computed(() => (active.value ? `/api/reports/${encodeURIComponent(active.value.id)}/html?t=${refreshTick.value}` : ''))
const pngUrl = computed(() => (active.value ? `/api/reports/${encodeURIComponent(active.value.id)}/png?t=${refreshTick.value}` : ''))
const externalUrl = computed(() => (active.value ? `/api/reports/${encodeURIComponent(active.value.id)}/html` : ''))

function syncHash(id: string | null) {
  if (!location.hash.startsWith('#/reports') && location.hash !== '' && location.hash !== '#/') return
  const target = id ? `#/reports?id=${encodeURIComponent(id)}` : '#/reports'
  if (location.hash !== target) history.replaceState(null, '', `${location.pathname}${location.search}${target}`)
}

async function loadReports(options?: { keepSelection?: boolean }) {
  controller?.abort()
  controller = new AbortController()
  loading.value = true
  error.value = ''
  try {
    const params = new URLSearchParams({ limit: '100' })
    if (selectedKind.value !== 'all') params.set('kind', selectedKind.value)
    if (query.value.trim()) params.set('query', query.value.trim())
    const data = await api<ReportListResponse>(`/reports?${params.toString()}`, { signal: controller.signal })
    items.value = data.items
    counts.value = data.counts
    const hashId = reportIdFromHash(location.hash)
    const preferred = options?.keepSelection ? activeId.value : (hashId ?? activeId.value)
    if (preferred && data.items.some(item => item.id === preferred)) {
      activeId.value = preferred
    } else {
      activeId.value = data.items[0]?.id ?? null
    }
    if (active.value && !active.value.has_png && viewMode.value === 'png') viewMode.value = 'html'
    syncHash(activeId.value)
  } catch (err) {
    if (err instanceof DOMException && err.name === 'AbortError') return
    error.value = friendly(err).message
  } finally {
    loading.value = false
  }
}

function selectReport(item: ReportItem) {
  activeId.value = item.id
  if (!item.has_png && viewMode.value === 'png') viewMode.value = 'html'
  syncHash(item.id)
}

function selectKind(kind: ReportKind | 'all') {
  if (selectedKind.value === kind) return
  selectedKind.value = kind
  void loadReports({ keepSelection: true })
}

function reloadActive() {
  refreshTick.value += 1
  void loadReports({ keepSelection: true })
}

async function removeReport(item: ReportItem) {
  if (deleting.value) return
  deleting.value = true
  error.value = ''
  try {
    await api(`/reports/${encodeURIComponent(item.id)}`, { method: 'DELETE' })
    if (activeId.value === item.id) activeId.value = null
    await loadReports()
  } catch (err) {
    error.value = friendly(err).message
  } finally {
    deleting.value = false
  }
}

function onHashChange() {
  const id = reportIdFromHash(location.hash)
  if (id && id !== activeId.value) {
    activeId.value = id
    if (!items.value.some(item => item.id === id)) void loadReports()
  }
}

watch(query, () => {
  clearTimeout(searchTimer)
  searchTimer = setTimeout(() => void loadReports({ keepSelection: true }), 180)
})

onMounted(() => {
  window.addEventListener('hashchange', onHashChange)
  void loadReports()
})

onUnmounted(() => {
  clearTimeout(searchTimer)
  controller?.abort()
  window.removeEventListener('hashchange', onHashChange)
})
</script>

<template>
  <div class="reports-shell" :class="{ collapsed: !railOpen }">
    <aside v-show="railOpen" class="reports-rail" aria-label="报告列表">
      <div class="rail-search">
        <Search :size="14" class="search-icon" />
        <input
          v-model="query"
          type="search"
          placeholder="搜索报告标题、表达式…"
          aria-label="搜索报告"
        />
        <button
          class="icon-button"
          type="button"
          title="刷新报告列表"
          aria-label="刷新报告列表"
          @click="reloadActive"
        >
          <RefreshCw :size="14" :class="{ spinning: loading }" />
        </button>
      </div>

      <div class="rail-tabs" role="tablist" aria-label="报告类型筛选">
        <button
          v-for="tab in REPORT_KINDS"
          :key="tab.id"
          role="tab"
          type="button"
          class="rail-tab"
          :class="{ active: selectedKind === tab.id }"
          :aria-selected="selectedKind === tab.id"
          @click="selectKind(tab.id)"
        >
          <span>{{ tab.label }}</span>
          <span class="tab-count">{{ counts[tab.id] ?? 0 }}</span>
        </button>
      </div>

      <div v-if="error" class="rail-error" role="alert">{{ error }}</div>

      <div class="rail-list">
        <div v-if="!items.length && !loading" class="rail-empty">
          <p class="rail-empty-title">暂无匹配报告</p>
          <p class="rail-empty-sub">在终端用 CLI 生成因子或对比报告后，点右上角刷新即可查看。</p>
        </div>

        <button
          v-for="item in items"
          :key="item.id"
          type="button"
          class="report-row"
          :class="{ selected: item.id === activeId }"
          @click="selectReport(item)"
        >
          <div class="row-top">
            <span class="row-kind" :title="kindLabel(item.kind)">
              <FileBarChart2 v-if="item.kind === 'factor'" :size="14" />
              <GitCompareArrows v-else-if="item.kind === 'compare'" :size="14" />
              <TrendingUp v-else :size="14" />
            </span>
            <span class="row-title">{{ item.title }}</span>
            <span
              class="row-metric mono"
              :class="headlineMetric(item).tone"
              :title="headlineMetric(item).label"
            >{{ headlineMetric(item).value }}</span>
          </div>
          <div class="row-sub">
            <span class="row-meta">{{ item.subtitle || kindLabel(item.kind) }}</span>
            <span v-if="item.alerts?.length" class="row-alert" :title="`${item.alerts.length} 条提示`">
              <AlertTriangle :size="11" />{{ item.alerts.length }}
            </span>
            <span class="row-time mono">{{ formatStamp(item.created_at) }}</span>
          </div>
        </button>
      </div>
    </aside>

    <main class="viewer-pane">
      <div class="viewer-bar">
        <button
          class="icon-button"
          type="button"
          :title="railOpen ? '收起列表' : '展开列表'"
          :aria-label="railOpen ? '收起列表' : '展开列表'"
          @click="railOpen = !railOpen"
        >
          <PanelLeftClose v-if="railOpen" :size="15" />
          <PanelLeftOpen v-else :size="15" />
        </button>

        <template v-if="active">
          <span class="viewer-kind">{{ kindLabel(active.kind) }}</span>
          <h2 class="viewer-title">{{ active.title }}</h2>
          <code v-if="active.expression" class="viewer-expr mono">{{ active.expression }}</code>

          <div class="viewer-actions push">
            <div v-if="active.has_png" class="mode-switch" role="group" aria-label="报告视图">
              <button
                type="button"
                class="mode-btn"
                :class="{ on: viewMode === 'html' }"
                @click="viewMode = 'html'"
              >
                <FileCode2 :size="13" />交互报告
              </button>
              <button
                type="button"
                class="mode-btn"
                :class="{ on: viewMode === 'png' }"
                @click="viewMode = 'png'"
              >
                <ImageIcon :size="13" />静态图
              </button>
            </div>

            <a
              class="bar-link"
              :href="externalUrl"
              target="_blank"
              rel="noopener"
              title="在新标签页打开完整离线报告"
            >
              <ExternalLink :size="13" />新窗口
            </a>

            <button
              class="icon-button danger"
              type="button"
              :disabled="deleting"
              title="删除此报告"
              aria-label="删除此报告"
              @click="removeReport(active)"
            >
              <Trash2 :size="14" />
            </button>
          </div>
        </template>
        <template v-else>
          <h2 class="viewer-title muted">报告查看器</h2>
        </template>
      </div>

      <div v-if="active" class="viewer-body">
        <iframe
          v-if="viewMode === 'html'"
          class="report-frame"
          :src="htmlUrl"
          :title="active.title"
        />
        <div v-else class="png-stage">
          <img :src="pngUrl" :alt="active.title" />
        </div>
      </div>

      <div v-else class="viewer-empty">
        <div class="empty-guide">
          <div class="empty-head">
            <Terminal :size="18" />
            <h3>从 CLI 生成研究报告，在此沉浸浏览</h3>
          </div>
          <p class="empty-desc">
            因子筛选、回测与多因子对比都在 CLI 中执行；每份报告自动生成离线交互 HTML 与高清 PNG，CLI 仅输出精简摘要，不撑爆上下文。
          </p>
          <div class="cmd-list">
            <div class="cmd-item">
              <span class="cmd-label">单因子评估报告</span>
              <code class="mono">ashare report factor '-ts_std(turnover, 20)' --json</code>
            </div>
            <div class="cmd-item">
              <span class="cmd-label">多因子横向对比</span>
              <code class="mono">ashare report compare ENTRY_A ENTRY_B --json</code>
            </div>
            <div class="cmd-item">
              <span class="cmd-label">回测 Tearsheet 登记</span>
              <code class="mono">ashare report html report.json --output out.html --register --json</code>
            </div>
          </div>
        </div>
      </div>
    </main>
  </div>
</template>

<style scoped>
.reports-shell{display:grid;grid-template-columns:288px minmax(0,1fr);height:100%;min-height:0;background:var(--panel)}
.reports-shell.collapsed{grid-template-columns:minmax(0,1fr)}

.reports-rail{display:flex;flex-direction:column;min-height:0;border-right:1px solid var(--line);background:var(--panel)}
.rail-search{display:flex;align-items:center;gap:6px;padding:8px 10px;border-bottom:1px solid var(--grid);position:relative}
.search-icon{color:var(--ink3);flex:none}
.rail-search input{flex:1;min-width:0;height:26px;font-size:12px;background:var(--chrome)}

.rail-tabs{display:flex;align-items:stretch;gap:2px;padding:0 10px;height:32px;min-height:32px;border-bottom:1px solid var(--line);background:var(--chrome);overflow-x:auto;overflow-y:hidden;scrollbar-width:none}
.rail-tabs::-webkit-scrollbar{display:none}
.rail-tab{display:inline-flex;align-items:center;gap:4px;height:100%;padding:0 8px;border:0;border-bottom:2px solid transparent;background:none;color:var(--ink3);font-size:12px;white-space:nowrap;transition:color .14s}
.rail-tab:hover{color:var(--ink)}
.rail-tab.active{color:var(--ink);font-weight:600;border-bottom-color:var(--accent)}
.tab-count{font-family:var(--mono);font-size:11px;color:var(--ink3)}
.rail-tab.active .tab-count{color:var(--ink2)}

.rail-error{padding:8px 10px;font-size:12px;color:var(--red);border-bottom:1px solid var(--grid)}
.rail-list{flex:1;min-height:0;overflow-y:auto;padding:4px 0}
.rail-empty{padding:28px 16px;text-align:center}
.rail-empty-title{margin:0 0 4px;font-weight:600;color:var(--ink2)}
.rail-empty-sub{margin:0;font-size:11.5px;color:var(--ink3);line-height:1.55}

.report-row{display:flex;flex-direction:column;gap:4px;width:100%;text-align:left;padding:9px 12px;border:0;border-bottom:1px solid var(--grid);background:transparent;transition:background .12s}
.report-row:hover{background:var(--chrome)}
.report-row.selected{background:var(--selected)}
.row-top{display:flex;align-items:center;gap:6px;min-width:0}
.row-kind{color:var(--ink3);display:inline-flex;flex:none}
.report-row.selected .row-kind{color:var(--accent)}
.row-title{flex:1;min-width:0;font-weight:500;color:var(--ink);white-space:nowrap;overflow:hidden;text-overflow:ellipsis}
.row-metric{font-size:12px;font-weight:600;flex:none}
.row-metric.up{color:var(--rise)}
.row-metric.down{color:var(--fall)}
.row-metric.muted{color:var(--ink3)}

.row-sub{display:flex;align-items:center;gap:8px;font-size:11px;color:var(--ink3);min-width:0}
.row-meta{flex:1;min-width:0;white-space:nowrap;overflow:hidden;text-overflow:ellipsis}
.row-alert{display:inline-flex;align-items:center;gap:2px;color:var(--warn);flex:none}
.row-time{flex:none}

.viewer-pane{display:flex;flex-direction:column;min-width:0;min-height:0;background:var(--bg)}
.viewer-bar{height:38px;min-height:38px;display:flex;align-items:center;gap:10px;padding:0 12px;border-bottom:1px solid var(--line);background:var(--chrome);min-width:0}
.viewer-kind{font-size:11px;font-weight:600;color:var(--ink2);padding:1px 6px;border:1px solid var(--line);border-radius:3px;background:var(--panel);flex:none}
.viewer-title{margin:0;font-size:13px;font-weight:600;color:var(--ink);white-space:nowrap;overflow:hidden;text-overflow:ellipsis;min-width:0}
.viewer-expr{font-size:11px;color:var(--ink3);white-space:nowrap;overflow:hidden;text-overflow:ellipsis;max-width:340px}
.viewer-actions{display:flex;align-items:center;gap:8px;flex:none}

.mode-switch{display:inline-flex;border:1px solid var(--line);border-radius:4px;overflow:hidden;background:var(--panel)}
.mode-btn{display:inline-flex;align-items:center;gap:4px;height:24px;padding:0 9px;border:0;background:transparent;color:var(--ink2);font-size:11.5px;white-space:nowrap;transition:background .12s,color .12s}
.mode-btn:hover{background:var(--chrome)}
.mode-btn.on{background:var(--selected);color:var(--accent);font-weight:600}

.bar-link{display:inline-flex;align-items:center;gap:4px;height:24px;padding:0 8px;border:1px solid var(--line);border-radius:4px;background:var(--panel);color:var(--ink2);font-size:11.5px;text-decoration:none;white-space:nowrap}
.bar-link:hover{background:var(--chrome);color:var(--ink)}
.icon-button.danger:hover{color:var(--red)}

.viewer-body{flex:1;min-height:0;display:flex;background:var(--panel)}
.report-frame{width:100%;height:100%;border:0;display:block;background:var(--panel)}
.png-stage{flex:1;min-height:0;overflow:auto;display:grid;place-items:center;padding:20px;background:var(--bg)}
.png-stage img{max-width:100%;height:auto;border:1px solid var(--line);border-radius:4px;background:var(--panel)}

.viewer-empty{flex:1;min-height:0;display:grid;place-items:center;padding:24px;background:var(--bg);overflow:auto}
.empty-guide{max-width:560px;width:100%;padding:24px 26px;background:var(--panel);border:1px solid var(--line);border-radius:6px}
.empty-head{display:flex;align-items:center;gap:8px;color:var(--ink);margin-bottom:8px}
.empty-head h3{margin:0;font-size:15px;font-weight:600}
.empty-desc{margin:0 0 16px;color:var(--ink2);font-size:12.5px;line-height:1.6}
.cmd-list{display:flex;flex-direction:column;gap:8px}
.cmd-item{display:flex;flex-direction:column;gap:3px;padding:8px 10px;border:1px solid var(--grid);border-radius:4px;background:var(--chrome)}
.cmd-label{font-size:11px;color:var(--ink3);font-weight:500}
.cmd-item code{font-size:11.5px;color:var(--ink);overflow-x:auto;white-space:nowrap}

@media (max-width: 820px){
  .reports-shell{grid-template-columns:minmax(0,1fr);grid-template-rows:210px minmax(0,1fr)}
  .reports-shell.collapsed{grid-template-rows:minmax(0,1fr)}
  .reports-rail{border-right:0;border-bottom:1px solid var(--line)}
  .viewer-expr{display:none}
}
@media (max-width: 520px){
  .viewer-kind{display:none}
  .viewer-bar{gap:6px;padding:0 8px}
  .mode-btn,.bar-link{padding:0 6px;font-size:11px}
}
</style>
