"""命令、参数、示例和 agent 说明的唯一登记表；不导入计算模块。"""

from dataclasses import dataclass, field


@dataclass(frozen=True)
class Argument:
    flags: tuple
    options: dict = field(default_factory=dict)

    def describe(self):
        return {
            "flags": list(self.flags),
            "default": self.options.get(
                "default", False if self.options.get("action") == "store_true" else None
            ),
            **{k: (v.__name__ if k == "type" else v) for k, v in self.options.items()},
        }


def arg(name, **options):
    return Argument((name,), options)


def flag(name, help=""):
    return arg(name, action="store_true", help=help)


@dataclass(frozen=True)
class Command:
    name: str
    handler: str
    description: str
    example: str
    arguments: tuple = ()
    heavy: bool = False
    forward: bool = False

    def describe(self):
        forwarded = []
        if self.name in FORWARDS:
            from .forward import argument_metadata

            forwarded = argument_metadata(self.name)
        return {
            "name": self.name,
            "description": self.description,
            "example": self.example,
            "arguments": [a.describe() for a in (*self.arguments, *GLOBAL)] + forwarded,
            "heavy": self.heavy,
            "forward": self.forward,
        }


GLOBAL = (
    flag("--json", "稳定 JSON；错误写 stderr"),
    flag("--debug", "显示脱敏后的诊断栈"),
    flag("--foreground", "不主动降低进程优先级"),
    arg(
        "--max-bytes",
        type=int,
        default=0,
        help="输出字节上限；超出时落盘并返回摘要（0 不限，可用 ASHARE_CLI_MAX_BYTES）",
    ),
)
ALPHA = (
    arg("--universe", default="TOP1800", help="TOP800、TOP1800、ALL；逗号分隔扫描"),
    arg(
        "--neutralize",
        default="none",
        help="none、industry、cap、cap+industry；可用逗号扫描",
    ),
    arg("--rebalance", default="1"),
    arg("--decay", default="0"),
    flag("--weights-portfolio"),
    arg("--trade-at", default="open", choices=["open", "close"]),
)
DATES = (arg("--start"), arg("--end"))
LIST = tuple(
    arg("--" + k.replace("_", "-"), default="")
    for k in ("search", "status", "universe", "neutralize", "category", "rebalance")
) + (
    arg("--sort", default="updated"),
    flag("--ascending"),
    arg("--group", default="none"),
    arg("--metric", default="sharpe"),
    arg("--minimum", type=float),
    arg("--maximum", type=float),
    arg("--sharpe-min", type=float),
    arg("--turnover-max", type=float),
    arg("--t-min", type=float),
    arg("--offset", type=int, default=0),
    arg("--limit", type=int, default=50),
)
COMMANDS = [
    Command(
        "help",
        "discovery:help_command",
        "全部命令和参数",
        "ashare help --json",
        (arg("topic", nargs="?"),),
    ),
    Command(
        "guide",
        "discovery:guide",
        "研究纪律和常用口径",
        "ashare guide windows --json",
        (arg("topic", nargs="?", default="all"),),
    ),
    Command(
        "status",
        "data:status",
        "快速数据、位置、任务和因子库总览",
        "ashare status --json",
    ),
    Command(
        "alpha check",
        "alpha:check",
        "检查表达式和等价改写",
        "ashare alpha check 'ts_ir(turnover,20)' --json",
        (arg("expression"),),
    ),
    Command(
        "alpha run",
        "alpha:run",
        "平台样本内和验证期回测，默认入库",
        "ashare alpha run '-ts_std(turnover,20)' --universe ALL --neutralize industry --json",
        (
            arg("expression"),
            *ALPHA,
            arg("--name"),
            flag("--no-save"),
            arg("--chart", metavar="PNG"),
        ),
        True,
    ),
    Command(
        "alpha sweep",
        "sweep:run",
        "批量筛选 BRAIN 模板，默认仅 IS、连续权重，不入因子库",
        "ashare alpha sweep --expr '-ts_std(turnover,[5,20,60])' --max-corr 0.70 --json",
        (
            arg("--expr", action="append", help="表达式或模板，可重复"),
            arg("--file", help="UTF-8 每行一个表达式，- 读标准输入"),
            arg("--universe", default="TOP1800", help="股票池，逗号分隔"),
            arg(
                "--neutralize",
                default="industry,cap+industry",
                help="none、industry、cap、cap+industry",
            ),
            arg("--decay", default="0,6,12", help="连续权重衰减天数，逗号分隔"),
            arg("--rebalance", default="1", help="调仓间隔交易日，逗号分隔"),
            arg("--trade-at", default="open", choices=["open", "close"]),
            flag("--full", "同时运行完整分组回测，指标仍取连续权重"),
            flag("--no-sub-universes", "不评估嵌套小池"),
            arg("--min-sharpe", type=float),
            arg("--min-fitness", type=float),
            arg("--max-turnover", type=float, default=0.70),
            arg("--min-sub-sharpe", type=float, help="所有嵌套小池的最低夏普"),
            arg("--min-coverage", type=float, help="窗口末日池内覆盖率下限，0–1"),
            arg(
                "--max-corr", type=float, help="与已入选者的 IS 日盈亏绝对相关上限，0–1"
            ),
            arg(
                "--max-library-corr",
                type=float,
                help="与因子库已有条目的 IS 日盈亏绝对相关上限，0–1（跨轮正交筛选）",
            ),
            arg(
                "--hypothesis",
                default="",
                help="本次扫描的经济学假设说明（自动记入探索台账）",
            ),
            arg(
                "--family",
                default="",
                help="本次扫描所属因子家族名（自动记入探索台账）",
            ),
            arg("--top", type=int, default=20),
            arg(
                "--validate-top",
                type=int,
                default=0,
                help="仅对冻结的前 K 名追加验证期指标",
            ),
            arg(
                "--workers",
                type=int,
                help="批量回测并发上限 1–8，默认 parallel_budget()",
            ),
            arg("--threads", type=int, help="panelops 线程数 1–64，默认 ops_threads()"),
            flag(
                "--gpu",
                "启用 GPU（MLX）一级粗筛再由 CPU/Rust 精确复核，默认关闭",
            ),
            flag("--gpu-full", "所有样本内连续权重配置均在 GPU 回测，默认不复核"),
            arg(
                "--cpu-verify",
                metavar="N|all",
                help="仅 --gpu-full，对 GPU 入选的前 N 组或全部配置用 CPU 重算和选拔",
            ),
            arg(
                "--gpu-top",
                type=int,
                help="GPU 一级最多放行给精算的候选数（仅 --gpu 时生效）",
            ),
            arg(
                "--gpu-margin",
                type=float,
                help="GPU 一级夏普安全边际，默认 0.25（仅 --gpu 时生效）",
            ),
        ),
        heavy=True,
    ),
    Command(
        "alpha test",
        "alpha:test",
        "完整面板的测试期，只许一次",
        "ashare alpha test ENTRY --once --json",
        (arg("entry"), flag("--once"), arg("--import-views"), *ALPHA),
        True,
    ),
    Command(
        "alpha import-views",
        "alpha:import_views_command",
        "导入既有测试期查看记录",
        "ashare alpha import-views test_views.jsonl --json",
        (arg("path"),),
    ),
    Command(
        "alpha corr",
        "alpha:corr",
        "与库内独立因子的样本内收益相关",
        "ashare alpha corr ENTRY --json",
        (arg("entry"), *ALPHA),
        True,
    ),
    Command(
        "library list",
        "library:list_entries",
        "按网页口径筛选排序分组",
        "ashare library list --sort sharpe --json",
        LIST,
    ),
    Command(
        "library show",
        "library:show",
        "查看条目和完整指标",
        "ashare library show ENTRY --json",
        (arg("entry"),),
    ),
    Command(
        "library series",
        "library:series",
        "导出多空、分组、IC 日序列",
        "ashare library series ENTRY --part validation --output series.csv --json",
        (
            arg("entry"),
            arg("--part", default="is", choices=["is", "validation", "test"]),
            arg(
                "--view", default="returns", choices=["returns", "groups", "ic", "all"]
            ),
            *DATES,
            arg("--output"),
        ),
    ),
    Command(
        "library compare",
        "library:compare",
        "比较条目；验证期需显式指定",
        "ashare library compare A B --validation --json",
        (arg("entries", nargs="+"), flag("--validation")),
    ),
    Command(
        "library rename",
        "library:rename",
        "同表达式所有配置同步更名",
        "ashare library rename ENTRY 新名字 --json",
        (arg("entry"), arg("name")),
    ),
    Command(
        "library tag",
        "library:tag",
        "设置条目标签",
        "ashare library tag ENTRY reviewed --json",
        (arg("entry"), arg("tags", nargs="+")),
    ),
    Command(
        "library export",
        "library:export",
        "导出因子库 JSON",
        "ashare library export --output library.json --json",
        (*LIST, arg("--output", required=True)),
    ),
    Command(
        "backtest entry",
        "backtest:entry",
        "网页送去回测的策略计算",
        "ashare backtest entry ENTRY --json",
        (arg("entry"), arg("--settings", default="{}", help="策略配置 JSON")),
        True,
    ),
    Command(
        "backtest weights",
        "backtest:weights",
        "外部目标权重的 A 股策略回测",
        "ashare backtest weights weights.npz --json",
        (arg("path"), arg("--settings", default="{}")),
        True,
    ),
    Command(
        "portfolio combine",
        "portfolio:combine",
        "在样本内严格因果地去重、加权并合成多因子信号",
        "ashare portfolio combine A B --method min_corr --json",
        (
            arg("entries", nargs="*", help="因子库条目 ID 或名称"),
            arg("--expr", action="append", help="额外纳入合成的原始表达式，可重复"),
            arg(
                "--method",
                default="equal",
                choices=["equal", "icir", "sharpe", "min_corr"],
                help="样本内加权方式：equal / icir / sharpe / min_corr",
            ),
            arg(
                "--standardize",
                default="rank_z",
                choices=["rank_z", "zscore"],
                help="逐日截面标准化方式",
            ),
            arg("--max-corr", type=float, help="样本内贪心去重相关上限，0–1"),
            arg("--universe", default="TOP1800", choices=["TOP800", "TOP1800", "ALL"]),
            arg(
                "--neutralize",
                default="industry",
                choices=["none", "industry", "cap", "cap+industry"],
            ),
            arg("--rebalance", type=int, default=1),
            arg("--trade-at", default="open", choices=["open", "close"]),
            flag("--validation", "追加展示验证期合成表现（不参与加权估计）"),
            arg("--save-signal", metavar="NPZ", help="将合成信号保存为压缩 NPZ"),
            flag("--report", "生成合成因子的离线评估报告并登记到报告中心"),
            flag("--no-png", "生成报告时跳过 PNG"),
            arg("--title", help="自定义报告标题"),
        ),
        heavy=True,
    ),
    Command(
        "portfolio optimize",
        "portfolio:optimize",
        "多因子合成 + 风险约束组合优化 + 真实 A 股成本回测，默认登记报告中心",
        "ashare portfolio optimize A B --rebalance month --max-weight 0.03 --json",
        (
            arg("entries", nargs="*", help="因子库条目 ID 或名称"),
            arg("--expr", action="append", help="额外纳入的原始表达式，可重复"),
            arg(
                "--signal",
                metavar="NPZ",
                help="直接读取统一 Alpha 面板 NPZ（来自 portfolio combine / ml fuse / WalkResult.save_alpha）",
            ),
            arg(
                "--method",
                default="equal",
                choices=["equal", "icir", "sharpe", "min_corr"],
                help="样本内因子合成加权方式",
            ),
            arg("--standardize", default="rank_z", choices=["rank_z", "zscore"]),
            arg("--max-corr", type=float, help="样本内因子去重相关上限，0–1"),
            arg(
                "--universe",
                default="TOP1800",
                choices=["TOP800", "TOP1800", "ALL", "csi300", "csi500", "csi1000"],
            ),
            arg(
                "--neutralize",
                default="industry",
                choices=["none", "industry", "cap", "cap+industry"],
            ),
            arg(
                "--rebalance",
                default="month",
                choices=["day", "week", "month", "quarter"],
            ),
            arg("--mode", default="optimize", choices=["optimize", "top_n"]),
            arg("--top-n", type=int, default=30, help="仅 --mode top_n 生效"),
            arg("--benchmark-weights", default="cap", choices=["cap", "equal"]),
            arg("--risk-aversion", type=float, default=10.0),
            arg("--max-weight", type=float, default=0.03),
            arg(
                "--industry-bound",
                type=float,
                default=0.03,
                help="行业偏离上限，负值关闭",
            ),
            arg(
                "--style-bound", type=float, default=0.5, help="风格偏离上限，负值关闭"
            ),
            arg("--max-turnover", type=float, help="单次调仓单边换手上限"),
            arg("--tracking-error", type=float, help="年化跟踪误差上限"),
            arg(
                "--cost-bps",
                type=float,
                default=15.0,
                help="优化目标中的单边交易成本（bp）",
            ),
            arg(
                "--risk-model",
                default="fundamental",
                choices=["fundamental", "statistical"],
            ),
            arg("--capital", type=float, default=1000.0, help="初始资金（万元）"),
            arg("--trade-at", default="open", choices=["open", "close"]),
            arg("--lots", default="board", choices=["board", "none"]),
            arg(
                "--benchmark",
                default="000300.SH",
                help="回测基准指数代码，空串或 none 关闭",
            ),
            flag("--validation", "追加运行验证期组合优化与成本回测"),
            arg(
                "--weights-out",
                metavar="NPZ",
                help="导出目标权重 NPZ（兼容 backtest weights）",
            ),
            arg("--html", metavar="HTML", help="额外导出回测 Tearsheet HTML"),
            arg("--title", help="自定义组合报告标题"),
            flag("--no-png", "登记报告中心时跳过 PNG"),
            flag("--no-register", "不登记到本地报告中心"),
        ),
        heavy=True,
    ),
    Command(
        "ml fuse",
        "ml_cmd:fuse",
        "滚动训练多模型（线性/GBDT/截面 MLP/ISAB 注意力/时序 GRU）并因果融合为统一 Alpha 面板 NPZ",
        "ashare ml fuse --feature-set basic --models ridge,lgbm,mlp --blend rank_icir --json",
        (
            arg("entries", nargs="*", help="作为特征的因子库条目 ID 或名称"),
            arg("--expr", action="append", help="额外纳入的原始特征表达式，可重复"),
            arg(
                "--feature-set",
                choices=["basic"],
                help="加入内置基础特征集（basic）",
            ),
            arg(
                "--models",
                default="ridge,lgbm,mlp",
                help="逗号分隔模型名：ridge / lasso / elasticnet / lgbm / lgbm_rank / mlp / cs_attn / gru",
            ),
            arg(
                "--label",
                default="ret5",
                choices=["ret1", "ret5", "ret10", "ret20"],
                help="滚动训练目标收益标签",
            ),
            arg(
                "--blend",
                default="rank_mean",
                choices=["equal", "rank_mean", "rank_icir"],
                help="多模型因果集成方式",
            ),
            arg(
                "--blend-lookback",
                type=int,
                default=60,
                help="rank_icir 滚动回看交易日数",
            ),
            arg(
                "--retrain",
                default="quarter",
                choices=["month", "quarter", "halfyear", "year"],
            ),
            arg(
                "--train-days",
                type=int,
                help="每折训练窗口交易日数（默认按样本长度自适应）",
            ),
            arg("--valid-days", type=int, default=60, help="每折早停验证窗口交易日数"),
            arg(
                "--loss",
                default="ic",
                choices=["ic", "rank_ic", "mse"],
                help="神经网络截面损失函数",
            ),
            arg("--epochs", type=int, default=20, help="神经网络最大训练轮数"),
            arg("--lookback", type=int, default=10, help="时序模型（gru）历史回看步数"),
            arg(
                "--backend",
                default="auto",
                choices=["auto", "mlx", "torch", "numpy"],
                help="神经网络后端（auto 优先 MLX/PyTorch，无 GPU 时自动走 NumPy）",
            ),
            arg("--universe", default="TOP1800", choices=["TOP800", "TOP1800", "ALL"]),
            arg(
                "--neutralize",
                default="industry",
                choices=["none", "industry", "cap", "cap+industry"],
            ),
            arg("--rebalance", type=int, default=5),
            arg("--trade-at", default="open", choices=["open", "close"]),
            arg("--seed", type=int, default=0),
            flag("--validation", "追加展示验证期融合表现（严禁触碰测试期）"),
            arg("--save-signal", metavar="NPZ", help="输出统一 Alpha 面板 NPZ 路径"),
            flag("--report", "登记融合因子的离线报告到报告中心"),
            flag("--no-png", "登记报告时跳过 PNG"),
            arg("--title", help="自定义报告标题"),
        ),
        heavy=True,
    ),
    Command(
        "memory status",
        "memory:status",
        "查看全局探索记忆地图、累计试验数与 Bonferroni t 门槛",
        "ashare memory status --json",
    ),
    Command(
        "memory log",
        "memory:log",
        "查询历史 sweep 探索会话记录",
        "ashare memory log --limit 20 --json",
        (
            arg("--family", default="", help="按因子家族筛选"),
            arg("--group", default="", help="按字段分组筛选"),
            arg("--limit", type=int, default=30, help="最多返回条数（1–200）"),
        ),
    ),
    Command(
        "memory note",
        "memory:note",
        "记录研究假设、结论或死胡同，供跨会话复用",
        "ashare memory note '低换手波动溢价' --family vol --status validated --json",
        (
            arg("title", help="假设或结论标题"),
            arg("--family", default="general", help="所属因子家族"),
            arg(
                "--status",
                default="open",
                choices=["open", "validated", "rejected", "promoted"],
            ),
            arg("--notes", default="", help="详细备注或依据"),
            arg("--entry", action="append", help="关联的因子库条目 ID，可重复"),
        ),
    ),
    Command(
        "eval factor",
        "research:evaluate",
        "单因子完整评估，止于验证期末",
        "ashare eval factor 'rank(turnover)' --json",
        (arg("expression"), arg("--rebalance", type=int, default=5), arg("--output")),
        True,
    ),
    Command(
        "mine run",
        "research:mine",
        "枚举、随机、进化或 LLM 挖掘",
        "ashare mine run --strategy random --count 20 --json",
        (
            arg(
                "--strategy",
                choices=["enumerate", "random", "evolution", "llm"],
                default="random",
            ),
            arg("--count", type=int, default=20),
            arg("--seed", type=int, default=0),
            arg("--screen-t", type=float, default=1.0),
            arg("--root"),
            arg(
                "--research-field",
                action="append",
                help="加入一个财报或资金流字段，可重复",
            ),
            arg(
                "--llm-args",
                default="",
                help="传给已有 LLM CLI 的参数字符串，不可含密钥",
            ),
        ),
        True,
    ),
    Command(
        "mine status",
        "research:mine_status",
        "挖掘次数和留出段状态",
        "ashare mine status --json",
        (arg("--root"),),
    ),
    Command(
        "mine ledger",
        "research:ledger",
        "读取挖掘台账",
        "ashare mine ledger --json",
        (arg("--root"), arg("--limit", type=int, default=50)),
    ),
    Command(
        "mine unlock",
        "research:unlock",
        "解锁一次搜索的留出段",
        "ashare mine unlock SEARCH --once --json",
        (arg("search"), arg("--root"), flag("--once")),
        True,
    ),
    Command(
        "report show",
        "reports:show",
        "读取已保存的 Tearsheet",
        "ashare report show report.json --json",
        (
            arg("path"),
            arg("--section", action="append"),
            *DATES,
            arg("--lang", default="zh", choices=["zh", "en"]),
        ),
    ),
    Command(
        "report html",
        "reports:html",
        "生成 Tearsheet HTML，可选登记到报告中心",
        "ashare report html report.json --output report.html --json",
        (
            arg("path"),
            arg("--output", required=True),
            flag("--register", "同时登记到报告中心供 Web 报告查看器浏览"),
            arg("--title", help="登记时的自定义标题"),
        ),
    ),
    Command(
        "report factor",
        "reports:factor",
        "生成单因子评估报告（离线 HTML + PNG + 精简摘要），默认登记到报告中心",
        "ashare report factor ENTRY --json",
        (
            arg("target", help="因子库条目 ID/名称，或任意因子表达式"),
            arg("--universe", help="覆盖股票池（TOP800、TOP1800、ALL）"),
            arg("--neutralize", help="覆盖中性化（none、industry、cap、cap+industry）"),
            arg("--rebalance", type=int, help="覆盖调仓间隔交易日"),
            arg("--decay", type=int, help="覆盖连续权重衰减天数"),
            flag("--weights-portfolio", "改用连续权重组合"),
            arg("--trade-at", choices=["open", "close"], help="覆盖成交价时点"),
            flag("--compare-neutral", "叠加行业中性/不中性化对比曲线"),
            arg("--title", help="自定义报告标题"),
            arg("--html", metavar="HTML", help="额外导出离线 HTML 到指定路径"),
            arg("--png", metavar="PNG", help="额外导出高清 PNG 到指定路径"),
            flag("--no-png", "跳过 PNG 渲染以加快批量出报告"),
            flag("--no-register", "不登记到本地报告中心"),
        ),
        heavy=True,
    ),
    Command(
        "report compare",
        "reports:compare",
        "生成多因子横向对比报告（离线 HTML + PNG + 等权组合与相关性诊断）",
        "ashare report compare A B --json",
        (
            arg("entries", nargs="+", help="2–8 个因子库条目 ID 或名称"),
            flag("--validation", "包含验证期对比（默认隐藏以防过拟合）"),
            arg("--title", help="自定义报告标题"),
            arg("--html", metavar="HTML", help="额外导出离线 HTML 到指定路径"),
            arg("--png", metavar="PNG", help="额外导出高清 PNG 到指定路径"),
            flag("--no-png", "跳过 PNG 渲染"),
            flag("--no-register", "不登记到本地报告中心"),
        ),
    ),
    Command(
        "report list",
        "reports:list_reports",
        "列出报告中心已生成的报告",
        "ashare report list --json",
        (
            arg(
                "--kind",
                choices=["factor", "compare", "backtest"],
                help="按报告类型筛选",
            ),
            arg("--query", default="", help="按标题、表达式或条目关键词搜索"),
            arg("--limit", type=int, default=30, help="最多返回条数（1–500）"),
        ),
    ),
    Command(
        "data status",
        "data:data_status",
        "快速读取面板元数据",
        "ashare data status --json",
    ),
    Command(
        "data fields",
        "data:fields",
        "字段、单位和可知时点",
        "ashare data fields --json",
        (
            flag("--include-research", "包含财报、资金流、事件等全部研究字段"),
            arg("--group", action="append", help="只取指定字段组，可重复，匹配任一组"),
            arg(
                "--require-flag",
                action="append",
                help="必须带有指定质量标记，可重复，要求全部命中",
            ),
            arg(
                "--exclude-flag",
                action="append",
                help="排除带有指定质量标记的字段，可重复",
            ),
            arg(
                "--min-train",
                type=float,
                help="下载版 2016 至 2024 年 TOP1800 在市覆盖率下限，0 到 1",
            ),
            arg(
                "--tier",
                choices=[
                    "高覆盖候选",
                    "按样本使用",
                    "事件或期末",
                    "需复核",
                    "状态或核查",
                    "仅交易约束",
                    "全空或常数",
                ],
                help="按下载版质量层筛选，自动包含研究字段",
            ),
            flag("--varying-only", "只保留下载版有值、非常数、可写入表达式的字段"),
            flag(
                "--unique-values",
                "筛选后只保留非常数表达式列，全期在市同值组按字段名取首个",
            ),
            arg(
                "--min-recent", type=float, help="下载版近 252 日在市覆盖率下限，0 到 1"
            ),
            arg(
                "--min-recent-cs-days",
                type=int,
                help="下载版近 252 日至少 20 只有值且有差异的天数下限",
            ),
            flag("--summary", "统计下载版匹配字段数、质量层、分组和各项标记数"),
            flag("--names-only", "只列字段名，可与质量筛选组合"),
            arg("--limit", type=int, help="最多返回字段条数（防止撑爆上下文）"),
            arg("--offset", type=int, default=0, help="分页偏移量"),
            arg("--output", help="将筛选结果写入 .json/.csv/.txt，stdout 仅返回摘要"),
        ),
    ),
    Command(
        "data field",
        "data:field",
        "单个字段说明",
        "ashare data field close --json",
        (arg("name"),),
    ),
    Command(
        "data search",
        "data:search",
        "按关键词查字段或证券",
        "ashare data search 收盘 --json",
        (arg("query"), arg("--limit", type=int, help="字段与证券各自最多返回条数")),
    ),
    Command(
        "data quote",
        "data:quote",
        "仅读取一只证券最近 N 天",
        "ashare data quote 000001.SZ --days 5 --json",
        (
            arg("symbol"),
            arg("--days", type=int, default=5),
            flag("--adjusted", "按 alpha 口径复权价格和成交量"),
            *DATES,
        ),
    ),
    Command(
        "data locations",
        "data:locations",
        "不扫描全目录的位置检查",
        "ashare data locations --json",
    ),
    Command(
        "jobs list",
        "jobs:list_jobs",
        "查询 CLI 任务",
        "ashare jobs list --json",
        (arg("--limit", type=int, default=50),),
    ),
    Command(
        "jobs show",
        "jobs:show",
        "查询任务和结果",
        "ashare jobs show JOB --json",
        (arg("job"),),
    ),
    Command(
        "jobs cancel",
        "jobs:cancel",
        "取消排队或运行中的 CLI 任务",
        "ashare jobs cancel JOB --json",
        (arg("job"),),
    ),
]

# 转调的每个叶子命令也必须登记。额外参数原样交给现有入口。
FORWARDS = {
    "data sync": ("ashare.data.__main__", ["sync"]),
    "data verify": ("ashare.data.__main__", ["verify"]),
    "data sync-research": ("ashare.data.__main__", ["sync-research"]),
    "data sync-equity": ("ashare.data.__main__", ["sync-equity"]),
    "data verify-research": ("ashare.data.__main__", ["verify-research"]),
    "data export-fields": ("ashare.data.__main__", ["export-fields"]),
    "data build-panel": ("ashare.data.__main__", ["build-panel"]),
    **{
        f"{group} {command}": ("ashare.data.__main__", [f"{command}-{group}"])
        for group in ("futures", "funds")
        for command in ("sync", "build", "verify")
    },
    **{
        f"crypto {command}": ("ashare.data.crypto.__main__", [command])
        for command in (
            "sync",
            "build",
            "verify",
            "signals-sync",
            "signals-build",
            "signals-verify",
        )
    },
    "spec": ("ashare.data.spec.__main__", []),
    "crypto metrics": ("ashare.data.crypto.metrics", []),
    "data oss": ("ashare.data.__main__", ["oss"]),
    "paper plugins": ("ashare.paper.ops.cli", ["plugins"]),
    "paper daily": ("ashare.paper.ops.cli", ["daily"]),
    "paper status": ("ashare.paper.__main__", ["status"]),
    "paper run": ("ashare.paper.__main__", ["start"]),
    "platform serve": ("ashare.platform.__main__", ["--service-results"]),
}
for name, (module, prefix) in FORWARDS.items():
    COMMANDS.append(
        Command(
            name,
            "forward:run",
            f"转调 {module} {' '.join(prefix)}".rstrip(),
            f"ashare {name} --json -- --help",
            (),
            name not in ("paper status", "paper plugins", "platform serve"),
            True,
        )
    )
COMMANDS.append(
    Command(
        "platform service",
        "forward:service",
        "管理既有常驻服务目标",
        "ashare platform service status --json",
        (
            arg(
                "action",
                choices=["install", "restart", "stop", "status"],
                default="status",
                nargs="?",
            ),
        ),
    )
)
COMMANDS.extend(
    [
        Command(
            "paper report",
            "reports:paper_report",
            "读取账户目录的 latest.json",
            "ashare paper report ACCOUNT --json",
            (arg("directory", nargs="?", help="默认使用模拟盘数据目录"),),
        ),
        Command(
            "timing",
            "discovery:timing",
            "只读择时研究指南或检查研究设定，不预约验证和确认",
            "ashare timing guide --json",
            (
                arg("action", choices=["guide", "check"], nargs="?", default="guide"),
                arg("path", nargs="?", help="check 所需的研究设定 JSON"),
            ),
        ),
    ]
)
BTC_SELECTION = (
    arg("--name", action="append", help="目录名称，可重复"),
    arg("--family", action="append", help="因子族，可重复"),
    arg("--expr", action="append", help="BTC 小时表达式或参数扫描，可重复"),
    arg("--file", help="UTF-8 每行一式，- 读标准输入"),
)
BTC_INPUTS = (
    arg("study", help="单币择时研究设定 JSON"),
    *BTC_SELECTION,
    arg("--data", help="小时数据根，默认由 crypto 位置解析"),
    arg("--version", help="指定小时面板版本"),
    flag("--spot", "读取同标的现货"),
    arg("--metrics-root", help="合约指标根，整点匹配"),
    arg("--source", action="append", help="最大年龄小时数=观测表.parquet，可重复"),
    arg("--market", help="最大年龄小时数=市场长表.parquet，按发布时间聚合"),
)
COMMANDS.extend(
    [
        Command(
            "btc catalog",
            "btc:catalog",
            "列出或展开 BTC 通用模板，无需行情",
            "ashare btc catalog --family price --json",
            BTC_SELECTION,
        ),
        Command(
            "btc sweep",
            "btc:sweep",
            "挖掘期小时因子批量扫描，按目标与期限分别排名",
            "ashare btc sweep study.json --family price --hours 4,24 --json",
            (
                *BTC_INPUTS,
                arg("--hours", default="1,4,24,168"),
                arg(
                    "--targets",
                    default="return",
                    help="return、volatility、downside，逗号分隔",
                ),
                arg("--top", type=int, default=10),
                arg("--min-samples", type=int, default=100),
                arg("--max-corr", type=float, default=1.0),
            ),
            heavy=True,
        ),
        Command(
            "btc evaluate",
            "btc:evaluate",
            "按 Study 设定做挖掘期日频正式检验",
            "ashare btc evaluate study.json --name momentum_168h --json",
            BTC_INPUTS,
            heavy=True,
        ),
        Command(
            "btc combine",
            "btc:combine",
            "只在挖掘期按日滚动拟合，对照永续持有和趋势",
            "ashare btc combine study.json --expr 'ts_delta(close,[24,168])' --method ridge --json",
            (
                *BTC_INPUTS,
                arg("--method", choices=["equal", "ic", "ridge"], default="equal"),
                arg("--train-days", type=int, default=365),
                arg("--refit-days", type=int, default=30),
                arg("--penalty", type=float, default=1.0),
                flag("--long-only"),
                flag("--positions", "附每日可交易时刻与目标仓位"),
            ),
            heavy=True,
        ),
    ]
)
REGISTRY = {command.name: command for command in COMMANDS}
