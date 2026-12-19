"""登记的 BRAIN 等价规则；改写后仍由平台白名单解析。"""

import ast
import copy

RULES = {
    "ts_ir": {
        "arguments": 2,
        "equivalent": "ts_mean(x,d)/ts_std(x,d)",
        "note": "均值除以样本标准差，不年化",
    },
    "ts_std_dev": {
        "arguments": 2,
        "equivalent": "ts_std(x,d)",
        "note": "样本标准差，分母 n-1",
    },
}


def prepare(source):
    from ashare.factor.library import RESEARCH_FIELDS
    from ashare.platform.language import (
        MAX_NODES,
        OPERATORS,
        ExpressionError,
        _tree,
        parse,
    )

    tree, _ = _tree(source)
    changes = []

    class Rewrite(ast.NodeTransformer):
        def visit_Call(self, node):
            node = self.generic_visit(node)
            name = node.func.id
            if name not in RULES:
                return node
            if len(node.args) != RULES[name]["arguments"]:
                raise ExpressionError(f"函数 {name} 需要 2 个位置参数", node)
            if name not in changes:
                changes.append(name)
            if name == "ts_std_dev":
                node.func.id = "ts_std"
                return node
            result = ast.copy_location(
                ast.BinOp(
                    left=ast.Call(
                        func=ast.Name(id="ts_mean", ctx=ast.Load()),
                        args=copy.deepcopy(node.args),
                        keywords=[],
                    ),
                    op=ast.Div(),
                    right=ast.Call(
                        func=ast.Name(id="ts_std", ctx=ast.Load()),
                        args=node.args,
                        keywords=[],
                    ),
                ),
                node,
            )
            # CL1 回归：嵌套 ts_ir 会复制子树，必须在继续向外展开前限流。
            if sum(1 for _ in ast.walk(result)) > MAX_NODES:
                raise ExpressionError("等价改写后的表达式过于复杂", node)
            return result

    rewritten = ast.unparse(
        ast.fix_missing_locations(Rewrite().visit(copy.deepcopy(tree)))
    )
    try:
        variants = parse(source, rewrite=Rewrite().visit)
    except ExpressionError as error:
        if "未知函数" in str(error):
            from .core import CLIError

            raise CLIError(
                str(error), hint="可用算子：" + ", ".join(sorted(OPERATORS))
            ) from None
        raise
    warnings = price_warnings(tree)
    inputs = [RESEARCH_FIELDS.keys() & v.expression.fields for v in variants]
    if any(inputs):
        warnings.append("研究字段使用 disclosed 历史代理，不能证明当时已收到源数据。")
        from ashare.data import research_field

        risk = {}
        for name in sorted(set().union(*inputs)):
            note = research_field(name).get("caution")
            if note:
                risk.setdefault(note, []).append(name)
        warnings.extend("、".join(keys) + "，" + note for note, keys in risk.items())
    if any(
        "mf_reconciled" not in keys and any(k.startswith("mf_") for k in keys)
        for keys in inputs
    ):
        warnings.append("资金流未引用 mf_reconciled，金额对账偏差不会自动过滤。")
    return variants, {
        "source": source,
        "rewritten": rewritten,
        "rewrites": [{"operator": name, **RULES[name]} for name in changes],
        "warnings": warnings,
    }


def price_warnings(tree):
    from .data import ADJUSTED_FIELDS

    names = {name: name for name in (*ADJUSTED_FIELDS, "adj_factor")}
    for statement in tree.body:
        if isinstance(statement, ast.Assign) and isinstance(statement.value, ast.Name):
            names[statement.targets[0].id] = names.get(statement.value.id)
        for node in ast.walk(statement):
            if not isinstance(node, ast.BinOp):
                continue
            left, right = (
                names.get(getattr(item, "id", None)) for item in (node.left, node.right)
            )
            if (
                isinstance(node.op, ast.Mult)
                and "adj_factor" in (left, right)
                and any(v in ADJUSTED_FIELDS and v != "volume" for v in (left, right))
            ) or (
                isinstance(node.op, ast.Div)
                and (left, right) == ("volume", "adj_factor")
            ):
                return [
                    "alpha 价格和成交量已自动复权，再用 adj_factor 可能重复复权。仅提示，不改写。"
                ]
    return []
