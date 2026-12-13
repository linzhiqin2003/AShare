"""原始表的完整 JSON 字节流，供写前检查和分页判重使用。"""

import hashlib

# 按行和列限制每批编码的数据量。长文本本身的字节数没有固定上限。
_BATCH_CELLS = 131_072


class _Blocks(list):
    """直接保留写入器交付的字节块，避免再复制成一份缓冲区和 Unicode 字符串。"""

    def write(self, data):
        if data:
            self.append(data)
        return len(data)

    def flush(self):
        pass


def _encoded(table):
    blocks = _Blocks()
    # 过滤可能留下中间空块，部分 Polars 版本的 JSON 写入器会提前结束。
    table.rechunk().write_json(blocks)
    return blocks


def chunks(table):
    """产生与整表合块后相同的 JSON 数组，保留列顺序和 Polars 的数值格式。"""
    if table.height * table.width <= _BATCH_CELLS:
        yield from _encoded(table)
        return
    rows = max(1, _BATCH_CELLS // table.width)
    for start in range(0, len(table), rows):
        blocks = _encoded(table.slice(start, rows))
        if start:
            blocks[0] = b"," + blocks[0][1:]  # 后续批的左括号换成元素分隔符
        if start + rows < len(table):
            blocks[-1] = blocks[-1][:-1]  # 仅末批保留右括号
        yield from blocks
        del blocks


def digest(table):
    h = hashlib.sha256()
    for block in chunks(table):
        h.update(block)
    return h.hexdigest()


def contains(table, text):
    """对序列化结果做与整串相同的子串检查，包含跨多个批次的匹配。"""
    needle = text.encode("utf-8", "surrogatepass") if text else b""
    overlap = len(needle) - 1
    tail = b""
    for block in chunks(table):
        if not needle:
            continue
        if needle in block or (tail and needle in tail + block[:overlap]):
            return True
        if overlap:
            tail = (tail + block[-overlap:])[-overlap:]
    return False
