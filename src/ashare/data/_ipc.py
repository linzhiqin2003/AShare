"""按 Polars 写出的原始 IPC 字节更新哈希，沿用原来的内容版本。"""

import io


class _HashWriter:
    def __init__(self, digest):
        self.digest = digest

    def write(self, data):
        self.digest.update(data)
        return len(data)

    def flush(self):
        pass


def update_ipc_hash(digest, frame):
    # 小表走内置缓冲，避免大量 Python 回调。大表逐块提交，避免保留整份 IPC。
    if frame.estimated_size() < 8 * 1024 * 1024:
        buffer = io.BytesIO()
        frame.write_ipc(buffer)
        digest.update(buffer.getvalue())
    else:
        frame.write_ipc(_HashWriter(digest))
