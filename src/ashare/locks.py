"""跨模块共用的文件锁；数据层和研究台账都从这里取，不经数据层内部模块。"""

from contextlib import contextmanager


@contextmanager
def lock(path, *, shared=False, blocking=True):
    import fcntl

    # 加锁只用文件描述符。正常路径不创建文本缓冲，也不重复创建目录。
    try:
        stream = path.open("ab", buffering=0)
    except FileNotFoundError:
        path.parent.mkdir(parents=True, exist_ok=True)
        stream = path.open("ab", buffering=0)
    with stream:
        mode = fcntl.LOCK_SH if shared else fcntl.LOCK_EX
        fcntl.flock(stream, mode | (0 if blocking else fcntl.LOCK_NB))
        yield
