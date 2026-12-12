"""研究和回测调度器共用的进程启动与异常收尾。"""

import logging
import time
from contextlib import ExitStack

LOG = logging.getLogger("ashare.platform")


def start_worker(context, target, *args):
    """启动成功后再移交队列，避免启动失败留下未启动的进程或半套句柄。"""
    with ExitStack() as stack:
        incoming = context.Queue()
        stack.callback(incoming.close)
        outgoing = context.Queue()
        stack.callback(outgoing.close)
        process = context.Process(target=target, args=(incoming, outgoing, *args))
        process.start()
        stack.pop_all()
        return process, incoming, outgoing


class PendingFinishes:
    """保留需要补写的终态，不占用进程名额。调用者持有调度锁。"""

    def __init__(self):
        self.items = {}
        self.next_try = 0.0

    def record(self, finish, key, status, elapsed=None):
        try:
            finish(key, status, elapsed)
        except Exception:
            LOG.exception("暂时无法记录任务终态 job=%s", key)
            self.items[key] = (status, elapsed)
            self.next_try = time.monotonic() + 0.25

    def retry(self, finish):
        if not self.items or time.monotonic() < self.next_try:
            return
        for key, args in list(self.items.items()):
            try:
                finish(key, *args)
            except Exception:
                LOG.exception("补写终态失败，暂停新任务调度")
                self.next_try = time.monotonic() + 2
                break
            del self.items[key]
