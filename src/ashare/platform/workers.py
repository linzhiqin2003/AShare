"""研究和回测调度器共用的进程启动与异常收尾。"""

import logging
import queue
import threading
import time
import weakref
from contextlib import ExitStack

LOG = logging.getLogger("ashare.platform")
_STOP = object()


def close_after_failure(*resources):
    """初始化失败时按给定顺序释放资源，避免单项清理失败中断回收或覆盖原错。"""
    for resource in resources:
        if resource is not None:
            try:
                resource.close()
            except Exception:
                LOG.exception("平台初始化失败后关闭资源出错")


def _forward(pending, writer, ready):
    try:
        with writer, ready:
            while (message := pending.get()) is not _STOP:
                # 工作进程正在启动或尚未取下一项时，只保留原请求，不复制序列化正文。
                ready.recv_bytes()
                writer.send(message)
                del message
    except (EOFError, BrokenPipeError, ConnectionResetError):
        # 取消或接收进程退出。调度器负责记录任务的终态。
        return
    except Exception:
        # 发送失败时关闭写端，让工作进程和监控线程都能退出本次任务。
        LOG.exception("发送工作进程请求失败")


class _Requests:
    """父进程是请求的唯一写者。提交仍异步，持有调度锁时不会等大消息写入。"""

    def __init__(self, writer, ready):
        self.writer, self.ready = writer, ready
        self.pending = queue.SimpleQueue()
        self._thread = None
        self._stop = weakref.finalize(self, self.pending.put, _STOP)

    def put(self, message):
        if not self._stop.alive:
            raise ValueError("请求队列已关闭")
        if self._thread is None:
            sender = threading.Thread(
                target=_forward,
                args=(self.pending, self.writer, self.ready),
                name="QueueFeederThread",
                daemon=True,
            )
            sender.start()
            self._thread = sender
        self.pending.put(message)

    def cancel_join_thread(self):
        """工作进程已停止，丢弃尚未发送的任务。"""
        if self._stop.alive:
            while True:
                try:
                    self.pending.get_nowait()
                except queue.Empty:
                    return

    def close(self):
        self._stop()
        if self._thread is None:
            self.writer.close()
            self.ready.close()


class _Receiver:
    def __init__(self, reader, ready):
        self.reader, self.ready = reader, ready
        self.waiting = False

    def get(self, timeout=None):
        try:
            if not self.waiting:
                self.ready.send_bytes(b"")
                self.waiting = True
            # 回测进程定时检查父进程。轮询超时后沿用上次请求，避免累积通知。
            if timeout is not None and not self.reader.poll(timeout):
                raise queue.Empty
            self.waiting = False
            return self.reader.recv()
        except (EOFError, BrokenPipeError, ConnectionResetError):
            return None


def start_worker(context, target, *args):
    """启动成功后再移交队列，避免启动失败留下未启动的进程或半套句柄。"""
    with ExitStack() as stack:
        if hasattr(context, "Pipe"):
            reader, writer = context.Pipe(duplex=False)
            stack.callback(reader.close)
            stack.callback(writer.close)
            wait_ready, signal_ready = context.Pipe(duplex=False)
            stack.callback(wait_ready.close)
            stack.callback(signal_ready.close)
            incoming = _Requests(writer, wait_ready)
            receiver = _Receiver(reader, signal_ready)
        else:
            incoming = receiver = context.Queue()
        stack.callback(incoming.close)
        outgoing = context.Queue()
        stack.callback(outgoing.close)
        process = context.Process(target=target, args=(receiver, outgoing, *args))
        process.start()
        try:
            if incoming is not receiver:
                reader.close()
                signal_ready.close()
            if hasattr(outgoing, "_writer"):
                # 结果仍由多个子进程共享写入。Queue.close 不能单关写端，
                # 父进程保留它会使监控线程在写者中断后仍等不到 EOF。
                outgoing._writer.close()
        except BaseException:
            process.kill()
            process.join()
            raise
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
