"""使用实际 spawn 管道复现工作进程异常退出后父进程遗留的端点。"""

import multiprocessing as mp
import threading

import pytest

from ashare.platform.workers import start_worker


def _block(incoming, outgoing, ready):
    ready.set()
    threading.Event().wait(60)


def _echo(incoming, outgoing):
    while (body := incoming.get()) is not None:
        outgoing.put(body)


def _cleanup(process, incoming, outgoing):
    if process.is_alive():
        process.kill()
    process.join(10)
    assert not process.is_alive()
    for channel in (incoming, outgoing):
        channel.cancel_join_thread()
        channel.close()
    process.close()


def test_cancel_large_message_releases_sender():
    ctx = mp.get_context("spawn")
    ready = ctx.Event()
    process, incoming, outgoing = start_worker(ctx, _block, ready)
    try:
        assert ready.wait(20)
        incoming.put(b"x" * (4 << 20))
        sender = incoming._thread
        assert sender.is_alive()
        process.terminate()
        process.join(10)
        assert process.exitcode is not None
        incoming.cancel_join_thread()
        incoming.close()
        sender.join(5)
        assert not sender.is_alive()
    finally:
        _cleanup(process, incoming, outgoing)


def test_output_reaches_eof_when_last_producer_exits():
    ctx = mp.get_context("spawn")
    process, incoming, outgoing = start_worker(ctx, _echo)
    try:
        for body in (b"x", b"y" * (2 << 20), b"end"):
            incoming.put(body)
            assert outgoing.get(timeout=20) == body
        incoming.put(None)
        process.join(10)
        assert process.exitcode == 0
        with pytest.raises(EOFError):
            outgoing.get(timeout=1)
    finally:
        _cleanup(process, incoming, outgoing)


class _ObservedRequest:
    def __init__(self, encoded):
        self.encoded = encoded

    def __reduce__(self):
        self.encoded.set()
        return bytes, (b"pending",)


def _delayed_reader(incoming, outgoing):
    import queue

    for _ in range(8):
        try:
            incoming.get(timeout=0.001)
        except queue.Empty:
            continue
        raise AssertionError("提前收到了请求")
    outgoing.put("waiting")
    outgoing.put(incoming.get(timeout=10))
    threading.Event().wait(60)


def test_polling_timeout_does_not_schedule_spurious_sends():
    ctx = mp.get_context("spawn")
    process, incoming, outgoing = start_worker(ctx, _delayed_reader)
    try:
        assert outgoing.get(timeout=20) == "waiting"
        incoming.put("first")
        assert outgoing.get(timeout=20) == "first"
        encoded = threading.Event()
        incoming.put(_ObservedRequest(encoded))
        process.terminate()
        process.join(10)
        incoming.cancel_join_thread()
        incoming.close()
        incoming._thread.join(5)
        assert not incoming._thread.is_alive()
        assert not encoded.is_set()
    finally:
        _cleanup(process, incoming, outgoing)


def _producer(outgoing):
    outgoing.put(b"child")


def _coordinator(incoming, outgoing):
    child = mp.get_context("spawn").Process(target=_producer, args=(outgoing,))
    child.start()
    child.join(20)
    assert child.exitcode == 0
    outgoing.put(b"parent")


def test_result_queue_accepts_nested_producers():
    ctx = mp.get_context("spawn")
    process, incoming, outgoing = start_worker(ctx, _coordinator)
    try:
        assert outgoing.get(timeout=30) == b"child"
        assert outgoing.get(timeout=10) == b"parent"
        process.join(10)
        assert process.exitcode == 0
        with pytest.raises(EOFError):
            outgoing.get(timeout=1)
    finally:
        _cleanup(process, incoming, outgoing)


def test_reader_disappears_mid_transfer():
    from ashare.platform.workers import _Requests

    ctx = mp.get_context("spawn")
    reader, writer = ctx.Pipe(duplex=False)
    wait_ready, signal_ready = ctx.Pipe(duplex=False)
    with reader, signal_ready:
        incoming = _Requests(writer, wait_ready)
        try:
            signal_ready.send_bytes(b"")
            incoming.put(b"x" * (4 << 20))
            assert reader.poll(10)
            # 已写入首字节，剩余正文超过管道容量。模拟工作进程此时被取消。
            reader.close()
            incoming.cancel_join_thread()
            incoming.close()
            incoming._thread.join(5)
            assert not incoming._thread.is_alive()
            assert writer.closed and wait_ready.closed
        finally:
            incoming.close()


def _interrupt_result(incoming, outgoing):
    outgoing.put(b"x" * (4 << 20))
    threading.Event().wait(60)


def test_partial_result_unblocks_after_last_producer_dies():
    ctx = mp.get_context("spawn")
    process, incoming, outgoing = start_worker(ctx, _interrupt_result)
    consumer = None
    finished = threading.Event()
    errors = []

    def consume():
        try:
            outgoing.get()
        except (EOFError, OSError) as exc:
            errors.append(exc)
        finally:
            finished.set()

    try:
        assert outgoing._reader.poll(20)
        process.kill()
        process.join(10)
        assert process.exitcode is not None
        # Queue.get(timeout=...) 只约束首字节，不能为半条消息的后半部分设超时。
        consumer = threading.Thread(target=consume, daemon=True)
        consumer.start()
        assert finished.wait(5)
        assert len(errors) == 1
    finally:
        outgoing._writer.close()
        if consumer is not None:
            consumer.join(5)
        _cleanup(process, incoming, outgoing)
