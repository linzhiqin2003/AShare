"""A failed Broker constructor has no caller available to close its journal."""

import pytest
from paperbroker import Broker, journal


@pytest.mark.parametrize("read_only", [False, True])
def test_symbol_sync_interruption_closes_journal(tmp_path, monkeypatch, read_only):
    with Broker(["A"], journal=tmp_path) as original:
        before = original.dump()
    handles = []

    def fail(broker):
        handles.append(broker.journal.handle)
        raise KeyboardInterrupt("symbol sync interrupted")

    with monkeypatch.context() as m:
        m.setattr(Broker, "_sync_symbols", fail)
        with pytest.raises(KeyboardInterrupt, match="symbol sync") as error:
            Broker(["A"], journal=tmp_path, read_only=read_only)
    assert len(handles) == 1 and handles[0].closed
    with Broker(["A"], journal=tmp_path) as retry:
        assert retry.dump() == before
    # Keep the traceback, and therefore the incomplete Broker, alive through retry.
    assert error.value.__traceback__ is not None


def test_failed_startup_append_releases_lock_without_discarding_log(
    tmp_path, monkeypatch
):
    with Broker(["A"], journal=tmp_path):
        pass
    failure = OSError("injected sync error")

    def fail_sync(fd):
        raise failure

    with monkeypatch.context() as m:
        m.setattr(journal, "sync_file", fail_sync)
        with pytest.raises(OSError, match="injected sync error") as error:
            Broker(["A", "B"], journal=tmp_path)
    assert error.value is failure

    # The full record was flushed before the failed sync. Reopening should
    # consume that exact record once, without a duplicate append.
    log = tmp_path / "events.jsonl"
    written = log.read_bytes()
    assert len(written.splitlines()) == 1
    with Broker(["A", "B"], journal=tmp_path) as retry:
        assert retry.symbols == ["A", "B"]
        assert retry.request_id == retry.journal.sequence == 1
        assert log.read_bytes() == written
        with pytest.raises(BlockingIOError):
            Broker(["A", "B"], journal=tmp_path)
    assert error.value.__traceback__ is not None


def test_cleanup_error_does_not_replace_startup_error(tmp_path, monkeypatch):
    def fail(broker):
        raise ValueError("invalid profile")

    close = journal.Journal.close

    def close_then_fail(log):
        close(log)
        raise OSError("device error")

    with monkeypatch.context() as m:
        m.setattr(Broker, "_sync_symbols", fail)
        m.setattr(journal.Journal, "close", close_then_fail)
        with pytest.raises(
            ValueError,
            match="^invalid profile\nJournal close also failed: device error$",
        ) as error:
            Broker(["A"], journal=tmp_path)
    assert str(error.value) == "invalid profile"
    assert error.value.args == ("invalid profile",)
    assert error.value.__notes__ == ["Journal close also failed: device error"]
    with Broker(["A"], journal=tmp_path) as retry:
        assert retry.symbols == ["A"]
