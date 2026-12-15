"""Closed journals must not keep a native engine and its history alive."""

import gc
import weakref

import pytest
from paperbroker import Broker


@pytest.mark.parametrize("read_only", [False, True])
def test_closed_journal_does_not_own_account(tmp_path, read_only):
    with Broker(["A"], journal=tmp_path) as seed:
        assert seed.session(1, 1, "continuous")["accepted"]
    with Broker(["A"], journal=tmp_path, read_only=read_only) as account:
        log = account.journal
        owner = weakref.ref(account)
        before = account.dump(), account.events(after=0), account.account()
        assert log.broker is account
    account.close()
    assert log.handle.closed and log.broker is account
    assert (account.dump(), account.events(after=0), account.account()) == before
    message = "read-only journal" if read_only else "journal failed"
    with pytest.raises(RuntimeError, match=message):
        account.checkpoint()
    with pytest.raises(RuntimeError, match=message):
        log.gc()
    with pytest.raises(RuntimeError, match=message):
        account.transfer(100, 2)
    assert account.dump() == before[0]
    del account
    gc.collect()
    assert owner() is None
    with pytest.raises(RuntimeError, match="closed journal"):
        _ = log.broker
    log.close()


def test_open_journal_keeps_owner_until_close(tmp_path):
    log = Broker(["A"], journal=tmp_path).journal
    owner = weakref.ref(log.broker)
    try:
        gc.collect()
        assert owner() is log.broker
        assert log.broker.session(1, 1, "continuous")["accepted"]
    finally:
        log.close()
    gc.collect()
    assert owner() is None
    with Broker(["A"], journal=tmp_path) as retry:
        assert retry.request_id == 1


def test_failed_recovery_releases_owner(tmp_path, monkeypatch):
    from paperbroker.journal import Journal

    seen = []

    def fail(self):
        seen.append((self, weakref.ref(self.broker)))
        raise ValueError("incomplete manifest")

    monkeypatch.setattr(Journal, "_recover", fail)
    with pytest.raises(ValueError, match="incomplete manifest"):
        Broker(["A"], journal=tmp_path)
    ((log, owner),) = seen
    assert log.handle.closed
    gc.collect()
    assert owner() is None
