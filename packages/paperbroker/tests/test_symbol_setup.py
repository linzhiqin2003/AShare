"""Opening and extending an instrument universe preserves its durable identity."""

import json
from dataclasses import asdict

import pytest
from paperbroker import Broker, Costs, Instrument, Lots, MarketConfig, api
from paperbroker.journal import canonical


def config_for(names):
    special = Instrument(
        tick=1,
        t_plus_one=False,
        costs=Costs(9, 1, 2, 3, 4, 5, 6),
        lots=Lots(1, 10),
        profile_id="etf-v2",
    )
    return MarketConfig(
        lots=Lots(10, 10),
        utc_offset_seconds=-3600,
        dividend_tax_ppm=200,
        instruments={s: special for s in names[1::3]},
    )


def test_default_profiles_expand_once_and_own_their_terms(monkeypatch):
    names = ["ABC", "DEF", "XYZ", "B", "E", "F", "G", "H"]
    cfg = config_for(names)
    expected = [api.native_profile(cfg, s) for s in names]
    seen = []
    as_dict = api.asdict

    def record(item):
        if isinstance(item, Instrument):
            seen.append(item.profile_id)
        return as_dict(item)

    monkeypatch.setattr(api, "asdict", record)
    native = api.native_config(cfg, names, 300.5)
    profiles = native["instruments"]
    assert list(profiles) == expected
    assert seen.count("cash-equity-v1") <= 1
    assert native["costs"] == {
        "commission_ppm": 250,
        "minimum": 50000,
        "sell_tax_ppm": 500,
    }
    assert native["lots"] == asdict(cfg.lots)
    assert native["initial_cash"] == 3005000
    for i, profile in enumerate(profiles):
        assert profile["name"] == names[i]
        profile["costs"]["minimum"] = -1
        profile["lots"]["step"] = -2
        assert profiles[i + 1 :] == expected[i + 1 :]
    assert native["costs"]["minimum"] == cfg.costs.minimum
    assert native["lots"]["step"] == 10
    assert api.native_config(cfg, names, 300.5)["instruments"] == expected


def test_manifest_and_append_do_not_materialize_the_account(tmp_path, monkeypatch):
    names = ["A", "ETF", "C", "D", "E", "F"]
    cfg = config_for(names)
    before = Broker.dump

    def unexpected(*args):
        raise AssertionError("symbol metadata should not need a full account dump")

    monkeypatch.setattr(Broker, "dump", unexpected)
    with Broker(names[:3], config=cfg, journal=tmp_path) as b:
        config = json.loads(before(b))["config"]
        assert (tmp_path / "manifest.json").read_bytes() == canonical(
            dict(version=3, symbols=names[:3], config=config)
        )
        b.session(50, 1, "continuous")
        result = b.append_symbols(names[3:])
        assert result["accepted"]
        assert b.symbols == names and b.symbol_ids == {
            s: i for i, s in enumerate(names)
        }
        assert not b.append_symbols(["D"], 51)["accepted"]
        assert b.symbols == names
        state = before(b)
    with Broker(names[::-1], config=cfg, journal=tmp_path, read_only=True) as restored:
        assert before(restored) == state
        assert restored.symbols == names
        assert restored.symbol_ids == {s: i for i, s in enumerate(names)}


def test_reopen_checks_also_unrequested_profiles_and_global_defaults(tmp_path):
    names = ["ONE", "TWO", "THREE"]
    cfg = config_for(names)
    with Broker(names, config=cfg, journal=tmp_path):
        pass
    path = tmp_path / "manifest.json"
    original = path.read_bytes()
    cfg.instruments["TWO"] = Instrument()
    with pytest.raises(ValueError, match="journal instrument profile mismatch"):
        Broker(["ONE"], config=cfg, journal=tmp_path)
    with pytest.raises(ValueError, match="journal configuration mismatch"):
        Broker(["TWO"], config=MarketConfig(), journal=tmp_path)
    assert path.read_bytes() == original


def test_adding_symbols_resynchronizes_only_once(monkeypatch):
    with Broker(["A"]) as b:
        original = b._sync_symbols
        calls = []

        def track():
            original()
            calls.append(list(b.symbols))

        monkeypatch.setattr(b, "_sync_symbols", track)
        assert b.append_symbols(["C", "B"], 1)["accepted"]
        assert calls == [["A", "C", "B"]]
        assert b.apply(
            dict(type="append", time=2, instruments=[api.native_profile(b.config, "D")])
        )["accepted"]
        assert calls[-1] == ["A", "C", "B", "D"]
