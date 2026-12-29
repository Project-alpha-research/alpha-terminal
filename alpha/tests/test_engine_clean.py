"""Backtests on stocks run on the same clean daily bars as Home, and each result counts the drops.

Two seams: `clean.prepare` (pure once `lookup` and `clock` are replaced) and the engine's
`run`, `montecarlo` and `walkforward`. The expected rows come from one plain rule written here with
`datetime`, not from pandas and not from the cleaner: a row stays when its day is Monday to Friday
(or the class keeps weekends) and its day plus one day is at or before `now`.
"""

from __future__ import annotations

import json
import time
from collections.abc import Callable
from concurrent.futures import ThreadPoolExecutor
from datetime import UTC, datetime, timedelta

import pandas as pd
import pytest
from alpha_terminal.engine import clean, state
from alpha_terminal.engine.runner import AlphaEngine
from lse_terminal.backtest.contract import BacktestError

REAL_LOOKUP = clean.lookup  # kept before the autouse fixture of conftest replaces it
NOW = datetime(2026, 12, 9, 12, tzinfo=UTC)
DAYS = [(2026, 11, 27), (2026, 11, 28)] + [(2026, 11, 30)] + [(2026, 12, d) for d in (1, 2, 3, 4)]
DAYS += [(2026, 12, 5), (2026, 12, 7), (2026, 12, 8), (2026, 12, 9)]
S = 'trades = [{"entry_i": 0, "exit_i": len(df) - 1}]'
P = "# run: AAPL 1d\n" + S
DROP_SENTENCE = "Dropped 2 weekend stub bars and 1 unfinished bar."
UNKNOWN = (
    "The market's class is not known, so its bars on weekends and on days the exchange was closed "
    "were kept."
)
PRICES = ("open", "high", "low", "close", "volume")
KEYS = ("Misplaced", "Duplicate", "Forming", "Weekend", "ClosedDay", "BadClose")


def stamp(day: tuple[int, int, int], hour: int = 0) -> int:
    return int(datetime(*day, hour, tzinfo=UTC).timestamp())


def bars(days: list[tuple[int, int, int]] = DAYS) -> pd.DataFrame:
    opens = [100.0 + i for i in range(len(days))]
    return pd.DataFrame(
        {
            "ts": [stamp(d) for d in days],
            "open": opens,
            "high": [o + 2 for o in opens],
            "low": [o - 2 for o in opens],
            "close": [o + 1 for o in opens],
            "volume": [1000.0] * len(days),
        }
    )


def kept_days(keep_weekend: bool) -> list[tuple[int, int, int]]:
    """The plain rule of the order, with datetime only."""
    rows = []
    for day in DAYS:
        date = datetime(*day, tzinfo=UTC)
        if (keep_weekend or date.weekday() < 5) and date + timedelta(days=1) <= NOW:
            rows.append(day)
    return rows


def rows_of(frame: pd.DataFrame) -> list[int]:
    return [int(t) for t in frame["ts"]]


@pytest.fixture
def lookup_gives(monkeypatch: pytest.MonkeyPatch) -> Callable[[str | None], list[str]]:
    def set_class(asset_class: str | None) -> list[str]:
        asked: list[str] = []

        def fake(symbol: str) -> str | None:
            asked.append(symbol)
            return asset_class

        monkeypatch.setattr(clean, "lookup", fake)
        return asked

    return set_class


def counts() -> dict[str, int]:
    return dict(state.current().dropped)


def prepared(frame, symbol: str, script: str):
    """`prepare` in a call state, as the engine has it; returns the frame, the counts and notes."""
    with state.call("run") as made:
        out = clean.prepare(frame, symbol, script)
        return out, dict(made.dropped), list(made.notes)


def test_a_stock_loses_weekend_stub_bars_and_the_unfinished_bar(lookup_gives) -> None:
    lookup_gives("stock")
    out, dropped, notes = prepared(bars(), "AAPL", S)
    expected = bars()[[stamp(d) in [stamp(k) for k in kept_days(False)] for d in DAYS]]
    assert rows_of(out) == [stamp(d) for d in kept_days(False)]
    assert len(out) == 8
    assert out.reset_index(drop=True).equals(expected.reset_index(drop=True))
    assert list(out.columns) == list(bars().columns)
    assert dropped["weekend"] == 2 and dropped["forming"] == 1
    assert dropped["misplaced"] == dropped["duplicate"] == dropped["bad_close"] == 0
    assert notes == [DROP_SENTENCE]


def test_an_etf_is_the_same_as_a_stock(lookup_gives) -> None:
    lookup_gives("etf")
    out, _, notes = prepared(bars(), "SPY", S)
    assert rows_of(out) == [stamp(d) for d in kept_days(False)]
    assert notes == [DROP_SENTENCE]


@pytest.mark.parametrize("asset_class", ["crypto", "forex"])
def test_crypto_and_forex_keep_their_weekends(lookup_gives, asset_class: str) -> None:
    lookup_gives(asset_class)
    out, dropped, notes = prepared(bars(), "BTC", S)
    assert rows_of(out) == [stamp(d) for d in kept_days(True)]
    assert len(out) == 10
    assert dropped["weekend"] == 0 and dropped["forming"] == 1
    assert notes == ["Dropped 1 unfinished bar."]


def test_an_unknown_class_keeps_weekends_and_says_so(lookup_gives) -> None:
    lookup_gives(None)
    out, dropped, notes = prepared(bars(), "AAPL", S)
    assert len(out) == 10
    assert dropped["weekend"] == 0 and dropped["forming"] == 1
    assert notes == ["Dropped 1 unfinished bar. " + UNKNOWN]


def test_the_real_lookup_with_no_terminal_gives_none_quickly(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(clean, "lookup", REAL_LOOKUP)
    monkeypatch.setenv("ALPHA_TERMINAL_URL", "http://127.0.0.1:1")
    started = time.monotonic()
    out, dropped, notes = prepared(bars(), "AAPL", S)
    assert time.monotonic() - started < 5
    assert len(out) == 10
    assert dropped["weekend"] == 0 and dropped["forming"] == 1
    assert notes == ["Dropped 1 unfinished bar. " + UNKNOWN]


def test_the_market_is_named_by_the_argument_then_by_the_pin(lookup_gives) -> None:
    asked = lookup_gives("stock")
    out, _, notes = prepared(bars(), "", P)
    assert len(out) == 8 and notes == [DROP_SENTENCE]
    assert asked == ["AAPL"]
    asked.clear()
    prepared(bars(), "MSFT", P)
    assert asked == ["MSFT"]


def test_with_no_name_there_is_no_lookup(lookup_gives) -> None:
    asked = lookup_gives("stock")
    out, _, notes = prepared(bars(), "", S)
    assert asked == []
    assert len(out) == 10
    assert notes == ["Dropped 1 unfinished bar. " + UNKNOWN]


def test_nothing_to_drop_returns_the_same_frame_and_makes_no_lookup(lookup_gives) -> None:
    asked = lookup_gives("stock")
    week = bars(DAYS[2:7])
    out, dropped, notes = prepared(week, "AAPL", S)
    assert out is week
    assert dropped == dict.fromkeys(
        ("misplaced", "duplicate", "forming", "weekend", "closed_day", "bad_close"), 0
    )
    assert notes == [] and asked == []


THANKSGIVING = [(2024, 11, 27), (2024, 11, 28), (2024, 11, 29)]


def test_a_bar_on_a_closed_day_alone_asks_for_the_class_once(lookup_gives) -> None:
    asked = lookup_gives("etf")
    out, dropped, notes = prepared(bars(THANKSGIVING), "SPY", S)
    assert rows_of(out) == [stamp(THANKSGIVING[0]), stamp(THANKSGIVING[2])]
    assert dropped["closed_day"] == 1 and sum(dropped.values()) == 1
    assert notes == ["Dropped 1 bar on a day the exchange was closed."]
    assert asked == ["SPY"]


def test_a_bar_on_a_closed_day_stays_when_the_class_is_not_known(lookup_gives) -> None:
    lookup_gives(None)
    given = bars(THANKSGIVING)
    out, dropped, notes = prepared(given, "SPY", S)
    assert out is given and not any(dropped.values())
    assert notes == [UNKNOWN]


def test_every_fault_is_dropped_and_counted_in_order(lookup_gives) -> None:
    lookup_gives("stock")
    frame = bars()
    twice = frame.iloc[[3]].assign(close=500.0)  # Tue 12-01, the later row wins
    odd = frame.iloc[[4]].assign(ts=stamp(DAYS[4], 12))  # Wed 12-02 at 12:00
    frame = pd.concat([frame.iloc[:4], twice, frame.iloc[4:5], odd, frame.iloc[5:]])
    frame.loc[frame["ts"] == stamp(DAYS[5]), "close"] = 0.0  # Thu 12-03
    out, dropped, notes = prepared(frame.reset_index(drop=True), "AAPL", S)
    assert dropped == {
        "misplaced": 1,
        "duplicate": 1,
        "forming": 1,
        "weekend": 2,
        "closed_day": 0,
        "bad_close": 1,
    }
    assert float(out.loc[out["ts"] == stamp(DAYS[3]), "close"].iloc[0]) == 500.0
    assert notes == [
        "Dropped 2 weekend stub bars, 1 unfinished bar, 1 bar not stamped at 00:00 UTC, "
        "1 repeated day and 1 bar with a missing or zero close."
    ]


def test_everything_dropped_says_what_was_dropped_and_what_to_do(lookup_gives) -> None:
    lookup_gives("stock")
    with pytest.raises(BacktestError) as told:
        prepared(bars([DAYS[7], (2026, 12, 6)]), "AAPL", S)
    assert str(told.value) == (
        "Dropped 2 weekend stub bars. No bar is left to test: choose data with more days."
    )


def at_five(count: int) -> pd.DataFrame:
    """Daily bars stamped at 05:00 UTC, as a file from another time zone has them."""
    days = pd.date_range("2025-01-01 05:00", periods=count)
    return pd.DataFrame({"ts": days.as_unit("s").asi8, **dict.fromkeys(PRICES, 100.0)})


def test_a_daily_file_stamped_at_another_hour_says_how_to_stamp_it(lookup_gives) -> None:
    lookup_gives("stock")
    says = (
        "Dropped 300 bars not stamped at 00:00 UTC. "
        "Stamp each daily bar at 00:00 UTC of its day, then import the file again."
    )
    engine = AlphaEngine()
    for call in (
        lambda: engine.run(S, at_five(300), "AAPL", "1d"),
        lambda: engine.montecarlo(S, at_five(300), runs=20, seed=1),
        lambda: engine.walkforward(S, at_five(300), {"k": "1,2"}, folds=1, train=0.6),
    ):
        with pytest.raises(BacktestError) as told:
            call()
        assert str(told.value) == says


def test_one_bar_at_another_hour_among_good_ones_is_dropped_and_counted(lookup_gives) -> None:
    lookup_gives("crypto")
    good = at_five(300).assign(ts=lambda df: df["ts"] - 5 * 3600)
    frame = pd.concat([good, at_five(300).iloc[[150]]]).sort_values("ts", ignore_index=True)
    out, dropped, notes = prepared(frame, "BTC", S)
    assert rows_of(out) == rows_of(good)
    assert dropped["misplaced"] == 1 and sum(dropped.values()) == 1
    assert notes == ["Dropped 1 bar not stamped at 00:00 UTC."]


def test_an_empty_or_missing_input_keeps_their_own_message(lookup_gives) -> None:
    lookup_gives("stock")
    for given in (bars([]), None):
        with pytest.raises(BacktestError, match="^no candles to backtest on$"):
            AlphaEngine().run(S, given, "AAPL", "1d")


def test_intraday_and_weekly_bars_go_on_untouched(lookup_gives) -> None:
    asked = lookup_gives("stock")
    start = stamp((2026, 12, 1))
    for gap in (3600, 604800):
        frame = bars()
        frame["ts"] = [start + i * gap for i in range(len(frame))]
        out, dropped, notes = prepared(frame, "AAPL", S)
        assert out is frame and notes == [] and not any(dropped.values())
    assert asked == []


def spaced(last: str, freq: str) -> pd.DataFrame:
    """30 bars of one length; the last one starts at `last`."""
    days = pd.date_range(end=last, periods=30, freq=freq)
    return pd.DataFrame({"ts": days.as_unit("s").asi8, **dict.fromkeys(PRICES, 100.0)})


@pytest.mark.parametrize(
    ("last", "freq", "minute", "gone"),
    [
        ("2026-12-27 10:00", "h", "10:20", 1),
        ("2026-12-27 10:00", "h", "10:59", 1),
        ("2026-12-27 10:00", "h", "11:00", 0),
        ("2026-12-21", "7D", "10:20", 1),
        ("2026-12-14", "7D", "10:20", 0),
        ("2026-12-01", "MS", "10:20", 1),
    ],
)
def test_an_unfinished_bar_of_any_length_is_dropped_and_said(
    monkeypatch, last: str, freq: str, minute: str, gone: int
) -> None:
    now = datetime.fromisoformat(f"2026-12-27T{minute}+00:00")
    monkeypatch.setattr(clean, "clock", lambda: now)
    frame = spaced(last, freq)
    frame.loc[5, "close"] = 200.0  # a jump of a bar that is not a day is not named
    engine = AlphaEngine()
    result = engine.run(S, frame, "BTC", "")
    assert [t for t, _ in result.equity_curve] == rows_of(frame)[: 30 - gone]
    walk = 'trades = [{"entry_i": int(params.get("k", 1)), "exit_i": 5}]'
    for stats in (
        result.stats,
        engine.montecarlo(S, frame, runs=20, seed=1),
        engine.walkforward(walk, frame, {"k": "1,2"}, folds=1, train=0.6),
    ):
        assert (stats["alphaBarsDroppedForming"], stats["alphaBarCount"]) == (gone, 30 - gone)
        assert stats["alphaNotes"].count("Dropped 1 unfinished bar.") == gone
        assert "alphaDataJumps" not in stats and "alphaDataGaps" not in stats
        assert "one-day move" not in stats["alphaNotes"] and "7 days" not in stats["alphaNotes"]


def stats_of(symbol: str, script: str = S, frame=None, **more):
    return AlphaEngine().run(script, bars() if frame is None else frame, symbol, "1d", **more)


def test_a_stock_run_uses_the_clean_bars(lookup_gives) -> None:
    lookup_gives("stock")
    result = stats_of("AAPL")
    s = result.stats
    assert s["alphaBarCount"] == 8
    assert (s["alphaBarsDroppedWeekend"], s["alphaBarsDroppedForming"]) == (2, 1)
    assert s["alphaBarsDroppedMisplaced"] == s["alphaBarsDroppedDuplicate"] == 0
    assert s["alphaBarsDroppedBadClose"] == 0
    assert DROP_SENTENCE in s["alphaNotes"]
    assert result.trades[0].exit_ts == stamp((2026, 12, 8))
    assert len(result.equity_curve) == 8


def test_a_crypto_run_keeps_its_weekends(lookup_gives) -> None:
    lookup_gives("crypto")
    s = stats_of("BTC").stats
    assert s["alphaBarCount"] == 10 and s["alphaBarsDroppedWeekend"] == 0
    assert s["alphaBarsDroppedForming"] == 1
    assert "Dropped 1 unfinished bar." in s["alphaNotes"]
    assert "class is not known" not in s["alphaNotes"]


def test_the_script_never_sees_a_dropped_bar(lookup_gives) -> None:
    lookup_gives("stock")
    gone = [stamp(DAYS[1]), stamp(DAYS[7]), stamp(DAYS[10])]
    check = f"len(df) != 8 or df.ts.isin({gone}).any()"
    script = f'if {check}: raise ValueError("saw a dropped bar")\ntrades = []'
    assert stats_of("AAPL", script).stats["alphaBarCount"] == 8


def test_monte_carlo_cleans_once_at_the_top(lookup_gives) -> None:
    lookup_gives("stock")
    script = '# run: AAPL 1d\ntrades = [{"entry_i": 0, "exit_i": 2}, {"entry_i": 3, "exit_i": 5}]'
    got = AlphaEngine().montecarlo(script, bars(), runs=20, seed=1)
    assert (got["alphaBarCount"], got["alphaBarsDroppedWeekend"]) == (8, 2)
    assert got["alphaBarsDroppedForming"] == 1
    assert got["alphaNotes"].count(DROP_SENTENCE) == 1


def test_walk_forward_cleans_once_at_the_top(lookup_gives) -> None:
    lookup_gives("stock")
    script = '# run: AAPL 1d\nk = int(params.get("k", 1))\ntrades = [{"entry_i": 0, "exit_i": k}]'
    got = AlphaEngine().walkforward(script, bars(), {"k": "1,2"}, folds=1, train=0.6)
    assert (got["alphaBarCount"], got["alphaBarsDroppedWeekend"]) == (8, 2)
    assert got["alphaBarsDroppedForming"] == 1
    assert got["alphaNotes"].count(DROP_SENTENCE) == 1


def test_the_data_hash_is_over_the_bars_the_run_used(lookup_gives, state) -> None:
    lookup_gives("stock")
    stock = AlphaEngine().run(P, bars(), "", "1d").stats["alphaDataHash"]
    lookup_gives("crypto")
    crypto = AlphaEngine().run(P, bars(), "", "1d").stats["alphaDataHash"]
    assert stock != crypto
    clean_frame = bars()[[d in kept_days(False) for d in DAYS]].reset_index(drop=True)
    direct = AlphaEngine().run(S, clean_frame, "T", "1d").stats["alphaDataHash"]
    assert stock == direct


def test_clean_bars_report_no_drops(lookup_gives) -> None:
    lookup_gives("stock")
    clean_frame = bars()[[d in kept_days(False) for d in DAYS]].reset_index(drop=True)
    s = stats_of("AAPL", frame=clean_frame).stats
    assert s["alphaBarCount"] == 8
    assert all(s[f"alphaBarsDropped{key}"] == 0 for key in KEYS)
    assert "Dropped" not in s["alphaNotes"]


def test_eight_threads_agree_and_leave_no_state(lookup_gives) -> None:
    lookup_gives("stock")
    engine = AlphaEngine()
    before = dict(vars(engine))

    def one(_: int):
        stats = engine.run(S, bars(), "AAPL", "1d").stats
        assert state._CALL.get() is None
        # A call that starts after another one was recorded names that earlier run.
        notes, said, repeated = stats["alphaNotes"].partition(
            "; The same script, settings and market were tested before: run "
        )
        named = int(repeated.split(" on ")[0]) if said else None
        assert named is None or 1 <= named < stats["alphaRunId"]
        assert stats.get("alphaRepeatOfRun") == named  # the field and the sentence agree
        assert repeated.count(";") == 0  # it is one sentence, and the last one
        own = ("alphaRunId", "alphaRepeatOfRun")  # they depend on which call was recorded first
        return {k: v for k, v in stats.items() if k not in own} | {"alphaNotes": notes}

    with ThreadPoolExecutor(8) as pool:
        results = list(pool.map(one, range(8)))
    assert all(r == results[0] for r in results)
    assert vars(engine) == before


def test_the_drop_counts_are_plain_ints_in_valid_json(lookup_gives) -> None:
    for asset_class, symbol in (("stock", "AAPL"), ("crypto", "BTC")):
        lookup_gives(asset_class)
        result = stats_of(symbol)
        json.dumps(result.to_json(), allow_nan=False)
        for key in KEYS:
            assert type(result.stats[f"alphaBarsDropped{key}"]) is int


def test_the_engine_version_moved_up_one() -> None:
    from alpha_terminal.engine import ENGINE_VERSION

    assert ENGINE_VERSION == 32  # 31 before join-r-figures, 30 before prove-s-exit-decided-by-close


def test_a_sweep_with_no_pin_cleans_by_the_carried_symbol(lookup_gives) -> None:  # 21
    asked = lookup_gives("stock")
    carried = {"alpha_symbol": "AAPL", "alpha_timeframe": "1d"}
    two = '# a sweep\ntrades = [{"entry_i": 0, "exit_i": 2}, {"entry_i": 3, "exit_i": 5}]'
    walk = '# a sweep\nk = int(params.get("k", 1))\ntrades = [{"entry_i": 0, "exit_i": k}]'
    for options in (carried, None):
        asked.clear()
        found = [
            AlphaEngine().montecarlo(two, bars(), runs=20, seed=1, options=options),
            AlphaEngine().walkforward(
                walk, bars(), {"k": "1"}, folds=1, train=0.6, options=options
            ),
        ]
        assert asked == (["AAPL", "AAPL"] if options else [])
        assert [f["alphaBarsDroppedWeekend"] for f in found] == ([2, 2] if options else [0, 0])


# --- R-A: the leverage flag, R-B: the data source ------------------------------------------


def test_a_whole_account_trade_after_costs_is_not_flagged_as_leverage(f10) -> None:
    result = AlphaEngine().run(
        'trades = [{"entry_i": 2, "exit_i": 8}]', f10(), "T", "1d", {"commission_pct": 0.10}
    )
    s = result.stats
    assert 1 < s["alphaGrossLeverageMax"] < 1.02
    assert s["alphaLeverageFlag"] == 0
    assert "above its equity" not in s["alphaNotes"]


SOURCE = "LSE market data (My Data has no dataset named 'SPY')"


def test_the_data_source_option_is_noted_and_read(f10) -> None:
    options = {"alpha_data_source": SOURCE}
    s = AlphaEngine().run("trades = []", f10(), "SPY", "1d", options).stats
    assert f"Data: {SOURCE}." in s["alphaNotes"]
    assert s["alphaDataSource"] == SOURCE
    mc = AlphaEngine().montecarlo(
        'trades = [{"entry_i": 0, "exit_i": 2}, {"entry_i": 3, "exit_i": 5}]',
        f10(),
        runs=20,
        seed=1,
        options=options,
    )
    assert mc["alphaDataSource"] == SOURCE


def test_a_long_data_source_is_cut_at_200_characters(f10) -> None:
    s = AlphaEngine().run("trades = []", f10(), "T", "1d", {"alpha_data_source": "x" * 300}).stats
    assert s["alphaDataSource"] == "x" * 200


@pytest.mark.parametrize("given", [None, "", 7])
def test_no_usable_data_source_adds_nothing(f10, given) -> None:
    options = {} if given is None else {"alpha_data_source": given}
    s = AlphaEngine().run("trades = []", f10(), "T", "1d", options).stats
    assert "alphaDataSource" not in s
    assert "Data:" not in s["alphaNotes"]
