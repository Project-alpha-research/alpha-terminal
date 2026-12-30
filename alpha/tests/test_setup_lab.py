"""Setup Lab: what happened after a setup, beside random dates. Cases 1-22 of the order."""

from __future__ import annotations

from datetime import UTC, date, datetime

import httpx
import numpy as np
import pandas as pd
import pytest
from alpha_terminal.engine import looks
from alpha_terminal.engine.ledger import LedgerError, append_row, read_rows
from alpha_terminal.engine.runs_table import runs_frame
from alpha_terminal.engine.trials import earlier_looks
from alpha_terminal.markets.bars import CleanBars, Pacer
from alpha_terminal.markets.universe import Market
from alpha_terminal.reports.words import headline_lines
from alpha_terminal.research.bars_store import refresh
from alpha_terminal.setup_lab import (
    SetupLabError,
    SetupLabResult,
    candle_table,
    compare_setup,
    load_bars,
    scan_setup,
    setup_lab,
    setup_many,
    study,
    take_apart,
    trade_setup,
    when_it_works,
)
from alpha_terminal.setup_lab.ahead import check_lookahead
from alpha_terminal.setup_lab.controls import (
    CLUSTER_GAP_BARS,
    eligible_returns,
    sample_dates,
    separate_matches,
)
from alpha_terminal.terminal_api import TerminalApi
from pandas.errors import DataError

pytestmark = pytest.mark.usefixtures("state")


def test_drift_uses_next_open_and_bar_positions() -> None:  # 1
    opened = [100.0 * 1.01**i for i in range(40)]
    closed = [p * 1.005 for p in opened]
    positions, returns = eligible_returns(opened, closed, 3, 5, 0.0006)
    assert positions.tolist() == list(range(3, 35))
    assert returns == pytest.approx([1.005 * 1.01**4 - 1 - 0.0006] * 32)


def test_random_dates_spacing_determinism_and_impossible() -> None:  # 2
    eligible = np.arange(100)
    left, right = np.random.default_rng(123), np.random.default_rng(123)
    for _ in range(100):
        selected = sample_dates(eligible, 4, left)
        assert selected.tolist() == sample_dates(eligible, 4, right).tolist()
        assert len(set(selected)) == 4
        assert np.all(np.diff(np.sort(selected)) > CLUSTER_GAP_BARS)
    with pytest.raises(ValueError, match="spacing"):
        sample_dates(np.arange(11), 2, left)


def test_3_twelve_positions_hold_one_spaced_pair() -> None:
    picked = sample_dates(np.arange(12), 2, np.random.default_rng(1), 3)
    assert picked.tolist() == [[0, 11]] * 3


@pytest.mark.parametrize(
    ("given", "kept"),
    [([0, 8, 16, 30, 41], [0, 30, 41]), ([0, 10], [0]), ([0, 11], [0, 11]), ([], [])],
)
def test_4_a_match_within_ten_bars_of_the_previous_one_joins_it(
    given: list[int], kept: list[int]
) -> None:
    assert separate_matches(given) == kept


def test_5_later_matches_do_not_change_earlier_ones() -> None:
    assert separate_matches([0, 8, 16, 30]) == [0, 30]
    assert separate_matches([0, 8, 16, 30, 41, 50]) == [0, 30, 41]


def test_6_later_closes_do_not_change_earlier_returns() -> None:
    opened = [100.0] * 40
    closed = [100.0 + i for i in range(40)]
    _, before = eligible_returns(opened, closed, 0, 3, 0.002)
    assert before[5] == pytest.approx(0.078)
    assert before[20] == pytest.approx(0.228)
    _, after = eligible_returns(opened, closed[:26] + [999.0] * 14, 0, 3, 0.002)
    assert after[:23].tolist() == before[:23].tolist()
    assert after[23] != before[23]


FRI = 1796342400  # 2026-12-04 00:00 UTC
DAY = 86400
MONDAY_NOON = datetime(2026, 12, 7, 12, tzinfo=UTC)


def terminal(stamps: list[int], category: str | None) -> TerminalApi:
    def handler(request: httpx.Request) -> httpx.Response:
        if request.url.path == "/api/instruments":
            rows = [] if category is None else [{"symbol": "SPY", "category": category}]
            return httpx.Response(200, json=rows)
        candles = [[t, 100.0, 101.0, 99.0, 100.0, 1000.0] for t in stamps]
        return httpx.Response(200, json={"candles": candles})

    client = httpx.Client(transport=httpx.MockTransport(handler), base_url="http://127.0.0.1")
    return TerminalApi(client=client)


FRI_TO_MON = [FRI, FRI + DAY, FRI + 2 * DAY, FRI + 3 * DAY]


def test_18_a_stock_loses_its_weekend_and_unfinished_bars() -> None:
    frame = load_bars("SPY", api=terminal(FRI_TO_MON, "Stocks"), now=MONDAY_NOON)
    assert list(frame.columns) == ["ts", "open", "high", "low", "close", "volume"]
    assert frame.index.equals(pd.RangeIndex(1))
    assert frame["ts"].tolist() == [FRI]
    assert frame["ts"].dtype == np.int64
    assert frame.attrs["note"] == "Dropped 2 weekend stub bars and 1 unfinished bar."


def test_19_an_unknown_class_keeps_the_weekend_and_says_so() -> None:
    frame = load_bars("SPY", api=terminal(FRI_TO_MON, None), now=MONDAY_NOON)
    assert frame["ts"].tolist() == [FRI, FRI + DAY, FRI + 2 * DAY]
    assert frame.attrs["note"] == (
        "Dropped 1 unfinished bar. The market's class is not known, so its bars on weekends and on "
        "days the exchange was closed were kept."
    )


def test_19_a_bar_on_a_closed_day_goes_and_an_unknown_class_keeps_it() -> None:
    thanksgiving = [int(pd.Timestamp(f"2024-11-{d}").timestamp()) for d in (27, 28, 29)]
    frame = load_bars("SPY", api=terminal(thanksgiving, "ETFs"), now=MONDAY_NOON)
    assert frame["ts"].tolist() == [thanksgiving[0], thanksgiving[2]]
    assert frame.attrs["note"] == "Dropped 1 bar on a day the exchange was closed."
    frame = load_bars("SPY", api=terminal(thanksgiving, None), now=MONDAY_NOON)
    assert frame["ts"].tolist() == thanksgiving
    assert frame.attrs["note"].startswith("The market's class is not known")


def test_19_a_repeated_day_is_counted() -> None:
    frame = load_bars("SPY", api=terminal([FRI, FRI], "Stocks"), now=MONDAY_NOON)
    assert frame.attrs["note"] == "Dropped 1 repeated day."


@pytest.mark.parametrize("stamps", [[], [FRI + 3 * DAY]])
def test_19_no_bars_is_a_plain_sentence(stamps: list[int]) -> None:
    with pytest.raises(SetupLabError, match="LSE sent no daily bars for SPY"):
        load_bars("SPY", api=terminal(stamps, "Stocks"), now=MONDAY_NOON)


VERDICTS = ("passed", "failed", "supported", "rejected", "significant", "proven", "validated")


def b13(close_1: float = 110.0, close_12: float = 95.0) -> pd.DataFrame:
    close = [100.0] * 13
    close[1], close[12] = close_1, close_12
    return pd.DataFrame(
        {
            "ts": 1577836800 + np.arange(13) * DAY,
            "open": 100.0,
            "high": 101.0,
            "low": 99.0,
            "close": close,
            "volume": 1000.0,
        }
    )


def true_at(*bars: int):
    return lambda df: pd.Series(df.index.isin(bars))


R2 = true_at(0, 11)


def one_day(df: pd.DataFrame, rule=R2, **options) -> SetupLabResult:
    options.setdefault("commission_pct", 0.1)
    return setup_lab(df, rule, symbol="SPY", horizons=(1,), **options)


def seeded(count: int) -> pd.DataFrame:
    rng = np.random.default_rng(3)
    close = 100 * np.exp(np.cumsum(rng.normal(0, 0.01, count)))
    opened = np.r_[close[0], close[:-1]]
    return pd.DataFrame(
        {
            "ts": 1262304000 + np.arange(count) * DAY,
            "open": opened,
            "high": np.maximum(opened, close),
            "low": np.minimum(opened, close),
            "close": close,
            "volume": 1000.0,
        }
    )


def above_its_mean(df: pd.DataFrame) -> pd.Series:
    return df.close > df.close.rolling(3).mean()


def test_7_two_matches_beside_random_dates() -> None:
    result = one_day(b13())
    row = result.data["horizons"][1]
    assert (row["n"], row["too_recent"], row["share_gain"]) == (2, 0, 0.5)
    for key, value in (("mean", 0.023), ("median", 0.023), ("random_mean", 0.023), ("diff", 0)):
        assert row[key] == pytest.approx(value, abs=1e-9)
    # By hand: twelve bars hold one spaced pair, bars 0 and 11, so every random mean is 0.023.
    assert row["range"] is None
    assert (row["earlier"]["n"], row["recent"]["n"]) == (1, 1)
    assert row["earlier"]["mean"] == pytest.approx(0.098)
    assert row["recent"]["mean"] == pytest.approx(-0.052)
    text = str(result)
    assert text == result.text
    assert "Setup Lab: SPY daily bars 2020-01-01 to 2020-01-13 (13 bars)." in text
    assert "UTC days; stock lists hold survivors only." in text
    assert "mean +2.30%" in text
    assert "2 matches are too few for a range" in text
    assert "cannot be told apart" not in text
    assert "lost money" not in text


def test_7_one_match_has_no_range() -> None:
    # Eleven of the twelve usable bars return -0.002 after costs and bar 0 returns 0.098.
    row = one_day(b13(close_12=100.0), true_at(0)).data["horizons"][1]
    assert row["random_mean"] == pytest.approx(0.0063, abs=0.002)
    assert row["diff"] == pytest.approx(0.098 - row["random_mean"], abs=1e-9)
    assert row["range"] is None


def test_7_the_range_holds_zero_in_about_95_of_100_markets_without_an_edge() -> None:
    holds, matches = 0, []
    for seed in range(400):
        rng = np.random.default_rng(seed)
        close = 100 * np.exp(np.cumsum(rng.normal(0, 0.01, 1500)))
        usable = eligible_returns(np.r_[100.0, close[:-1]], close, 0, 5, 0.002)
        # The rule is a coin that never looks at the prices, so no market has an edge.
        kept = separate_matches(np.flatnonzero(rng.random(1500) < 0.035).tolist())
        row = study.horizon_figures(np.arange(1500) * DAY, kept, usable, 5, str(seed))
        holds += row["range"][0] <= 0 <= row["range"][1]
        matches.append(row["n"])
    assert np.mean(matches) == pytest.approx(40, abs=5)
    assert 0.93 <= holds / 400 <= 0.975, holds


def test_8_a_loss_is_said_plainly() -> None:
    result = one_day(b13(close_1=95.0))
    assert result.data["horizons"][1]["mean"] == pytest.approx(-0.052)
    assert "h=1: lost money after costs" in result.text


def test_9_the_commission_is_stated() -> None:
    free = one_day(b13(), commission_pct=0)
    assert "not after costs" in free.text
    default = one_day(b13(), commission_pct=None)
    assert default.data["commission_pct"] == 0.10
    assert "0.10% a side (default)" in default.text
    for bad, named in ((-1, "-1"), ("x", "'x'")):
        result = one_day(b13(), commission_pct=bad)
        assert result.data["commission_pct"] == 0.10
        assert any(f"commission_pct was {named}" in n for n in result.data["notes"])
        assert f"commission_pct was {named}" in result.text


def test_10_a_match_too_recent_is_counted_apart() -> None:
    result = one_day(b13(), true_at(0, 12))
    row = result.data["horizons"][1]
    assert (row["n"], row["too_recent"]) == (1, 1)
    assert "1 match too recent for h=1" in result.text
    assert "h=1 n=1 " in result.text


def test_11_no_match_is_still_a_recorded_answer() -> None:
    result = setup_lab(b13(), true_at(), symbol="SPY")
    assert len(result.data["match_bars"]) == 0
    assert all(r["n"] == 0 and r["mean"] is None for r in result.data["horizons"].values())
    assert "no complete matches" in result.text
    (row,) = read_rows()
    assert row["variants"] == 5


def test_12_every_horizon_is_shown_without_a_verdict() -> None:
    result = setup_lab(seeded(300), above_its_mean, symbol="SPY", warmup=3)
    assert list(result.data["horizons"]) == [1, 3, 5, 10, 20]
    for h in (1, 3, 5, 10, 20):
        assert f"\nh={h} n=" in result.text
    empty = setup_lab(b13(), true_at(), symbol="SPY")
    assert sum(line.startswith("h=") for line in empty.text.splitlines()) == 5
    for word in (*VERDICTS, "grade"):
        assert word not in result.text.lower()


def test_12_matches_closer_than_the_horizon_are_said_to_overlap() -> None:
    result = setup_lab(seeded(60), true_at(0, 12), symbol="SPY")
    assert "h=20: matches overlap, so they are not independent" in result.text
    assert "h=10: matches overlap" not in result.text


def test_13_the_same_call_gives_the_same_answer_and_two_rows() -> None:
    first, second = one_day(b13()), one_day(b13())
    assert (first.data.pop("run_id"), second.data.pop("run_id")) == (1, 2)
    assert (first.data.pop("repeat").run, second.data.pop("repeat").run) == (0, 1)
    assert first.data == second.data
    one, two = read_rows()
    assert one["look_key"] == two["look_key"]
    assert len(one["look_key"]) == 64


def test_14_the_ledger_row() -> None:
    df = b13()
    one_day(df)
    one_day(df, commission_pct=0)
    row, free = read_rows()
    assert (row["source"], row["kind"], row["market"]) == ("setup_lab", "setup_lab", "SPY|1d")
    assert (row["variants"], row["costs"]["pct"], row["labels"]) == (1, 0.1, [])
    assert row["bars_from"] == int(df.ts.iloc[0])
    assert row["bars_to"] == int(df.ts.iloc[-1])
    assert free["labels"] == ["costs-off"]


def test_15_a_ledger_that_fails_still_returns_the_result(monkeypatch: pytest.MonkeyPatch) -> None:
    def refuse(_row: dict) -> dict:
        raise LedgerError("x")

    monkeypatch.setattr(looks, "append_row", refuse)
    result = one_day(b13())
    assert result.data["notes"][0].startswith("Not recorded; not in the try count")
    assert result.data["run_id"] == 0
    assert result.data["notes"][0] in result.text
    assert "counted as one try" not in result.text


def test_16_a_rule_that_reads_the_next_bar_is_flagged() -> None:
    df = seeded(60)
    cheat = one_day(df, lambda d: d.close.shift(-1) > d.close)
    assert cheat.data["lookahead"]["flags"]
    assert "Look-ahead suspected at bar " in cheat.text
    clean = one_day(df, above_its_mean)
    assert clean.data["lookahead"]["flags"] == []
    assert clean.data["lookahead"]["checked"] == min(8, len(clean.data["match_bars"]))


def next_close_higher(df: pd.DataFrame) -> pd.Series:
    return df.close.shift(-1) > df.close


def three_lower_closes(df: pd.DataFrame) -> pd.Series:
    return (df.close.diff() < 0).rolling(3).sum() == 3


def kept_of(row: dict) -> tuple[int, int]:
    return tuple(row["readings"][f"alphaLookahead{name}"] for name in ("Checked", "Flags"))


@pytest.mark.parametrize("pct", [0.1, 0])
def test_16_the_row_and_home_hold_the_warning(pct: float) -> None:
    off = [] if pct else ["costs-off"]
    seen = one_day(seeded(300), next_close_higher, commission_pct=pct).data["lookahead"]
    clean = one_day(seeded(300), three_lower_closes, commission_pct=pct).data["lookahead"]
    row, other = read_rows()
    assert row["labels"] == [*off, "lookahead-suspected"]
    assert kept_of(row) == (seen["checked"], len(seen["flags"]))
    assert len(seen["flags"]) > 0
    assert (other["labels"], kept_of(other)) == (off, (clean["checked"], 0))
    assert runs_frame([row, other])["lookahead"].tolist() == [len(seen["flags"]), 0]
    checked = f"Look-ahead: none found at {clean['checked']} cut points."
    assert checked in headline_lines(other)


SISTERS = {
    "setup_trade": lambda df, rule: trade_setup(df, rule, symbol="SPY", stop_atr=2.0, warmup=20),
    "when_it_works": lambda df, rule: when_it_works(df, rule, symbol="SPY"),
    "setup_compare": lambda df, rule: compare_setup(df, rule, symbol="SPY", seconds=0),
    "take_apart": lambda df, rule: take_apart(
        {"one": rule, "two": lambda d: d.close > 0}, df, symbol="SPY"
    ),
}


@pytest.mark.parametrize("kind", SISTERS)
def test_16_the_sister_looks_record_the_warning_too(kind: str) -> None:
    for rule in (next_close_higher, three_lower_closes):
        SISTERS[kind](seeded(300), rule)
    cheat, clean = read_rows()
    assert (cheat["kind"], clean["kind"]) == (kind, kind)
    assert "lookahead-suspected" in cheat["labels"] and "lookahead-suspected" not in clean["labels"]
    assert kept_of(cheat)[1] > 0
    assert kept_of(clean)[0] > 0 and kept_of(clean)[1] == 0


def test_16_the_candles_record_their_check() -> None:
    seen = candle_table(seeded(400), symbol="SPY").data["lookahead"]
    assert kept_of(read_rows()[0]) == (seen["checked"], 0)


def test_16_the_label_makes_no_look_a_new_try(tmp_path, monkeypatch: pytest.MonkeyPatch) -> None:
    one_day(seeded(60), next_close_higher)
    (row,) = read_rows()
    monkeypatch.setenv("ALPHA_TERMINAL_STATE_DIR", str(tmp_path / "older"))
    # The same look as it was recorded before the warning stood in the row.
    kept = {k: v for k, v in row["readings"].items() if not k.startswith("alphaLookahead")}
    append_row({**row, "labels": [], "readings": kept})
    again = [one_day(seeded(60), next_close_higher).text for _ in range(2)]
    assert all("The same look as run " in text and "no new try" in text for text in again)
    assert earlier_looks(read_rows(), "SPY|1d", "another look")[0] == 1


def test_16_a_rerun_that_raises_is_counted_and_said() -> None:
    def needs_every_bar(df: pd.DataFrame) -> pd.Series:
        df.close.iloc[12]
        return R2(df)

    result = one_day(b13(), needs_every_bar)
    assert result.data["lookahead"] == {"checked": 2, "flags": [], "errors": 2}
    assert "raised an error on 2 of 2 cut copies" in result.text


@pytest.mark.parametrize(
    "error", [TypeError, AttributeError, ZeroDivisionError, RuntimeError, DataError]
)
def test_16_any_error_on_a_short_copy_is_a_note(error: type[Exception]) -> None:
    def needs_every_bar(df: pd.DataFrame) -> pd.Series:
        if len(df) < 13:
            raise error("too short")
        return R2(df)

    result = one_day(b13(), needs_every_bar)
    assert "raised an error on 2 of 2 cut copies" in result.text
    assert len(read_rows()) == 1


CHANGED = "the rule gave a different answer when later bars were removed or changed"


def up_two_percent(df: pd.DataFrame) -> pd.Series:
    return df.close > 1.02 * df.close.shift(1)


def next_close_not_lower(df: pd.DataFrame) -> pd.Series:
    return up_two_percent(df) & ~(df.close.shift(-1) < df.close)


def next_close_not_higher(df: pd.DataFrame) -> pd.Series:
    return up_two_percent(df) & ~(df.close.shift(-1) > df.close)


def next_volume_not_lower(df: pd.DataFrame) -> pd.Series:
    return up_two_percent(df) & ~(df.volume.shift(-1) < df.volume)


def eight_bars() -> pd.DataFrame:
    """Whole numbers, so the check must make them float before it changes them."""
    close = [100, 103, 104, 103, 107, 106, 110, 111]
    prices = {"open": close, "high": close, "low": close, "close": close}
    return pd.DataFrame({"ts": 1577836800 + np.arange(8) * DAY, **prices, "volume": range(5, 13)})


@pytest.mark.parametrize(
    ("rule", "days", "bar"),
    [
        # Bar 4 rises 3.9% too, but the next close is lower. Bar 6 lies within 10 bars of bar 1.
        (next_close_not_lower, 2, 1),
        (next_volume_not_lower, 3, 1),
        # Only a higher tomorrow, so only the copy whose later bars rise, changes this one.
        (next_close_not_higher, 1, 4),
    ],
)
def test_16_a_rule_that_reads_tomorrow_in_a_not_form_is_flagged(rule, days: int, bar: int) -> None:
    df = eight_bars()
    result = one_day(df, rule)
    assert (result.data["match_days"], result.data["match_bars"]) == (days, [bar])
    assert result.data["lookahead"] == {"checked": 1, "flags": [bar], "errors": 0}
    assert f"Look-ahead suspected at bar {bar}: {CHANGED}" in result.text
    pd.testing.assert_frame_equal(df, eight_bars())


def test_16_a_not_form_that_compares_two_prices_of_one_later_bar_is_flagged() -> None:
    # Every day is an up day, so the rule is true on each bar, and also where the later bar is
    # missing. Both prices of a bar move together, so another price level would not find it either.
    opens = 100.0 + np.arange(60)
    prices = {"open": opens, "high": opens + 1, "low": opens, "close": opens + 1}
    df = pd.DataFrame({**prices, "volume": 1000})

    def up_in_three_days(d: pd.DataFrame) -> pd.Series:
        return ~(d.close.shift(-3) <= d.open.shift(-3))

    mask = up_in_three_days(df).to_numpy()
    assert mask.all()
    seen = check_lookahead(df, up_in_three_days, mask, [5, 20, 40])
    assert seen == {"checked": 3, "flags": [5, 20, 40], "errors": 0}


def test_16_a_difference_on_one_copy_counts_before_an_error_on_another() -> None:
    def needs_every_bar(df: pd.DataFrame) -> pd.Series:
        if len(df) < 8:
            raise ValueError("too short")
        return next_close_not_lower(df)

    seen = one_day(eight_bars(), needs_every_bar).data["lookahead"]
    assert seen == {"checked": 1, "flags": [1], "errors": 0}


def test_16_four_clean_rules_are_not_flagged() -> None:
    df = seeded(1000).assign(volume=np.random.default_rng(4).integers(500, 2000, 1000))

    def crossed(d: pd.DataFrame) -> pd.Series:
        above = d.close.rolling(10).mean() > d.close.rolling(30).mean()
        return above & ~above.shift(1, fill_value=False)

    rules = {
        "three lower closes": lambda d: (d.close.diff() < 0).rolling(3).sum() == 3,
        "a 20-day low on heavy volume": lambda d: (
            (d.close <= d.close.rolling(20).min()) & (d.volume > d.volume.rolling(20).mean())
        ),
        "a 200-day average": lambda d: d.close > d.close.rolling(200).mean(),
        "a cross of two averages": crossed,
    }
    for name, rule in rules.items():
        seen = one_day(df, rule).data["lookahead"]
        assert seen["checked"] > 0, name
        assert (seen["flags"], seen["errors"]) == ([], 0), name


@pytest.mark.parametrize(("ask", "options"), [(scan_setup, {"within": 20}), (setup_many, {})])
def test_16_the_library_answers_say_it_too(ask, options: dict) -> None:
    days = pd.date_range(end="2026-12-07", periods=300)
    walk = seeded(300)
    walk[["open", "high", "low", "close"]] **= 2  # moves of about 2% a day
    frame = walk.drop(columns="ts").set_index(days)
    known = {Market("WALK", "crypto"): CleanBars(frame, 0, {})}
    refresh(TerminalApi(), list(known), Pacer(), today=date(2026, 12, 8), known=known)
    text = ask(next_close_not_lower, **options).text
    assert "WALK: Look-ahead suspected at bar " in text
    assert CHANGED in text
    (row,) = read_rows()
    assert row["labels"] == ["lookahead-suspected"]
    assert kept_of(row)[0] >= kept_of(row)[1] > 0


def test_17_later_closes_do_not_move_earlier_matches() -> None:
    before = seeded(60)
    after = before.copy()
    after.loc[41:, "close"] *= 3
    one, two = (one_day(df, above_its_mean).data["match_bars"] for df in (before, after))
    assert [p for p in one if p <= 38] == [p for p in two if p <= 38]


@pytest.mark.parametrize(
    ("df", "rule", "words"),
    [
        (b13(), lambda df: [True] * 5, "one True or False per bar"),
        (b13(), lambda df: [np.nan] + [True] * 12, "one True or False per bar"),
        (b13().assign(open=[100.0] * 3 + [0.0] + [100.0] * 9), R2, "missing or zero open"),
    ],
)
def test_21_an_answer_that_cannot_be_used_writes_no_row(df, rule, words: str) -> None:
    with pytest.raises(SetupLabError, match=words):
        one_day(df, rule)
    assert read_rows() == []


@pytest.mark.parametrize("options", [{"warmup": -1}, {"horizons": (0,)}])
def test_21_an_impossible_window_is_named(options: dict) -> None:
    with pytest.raises(SetupLabError, match="warmup"):
        setup_lab(b13(), R2, symbol="SPY", **options)
    assert read_rows() == []


def test_22_the_runs_table_takes_a_setup_lab_row() -> None:
    one_day(b13())
    (row,) = read_rows()
    engine = {**row, "run_index": 2, "kind": "run", "source": "engine"}
    frame = runs_frame([engine, row | {"run_index": 3}])
    assert frame["kind"].tolist() == [1, 4]
    assert frame["bars_from"].tolist() == [20200101, 20200101]


def test_the_ledger_row_keeps_what_was_printed() -> None:
    df = b13()
    df.attrs["note"] = "Dropped 1 unfinished bar."
    result = one_day(df)
    kept = read_rows()[0]["readings"]
    assert kept["notes"] == ["Dropped 1 unfinished bar.", *result.data["notes"]]
    assert (kept["match_days"], kept["matches"]) == (2, 2)
    assert kept["horizons"]["1"]["mean"] == pytest.approx(0.023)
    assert kept["horizons"]["1"]["recent"]["n"] == 1


def test_one_horizon_may_be_a_plain_number() -> None:
    one, many = (
        setup_lab(seeded(300), above_its_mean, symbol="SPY", horizons=h) for h in (5, (5,))
    )
    assert one.data["horizons"] == many.data["horizons"]
    before, again = many.text.split("The same test was made before: run 1 on ")
    said = again.partition(". ")[2]
    assert said.startswith("The same look as run 1, so no new try (run 2). Random dates: ")
    first = "Each horizon counted as one try (run 1)."
    assert one.text == before + said.replace(
        "The same look as run 1, so no new try (run 2).", first
    )
