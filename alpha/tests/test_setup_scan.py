"""Setup scan: which markets of the bars library show a setup now, on a library of made-up markets.

The library is written by its own `refresh`, in a temporary state folder, so the files a scan reads
are the files the nightly job writes.
"""

from __future__ import annotations

from collections.abc import Mapping
from datetime import date
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
from alpha_terminal.engine.ledger import ledger_path, read_rows
from alpha_terminal.engine.runs_table import runs_frame
from alpha_terminal.home.bars import CleanBars, Pacer
from alpha_terminal.home.universe import Market
from alpha_terminal.reports.words import headline_lines
from alpha_terminal.research.bars_store import refresh
from alpha_terminal.setup_lab import SetupLabError, scan_setup, setup_lab
from alpha_terminal.terminal_api import TerminalApi

BARS = 40
DAYS = pd.date_range(end="2026-12-07", periods=BARS)
SETUP_VOLUME = 7.0
BROKEN_CLOSE = 666.0


@pytest.fixture(autouse=True)
def state(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Path:
    folder = tmp_path / "state"
    monkeypatch.setenv("ALPHA_TERMINAL_STATE_DIR", str(folder))
    return folder


def market(*setup_bars: int, days: pd.DatetimeIndex = DAYS, close: float = 100.0) -> pd.DataFrame:
    """Flat prices; the volume marks the bars where the made-up setup is there."""
    volume = np.full(len(days), 1000.0)
    volume[list(setup_bars)] = SETUP_VOLUME
    prices = {"open": 100.0, "high": 101.0, "low": 99.0, "close": close}
    return pd.DataFrame(prices, index=days).assign(volume=volume)


def fill(frames: Mapping[str, pd.DataFrame]) -> None:
    known = {Market(symbol, "crypto"): CleanBars(frame, 0, {}) for symbol, frame in frames.items()}
    refresh(TerminalApi(), list(known), Pacer(), today=date(2026, 12, 8), known=known)


def rule(df: pd.DataFrame) -> pd.Series:
    if df.close.iloc[0] == BROKEN_CLOSE:
        raise ValueError("the made-up rule cannot read this market")
    return df.volume == SETUP_VOLUME


def four_markets() -> dict[str, pd.DataFrame]:
    today = market(5, 20, 39)
    # Bar 5 earns 10 percent over the five bars after it, bar 20 nothing.
    today.iloc[10, today.columns.get_loc("close")] = 110.0
    return {
        "TODAY": today,
        "TWO/AGO": market(37),
        "NEVER": market(),
        "BROKEN": market(39, close=BROKEN_CLOSE),
    }


def test_the_newest_bar_alone_is_listed_by_default() -> None:
    fill(four_markets())
    result = scan_setup(rule, name="pullback")
    text = str(result)
    assert 'Setup scan "pullback": 1 of 3 markets match on the newest completed bar.' in text
    assert "\nTODAY 2026-12-07 close 100, 0 bars ago\n" in text
    assert "TWO/AGO" not in text
    assert "NEVER" not in text
    assert text == str(scan_setup(rule, name="pullback", within=0)).replace("run 2", "run 1")


def test_within_three_also_lists_the_match_of_two_bars_ago() -> None:
    fill(four_markets())
    text = str(scan_setup(rule, name="pullback", within=3))
    assert "2 of 3 markets match on the newest completed bar or up to 3 bars before it." in text
    assert text.index("TODAY 2026-12-07 close 100, 0 bars ago") < text.index(
        "TWO/AGO 2026-12-05 close 100, 2 bars ago"
    )
    assert "NEVER" not in text
    assert "TWO/AGO" not in str(scan_setup(rule, within=1))


def test_the_past_of_a_listed_market_leaves_the_present_match_out() -> None:
    fill(four_markets())
    result = scan_setup(rule)
    # (10% + 0%) / 2, less 0.10% on each side.
    assert "\n  n=2 mean +4.80% random " in str(result)
    assert "(+4.80% n=2 | none n=0)" in str(result)
    assert "after costs of 0.10% a side (default)" in str(result)
    ((_, past),) = ((m["symbol"], m["past"]) for m in result.data["matches"])
    assert past["n"] == 2
    # The same rule and seed in Setup Lab: bar 39 has no five bars after it, so the sets are equal.
    bars = four_markets()["TODAY"].reset_index(drop=True)
    bars.insert(0, "ts", DAYS.as_unit("s").asi8)
    lab = setup_lab(bars, rule, symbol="TODAY", horizons=(5,)).data["horizons"][5]
    assert (past["mean"], past["random_mean"]) == (lab["mean"], lab["random_mean"])


def test_the_end_states_count_the_skipped_markets_and_quote_the_first_error() -> None:
    fill({**four_markets(), "NEW": market(4, days=DAYS[-5:])})
    text = str(scan_setup(rule, warmup=5))
    assert (
        "Markets read: 3. Skipped: 1 with too few bars, 1 where the rule raised an error." in text
    )
    assert "First error, on BROKEN: the made-up rule cannot read this market (ValueError)." in text
    assert "Library's last day: 2026-12-07; survivors only." in text
    assert "A match is a reading, not a signal to buy." in text


def test_an_answer_of_the_wrong_length_is_a_rule_error() -> None:
    fill({"A": market()})
    text = str(scan_setup(lambda df: [True] * 5))
    assert "First error, on A: The rule gave 5 answers for 40 bars" in text


def test_an_error_only_pandas_raises_skips_the_market_and_the_rest_is_scanned() -> None:
    def too_many_indexers(df: pd.DataFrame) -> pd.Series:
        return df.iloc[0, 0, 0] if df.close.iloc[0] == BROKEN_CLOSE else rule(df)

    fill(four_markets())
    text = str(scan_setup(too_many_indexers))
    assert "TODAY 2026-12-07 close 100, 0 bars ago" in text
    assert "Markets read: 3. Skipped: 1 where the rule raised an error." in text
    assert "First error, on BROKEN: Too many indexers (IndexingError)." in text


def test_a_bars_file_that_cannot_be_read_is_counted_and_the_rest_is_scanned(state: Path) -> None:
    fill({"A": market(39), "B": market(39), "C": market(39)})
    (state / "bars" / "A.csv.gz").write_bytes(b"not gzip")
    (state / "bars" / "B.csv.gz").unlink()
    text = str(scan_setup(rule))
    assert "Markets read: 1." in text
    assert "2 with a bars file that cannot be read (run alpha-terminal scan to write it)" in text


def test_a_match_with_a_zero_open_in_its_history_is_still_listed() -> None:
    bars = market(39)
    bars.iloc[3, 0] = 0.0
    fill({"A": bars})
    text = str(scan_setup(rule))
    assert "A 2026-12-07 close 100, 0 bars ago\n  The bars hold a missing or zero open" in text


def test_the_most_recent_come_first_then_the_most_traded_and_the_rest_are_counted() -> None:
    frames = {f"LONGNAME{n:02}/USD": market(5, 20, 39) for n in range(30)}
    for n, frame in enumerate(frames.values()):
        frame.loc[frame.volume == 1000.0, "volume"] = 1000.0 + n
    frames["OLD"] = market(39, days=DAYS - pd.Timedelta(days=9), close=9e9)
    frames["NOVOLUME"] = market(39).assign(volume=[np.nan] * 39 + [SETUP_VOLUME])
    fill(frames)
    result = scan_setup(rule, name="n" * 500)
    found = [m["symbol"] for m in result.data["matches"]]
    assert found[:2] == ["LONGNAME29/USD", "LONGNAME28/USD"]
    assert found[-2:] == ["NOVOLUME", "OLD"]
    text = str(result)
    shown = sum(" bars ago" in line for line in text.splitlines())
    assert 15 <= shown <= 25
    assert f"{32 - shown} more markets match and are not shown." in text
    assert len(text) < 3000


def test_twenty_five_short_names_all_fit() -> None:
    fill({f"M{n:02}": market(5, 20, 39) for n in range(26)})
    text = str(scan_setup(rule, name="pullback"))
    assert text.count(" bars ago") == 25
    assert "1 more market matches and is not shown." in text
    assert len(text) < 3000


def test_changing_the_bars_after_a_match_never_changes_an_earlier_match() -> None:
    def above_its_mean(df: pd.DataFrame) -> pd.Series:
        return df.close > df.close.rolling(3).mean()

    def jumps(*bars: int) -> pd.DataFrame:
        frame = market()
        frame.iloc[list(bars), frame.columns.get_loc("close")] = 110.0
        return frame

    # The bars are the same up to bar 30; after it everything differs.
    fill({"A": jumps(5, 20, 33), "B": jumps(5, 20, 35), "CUT": jumps(5, 20)[:31]})
    found = {
        m["symbol"]: m for m in scan_setup(above_its_mean, warmup=3, within=20).data["matches"]
    }
    assert {s: m["bars_since"] for s, m in found.items()} == {"A": 6, "B": 4, "CUT": 10}
    assert found["A"]["earlier"] == found["B"]["earlier"] == [5, 20]
    assert found["CUT"]["earlier"] == [5]
    assert found["A"]["past"]["mean"] == found["B"]["past"]["mean"] == pytest.approx(-0.002)


def test_one_call_is_one_ledger_row_and_the_runs_table_names_its_kind() -> None:
    fill(four_markets())
    text = str(scan_setup(rule, warmup=2, name="pullback", within=3))
    (row,) = read_rows()
    assert (row["source"], row["kind"], row["variants"]) == ("setup_scan", "setup_scan", 3)
    assert row["options"]["name"] == "pullback"
    assert (row["costs"]["pct"], row["costs"]["from"]) == (0.1, "default")
    assert "Recorded as run 1, a look at 3 markets." in text
    frame = runs_frame([row])
    assert frame["kind"].tolist() == [6]
    assert frame["bars_to"].tolist() == [20261207]
    assert headline_lines(row)[0].startswith("Last run: run 1, Setup scan, ")


def test_a_ledger_that_cannot_be_written_still_gives_the_list() -> None:
    fill(four_markets())
    ledger_path().parent.mkdir(parents=True)
    ledger_path().write_text("not json\n")
    text = str(scan_setup(rule))
    assert "TODAY 2026-12-07" in text
    assert "Not recorded; not in the try count." in text
    assert "Recorded as run" not in text


def test_an_empty_library_is_one_sentence_that_says_how_to_fill_it() -> None:
    text = str(scan_setup(rule))
    assert text == "The bars library is empty: run alpha-terminal scan to fill it, then ask again."
    assert read_rows() == []


@pytest.mark.parametrize("options", [{"warmup": -1}, {"within": -1}])
def test_an_impossible_window_is_named(options: dict) -> None:
    with pytest.raises(SetupLabError, match="warmup and within must be 0 or more"):
        scan_setup(rule, **options)


def wavy(phase: float) -> pd.DataFrame:
    frame = market(days=pd.date_range(end="2026-12-07", periods=120))
    return frame.assign(close=100 + np.sin(np.arange(120) * 0.7 + phase))


def reads_ahead(df: pd.DataFrame) -> pd.Series:
    return df.close.shift(-4) > df.close


def three_lower_closes(df: pd.DataFrame) -> pd.Series:
    falls = df.close.diff() < 0
    return falls & falls.shift(1, fill_value=False) & falls.shift(2, fill_value=False)


def test_a_rule_that_reads_four_bars_ahead_is_flagged_with_the_market() -> None:
    fill({"WAVE": wavy(0.0)})
    result = scan_setup(reads_ahead, within=20)
    assert "\nWAVE: Look-ahead suspected at bar " in str(result)
    assert any(note.startswith("WAVE: Look-ahead suspected") for note in result.data["notes"])
    assert "markets checked" not in str(result)


def test_several_flagged_markets_give_the_first_and_the_count() -> None:
    fill({f"M{n:02}": wavy(n / 10) for n in range(12)} | {"QUIET": market()})
    result = scan_setup(reads_ahead, within=20)
    text, first = str(result), result.data["matches"][0]["symbol"]
    assert text.count("Look-ahead suspected at bar ") == 1
    assert f"\n{first}: Look-ahead suspected at bar " in text
    assert f"This was found on 12 of the 12 markets checked; {first} is the first." in text
    assert len(text) < 3000


def test_three_lower_closes_are_not_flagged() -> None:
    fill({f"M{n:02}": wavy(n / 10) for n in range(12)})
    result = scan_setup(three_lower_closes, within=20)
    assert result.data["matches"]
    assert "ook-ahead" not in str(result)


def test_a_rule_that_fails_on_the_cut_bars_was_not_checked_and_says_so() -> None:
    def needs_all(df: pd.DataFrame) -> pd.Series:
        if len(df) < 40:
            raise ValueError("too short")
        return rule(df)

    fill({"A": market(5, 20, 39), "B": market(5, 39)})
    text = str(scan_setup(needs_all))
    assert "\nB: Look-ahead check: the rule raised an error on 1 of 2 cut copies" in text
    assert "This was found on 2 of the 2 markets checked; B is the first." in text
