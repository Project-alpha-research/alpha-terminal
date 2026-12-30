"""Setup scan: which markets of the bars library show a setup now, on a library of made-up markets.

The library is written by its own `refresh`, in a temporary state folder, so the files a scan reads
are the files the nightly job writes.
"""

from __future__ import annotations

import contextlib
import json
import re
from collections.abc import Callable, Mapping
from datetime import UTC, date, datetime, timedelta
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
from alpha_terminal.engine.ledger import ledger_path, read_rows
from alpha_terminal.engine.runs_table import runs_frame
from alpha_terminal.markets.bars import CleanBars, Pacer
from alpha_terminal.markets.universe import Market
from alpha_terminal.reports.words import headline_lines
from alpha_terminal.research.bars_store import refresh
from alpha_terminal.setup_lab import SetupLabError, scan_setup, setup_lab, setup_many
from alpha_terminal.terminal_api import TerminalApi, TerminalApiError

pytestmark = pytest.mark.usefixtures("state")

BARS = 40
DAYS = pd.date_range(end="2026-12-07", periods=BARS)
SETUP_VOLUME = 7.0
BROKEN_CLOSE = 666.0


def market(*setup_bars: int, days: pd.DatetimeIndex = DAYS, close: float = 100.0) -> pd.DataFrame:
    """Flat prices; the volume marks the bars where the made-up setup is there."""
    volume = np.full(len(days), 1000.0)
    volume[list(setup_bars)] = SETUP_VOLUME
    prices = {"open": 100.0, "high": 101.0, "low": 99.0, "close": close}
    return pd.DataFrame(prices, index=days).assign(volume=volume)


def fill(frames: Mapping[str, pd.DataFrame], today: date = date(2026, 12, 8), **classes) -> None:
    """Each market is a coin unless `classes` names another class for it."""
    known = {
        Market(symbol, classes.get(symbol, "crypto")): CleanBars(frame, 0, {})
        for symbol, frame in frames.items()
    }
    refresh(TerminalApi(), list(known), Pacer(), today=today, known=known)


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


def test_the_newest_bar_alone_is_listed_by_default(without_repeat) -> None:
    fill(four_markets())
    result = scan_setup(rule, name="pullback")
    text = str(result)
    assert 'Setup scan "pullback": 1 of 3 markets match on the newest completed bar.' in text
    assert "\nTODAY 2026-12-07 close 100, 0 bars ago\n" in text
    assert "TWO/AGO" not in text
    assert "NEVER" not in text
    fresh = "Recorded as run 1, a look at 3 markets."
    again = "The same look as run 1, so no new try (run 2)."
    same = str(scan_setup(rule, name="pullback", within=0))
    assert text.replace(fresh, again) == without_repeat(same) != text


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
    assert found[-1] == "NOVOLUME"
    assert [m["symbol"] for m in result.data["old"]] == ["OLD"]
    text = str(result)
    shown = sum(" bars ago" in line for line in text.splitlines())
    assert 15 <= shown <= 25
    assert f"{31 - shown} more markets match: LONGNAME" in text
    assert len(text) < 3000


def test_twenty_five_short_names_all_fit() -> None:
    fill({f"M{n:02}": market(5, 20, 39) for n in range(26)})
    text = str(scan_setup(rule, name="pullback"))
    assert text.count(" bars ago") == 25
    assert "\n1 more market matches: M25.\n" in text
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
    data = scan_setup(above_its_mean, warmup=3, within=20).data
    # The bars of CUT end before those of the other two, so its match is an old one.
    assert [m["symbol"] for m in data["old"]] == ["CUT"]
    found = {m["symbol"]: m for m in data["matches"] + data["old"]}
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


SAYS_NOTHING = (
    "A rule that reads later bars cannot be true on the newest bar, so this count says nothing "
    "about today."
)
NEVER_TRUE = "The rule was never true on any market, so it was not checked for look-ahead."


def seven_markets(count: int = 7) -> None:
    """60 closes of 100, 101, 100, 101 and so on; the last one is 101."""
    bars = market(days=pd.date_range(end="2026-12-07", periods=60))
    bars["close"] = np.tile([100.0, 101.0], 30)
    fill({f"M{n}": bars for n in range(count)})


def test_a_rule_that_reads_tomorrow_is_flagged_without_a_match_now() -> None:
    seven_markets()
    text = str(scan_setup(lambda df: df.close.shift(-1) > df.close))
    assert "0 of 7 markets match" in text
    assert "\nM0: Look-ahead suspected at bar " in text
    assert "This was found on 5 of the 5 markets checked; M0 is the first." in text
    assert SAYS_NOTHING in text and NEVER_TRUE not in text
    readings = read_rows()[-1]["readings"]
    assert readings["alphaLookaheadChecked"] == readings["alphaLookaheadFlags"] == 40


def test_the_markets_with_the_most_earlier_matches_are_checked() -> None:
    earlier = {0: [5], 1: [5, 17, 29], 2: [5, 17], 3: [5], 4: [5], 5: [], 6: [5]}
    # Each market has its own close, so that the rule can write down which one it was given.
    fill({f"M{n}": market(*bars, close=100.0 + n / 10) for n, bars in earlier.items()})
    given: list[int] = []

    def writes_down(df: pd.DataFrame) -> pd.Series:
        given.append(round(10 * (df.close.iloc[0] - 100)))
        return rule(df)

    assert "0 of 7 markets match" in str(scan_setup(writes_down))
    # The first seven are the scan itself. M0, M3, M4 and M6 have one match each: M6 is too many.
    assert list(dict.fromkeys(given[7:])) == [1, 2, 0, 3, 4]


def test_an_honest_rule_without_a_match_now_is_checked_and_nothing_is_said() -> None:
    seven_markets()
    text = str(scan_setup(lambda df: df.close < df.close.shift(1)))
    assert "0 of 7 markets match" in text
    assert "ook-ahead" not in text and SAYS_NOTHING not in text
    readings = read_rows()[-1]["readings"]
    assert readings["alphaLookaheadChecked"] > 0 and readings["alphaLookaheadFlags"] == 0


def test_a_rule_that_is_never_true_was_not_checked_and_says_so() -> None:
    seven_markets()
    text = str(scan_setup(lambda df: df.close > 1000))
    assert "0 of 7 markets match" in text and NEVER_TRUE in text


def test_one_match_now_keeps_the_check_on_the_markets_with_a_match() -> None:
    fill({"NOW": market(5, 20, 39), "PAST": market(2, 10, 18, 26)})
    result = scan_setup(rule)
    assert "1 of 2 markets match" in str(result) and result.data["notes"] == []
    assert read_rows()[-1]["readings"]["alphaLookaheadChecked"] == 3


def test_a_rule_that_fails_everywhere_gets_no_word_on_look_ahead() -> None:
    fill({"A": market(5, close=BROKEN_CLOSE), "B": market(5, close=BROKEN_CLOSE)})
    text = str(scan_setup(rule))
    assert "2 where the rule raised an error" in text and "ook-ahead" not in text


def ends(day: str) -> pd.DataFrame:
    """A match on the last bar, on this day."""
    return market(5, 39, days=pd.date_range(end=day, periods=BARS))


def test_a_market_whose_bars_are_old_is_no_match_now() -> None:
    stocks = {"A": "2026-12-24", "B": "2026-12-24", "C": "2026-12-24", "ZOLD": "2026-12-02"}
    frames = {symbol: ends(day) for symbol, day in stocks.items()}
    # The coin has a bar on a Sunday; the stocks end before it and are not behind.
    fill(
        frames | {"COIN": ends("2026-12-27")}, date(2026, 12, 28), **dict.fromkeys(stocks, "stock")
    )
    result = scan_setup(rule, name="pullback")
    text = result.text
    assert "4 of 5 markets match on the newest completed bar." in text
    assert [m["symbol"] for m in result.data["matches"]] == ["COIN", "A", "B", "C"]
    assert [m["symbol"] for m in result.data["old"]] == ["ZOLD"]
    said = (
        "\nBars that are old, so not counted as a match now: "
        "ZOLD, bars end 2026-12-02 (its class: 2026-12-24).\n"
    )
    assert said in text
    assert text.index("\nC 2026-12-24") < text.index(said) < text.index("\nMarkets read: ")
    assert "ZOLD 2026-12-02 close" not in text
    assert "Markets read: 5, 1 of them with old bars. Skipped: none." in text


def test_an_old_market_without_a_match_is_counted_and_not_listed() -> None:
    quiet = market(days=DAYS - pd.Timedelta(days=9))
    fill({"A": market(39), "B": market(39), "QUIET": quiet})
    result = scan_setup(rule)
    assert "Markets read: 3, 1 of them with old bars." in result.text
    assert "Bars that are old" not in result.text
    assert result.data["old"] == []


def test_a_class_that_ends_together_on_an_old_day_has_no_old_market() -> None:
    fill(
        {"A": ends("2026-12-02"), "B": ends("2026-12-02"), "COIN": ends("2026-12-27")},
        date(2026, 12, 28),
        A="stock",
        B="stock",
    )
    result = scan_setup(rule)
    assert len(result.data["matches"]) == 3
    assert "old" not in result.text


def test_on_a_tie_the_later_day_is_the_day_of_the_class() -> None:
    fill({"EARLY": ends("2026-12-02"), "LATE": ends("2026-12-07")})
    data = scan_setup(rule).data
    assert [m["symbol"] for m in data["matches"]] == ["LATE"]
    assert [m["symbol"] for m in data["old"]] == ["EARLY"]


def test_one_market_that_is_ahead_does_not_make_the_rest_of_its_class_old() -> None:
    stocks = dict.fromkeys("ABC", "2026-12-24") | {"AHEAD": "2026-12-25"}
    fill(
        {symbol: ends(day) for symbol, day in stocks.items()},
        date(2026, 12, 28),
        **dict.fromkeys(stocks, "stock"),
    )
    data = scan_setup(rule).data
    assert [m["symbol"] for m in data["matches"]] == ["AHEAD", "A", "B", "C"]
    assert (data["old"], data["behind"]) == ([], 0)


def test_stocks_are_not_old_beside_a_larger_number_of_coins() -> None:
    days = {"S1": "2026-12-24", "S2": "2026-12-24"}
    days |= dict.fromkeys(("C1", "C2", "C3"), "2026-12-27")
    fill(
        {symbol: ends(day) for symbol, day in days.items()},
        date(2026, 12, 28),
        S1="stock",
        S2="stock",
    )
    data = scan_setup(rule).data
    assert [m["symbol"] for m in data["matches"]] == ["C1", "C2", "C3", "S1", "S2"]
    assert (data["old"], data["behind"]) == ([], 0)


def test_many_old_markets_are_named_five_at_most() -> None:
    old = {f"OLD{n}": ends("2026-12-02") for n in range(7)}
    fill(old | {f"M{n}": ends("2026-12-07") for n in range(8)})
    result = scan_setup(rule)
    (line,) = [text for text in result.text.splitlines() if text.startswith("Bars that are old")]
    assert line.count("bars end") == 5
    assert line.endswith(" and 2 more.")
    assert len(result.data["old"]) == 7


def test_only_the_earlier_matches_say_that_a_match_was_open_on_a_jump() -> None:
    before, now = market(5, 20, 39), market(5, 39)
    for frame in (before, now):
        frame.iloc[22:, :4] *= 1.6
    fill({"BEFORE": before, "NOW": now})
    text = scan_setup(rule).text
    said = {name: text.split(f"\n{name} ")[1].splitlines()[2] for name in ("BEFORE", "NOW")}
    move = f"  Largest one-day move +60% on {DAYS[22]:%Y-%m-%d}"
    assert said == {"BEFORE": f"{move}, a match was open.", "NOW": f"{move}."}


def names_in(text: str) -> tuple[list[str], list[str], int]:
    """The markets with a block, those named in the sentence, and the count after "and"."""
    blocks = re.findall(r"^(\S+) \d{4}-\d\d-\d\d close ", text, re.MULTILINE)
    (said,) = re.findall(r"^\d+ more markets match: (.*)\.$", text, re.MULTILINE)
    named, _, rest = said.partition(" and ")
    return blocks, named.split(", "), int(rest.split()[0]) if rest else 0


def test_every_one_of_64_matches_is_named_once() -> None:
    fill({f"M{n:02}": market(5, 20, 39) for n in range(64)})
    result = scan_setup(rule)
    blocks, named, more = names_in(result.text)
    assert blocks + named == [m["symbol"] for m in result.data["matches"]]
    assert (len(set(blocks + named)), more) == (64, 0)
    assert f"\n{len(named)} more markets match: {named[0]}, {named[1]}, " in result.text
    assert len(result.text) < 3000


def test_of_400_matches_those_without_a_name_are_counted() -> None:
    fill({f"M{n:03}": market(5, 20, 39) for n in range(400)})
    result = scan_setup(rule)
    blocks, named, more = names_in(result.text)
    assert more > 0
    assert len(blocks) + len(named) + more == len(result.data["matches"]) == 400
    assert blocks + named == [m["symbol"] for m in result.data["matches"]][:-more]
    assert f" and {more} more; all are in the result's data, under matches.\n" in result.text
    (said,) = re.findall(r"more markets match: (.*)", result.text)
    assert 1100 < len(said) <= 1200
    assert len(result.text) < 3000


def test_when_every_match_has_a_block_no_more_are_named() -> None:
    fill({f"M{n}": market(5, 20, 39) for n in range(5)})
    text = scan_setup(rule).text
    assert text.count(" bars ago") == 5
    assert " more market" not in text


NOW = datetime(2026, 12, 28, 15, tzinfo=UTC)


def test_a_library_that_is_26_days_old_says_so_first_and_withholds_nothing() -> None:
    fill({"A": ends("2026-12-02")}, date(2026, 12, 3))
    result = scan_setup(rule, now=NOW)
    assert result.text.splitlines()[0] == (
        "The library's bars end on 2026-12-02, 26 days ago, so this is not a scan of today. "
        "Run alpha-terminal scan first."
    )
    assert "\nA 2026-12-02 close 100, 0 bars ago\n" in result.text


@pytest.mark.parametrize(("last", "old"), [("2026-12-24", False), ("2026-12-23", True)])
def test_four_days_pass_as_a_long_weekend(last: str, old: bool) -> None:
    fill({"A": ends(last)}, date.fromisoformat(last) + timedelta(days=1))
    text = scan_setup(rule, now=NOW).text
    assert ("not a scan of today" in text) is old
    assert text.startswith("Setup scan ") is not old


class Refusing(TerminalApi):
    """Gives no bars. Without a status it did not answer, and a refresh stops there."""

    def __init__(self, status: int | None) -> None:
        super().__init__()
        self.status = status

    def get(self, path: str, params=None, **_more):
        raise TerminalApiError("no bars", self.status)


def next_scan(
    api: TerminalApi, symbols: list[str], given: Mapping[str, pd.DataFrame], **classes
) -> None:
    """The scan of 29 December on the whole list, where only `given` has new bars.

    Each market is a stock unless `classes` names another class for it.
    """
    markets = [Market(symbol, classes.get(symbol, "stock")) for symbol in symbols]
    known = {m: CleanBars(given[m.symbol], 0, {}) for m in markets if m.symbol in given}
    pacer = Pacer(clock=lambda: 0.0, sleep=lambda _seconds: None)
    refresh(api, markets, pacer, today=date(2026, 12, 29), known=known)


def test_after_a_scan_that_broke_off_the_bars_it_did_not_reach_are_old() -> None:
    stocks = [f"S{n}" for n in range(10)]
    quiet = market(days=pd.date_range(end="2026-12-23", periods=BARS))
    before = {symbol: quiet for symbol in stocks} | {"S7": ends("2026-12-23")}
    fill(before, date(2026, 12, 24), **dict.fromkeys(stocks, "stock"))
    with pytest.raises(TerminalApiError):
        next_scan(Refusing(None), stocks, {s: ends("2026-12-28") for s in stocks[:4]})

    result = scan_setup(rule, now=datetime(2026, 12, 29, tzinfo=UTC))

    assert [m["symbol"] for m in result.data["old"]] == ["S7"]
    assert result.data["behind"] == 6
    assert [m["symbol"] for m in result.data["matches"]] == stocks[:4]
    assert "S7, bars end 2026-12-23 (its class: 2026-12-28)." in result.text


def test_a_market_that_lse_failed_to_give_in_the_last_scan_is_behind() -> None:
    stocks = ["A", "B", "C"]
    fill(
        dict.fromkeys(stocks, ends("2026-12-23")),
        date(2026, 12, 24),
        **dict.fromkeys(stocks, "stock"),
    )
    next_scan(Refusing(502), stocks, {s: ends("2026-12-28") for s in ("A", "C")})
    data = scan_setup(rule).data
    assert [m["symbol"] for m in data["matches"]] == ["A", "C"]
    assert ([m["symbol"] for m in data["old"]], data["behind"]) == (["B"], 1)


FIVE = ["A", "B", "C", "X/USD", "Y/USD"]
PAIRS = {"X/USD": "forex", "Y/USD": "forex"}
NEW_LINE = "Not read in the newest scan, so not looked at for now: "


def five_markets() -> None:
    """Three stocks and two currency pairs, all read on 5 December with a match on 4 December."""
    classes = dict.fromkeys("ABC", "stock") | PAIRS
    fill(dict.fromkeys(FIVE, ends("2026-12-04")), date(2026, 12, 5), **classes)


def five_now(days: Mapping[str, str], api: TerminalApi | None = None):
    """The answer after the scan of 29 December, which gave these markets bars up to these days."""
    five_markets()
    next_scan(api or Refusing(502), FIVE, {s: ends(day) for s, day in days.items()}, **PAIRS)
    return scan_setup(rule, now=datetime(2026, 12, 29, tzinfo=UTC))


def symbols(matches: list[dict]) -> list[str]:
    return [match["symbol"] for match in matches]


@pytest.mark.parametrize("status", [None, 502])
def test_a_class_the_newest_scan_did_not_read_has_no_match_now(status: int | None) -> None:
    five_markets()
    given = dict.fromkeys("ABC", ends("2026-12-28"))
    stops = pytest.raises(TerminalApiError) if status is None else contextlib.nullcontext()
    with stops:  # without an answer the scan breaks off, with a 502 it goes on
        next_scan(Refusing(status), FIVE, given, **PAIRS)

    result = scan_setup(rule, now=datetime(2026, 12, 29, tzinfo=UTC))

    assert symbols(result.data["matches"]) == ["A", "B", "C"]
    assert symbols(result.data["old"]) == ["X/USD", "Y/USD"]
    assert result.data["behind"] == 2
    assert result.data["unread"] == {"forex": {"markets": 2, "last": "2026-12-04"}}
    first, second = result.text.splitlines()[:2]
    assert "3 of 5 markets match on the newest completed bar." in first
    assert second == f"{NEW_LINE}2 currency pairs (bars to 2026-12-04)."
    assert "X/USD, bars end 2026-12-04; Y/USD, bars end 2026-12-04." in result.text


def test_a_class_that_was_read_in_part_is_no_unread_class() -> None:
    result = five_now(dict.fromkeys(["A", "B", "C", "X/USD"], "2026-12-28"))
    assert symbols(result.data["matches"]) == ["A", "B", "C", "X/USD"]
    assert (symbols(result.data["old"]), result.data["behind"]) == (["Y/USD"], 1)
    assert "Y/USD, bars end 2026-12-04 (its class: 2026-12-28)." in result.text
    assert result.data["unread"] == {}
    assert NEW_LINE not in result.text


def test_classes_that_were_all_read_may_end_on_other_days() -> None:
    days = dict.fromkeys("ABC", "2026-12-24") | dict.fromkeys(PAIRS, "2026-12-28")
    result = five_now(days)
    assert len(result.data["matches"]) == 5
    assert (result.data["old"], result.data["behind"], result.data["unread"]) == ([], 0, {})


def test_a_library_that_is_old_as_a_whole_has_no_unread_class() -> None:
    five_markets()
    result = scan_setup(rule, now=datetime(2026, 12, 29, tzinfo=UTC))
    assert len(result.data["matches"]) == 5
    assert result.text.startswith("The library's bars end on 2026-12-04, 25 days ago")
    assert NEW_LINE not in result.text


def test_rows_of_before_the_day_of_reading_make_no_class_unread(state: Path) -> None:
    five_markets()
    path = state / "bars" / "index.json"
    kept = json.loads(path.read_text())
    for row in kept["markets"]:
        if row["asset_class"] == "forex":
            del row["refreshed_at"]
    path.write_text(json.dumps(kept))
    result = scan_setup(rule)
    assert (len(result.data["matches"]), result.data["unread"]) == (5, {})


def test_many_markets_of_an_unread_class_keep_the_text_short() -> None:
    pairs = dict.fromkeys((f"LONGNAME{n:02}/USD" for n in range(60)), "forex")
    stocks = [f"S{n:02}" for n in range(30)]
    old = dict.fromkeys([*stocks, *pairs], market(5, 20, 39, days=DAYS))
    fill(old, date(2026, 12, 8), **dict.fromkeys(stocks, "stock"), **pairs)
    now = market(5, 20, 39, days=pd.date_range(end="2026-12-28", periods=BARS))
    next_scan(Refusing(502), [*stocks, *pairs], dict.fromkeys(stocks, now), **pairs)
    result = scan_setup(rule, name="n" * 60)
    assert (len(result.data["matches"]), len(result.data["old"])) == (30, 60)
    assert f"\n{NEW_LINE}60 currency pairs (bars to 2026-12-07).\n" in result.text
    assert len(result.text) < 3000


def test_each_unread_class_is_named_in_words() -> None:
    classes = {"A": "stock", "GAS": "commodity", "ES.F": "futures", "NQ.F": "futures"}
    fill(dict.fromkeys(classes, ends("2026-12-04")), date(2026, 12, 5), **classes)
    next_scan(Refusing(502), list(classes), {"A": ends("2026-12-28")}, **classes)
    said = "1 commodity (bars to 2026-12-04), 2 futures (bars to 2026-12-04)."
    assert f"\n{NEW_LINE}{said}\n" in scan_setup(rule).text


def fill_with_small(count: int) -> None:
    """Three daily stocks and `count` small ones; a small stock is read on one day of the week."""
    markets = [Market(f"BIG{n}", "stock") for n in range(3)]
    markets += [Market(f"TINY{n}", "stock", "small") for n in range(count)]
    known = {m: CleanBars(market(5, 39), 0, {}) for m in markets}
    for n in range(7):
        refresh(TerminalApi(), markets, Pacer(), today=date(2026, 12, 8 + n), known=known)


@pytest.mark.parametrize("ask", [scan_setup, setup_many])
def test_the_small_stocks_that_are_not_read_are_counted(ask: Callable) -> None:
    fill_with_small(4)
    text = ask(rule).text
    said = "Not read: 4 small stocks, because their bars can be a week old."
    assert f"\nMarkets read: 3. Skipped: none. {said}\n" in text
    assert "TINY" not in text


@pytest.mark.parametrize("ask", [scan_setup, setup_many])
def test_without_small_stocks_nothing_is_said_of_them(ask: Callable) -> None:
    fill_with_small(0)
    assert "\nMarkets read: 3. Skipped: none.\n" in ask(rule).text


def test_a_question_on_coins_alone_says_nothing_of_small_stocks() -> None:
    fill_with_small(4)
    coin = Market("COIN", "crypto")
    known = {coin: CleanBars(market(5, 39), 0, {})}
    refresh(TerminalApi(), [coin], Pacer(), today=date(2026, 12, 15), known=known)
    assert "small stock" not in setup_many(rule, group="coins").text
    assert "Not read: 4 small stocks" in setup_many(rule, group="stocks").text
