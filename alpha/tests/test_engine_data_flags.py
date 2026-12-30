"""A price jump or a hole in the bars is named on the result that used them.

Seams: `markets.bars.gaps_and_jumps` with hand-made bars, the built app's backtest route, the
engine's `montecarlo` and `walkforward`, and `setup_lab`. The expected days and sizes are planted
by hand.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest
from alpha_terminal.engine.ledger import read_rows
from alpha_terminal.engine.runner import AlphaEngine
from alpha_terminal.launcher import build_app
from alpha_terminal.markets.bars import Fault, gaps_and_jumps
from alpha_terminal.setup_lab import setup_lab
from fastapi.testclient import TestClient

JUMP_NOTE = (
    "1 one-day move over 50% up or 30% down (largest +62% on 2021-03-04): "
    "check that it is a real price."
)
GAP_NOTE = "1 gap over 7 days (longest 12 days, from 2020-01-03)."
OPEN_THEN = " A trade was open on that day."
KEYS = {"alphaDataJumps", "alphaDataGaps"}
ACROSS = ("2021-03-01", "2021-03-10")
ELSEWHERE = ("2020-06-01", "2020-06-10")


def planted(
    moves: dict[str, float] | None = None, hole: bool = False, end: str = "2021-06-30"
) -> pd.DataFrame:
    """Daily bars from 2020-01-01 at 100, times a factor from each named day on.

    With `hole`, 2020-01-03 is followed by 2020-01-15.
    """
    days = pd.date_range("2020-01-01", end)
    if hole:
        days = days[(days <= "2020-01-03") | (days >= "2020-01-15")]
    price = pd.Series(100.0, index=days)
    for day, factor in (moves or {}).items():
        price[price.index >= day] *= factor
    frame = pd.DataFrame({field: price for field in ("open", "high", "low", "close")})
    frame["volume"] = 1000.0
    return frame


def day(text: str) -> pd.Timestamp:
    return pd.Timestamp(text)


def test_a_planted_jump_and_hole_give_their_days_and_sizes() -> None:
    gaps, jumps = gaps_and_jumps(planted({"2021-03-04": 1.62}, hole=True))
    assert gaps == [Fault(day("2020-01-03"), 12)]
    assert jumps == [Fault(day("2021-03-04"), pytest.approx(0.62))]


def test_clean_bars_give_no_gap_and_no_jump() -> None:
    assert gaps_and_jumps(planted()) == ([], [])
    # Exactly at the limits is not over them.
    week = planted().iloc[[0, 7]]
    assert gaps_and_jumps(week) == ([], [])
    assert gaps_and_jumps(planted({"2021-03-04": 1.5})) == ([], [])
    for before in (100.0, 130.0, 17.3, 0.9):  # 70 / 100 - 1 is a hair below -0.3 in floats
        for factor in (1.5, 0.7):
            two = pd.DataFrame({"close": [before, before * factor]}, index=week.index)
            assert gaps_and_jumps(two) == ([], [])


def test_a_missed_two_for_one_split_is_found_whatever_the_market_did_that_day() -> None:
    days = np.random.default_rng(5).normal(0, 0.015, 1000)
    for change in days:
        jumps = gaps_and_jumps(planted({"2021-03-04": 0.5 * (1 + change)}))[1]
        assert [jump.day for jump in jumps] == [day("2021-03-04")]


def test_later_bars_do_not_move_what_was_found_earlier() -> None:
    moves = {"2020-05-02": 0.4}
    early = gaps_and_jumps(planted(moves, hole=True, end="2020-12-31"))
    gaps, jumps = gaps_and_jumps(planted(moves | {"2021-03-04": 1.62}, hole=True))
    assert early == (gaps, jumps[:1])
    assert jumps[0] == Fault(day("2020-05-02"), pytest.approx(-0.6))


def candles(frame: pd.DataFrame) -> pd.DataFrame:
    """The same bars as the engine and Setup Lab take them: a `ts` column in epoch seconds."""
    out = frame.reset_index(drop=True)
    out.insert(0, "ts", frame.index.as_unit("s").asi8)
    return out


def trading(*spans: tuple[str, str]) -> str:
    """A script with one trade from the bar of the first day to the bar of the last day."""
    return f"""import pandas as pd
at = lambda day: int((df.ts < pd.Timestamp(day).timestamp()).sum())
trades = [{{"entry_i": at(a), "exit_i": at(b)}} for a, b in {list(spans)}]"""


def ran(frame: pd.DataFrame, *spans: tuple[str, str], **options) -> dict:
    return AlphaEngine().run(trading(*spans), candles(frame), "T", "1d", options).stats


class Provider:
    name = "lse"

    def __init__(self, frame: pd.DataFrame) -> None:
        self.frame = frame

    def configured(self) -> bool:
        return True

    def candles(self, symbol: str, timeframe: str, **kwargs) -> pd.DataFrame:
        return self.frame


def posted(frame: pd.DataFrame, *spans: tuple[str, str]) -> dict:
    app = build_app()
    app.state.registry.register(Provider(candles(frame)))
    body = {
        "provider": "lse",
        "engine": "python",
        "symbol": "AAA",
        "timeframe": "1d",
        "limit": 0,
        "script": trading(*spans),
        "options": {},
    }
    client = TestClient(app, base_url="http://127.0.0.1")
    return client.post("/api/backtest", json=body).json()["stats"]


def test_a_backtest_through_the_app_names_the_jump_and_the_hole() -> None:
    stats = posted(planted({"2021-03-04": 1.62}, hole=True), ELSEWHERE)
    notes = stats["alphaNotes"].split("; ")
    assert JUMP_NOTE in notes and GAP_NOTE in notes
    assert (stats["alphaDataJumps"], stats["alphaDataGaps"]) == (1, 1)
    [row] = read_rows()
    assert (row["readings"]["alphaDataJumps"], row["readings"]["alphaDataGaps"]) == (1, 1)
    assert JUMP_NOTE in row["readings"]["alphaNotes"]


def test_clean_bars_through_the_app_give_two_zeros_and_no_note() -> None:
    stats = posted(planted(), ELSEWHERE)
    assert (stats["alphaDataJumps"], stats["alphaDataGaps"]) == (0, 0)
    assert "one-day move" not in stats["alphaNotes"]
    assert "over 7 days" not in stats["alphaNotes"]


@pytest.mark.parametrize(
    ("span", "is_open"),
    [
        (ACROSS, True),
        (("2021-03-04", "2021-03-08"), True),
        (("2021-03-01", "2021-03-04"), True),
        (("2021-03-05", "2021-03-08"), False),
        (("2021-03-01", "2021-03-03"), False),
        (ELSEWHERE, False),
    ],
)
def test_the_jump_note_says_when_a_trade_was_open(span: tuple[str, str], is_open: bool) -> None:
    notes = ran(planted({"2021-03-04": 1.62}), span)["alphaNotes"].split("; ")
    assert (JUMP_NOTE + OPEN_THEN in notes, JUMP_NOTE in notes) == (is_open, not is_open)


def test_many_faults_are_counted_and_the_largest_is_named() -> None:
    frame = planted({"2020-05-02": 0.3, "2020-09-01": 1.55, "2021-03-04": 1.62}, hole=True)
    frame = frame[(frame.index <= "2020-12-01") | (frame.index >= "2020-12-10")]
    stats = ran(frame, ELSEWHERE)
    assert (stats["alphaDataJumps"], stats["alphaDataGaps"]) == (3, 2)
    notes = stats["alphaNotes"].split("; ")
    many = (
        "3 one-day moves over 50% up or 30% down (largest -70% on 2020-05-02): "
        "check that they are real prices."
    )
    assert many in notes
    assert "2 gaps over 7 days (longest 12 days, from 2020-01-03)." in notes
    # Only smaller jumps were crossed: the largest of those is named by its day.
    crossed = ran(frame, ("2020-08-20", "2021-03-10"))["alphaNotes"].split("; ")
    assert f"{many} A trade was open on the jump of 2021-03-04." in crossed


def test_a_jump_outside_the_tested_window_is_not_named() -> None:
    frame = planted({"2021-03-04": 1.62}, hole=True)
    stats = ran(frame, ELSEWHERE, **{"from": "2020-02-01", "to": "2021-02-01"})
    assert (stats["alphaDataJumps"], stats["alphaDataGaps"]) == (0, 0)
    assert "one-day move" not in stats["alphaNotes"]


def test_a_short_window_of_daily_bars_is_still_checked() -> None:
    """Friday, Monday and Tuesday have a median step of 2 days and are daily bars all the same."""
    frame = planted({"2021-03-08": 1.62})
    frame = frame[frame.index.day_of_week < 5]
    stats = ran(frame, **{"from": "2021-03-05", "to": "2021-03-09"})
    assert (stats["alphaDataJumps"], stats["alphaDataGaps"]) == (1, 0)


def test_bars_that_are_not_daily_get_no_key_and_no_note() -> None:
    frame = candles(planted({"2021-03-04": 1.62}))
    for step, name in ((3600, "1h"), (604800, "1w")):
        frame["ts"] = [1262304000 + i * step for i in range(len(frame))]
        stats = AlphaEngine().run("trades = []", frame, "T", name).stats
        assert not KEYS & set(stats)
        assert "over 50%" not in stats["alphaNotes"] and "over 7 days" not in stats["alphaNotes"]


def test_a_monte_carlo_names_them_once_with_its_base_runs_trades() -> None:
    frame = candles(planted({"2021-03-04": 1.62}, hole=True))
    got = AlphaEngine().montecarlo(trading(ELSEWHERE, ACROSS), frame, runs=20, seed=1)
    assert (got["alphaDataJumps"], got["alphaDataGaps"]) == (1, 1)
    notes = got["alphaNotes"].split("; ")
    assert notes.count(JUMP_NOTE + OPEN_THEN) == notes.count(GAP_NOTE) == 1


@pytest.mark.parametrize("order", ["0,1", "1,0"])
@pytest.mark.parametrize(("factor", "is_open"), [(1.62, True), (0.38, False)])
def test_a_walk_forward_reads_the_best_variants_trades(
    order: str, factor: float, is_open: bool
) -> None:
    """Variant 1 crosses the jump: it is the best when the price goes up and not when it falls."""
    frame = candles(planted({"2020-06-05": 1.02, "2021-03-04": factor}))
    pick = trading(ELSEWHERE, ACROSS) + '\ntrades = [trades[int(params["k"])]]'
    got = AlphaEngine().walkforward(pick, frame, {"k": order}, folds=2, train=0.6)
    assert got["alphaBestParams"] == ("k=1" if is_open else "k=0")
    assert (got["alphaDataJumps"], got["alphaDataGaps"]) == (1, 0)
    assert got["alphaNotes"].count("one-day move over 50% up or 30% down") == 1
    assert (OPEN_THEN in got["alphaNotes"]) is is_open


def looked(frame: pd.DataFrame, match: str, horizons: tuple[int, ...] = (1, 5)) -> list[str]:
    """Setup Lab's printed lines for a rule that is true on one day."""
    stamp = int(day(match).timestamp())
    result = setup_lab(candles(frame), lambda df: df.ts == stamp, symbol="T", horizons=horizons)
    return result.text.splitlines()


def test_setup_lab_prints_the_same_sentences() -> None:
    lines = looked(planted({"2021-03-04": 1.62}, hole=True), "2020-06-01")
    assert lines.count(JUMP_NOTE) == lines.count(GAP_NOTE) == 1
    clean = "\n".join(looked(planted(), "2020-06-01"))
    assert "one-day move" not in clean and "over 7 days" not in clean


@pytest.mark.parametrize(
    ("match", "is_open"),
    [
        ("2021-02-26", False),  # five bars later is 2021-03-03, the day before the jump
        ("2021-02-27", True),
        ("2021-03-03", True),  # entered on the day of the jump
        ("2021-03-04", False),  # the setup itself is on the jump; the trade starts the day after
    ],
)
def test_a_match_is_open_from_the_next_bar_to_its_longest_horizon(match, is_open) -> None:
    lines = looked(planted({"2021-03-04": 1.62}), match)
    assert (JUMP_NOTE + OPEN_THEN in lines, JUMP_NOTE in lines) == (is_open, not is_open)


@pytest.mark.parametrize(("end", "is_open"), [("2021-03-07", True), ("2021-03-05", False)])
def test_only_the_horizons_that_are_complete_count(end: str, is_open: bool) -> None:
    """Of 3 and 20 bars after 2021-03-03, the first is complete on 2021-03-06, the second never."""
    lines = looked(planted({"2021-03-04": 1.62}, end=end), "2021-03-03", (3, 20))
    assert (JUMP_NOTE + OPEN_THEN in lines, JUMP_NOTE in lines) == (is_open, not is_open)
