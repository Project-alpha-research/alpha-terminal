"""`find_shape`: any stretch searched in a whole made-up library, with what came after each find."""

from __future__ import annotations

import base64
import re
import sys
from collections.abc import Mapping
from datetime import date
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
from alpha_terminal.engine.ledger import read_rows
from alpha_terminal.engine.runs_table import runs_frame
from alpha_terminal.home.bars import CleanBars, Pacer
from alpha_terminal.home.universe import Market
from alpha_terminal.launcher import build_app
from alpha_terminal.reports.words import FORBIDDEN_WORDS
from alpha_terminal.research.bars_store import refresh
from alpha_terminal.research.reading import ResearchError, pct
from alpha_terminal.setup_lab import SetupLabError
from alpha_terminal.setup_lab.scan import EMPTY
from alpha_terminal.shapes import find_shape
from alpha_terminal.shapes.alike import closest, likeness, likeness_to, shared_level
from alpha_terminal.shapes.find_report import _difference
from alpha_terminal.terminal_api import TerminalApi, TerminalApiError
from alpha_terminal.text import day
from fastapi.testclient import TestClient

module = sys.modules["alpha_terminal.shapes.find_shape"]  # the function hides the module's name
DAYS = pd.date_range("2020-01-01", periods=1500)
COUNT = 24
AT = 900  # the first bar of the stretch that is asked for
FROM, TO = f"{DAYS[AT]:%F}", f"{DAYS[AT + COUNT - 1]:%F}"
HORIZONS = (5, 20)


@pytest.fixture(autouse=True)
def state(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("ALPHA_TERMINAL_STATE_DIR", str(tmp_path / "state"))


def walk(seed: int, number: int, count: int = len(DAYS)) -> np.ndarray:
    steps = np.random.default_rng([seed, number]).normal(0, 0.012, 3000)[:count]
    return 100 * np.exp(np.cumsum(steps))


def frame(close: np.ndarray) -> pd.DataFrame:
    opened = np.r_[close[:1], close[:-1]]
    high, low = np.maximum(opened, close), np.minimum(opened, close)
    ts = DAYS[0].timestamp() + 86400 * np.arange(len(close))
    prices = {"open": opened, "high": high, "low": low, "close": close, "volume": 1.0}
    return pd.DataFrame({"ts": ts.astype(np.int64), **prices})


def library(seed: int = 1, markets: int = 12, count: int = len(DAYS)) -> dict[str, pd.DataFrame]:
    return {f"M{n:02}": frame(walk(seed, n, count)) for n in range(markets)}


def planted(*places: tuple[str, int, float]) -> dict[str, pd.DataFrame]:
    """The asked stretch of M00 copied into other markets: three times as large, with noise.

    The third number is the move of the 20 days after the copy, done by its fifth day.
    """
    bars = library()
    shape = bars["M00"]["close"].to_numpy()[AT : AT + COUNT]
    noise = np.random.default_rng(3)
    for symbol, at, after in places:
        close = bars[symbol]["close"].to_numpy(copy=True)
        copy = 300 + 3 * (shape - shape[0]) + noise.normal(0, 0.02, COUNT)
        end = at + COUNT
        level = copy[-1]
        later = np.r_[np.linspace(level, level * (1 + after), 6)[1:], [level * (1 + after)] * 15]
        rest = close[end + 20 :] / close[end - 1] * later[-1]
        whole = np.r_[close[:at] / close[at - 1] * copy[0], copy, later, rest]
        bars[symbol] = frame(whole[: len(close)])
    return bars


def fill(bars: Mapping[str, pd.DataFrame], asset_class: str = "stock") -> None:
    known = {}
    for symbol, one in bars.items():
        days = pd.DatetimeIndex(pd.to_datetime(one["ts"], unit="s"), name=None)
        plain = one.drop(columns="ts").set_axis(days)
        known[Market(symbol, asset_class)] = CleanBars(plain, 0, {})
    last = max(int(one["ts"].iloc[-1]) for one in bars.values())
    today = date.fromisoformat(f"{pd.Timestamp(last + 86400, unit='s'):%F}")
    refresh(TerminalApi(), list(known), Pacer(), today=today, known=known)


def asked(bars: Mapping[str, pd.DataFrame], symbol: str = "M00"):
    return module.take_stretch(bars[symbol], symbol, FROM, TO)


def searched(bars: Mapping[str, pd.DataFrame], top: int = 30, level: float | None = None):
    found = module.search(asked(bars), list(bars), bars.__getitem__, top, level)
    rows = module.follow(found.finds, asked(bars), bars.__getitem__, HORIZONS, 0.0)
    return found, rows


# --- the likeness ---


def test_the_last_stretch_is_compared_by_the_same_lines_as_before() -> None:
    close = walk(5, 0, 400)
    free = likeness_to(close[-20:], close)
    np.testing.assert_allclose(likeness(close, 20), free[: 400 - 39], rtol=0, atol=1e-12)
    close[50:75] = 7.0
    assert np.isnan(likeness_to(close[-20:], close)[50:56]).all()
    for at in (0, 20, 200):
        want = np.corrcoef(close[at : at + 20], close[-20:])[0, 1]
        assert free[at] == pytest.approx(want)


def test_one_level_for_all_is_that_of_one_market_when_there_is_one() -> None:
    alike = likeness(walk(5, 1, 900), 20)
    chosen, level = closest(np.where(alike > 0.5, alike, np.nan), 8, 20)
    assert shared_level([alike], 8, 20, floor=0.5) == level
    # Two markets with the same numbers: each value counts in both, so half as many of each fit.
    assert shared_level([alike, alike], 16, 20, floor=0.5) == level
    assert shared_level([np.full(9, 0.4)], 3, 20, floor=0.5) is None


# --- what is found ---


def test_planted_copies_are_found_first_whatever_their_size() -> None:
    bars = planted(("M03", 300, 0.0), ("M07", 1200, 0.0), ("M05", AT, 0.0))
    found, _ = searched(bars, top=2)
    assert [(f["symbol"], f["start"]) for f in found.finds] == [("M03", 300), ("M07", 1200)]
    assert all(f["likeness"] > 0.99 for f in found.finds)
    assert found.same_days == 1  # M05 on the same days is the same event
    own = bars["M03"]["close"]
    assert found.finds[0]["move"] == pytest.approx(own[323] / own[300] - 1)


def test_the_finds_are_separate_and_never_share_a_day_with_the_asked_stretch() -> None:
    for top in (5, 30):
        found, _ = searched(library(2), top=top)
        assert 0 < len(found.finds) <= top
        for symbol in {f["symbol"] for f in found.finds}:
            starts = [f["start"] for f in found.finds if f["symbol"] == symbol]
            assert all(b - a >= COUNT for a, b in zip(starts, starts[1:], strict=False))
        assert all(f["end"] < AT or f["start"] > AT + COUNT - 1 for f in found.finds)
        assert [f["to"] for f in found.finds] == sorted(f["to"] for f in found.finds)


def test_one_shared_day_is_enough_to_leave_a_stretch_out() -> None:
    beside = (("M03", AT - COUNT, 0.0), ("M07", AT + COUNT, 0.0))
    sharing = (("M04", AT - COUNT + 1, 0.0), ("M08", AT + COUNT - 1, 0.0))
    found, _ = searched(planted(*beside, *sharing), level=0.99)
    assert [(f["symbol"], f["start"]) for f in found.finds] == [(s, at) for s, at, _ in beside]


def test_with_too_few_close_ones_only_those_above_a_half_are_taken() -> None:
    bars = {name: one for name, one in library(2).items() if name in ("M00", "M01")}
    found, _ = searched(bars, top=1000)
    assert 0 < len(found.finds) < 1000
    assert min(f["likeness"] for f in found.finds) > 0.5


def test_gains_and_losses_stand_in_one_list() -> None:
    bars = planted(("M03", 300, 0.10), ("M07", 1200, -0.10))
    found, rows = searched(bars, top=2)
    after = [f["after"][5] for f in found.finds]
    assert after == pytest.approx([0.10, -0.10])
    assert rows[5]["mean"] == pytest.approx(0, abs=1e-9)
    assert (rows[20]["up"], rows[20]["n"]) == (1, 2)


def test_the_difference_by_hand() -> None:
    """Closes of 100, then +10% on bar 10: the four dates of one day return 10%, 0, 0 and 0."""
    bars = {"A": frame(np.array([100.0] * 10 + [110.0] * 4)), "Q": frame(walk(1, 1, 12))}
    stretch = module.Stretch("Q", bars["Q"], 2, 11)  # ten bars that end on the day of bar 11
    ts = bars["A"]["ts"].tolist()
    finds = [{"symbol": "A", "end": end, "to": ts[end]} for end in (9, 11, 12)]
    row = module.follow(finds, stretch, bars.__getitem__, (1,), 0.002)[1]
    assert [find["after"][1] for find in finds] == pytest.approx([0.098, -0.002, -0.002])
    # All dates: 2.5% before costs. The costs stand on both sides and fall away.
    assert row["whole"]["difference"] == pytest.approx((0.075 - 0.025 - 0.025) / 3)
    # Over by bar 11: the dates 9 and 10, so 5%. After it: date 12 alone.
    assert (row["known"]["n"], row["later"]["n"], row["open_then"]) == (1, 1, 1)
    assert row["known"]["difference"] == pytest.approx(0.05)
    assert row["later"]["difference"] == pytest.approx(0)
    assert (row["up"], row["usual_up"], row["mean"]) == (1, 0.25, pytest.approx(0.094 / 3))


def with_finds_in(blocks: int, asked_at: int = 25) -> dict:
    """The figures of one find in each of `blocks` blocks of 14 days, on one random walk.

    The asked stretch ends in the block of the number `asked_at`; its last day splits the finds.
    """
    bars = {"A": frame(walk(8, 0, 420)), "Q": frame(walk(8, 1, 420))}
    ts = bars["A"]["ts"].to_numpy()
    block = ts // (14 * 86400)
    firsts = [int(np.flatnonzero(block == b)[0]) for b in np.unique(block)[2 : 2 + blocks]]
    # A find on the third day of a block; its five days are over inside the same block.
    finds = [{"symbol": "A", "end": at + 2, "to": int(ts[at + 2])} for at in firsts]
    end = int(np.flatnonzero(block == np.unique(block)[asked_at])[0])
    stretch = module.Stretch("Q", bars["Q"], end - 9, end)
    return module.follow(finds, stretch, bars.__getitem__, (5,), 0.002)[5]


def test_a_range_needs_ten_blocks_of_days() -> None:
    nine, ten = with_finds_in(9), with_finds_in(10)
    assert (nine["whole"]["n"], nine["whole"]["blocks"], nine["whole"]["range"]) == (9, 9, None)
    assert nine["whole"]["difference"] is not None and nine["mean"] is not None
    assert ten["whole"]["blocks"] == 10
    low, high = ten["whole"]["range"]
    assert low < ten["whole"]["difference"] < high


def test_each_part_needs_its_own_ten_blocks() -> None:
    # Blocks 2 to 13 hold a find, and the asked stretch ends at the start of block 11.
    row = with_finds_in(12, asked_at=11)
    parts = {name: row[name] for name in ("whole", "known", "later")}
    assert {name: part["blocks"] for name, part in parts.items()} == {
        "whole": 12,
        "known": 9,
        "later": 3,
    }
    assert [name for name, part in parts.items() if part["range"]] == ["whole"]


@pytest.mark.parametrize(
    ("blocks", "said"),
    [(1, "no range: one block of days"), (4, "no range: only 4 blocks of days")],
)
def test_a_part_without_a_range_says_why(blocks: int, said: str) -> None:
    part = with_finds_in(blocks)["whole"]
    assert part["blocks"] == blocks
    assert _difference(part) == f"difference {pct(part['difference'])} ({said})"


def test_on_random_prices_the_range_holds_zero() -> None:
    holds = 0
    for seed in range(20):
        _, rows = searched(library(100 + seed))
        low, high = rows[5]["whole"]["range"]
        holds += low <= 0 <= high
    assert holds >= 17


# --- no look-ahead ---


def test_later_bars_change_no_return_of_a_find() -> None:
    before = library(3)
    found, _ = searched(before)
    again, _ = searched(library(3, count=len(DAYS) + 200), level=found.level)
    old = {(f["symbol"], f["start"]): f["after"] for f in again.finds}
    for find in found.finds:
        for h, value in find["after"].items():
            assert value is None or old[find["symbol"], find["start"]][h] == value


def test_what_was_known_on_the_last_day_does_not_move_with_the_bars_after_it() -> None:
    bars = library(4)
    changed = {}
    for n, (symbol, one) in enumerate(bars.items()):
        close = one["close"].to_numpy(copy=True)
        later = np.random.default_rng([9, n]).normal(0, 0.05, len(close) - AT - COUNT)
        close[AT + COUNT :] = close[AT + COUNT - 1] * np.exp(np.cumsum(later))
        changed[symbol] = frame(close)
    level = searched(bars)[0].level
    (one, first), (other, second) = (searched(b, level=level) for b in (bars, changed))

    def known(found) -> list[tuple]:
        return [
            (f["symbol"], f["start"], f["likeness"], f["move"])
            for f in found.finds
            if f["end"] < AT
        ]

    assert len(known(one)) > 3
    assert known(one) == known(other)
    for h in HORIZONS:
        assert first[h]["known"] == second[h]["known"]
        assert first[h]["later"] != second[h]["later"]


def test_a_find_that_is_too_new_is_counted_as_not_over() -> None:
    bars = planted(("M03", len(DAYS) - COUNT - 7, 0.0))
    found, rows = searched(bars, top=1)
    assert (rows[5]["n"], rows[5]["not_over"]) == (1, 0)
    assert (rows[20]["n"], rows[20]["not_over"], rows[20]["mean"]) == (0, 1, None)
    assert found.finds[0]["after"][20] is None


# --- the call ---


def test_the_call_writes_one_row_and_a_short_text() -> None:
    fill(planted(("M03", 300, 0.10), ("M07", 1200, -0.10), ("M05", AT, 0.0)))
    found = find_shape("M00", FROM, TO)
    text = str(found)
    [row] = read_rows()
    assert (row["kind"], row["symbol"], row["variants"]) == ("find_shape", "M00", 2)
    assert "Recorded as run 1, counted as 2 tries." in text
    assert runs_frame([row])["k_find_shape"].tolist() == [1.0]
    assert len(text) < 3000
    listed = re.findall(r"^M\d\d 20\d\d", text, re.MULTILINE)
    assert len(listed) == min(12, len(found.data["finds"]))
    assert f"{len(found.data['finds']) - 12} older ones are in .data['finds']." in text
    assert "1 other market had this shape" in text
    assert re.search(
        r"Went up after 20 days: \d+ of \d+\. All dates of these markets: \d+%\.", text
    )
    for said in (
        "Any stretch has lookalikes, also in random prices. Read the difference, not the likeness.",
        "after costs of 0.10% a side (default)",
        "UTC days; stock lists hold survivors only.",
        f"The library's last day: {DAYS[-1]:%F}.",
        "also from later years",
    ):
        assert said in text
    assert not set(re.findall(r"[a-z]+", text.lower())) & set(FORBIDDEN_WORDS)
    assert find_shape("M00", FROM, TO).data["look_key"] == found.data["look_key"]
    assert find_shape("M00", FROM, TO, top=5).data["look_key"] != found.data["look_key"]


def test_bars_and_markets_that_are_left_out_are_named(monkeypatch) -> None:
    bars = library()
    bars["M02"] = bars["M02"].iloc[-9:].reset_index(drop=True)
    fill(bars)
    broken = bars["M00"].copy()
    broken.loc[7, "low"] = 0.0
    monkeypatch.setattr(module, "market_bars", lambda _symbol: broken)
    text = str(find_shape("M00", FROM, TO))
    assert "Left out: 1 market, first M02 (too few bars)." in text
    assert "Left out: 1 bar with a missing or zero price (2020-01-08)." in text


def test_a_find_that_was_still_open_on_the_last_day_is_in_neither_part() -> None:
    fill(library())
    # Ten bars, so an outcome of 20 days can reach past the last one.
    found = find_shape("M00", FROM, f"{DAYS[AT + 9]:%F}", top=200)
    row = found.data["rows"][20]
    assert row["open_then"] == row["n"] - row["known"]["n"] - row["later"]["n"] > 0
    assert f"in neither, still open that day: {row['open_then']}" in str(found)


def test_a_market_outside_the_library_is_searched_too(monkeypatch) -> None:
    bars = library()
    own = bars.pop("M00")
    fill(bars)
    monkeypatch.setattr(module, "market_bars", lambda _symbol: own)
    found = find_shape("M00", FROM, TO)
    assert found.data["markets"] == 12
    assert find_shape("M00", FROM, TO, group="stocks").data["markets"] == 11


def test_without_a_commission_it_says_so() -> None:
    fill(library())
    assert "not after costs" in str(find_shape("M00", FROM, TO, commission_pct=0))


def test_a_day_without_a_bar_takes_the_next_one_and_says_so() -> None:
    bars = library()
    keep = pd.to_datetime(bars["M00"]["ts"], unit="s").dt.day_of_week < 5
    bars["M00"] = bars["M00"][keep].reset_index(drop=True)
    fill(bars)
    text = str(find_shape("M00", "2022-07-02", "2022-08-14"))  # a Saturday and a Sunday
    assert "2022-07-02 has no bar; the stretch begins on 2022-07-04." in text
    assert "2022-08-14 has no bar; the stretch ends on 2022-08-12." in text


@pytest.mark.parametrize(
    ("start", "end", "says"),
    [
        (TO, FROM, "start must be before end"),
        (FROM, f"{DAYS[AT + 8]:%F}", "has 9 daily bars. Ask for 10 to 120"),
        (FROM, f"{DAYS[AT + 120]:%F}", "has 121 daily bars. Ask for 10 to 120"),
        ("then", TO, "start must be a day such as"),
        ("2001-01-01", "2001-03-01", "has 0 daily bars"),
    ],
)
def test_a_stretch_that_cannot_be_used_is_one_sentence(start: str, end: str, says: str) -> None:
    fill(library())
    with pytest.raises(ResearchError, match=says):
        find_shape("M00", start, end)
    assert read_rows() == []


def test_an_unknown_market_a_flat_stretch_and_an_empty_library(monkeypatch) -> None:
    def away(_symbol: str) -> pd.DataFrame:
        raise TerminalApiError("The terminal has no such market.", 404)

    bars = library(markets=3)
    flat = bars["M01"]["close"].to_numpy(copy=True)
    flat[AT : AT + COUNT] = 50.0
    bars["M01"] = frame(flat)
    monkeypatch.setattr(module, "market_bars", lambda symbol: bars[symbol])
    assert str(find_shape("M00", FROM, TO)) == EMPTY
    fill(bars)
    with pytest.raises(ResearchError, match="are all the same, so they have no shape to look for"):
        find_shape("M01", FROM, TO)
    monkeypatch.setattr(module, "market_bars", away)
    with pytest.raises(ResearchError, match="No daily bars for NOPE. The terminal has no such"):
        find_shape("NOPE", FROM, TO)
    with pytest.raises(SetupLabError, match="Ask for one of: all, stocks"):
        monkeypatch.setattr(module, "market_bars", lambda symbol: bars[symbol])
        find_shape("M00", FROM, TO, group="coins")


@pytest.mark.parametrize(
    ("more", "says"),
    [
        ({"top": 0}, "top must be"),
        ({"horizons": ()}, "horizons must be"),
        ({"horizons": (0,)}, "horizons must be"),
        ({"horizons": 5}, "horizons must be"),
    ],
)
def test_a_setting_that_cannot_be_used_is_one_sentence(more: dict, says: str) -> None:
    fill(library(markets=2))
    with pytest.raises(ResearchError, match=says):
        find_shape("M00", FROM, TO, **more)


def test_nothing_alike_is_said_and_makes_no_figure() -> None:
    # One market that only ever rises beside a stretch that falls.
    bars = library(markets=1)
    bars["M00"] = frame(np.r_[np.linspace(100, 90, 40), np.linspace(90.1, 300, 1460)])
    fill(bars)
    text = str(find_shape("M00", f"{DAYS[5]:%F}", f"{DAYS[35]:%F}"))
    assert "No stretch is alike" in text
    assert "Went up" not in text


def flat(text: str) -> str:
    """The text of a page without its line breaks."""
    return " ".join(text.split())


@pytest.mark.parametrize("top", [2, 30])
def test_the_page_shows_every_find_in_the_order_of_its_days(top: int) -> None:
    fill(planted(("M03", 300, 0.10), ("M07", 1200, -0.10)))
    client = TestClient(build_app(), base_url="http://127.0.0.1")
    found = find_shape("M00", FROM, TO, top=top, as_page=True, api=TerminalApi(client=client))
    [page] = client.get("/api/notebooks").json()
    assert f"Open Workspace, Notebook, ALPHA reports, {page['name']}." in str(found)
    blocks = client.get(f"/api/notebooks/{page['id']}").json()["blocks"]
    names = [block["name"] for block in blocks if block["type"] == "image"]
    drawn = found.data["finds"][-24:]
    assert names[0].startswith("The stretch you asked for")
    assert names[1:] == [f"{f['symbol']} {day(f['from'])} to {day(f['to'])}" for f in drawn]
    said = "\n".join(block.get("text", "") for block in blocks)
    pictures = [
        base64.b64decode(block["src"].partition(",")[2]).decode()
        for block in blocks
        if block["type"] == "image"
    ]
    if top == 2:  # a good and a bad one, after costs
        assert "5 days later +9.80%" in pictures[1] and "5 days later -10.20%" in pictures[2]
        assert all('class="after"' in picture for picture in pictures)
        assert all(picture.count('class="body"') == COUNT + 20 for picture in pictures)
    why = r"no range: (?:one block|only \d blocks) of days"
    assert re.findall(why, flat(said)) == re.findall(why, str(found))
    assert (top == 2) <= ("no range: only 2 blocks of days" in flat(said))
    left = len(found.data["finds"]) - len(drawn)
    assert (f"{left} older finds not drawn" in said) == (left > 0)


def test_a_page_that_cannot_be_written_keeps_the_answer(monkeypatch) -> None:
    def away(*_args: object) -> None:
        raise TerminalApiError("The terminal does not answer.")

    fill(library())
    monkeypatch.setattr("alpha_terminal.shapes.find_report.write_named_page", away)
    text = str(find_shape("M00", FROM, TO, as_page=True))
    assert "The page was not written. The terminal does not answer." in text
    assert "Went up after 20 days" in text


def test_a_future_among_the_finds_says_that_the_joining_is_not_known() -> None:
    bars = planted(("M03", 300, 0.0))
    fill({**{s: b for s, b in bars.items() if s != "M03"}, "ES.F": bars["M03"]})
    said = "How LSE joins one contract to the next is not known"
    found = find_shape("M00", FROM, TO, top=1)
    assert [find["symbol"] for find in found.data["finds"]] == ["ES.F"]
    assert str(found).count(said) == 1
    fill(planted(("M03", 300, 0.0)))
    assert said not in str(find_shape("M00", FROM, TO, top=1, group="stocks"))


def test_the_longest_text_gives_up_its_oldest_lines_and_counts_them() -> None:
    fill({f"A-VERY-LONG-NAME-OF-A-MARKET-{s}/USD": one for s, one in library().items()})
    found = find_shape("A-VERY-LONG-NAME-OF-A-MARKET-M00/USD", FROM, TO, horizons=(5, 10, 20, 60))
    text = str(found)
    listed = len(re.findall(r"^A-VERY-LONG-NAME-OF-A-MARKET-M\d\d/USD 20", text, re.MULTILINE))
    assert len(text) < 3000
    assert 0 < listed < 12
    assert f"{len(found.data['finds']) - listed} older ones are in .data['finds']." in text
    assert "Recorded as run 1, counted as 4 tries." in text
