"""`mine_shapes`: the answer about groups of shapes, on a library of made-up random prices.

What the grouping itself does is tested in `test_shapes_mined.py`; here it is the call around it.
"""

from __future__ import annotations

import re
import sys
from collections.abc import Mapping
from datetime import date
from pathlib import Path
from types import SimpleNamespace

import httpx
import numpy as np
import pandas as pd
import pytest
from alpha_terminal.engine.ledger import read_rows
from alpha_terminal.engine.runs_table import runs_frame
from alpha_terminal.engine.trials import earlier_looks
from alpha_terminal.home.bars import CleanBars, Pacer
from alpha_terminal.home.universe import Market
from alpha_terminal.launcher import build_app
from alpha_terminal.local_data import LocalDataError
from alpha_terminal.reports.words import FORBIDDEN_WORDS, kind_words
from alpha_terminal.research.bars_store import BarsStoreError, refresh
from alpha_terminal.research.crypto_wide import LEFT, TRADING, Coin, WidePanel
from alpha_terminal.research.reading import ResearchError
from alpha_terminal.setup_lab import SetupLabError
from alpha_terminal.setup_lab.scan import EMPTY
from alpha_terminal.shapes import mine_report, mine_shapes
from alpha_terminal.shapes.groups import Groups
from alpha_terminal.shapes.mined import Mined
from alpha_terminal.terminal_api import TerminalApi
from fastapi.testclient import TestClient

DAYS = pd.date_range("2021-01-01", periods=900)
UNSEEN = "2022-09-01"
MODULE = sys.modules["alpha_terminal.shapes.mine_shapes"]  # the function hides its name


@pytest.fixture(autouse=True)
def state(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Path:
    folder = tmp_path / "state"
    monkeypatch.setenv("ALPHA_TERMINAL_STATE_DIR", str(folder))
    return folder


def walk(number: int, days: pd.DatetimeIndex = DAYS) -> pd.DataFrame:
    """A random walk; a longer one of the same number begins with the same bars."""
    steps = np.random.default_rng([11, number]).normal(0, 0.02, 3000)[: len(days)]
    close = 100 * np.exp(np.cumsum(steps))
    opened = np.r_[100.0, close[:-1]]
    high, low = np.maximum(opened, close), np.minimum(opened, close)
    prices = {"open": opened, "high": high, "low": low, "close": close, "volume": 1000.0}
    return pd.DataFrame(prices, index=days)


def fill(frames: Mapping[str, pd.DataFrame], asset_class: str = "crypto") -> None:
    known = {Market(s, asset_class): CleanBars(frame, 0, {}) for s, frame in frames.items()}
    day = max(frame.index[-1] for frame in frames.values()) + pd.Timedelta(days=1)
    refresh(TerminalApi(), list(known), Pacer(), today=date.fromisoformat(f"{day:%F}"), known=known)


def eight(days: pd.DatetimeIndex = DAYS) -> dict[str, pd.DataFrame]:
    return {f"C{number}/USD": walk(number, days) for number in range(8)}


def group_lines(text: str) -> list[str]:
    return [line for line in text.splitlines() if re.match(r"\d+ (up|down|flat)", line)]


def training(line: str) -> str:
    return line.split("|")[1]


def test_one_row_counts_each_group_as_a_try_and_the_same_call_is_one_look() -> None:
    fill(eight())
    found = mine_shapes("crypto")
    lines = group_lines(str(found))
    [row] = read_rows()
    assert (row["kind"], row["symbol"], row["variants"]) == ("mine_shapes", "library", len(lines))
    assert len(lines) == len(found.data["rows"]) >= 5
    assert f"{len(lines)} groups were made and all are shown." in str(found)
    assert f"Recorded as run 1, counted as {len(lines)} tries." in str(found)
    wanted = {"group", "window", "points", "horizon", "unseen_from", "commission_pct", "seed"}
    assert wanted <= set(row["options"])

    again = mine_shapes("coins")
    assert again.data["rows"] == found.data["rows"]
    rows = read_rows()
    assert rows[0]["look_key"] == rows[1]["look_key"]
    assert earlier_looks(rows, "LIBRARY|1d", "another look")[0] == len(lines)
    assert mine_shapes("crypto", window=30).data["look_key"] != rows[0]["look_key"]
    assert len(runs_frame(rows)) == 2
    assert kind_words("mine_shapes") == "Mined shapes"


def test_the_words_of_a_centre() -> None:
    assert mine_report.shape_words(np.array([1, -1, -1.1, 0.5, 0.6])) == "down, flat, up, flat"
    assert mine_report.shape_words(np.array([0.0, 0.3, 0.0])) == "up, down"


def test_the_groups_stand_in_the_order_of_their_unseen_matches() -> None:
    fill(eight())
    found = mine_shapes("crypto")
    counts = [row["unseen"]["matches"] for row in found.data["rows"]]
    assert counts == sorted(counts, reverse=True)
    shown = [
        int(line.split("|")[2].split()[0].replace(",", "")) for line in group_lines(str(found))
    ]
    assert shown == counts


def test_the_unseen_part_is_the_last_third_and_a_day_sets_it_by_hand() -> None:
    fill(eight())
    third = DAYS[0] + (DAYS[-1] - DAYS[0]) * 2 / 3
    assert f"Unseen part from {third:%Y-%m-%d}. The groups were made without it." in str(
        mine_shapes("crypto")
    )
    assert f"Unseen part from {UNSEEN}." in str(mine_shapes("crypto", unseen_from=UNSEEN))


def test_the_last_third_begins_at_the_median_first_day() -> None:
    late = DAYS[300:]
    fill({"OLD": walk(0), **{f"C{n}": walk(n, late) for n in range(1, 8)}})
    third = late[0] + (late[-1] - late[0]) * 2 / 3
    assert f"Unseen part from {third:%Y-%m-%d}." in str(mine_shapes())


def test_later_bars_change_no_centre_and_no_training_figure() -> None:
    fill(eight())
    before = mine_shapes("crypto", unseen_from=UNSEEN)
    fill(eight(pd.date_range(DAYS[0], periods=1100)))
    after = mine_shapes("crypto", unseen_from=UNSEEN)
    np.testing.assert_array_equal(before.data["centers"], after.data["centers"])

    def told(found) -> list[str]:
        words = [line.split(" ", 1)[1] for line in group_lines(str(found))]  # without the number
        return sorted("|".join(line.split("|")[:2]) for line in words)

    assert told(before) == told(after)
    assert before.data["bars_to"] < after.data["bars_to"]
    assert before.data["look_key"] != after.data["look_key"]


def same_training(before, after) -> None:
    np.testing.assert_array_equal(before.data["centers"], after.data["centers"])
    parts = [{r["group"]: r["training"] for r in found.data["rows"]} for found in (before, after)]
    assert parts[0] == parts[1]


def test_a_market_that_goes_flat_after_the_split_stays_in_the_training() -> None:
    fill(eight())
    before = mine_shapes("crypto", unseen_from=UNSEEN)
    longer = eight(pd.date_range(DAYS[0], periods=1100))
    longer["C3/USD"].loc["2023-08-01":, ["open", "high", "low", "close"]] = 100.0
    fill(longer)
    after = mine_shapes("crypto", unseen_from=UNSEEN)
    same_training(before, after)
    assert "8 markets read, none left out, 1 read in one part only: C3/USD (not in " in str(after)
    assert "not in the unseen part: pip window ending at bar" in str(after)


def test_a_young_market_joins_no_training_when_it_grows(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    young = pd.date_range(end=pd.Timestamp(UNSEEN) - pd.Timedelta(days=1), periods=45)[0]
    found = []
    for bars in (55, 145):
        # A library of its own: a second refresh on the same day adds no bars.
        monkeypatch.setenv("ALPHA_TERMINAL_STATE_DIR", str(tmp_path / f"state-{bars}"))
        fill({**eight(), "NEW/USD": walk(9, pd.date_range(young, periods=bars))})
        found.append(mine_shapes("crypto", unseen_from=UNSEEN))
    same_training(*found)
    assert "8 markets read, 1 left out: NEW/USD (too few bars)." in str(found[0])
    assert (
        "9 markets read, none left out, 1 read in one part only: NEW/USD (not in the training "
        "part: too few bars before the unseen part)." in str(found[1])
    )
    totals = [sum(row["unseen"]["matches"] for row in one.data["rows"]) for one in found]
    assert totals[1] > totals[0]


@pytest.mark.parametrize("pct", [0, 0.10])
def test_the_commission_is_on_both_sides_of_a_difference(pct: float) -> None:
    fill(eight())
    plain, dear = mine_shapes("crypto", commission_pct=pct), mine_shapes("crypto", commission_pct=1)
    for one, other in zip(plain.data["rows"], dear.data["rows"], strict=True):
        for part in ("training", "unseen"):
            assert one[part]["difference"] == pytest.approx(other[part]["difference"], abs=1e-12)
    text = str(plain)
    assert "any commission gives the same difference" in text
    assert ("not after costs" in text) == (pct == 0)


def counts_from(window: int) -> str:
    return (
        f"A match counts from the first day on which the last {window} bars fall into the group. "
        "The shape can need some more days to be whole, so its last part can lie in the figure."
    )


@pytest.mark.parametrize("window", [24, 30])
def test_the_head_says_from_which_day_a_match_counts(window: int) -> None:
    fill(eight())
    head = str(mine_shapes("crypto", window=window)).split("Group | training")[0]
    assert counts_from(window) in head


def test_the_groups_of_the_made_up_library_stay_as_they_were() -> None:
    # Read before the sentence on the first day was added: words move no figure.
    fill(eight())
    found = mine_shapes("crypto")
    matches = [(r["training"]["matches"], r["unseen"]["matches"]) for r in found.data["rows"]]
    assert matches == [
        *[(126, 65), (115, 62), (120, 58), (115, 57)],
        *[(119, 54), (120, 53), (112, 52), (114, 52)],
    ]
    first = [-1.021, -0.88, 0.884, 0.183, 0.833]
    assert found.data["centers"][0].tolist() == pytest.approx(first, abs=0.001)
    assert read_rows()[0]["variants"] == 8


def made_up(groups: int) -> dict:
    """The data of an answer with long lines: the widest figures a real one can hold."""
    part = {"matches": 12345, "difference": -0.1234, "range": (-0.1567, 0.1234), "blocks": 1234}
    centers = np.tile([1.0, -1.0, 1.0, -1.0, 1.0], (groups, 1))
    rows = [{"group": g, "training": part, "unseen": part} for g in range(groups)]
    left = {f"M{n}": "the prices are flat" for n in range(9)}
    mined = Mined(Groups(centers, 0.21), 1_700_000_000, rows, 324, left, 500_000)
    return mine_report.answer_data(
        mined,
        {
            "group": "all",
            "window": 24,
            "horizon": 10,
            "commission_pct": 0.1,
            "commission_from": "default",
            "bars_from": 1_400_000_000,
            "bars_to": 1_790_000_000,
            "wide": False,
            "notes": [],
            "recorded": "Recorded as run 1000, counted as 20 tries.",
            "page": "",
        },
    )


def test_twenty_groups_stay_short_and_none_is_lost() -> None:
    data = made_up(20)
    text = mine_report.render(data)
    assert len(text) < 3000
    shown = len(group_lines(text))
    assert shown == 20 or f"and {20 - shown} more in .data" in text
    assert ("all are shown" in text) == (shown == 20)
    # Every range here holds zero.
    assert (
        "No group's unseen range leaves out zero: what followed that first day cannot be told "
        "apart from other days." in text
    )
    assert counts_from(24) in text


def test_what_held_in_training_only_is_said() -> None:
    data = made_up(5)
    clear = {"matches": 50, "difference": 0.02, "range": (0.01, 0.03), "blocks": 30}
    data["rows"][2] = {**data["rows"][2], "training": clear}
    text = mine_report.render(data)
    assert "Group 3 held in training only." in text
    data["rows"][3] = {**data["rows"][3], "training": clear, "unseen": clear}
    text = mine_report.render(data)
    assert "The unseen range leaves out zero in group 4." in text
    assert "No group's unseen range" not in text
    assert (
        "About 1 in 20 ranges leaves out zero by luck alone: here that is 0.25; in the unseen part "
        "it is 1." in text
    )


def test_a_loss_after_a_shape_and_a_changed_sign_are_said_too() -> None:
    data = made_up(5)
    gain = {"matches": 50, "difference": 0.02, "range": (0.01, 0.03), "blocks": 30}
    loss = {"matches": 50, "difference": -0.02, "range": (-0.03, -0.01), "blocks": 30}
    data["rows"][0] = {**data["rows"][0], "training": loss, "unseen": loss}
    data["rows"][1] = {**data["rows"][1], "training": gain, "unseen": loss}
    text = mine_report.render(data)
    assert "The unseen range leaves out zero in groups 1, 2." in text
    assert "The difference changed its sign after training in group 2." in text


def test_a_group_without_a_match_says_so() -> None:
    data = made_up(5)
    none = {"matches": 0, "difference": None, "range": None, "blocks": 0}
    data["rows"][4] = {**data["rows"][4], "unseen": none}
    assert group_lines(mine_report.render(data))[4].endswith("| none")


def test_short_markets_and_an_empty_library_are_one_sentence() -> None:
    assert str(mine_shapes()) == EMPTY
    fill({f"C{n}": walk(n, DAYS[:40]) for n in range(6)})
    with pytest.raises(ResearchError, match=r"needs at least 58 daily bars.*longest.*40"):
        mine_shapes()
    assert read_rows() == []


@pytest.mark.parametrize(
    ("asked", "says"),
    [
        ({"unseen_from": "2020-12-31"}, "unseen_from must lie between 2021-01-0"),
        ({"unseen_from": "2030-01-01"}, "unseen_from must lie between"),
        ({"unseen_from": "soon"}, "unseen_from must be a day such as"),
        ({"unseen_from": "2021-01-30"}, "too few different shapes"),
        ({"window": 9}, "window must be a whole number from 10 to 120"),
        ({"horizon": 61}, "horizon must be a whole number from 1 to 60"),
    ],
)
def test_a_setting_that_cannot_be_used_is_one_sentence(asked: dict, says: str) -> None:
    fill(eight())
    with pytest.raises(ResearchError, match=says):
        mine_shapes("crypto", **asked)
    assert read_rows() == []


def test_an_unknown_group_names_the_known_ones() -> None:
    fill(eight())
    with pytest.raises(SetupLabError, match="Ask for one of: all, coins"):
        mine_shapes("stocks")


def test_a_flat_market_is_named_and_the_rest_is_read() -> None:
    flat = walk(0) * 0 + 100.0
    fill({**eight(), "PEG": flat})
    text = str(mine_shapes("crypto"))
    assert "8 markets read, 1 left out: PEG (" in text


def test_a_market_that_cannot_be_read_is_named_and_the_rest_is_read(monkeypatch) -> None:
    kept = MODULE.stored_bars

    def one_is_broken(symbol: str) -> pd.DataFrame:
        if symbol == "C3/USD":
            raise BarsStoreError("The stored bars of C3/USD cannot be read.")
        return kept(symbol)

    fill(eight())
    monkeypatch.setattr(MODULE, "stored_bars", one_is_broken)
    text = str(mine_shapes("crypto"))
    assert "7 markets read, 1 left out: C3/USD (The stored bars of C3/USD cannot be read)." in text


def test_another_seed_is_another_grouping_and_another_look() -> None:
    fill(eight())
    one, other = mine_shapes("crypto"), mine_shapes("crypto", seed=8)
    assert not np.array_equal(one.data["centers"], other.data["centers"])
    assert one.data["look_key"] != other.data["look_key"]


def test_the_wide_coin_table_counts_coins_that_left(monkeypatch: pytest.MonkeyPatch) -> None:
    frames = eight()
    frames["C7/USD"].iloc[700:] = np.nan
    wide = {
        name: pd.DataFrame({s: frame[name] for s, frame in frames.items()})
        for name in ("open", "high", "low", "close", "volume")
    }
    coins = {s: Coin(DAYS[0], DAYS[-1], TRADING, ()) for s in frames}
    coins["C7/USD"] = Coin(DAYS[0], DAYS[699], LEFT, ())
    panel = WidePanel(**wide, markets=(), missing=(), short=(), coins=coins)
    monkeypatch.setattr(MODULE, "wide_panel", lambda: panel)
    found = mine_shapes("crypto-wide")
    assert found.data["markets"] == 8
    assert "survivors" not in str(found)
    assert "coins that left are in it" in str(found)


def test_without_the_wide_files_it_is_one_sentence(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("ALPHA_DATA_DIR", str(tmp_path / "none"))
    with pytest.raises(LocalDataError, match="This computer has no"):
        mine_shapes("crypto-wide")


def test_a_page_has_one_chart_for_each_group() -> None:
    fill(eight())
    client = TestClient(build_app(), base_url="http://127.0.0.1")
    api = TerminalApi(client=client)
    assert "page" not in str(mine_shapes("crypto")).lower()
    assert client.get("/api/notebooks").json() == []
    found = mine_shapes("crypto", as_page=True, api=api)
    [page] = client.get("/api/notebooks").json()
    blocks = client.get(f"/api/notebooks/{page['id']}").json()["blocks"]
    assert sum(block["type"] == "ink" for block in blocks) == len(found.data["rows"])
    assert f"Open Workspace, Notebook, {page['folder']}, {page['name']}." in str(found)
    said = "\n".join(block.get("text", "") for block in blocks)
    assert counts_from(24) in " ".join(said.split())
    # The page gives a block room by its line breaks, so a longer line would run into the next one.
    assert max(map(len, said.splitlines())) <= 90
    assert said.count("training: ") == said.count("unseen: ") == len(found.data["rows"])


def test_a_page_that_cannot_be_written_withholds_no_reading() -> None:
    fill(eight())
    api = SimpleNamespace(post=lambda *_a, **_k: (_ for _ in ()).throw(httpx.ConnectError("away")))
    text = str(mine_shapes("crypto", as_page=True, api=api))
    assert "The page was not written. away" in text
    assert group_lines(text)


def test_no_word_of_the_answer_is_a_verdict() -> None:
    fill(eight())
    found = set(re.findall(r"[a-z]+", str(mine_shapes("crypto")).lower()))
    assert not found & set(FORBIDDEN_WORDS)
