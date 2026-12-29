"""The sector limit of the rank account, and the sector words it reads from the kept days."""

from __future__ import annotations

import re
from types import SimpleNamespace

import numpy as np
import pandas as pd
import pytest
from alpha_terminal.engine.ledger import read_rows
from alpha_terminal.engine.run_store import load_result
from alpha_terminal.engine.trials import look_key
from alpha_terminal.home.universe import Market
from alpha_terminal.kept.store import screener_folder
from alpha_terminal.research import panel_test
from alpha_terminal.research.rank_account import rank_account
from alpha_terminal.research.sectors import NO_WORDS, sectors

FRAMES = ("open", "high", "low", "close", "volume")
MARKETS = [f"M{i:02d}" for i in range(30)]
TECH = MARKETS[:10]
RULE = {"name": "slow", "buy": 5, "hold": 15, "source": "abc"}


@pytest.fixture(autouse=True)
def state(tmp_path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("ALPHA_TERMINAL_STATE_DIR", str(tmp_path / "state"))
    monkeypatch.setattr("alpha_terminal.research.rank_account.CHANCE", 3)


def keep(day: str, words: dict[str, str | None], column: str = "sector") -> None:
    folder = screener_folder()
    folder.mkdir(parents=True, exist_ok=True)
    table = pd.DataFrame(
        {"symbol": list(words), column: pd.Series(list(words.values()), dtype="str")}
    )
    table.assign(price=1.0).to_parquet(folder / f"{day}.parquet", index=False)


def made(days: int = 600, seed: int = 1):
    rng = np.random.default_rng(seed)
    index = pd.date_range("2022-01-03", periods=days)
    slow = pd.DataFrame(np.cumsum(rng.normal(0, 1, (days, 30)), axis=0), index, MARKETS)
    slow[TECH] += 15  # the first ten are the strongest most of the time
    close = 100 * np.cumprod(1 + rng.normal(0, 0.01, (days, 30)), axis=0)
    opened = np.vstack([np.full(30, 100.0), close[:-1]])
    return panel_of(pd.DataFrame(opened, index, MARKETS), pd.DataFrame(close, index, MARKETS)), slow


def panel_of(opened: pd.DataFrame, close: pd.DataFrame) -> SimpleNamespace:
    return SimpleNamespace(
        open=opened, high=close, low=close, close=close, volume=close * 0 + 1000,
        markets=tuple(Market(s, "stock") for s in MARKETS),
    )  # fmt: skip


def until(panel: SimpleNamespace, days: int) -> SimpleNamespace:
    return SimpleNamespace(
        **{name: getattr(panel, name).iloc[:days] for name in FRAMES}, markets=panel.markets
    )


def test_a_word_comes_from_the_newest_file_that_has_one() -> None:
    keep("2026-12-01", {"AAA": "Energy", "BBB": "Utilities", "CCC": "Old"})
    keep("2026-12-02", {"AAA": "Technology", "BBB": "", "CCC": None, "DDD": " "})
    assert sectors(["AAA", "BBB", "CCC", "DDD", "EEE"]) == (
        {"AAA": "Technology", "BBB": "Utilities", "CCC": "Old"},
        "2026-12-02",
    )


def test_no_file_and_no_column_and_a_damaged_file_give_no_word() -> None:
    assert sectors(["AAA"]) == ({}, "")
    keep("2026-12-01", {"AAA": "Energy"}, column="industry")
    (screener_folder() / "2026-12-02.parquet").write_bytes(b"not a table")
    assert sectors(["AAA"]) == ({}, "")
    keep("2026-11-30", {"AAA": "Energy"})
    assert sectors(["AAA"]) == ({"AAA": "Energy"}, "2026-11-30")


def test_without_words_the_account_runs_without_the_limit_and_says_so() -> None:
    panel, slow = made()
    plain = rank_account(slow, panel=panel, **RULE)
    asked = rank_account(slow, panel=panel, max_per_sector=2, **RULE)
    assert NO_WORDS in asked.text
    assert "So the account ran without the limit" in asked.text
    assert NO_WORDS not in plain.text
    assert asked.data["rows"]["rule"] == plain.data["rows"]["rule"]
    assert "no_limit" not in asked.data["rows"]
    assert asked.data["variants"] == 2
    keep("2026-12-27", {"OTHER": "Energy"})
    other = rank_account(slow, panel=panel, max_per_sector=2, **RULE)
    assert "None of these markets has a sector word. So the account ran without" in other.text


def test_never_more_names_of_a_sector_than_the_limit() -> None:
    keep("2026-12-27", dict.fromkeys(TECH, "Technology"))
    panel, slow = made()
    free, limited = [], []
    # The account of each day between two rankings is the one a shorter panel ends with.
    for days in range(2, 600, 20):
        part = until(panel, days)
        for found, most in ((free, None), (limited, 2)):
            held = rank_account(slow.iloc[:days], panel=part, max_per_sector=most, **RULE).data[
                "holds"
            ]
            found.append(len(set(held) & set(TECH)))
    assert max(limited) <= 2
    assert max(free) > 2


def test_the_row_without_the_limit_is_the_plain_call() -> None:
    keep("2026-12-27", dict.fromkeys(TECH, "Technology"))
    panel, slow = made()
    plain = rank_account(slow, panel=panel, **RULE).data["rows"]
    found = rank_account(slow, panel=panel, max_per_sector=2, **RULE)
    assert found.data["rows"]["no_limit"] == pytest.approx(plain["rule"], abs=1e-9)
    assert found.data["rows"]["rule"] != plain["rule"]
    assert found.data["empty_seats"] == 0
    assert "left a seat empty" not in found.text
    # The sectors stand under the table.
    assert found.text.index("By chance, middle") < found.text.index("by sector now")
    text = found.text
    for part in (
        "at most 2 new names of one sector",
        "The rule without the sector limit",
        "20 of the 30 markets have no sector word, so the limit does not count them.",
        "A name that has a seat is not sent away by the limit.",
        "The accounts by chance keep no sector limit.",
        "The sector words are those of 2026-12-27. A company that changed its sector is counted "
        "under today's word in all years.",
    ):
        assert text.count(part) == 1, part
    assert len(text) < 3000


def test_the_limit_is_for_new_names_and_sells_nobody() -> None:
    keep("2026-12-27", dict.fromkeys(TECH, "Technology"))
    panel, _ = made(days=60)
    # M00 and M01 sit; from day 20 on M02 ranks above both, and all three stay in the band.
    order = pd.DataFrame(
        [[*range(30, 0, -1)]] * 20 + [[29, 28, 40, *range(27, 0, -1)]] * 40,
        panel.close.index, MARKETS, dtype=float,
    )  # fmt: skip
    call = {"name": "x", "buy": 3, "hold": 6, "panel": panel}
    found = rank_account(order, max_per_sector=2, **call)
    assert set(found.data["holds"]) == {"M00", "M01", "M10"}
    # Day 0 takes M10 in place of M02. On days 20 and 40 M02 is first; it waits, both others stay.
    assert (found.data["passed_over"], found.data["stayed"]) == (3, 4)
    assert "The limit passed a stronger name over 3 times." in found.text
    assert "4 times such a name stayed before a stronger one of its sector." in found.text
    free = rank_account(order, **call)
    assert set(free.data["holds"]) == {"M00", "M01", "M02"}


def test_a_seat_that_the_limit_leaves_empty_is_counted() -> None:
    keep("2026-12-27", dict.fromkeys(MARKETS, "Technology"))
    panel, slow = made(days=100)
    found = rank_account(slow, panel=panel, max_per_sector=2, **RULE)
    assert len(found.data["holds"]) == 2
    assert "On 5 of the 5 rankings the limit left a seat empty; its money stayed in cash." in (
        found.text
    )


@pytest.mark.parametrize(
    ("hold", "most", "variants"), [(15, 2, 3), (5, 2, 2), (15, None, 2), (5, None, 1)]
)
def test_each_row_a_person_can_keep_is_one_try(hold: int, most: int | None, variants: int) -> None:
    keep("2026-12-27", dict.fromkeys(TECH, "Technology"))
    panel, slow = made(days=100)
    call = {**RULE, "hold": hold, "max_per_sector": most}
    rank_account(slow, panel=panel, **call)
    (row,) = read_rows()
    assert row["variants"] == variants
    assert ("max_per_sector" in row["options"]) == (most is not None)
    settings = {"buy": "5", "hold": str(hold), "every": 20, "sleeves": 1, "no_trade": 0.0}
    if most is not None:
        settings["max_per_sector"] = most
    by_code = look_key(
        panel_test.script_hash(None, "", "abc"),
        [panel_test.panel_facts(panel)["data"]],
        {"params": settings, "commission_pct": 0.1, "capital": 100_000.0},
    )
    assert row["look_key"] == panel_test.values_key(by_code, slow)


@pytest.mark.parametrize("most", [None, 2])
def test_the_sectors_add_up_to_the_invested_part(most: int | None) -> None:
    keep("2026-12-27", {**dict.fromkeys(TECH, "Technology"), "M10": "Energy"})
    panel, slow = made()
    found = rank_account(slow, panel=panel, max_per_sector=most, **RULE)
    parts = found.data["sectors_now"]
    assert sum(parts.values()) == pytest.approx(found.data["invested"], abs=1e-9)
    assert 0.9 < found.data["invested"] <= 1
    assert list(parts)[-1] == "not known"
    shown = ", ".join(f"{word} {part:.0%}" for word, part in parts.items())
    assert f"The account by sector now: {shown}." in found.text


def test_a_newer_word_counts_in_all_years_and_a_later_bar_in_none_before() -> None:
    keep("2026-12-26", dict.fromkeys(TECH, "Technology"))
    panel, slow = made()
    call = {**RULE, "panel": panel, "max_per_sector": 1}
    first = rank_account(slow, **call)
    assert "The sector words are those of 2026-12-26." in first.text
    keep("2026-12-27", {name: f"Sector {i}" for i, name in enumerate(TECH)})
    second = rank_account(slow, **call)
    assert "The sector words are those of 2026-12-27." in second.text
    for name in FRAMES:
        getattr(panel, name).iloc[400:] *= 1.5
    later = slow.copy()
    later.iloc[400:] = later.iloc[400:, ::-1].to_numpy()
    rank_account(later, **call)
    runs = [load_result(row["result_sha256"])["returns"] for row in read_rows()]
    assert runs[0][:30] != runs[1][:30]
    assert runs[1][:399] == runs[2][:399]
    assert runs[1] != runs[2]


@pytest.mark.parametrize("most", [0, 1.5, True, "4"])
def test_a_limit_that_is_no_whole_number_is_one_sentence(most: object) -> None:
    panel, slow = made(days=60)
    found = rank_account(slow, panel=panel, max_per_sector=most, **RULE)
    assert str(found) == "max_per_sector must be a whole number of names from 1."
    assert read_rows() == []


def test_the_longest_text_with_a_limit_stays_below_the_length() -> None:
    panel, slow = made()
    wide = {name: f"LONGNAME{i:02d}.F" for i, name in enumerate(MARKETS)}
    for name in FRAMES:
        setattr(panel, name, getattr(panel, name).rename(columns=wide))
    panel.markets = tuple(Market(name, "stock") for name in wide.values())
    words = [
        "Basic Materials", "Communication Services", "Consumer Cyclical", "Consumer Defensive",
        "Energy", "Financial Services", "Healthcare", "Industrials", "Real Estate",
        "Technology", "Utilities",
    ]  # fmt: skip
    keep("2026-12-27", {name: words[i % 11] for i, name in enumerate(list(wide.values())[:28])})
    found = rank_account(
        slow.rename(columns=wide),
        panel=panel,
        name="a long name " * 30,
        symbols=[*wide.values(), *(f"MISSING{i:02d}.F" for i in range(60))],
        buy=25,
        hold=26,
        sleeves=4,
        no_trade=20,
        commission_pct=0,
        max_per_sector=2,
    )
    assert "at most 2 new names of one sector in each sleeve" in found.text
    assert "left a seat empty" in found.text
    assert len(found.data["sectors_now"]) == 12
    assert len(found.text) < 3000
    # Only the lists of symbols get shorter, and the held names say how many are left out.
    assert re.search(r"Holds now: LONGNAME\d\d\.F, .* and \d+ more; last ranked on", found.text)
    assert "is counted under today's word in all years." in found.text
