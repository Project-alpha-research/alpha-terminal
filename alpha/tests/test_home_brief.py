"""The daily brief: its lines from literal tables, and its page on the real terminal."""

from __future__ import annotations

import pandas as pd
import pytest
from alpha_terminal.home.brief import (
    BRIEF_FOLDER,
    brief_lines,
    write_daily_brief,
)
from alpha_terminal.launcher import build_app
from alpha_terminal.terminal_api import TerminalApi
from fastapi.testclient import TestClient

DAY = pd.Timestamp("2026-12-07")
NAME = "Home brief 2026-12-07"


def one_row(**values: float) -> pd.DataFrame:
    return pd.DataFrame([values], index=pd.DatetimeIndex([DAY]))


def tables() -> dict[str, pd.DataFrame]:
    return {
        "alpha_things": one_row(aapl=19.0, msft=0.0),
        "alpha_trend_breadth": one_row(all=62.5),
        "alpha_trend": one_row(aapl=12.5, msft=-3.0, spy=4.0),
        "alpha_vol_state": one_row(aapl=4.0, msft=2.0),
        "alpha_crash": one_row(aapl=1.0, msft=0.0),
    }


def test_the_lines_say_what_the_tables_say() -> None:
    lines = brief_lines(tables(), {}, DAY)
    assert lines[0] == "Home brief, 2026-12-07 (the last completed UTC day)."
    assert lines[1] == "Readings; no tested edge."
    assert "AAPL: the crash flag turned on at this bar." in lines
    assert "AAPL: crash flag on." not in " ".join(lines)
    assert "Share of markets in uptrend: 62%." in lines
    assert "Strongest trend: AAPL (12.5), SPY (4.0), MSFT (-3.0)." in lines
    assert "Weakest trend: MSFT (-3.0), SPY (4.0), AAPL (12.5)." in lines
    assert "Volatility high or extreme: AAPL." in lines
    assert "Crash flag on: AAPL." in lines
    assert lines[-1] == "UTC daily bars; last bar 2026-12-07; survivors only."


def test_a_trend_change_says_which_way() -> None:
    done = {"alpha_things": one_row(aapl=64.0, msft=128.0)}
    lines = brief_lines(done, {}, DAY)
    assert "AAPL: the combined trend forecast turned up." in lines
    assert "MSFT: the combined trend forecast turned down." in lines


def test_a_data_finding_is_a_sentence() -> None:
    lines = brief_lines(tables(), {"NVDA": 32}, DAY)
    assert (
        "NVDA: a one-day move over 50% up or 30% down. Check for a split that is not adjusted."
        in lines
    )


def test_a_market_with_too_few_bars_says_how_many_it_has() -> None:
    findings = {"BRK.B": 16 | 32, "NVDA": 16}
    lines = brief_lines(tables(), findings, DAY, short={"BRK.B": 120})
    assert "BRK.B: needs 300 bars, has 120." in lines
    assert "BRK.B: a one-day move over 50% up or 30% down." in " ".join(lines)
    # A market without a count keeps the general sentence, as all do without the mapping.
    assert "NVDA: fewer than 300 completed bars, so it has no readings." in lines
    plain = brief_lines(tables(), findings, DAY)
    assert plain == brief_lines(tables(), findings, DAY, short={})
    assert "BRK.B: fewer than 300 completed bars, so it has no readings." in plain


def test_a_missing_table_drops_its_line() -> None:
    done = tables()
    del done["alpha_vol_state"]
    assert not [line for line in brief_lines(done, {}, DAY) if line.startswith("Volatility")]


def test_no_market_in_high_volatility_says_none_and_no_crash_says_off() -> None:
    done = tables()
    done["alpha_vol_state"] = one_row(aapl=1.0)
    done["alpha_crash"] = one_row(aapl=0.0)
    lines = brief_lines(done, {}, DAY)
    assert "Volatility high or extreme: None." in lines
    assert "Crash flag: off in every market." in lines


def test_only_the_top_five_are_named() -> None:
    done = tables()
    done["alpha_trend"] = one_row(**{f"m{i}": float(i) for i in range(8)})
    lines = brief_lines(done, {}, DAY)
    assert "Strongest trend: M7 (7.0), M6 (6.0), M5 (5.0), M4 (4.0), M3 (3.0)." in lines
    assert "Weakest trend: M0 (0.0), M1 (1.0), M2 (2.0), M3 (3.0), M4 (4.0)." in lines


def test_a_stocks_friday_value_still_counts_on_a_crypto_only_sunday() -> None:
    index = pd.DatetimeIndex(["2026-12-04", "2026-12-06"])
    trend = pd.DataFrame(
        {"aapl": [12.5, float("nan")], "btc_usd": [1.0, 2.0]},
        index=index,
    )
    lines = brief_lines({"alpha_trend": trend}, {}, pd.Timestamp("2026-12-06"))
    assert "Strongest trend: AAPL (12.5), BTC/USD (2.0)." in lines


@pytest.mark.parametrize(
    ("name", "shown"),
    [
        ("BTC/USD", "BTC/USD"),
        ("btc_usd", "BTC/USD"),
        ("BRK.B", "BRK.B"),
        ("brk_b", "BRK.B"),
        ("spy", "SPY"),
        ("eth_usdt", "ETH/USDT"),
        ("a_b_usd", "A_B/USD"),
    ],
)
def test_a_market_has_the_name_the_owner_knows(name: str, shown: str) -> None:
    done = {"alpha_trend": one_row(**{name: 1.0})}
    assert f"Strongest trend: {shown} (1.0)." in brief_lines(done, {}, DAY)


def test_every_line_names_a_market_as_the_board_does() -> None:
    # A scan's tables still hold the raw symbol.
    done = {
        "alpha_things": one_row(**{"BTC/USD": 16.0}),
        "alpha_trend": one_row(**{"BTC/USD": 4.3, "BRK.B": 1.0}),
        "alpha_vol_state": one_row(**{"BTC/USD": 4.0}),
        "alpha_crash": one_row(**{"BTC/USD": 1.0}),
    }
    lines = brief_lines(done, {"BRK.B": 32}, DAY)
    assert "Strongest trend: BTC/USD (4.3), BRK.B (1.0)." in lines
    assert "Volatility high or extreme: BTC/USD." in lines
    assert "Crash flag on: BTC/USD." in lines
    assert "BRK.B: a one-day move over 50% up or 30% down." in " ".join(lines)
    assert [line for line in lines if line.startswith("BTC/USD: ")]
    assert "_" not in " ".join(lines)


def test_a_value_older_than_four_rows_does_not_count() -> None:
    index = pd.date_range("2026-12-01", periods=6)
    trend = pd.DataFrame({"aapl": [9.0, *[float("nan")] * 5], "btc_usd": [1.0] * 6}, index=index)
    lines = brief_lines({"alpha_trend": trend}, {}, index[-1])
    assert "Strongest trend: BTC/USD (1.0)." in lines


@pytest.fixture()
def api() -> TerminalApi:
    client = TestClient(build_app(), base_url="http://127.0.0.1")
    return TerminalApi(client=client)


def texts(api: TerminalApi, page: str) -> list[str]:
    return [b.get("text", "") for b in api.get(f"/api/notebooks/{page}")["blocks"]]


def test_the_document_lays_one_text_block_per_line(api: TerminalApi) -> None:
    done = {"alpha_trend_breadth": one_row(all=62.5)}
    doc = api.get(f"/api/notebooks/{write_daily_brief(api, done, {}, DAY)}")
    assert doc["folder"] == BRIEF_FOLDER == "ALPHA briefs"
    assert doc["name"] == NAME
    assert doc["view"] == {"x": 0, "y": 0, "zoom": 1}
    blocks = doc["blocks"]
    assert [b["y"] for b in blocks] == [40, 146, 202, 258]  # the title wraps to two lines
    assert [b["id"] for b in blocks] == ["b1", "b2", "b3", "b4"]
    assert (blocks[0]["size"], blocks[0]["bold"], blocks[0]["h"]) == (28, True, 90)
    assert all((b["size"], b["h"], "bold" in b) == (16, 40, False) for b in blocks[1:])
    assert all((b["type"], b["x"], b["w"]) == ("text", 40, 720) for b in blocks)
    assert [b["text"] for b in blocks] == [
        "Home brief, 2026-12-07 (the last completed UTC day).",
        "Readings; no tested edge.",
        "Share of markets in uptrend: 62%.",
        "UTC daily bars; last bar 2026-12-07; survivors only.",
    ]


def test_a_long_line_about_tomorrow_stays_whole_in_a_higher_block(api: TerminalApi) -> None:
    ahead = ["Next trading day (Tuesday 2026-12-08, UTC).", "word " * 20 + "end."]
    page = write_daily_brief(api, {}, {}, DAY, ahead)
    blocks = api.get(f"/api/notebooks/{page}")["blocks"]
    assert [b["h"] for b in blocks] == [90, 40, 40, 55, 40]  # two lines of text need 55
    assert [b["text"] for b in blocks] == [
        "Home brief, 2026-12-07 (the last completed UTC day).",
        "Readings; no tested edge.",
        *ahead,
        "UTC daily bars; last bar 2026-12-07; survivors only.",
    ]


def test_the_brief_is_written_as_one_page(api: TerminalApi) -> None:
    done = tables()
    page = write_daily_brief(api, done, {}, DAY)
    listed = api.get("/api/notebooks")
    assert [(n["id"], n["name"], n["folder"]) for n in listed] == [(page, NAME, BRIEF_FOLDER)]
    assert len(api.get(f"/api/notebooks/{page}")["blocks"]) == len(brief_lines(done, {}, DAY))


def test_a_second_write_the_same_day_rewrites_the_page(api: TerminalApi) -> None:
    first = write_daily_brief(api, tables(), {}, DAY)
    second = write_daily_brief(api, tables(), {"NVDA": 32}, DAY)
    assert second == first
    assert len(api.get("/api/notebooks")) == 1
    texts = [b["text"] for b in api.get(f"/api/notebooks/{first}")["blocks"]]
    assert any(text.startswith("NVDA:") for text in texts)


def test_a_page_of_the_owner_with_the_same_name_is_left_alone(api: TerminalApi) -> None:
    mine = api.post("/api/notebooks", {"name": NAME, "folder": "My notes"})["id"]
    ours = write_daily_brief(api, tables(), {}, DAY)
    assert ours != mine
    assert api.get(f"/api/notebooks/{mine}")["blocks"] == []
    folders = sorted(n["folder"] for n in api.get("/api/notebooks"))
    assert folders == [BRIEF_FOLDER, "My notes"]


def test_a_page_the_owner_wrote_on_stays_and_the_new_text_goes_to_a_second_page(
    api: TerminalApi,
) -> None:
    first = write_daily_brief(api, tables(), {}, DAY)
    page = api.get(f"/api/notebooks/{first}")
    page["blocks"].append(
        {"id": "o1", "type": "text", "x": 40, "y": 900, "w": 300, "h": 40, "text": "OWNER NOTE"}
    )
    api.put(f"/api/notebooks/{first}", page)
    owners = api.get(f"/api/notebooks/{first}")["blocks"]
    second = write_daily_brief(api, tables(), {"NVDA": 32}, DAY)
    assert api.get(f"/api/notebooks/{first}")["blocks"] == owners
    assert "OWNER NOTE" in texts(api, first)
    assert second != first
    assert any(text.startswith("NVDA:") for text in texts(api, second))
    # A third scan goes on with our second page.
    assert write_daily_brief(api, tables(), {}, DAY) == second
    names = sorted(n["name"] for n in api.get("/api/notebooks"))
    assert names == [NAME, f"{NAME} (page 2)"]


def test_a_page_of_today_with_no_stored_hash_stays_and_one_new_page_is_written(
    api: TerminalApi,
) -> None:
    old = api.post("/api/notebooks", {"name": NAME, "folder": BRIEF_FOLDER})["id"]
    before = api.get(f"/api/notebooks/{old}")
    new = write_daily_brief(api, tables(), {}, DAY)
    assert new != old
    assert write_daily_brief(api, tables(), {"NVDA": 32}, DAY) == new
    assert api.get(f"/api/notebooks/{old}") == before
    assert len(api.get("/api/notebooks")) == 2
