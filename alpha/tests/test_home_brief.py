"""The daily brief: lines and document from literal tables, and the page on the real terminal."""

from __future__ import annotations

import re
from pathlib import Path

import pandas as pd
import pytest
from alpha_terminal.home.brief import (
    ALPHA_LABEL,
    BRIEF_FOLDER,
    brief_document,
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
    assert lines[1] == "Reading; no tested edge; today's list (survivors only)."
    assert "AAPL: the crash flag turned on at this bar." in lines
    assert "AAPL: crash flag on." not in " ".join(lines)
    assert "Share of markets in uptrend: 62%." in lines
    assert "Strongest trend: AAPL (12.5), SPY (4.0), MSFT (-3.0)." in lines
    assert "Weakest trend: MSFT (-3.0), SPY (4.0), AAPL (12.5)." in lines
    assert "Volatility high or extreme: AAPL." in lines
    assert "Crash flag on: AAPL." in lines
    assert lines[-1].startswith("Bars are UTC days.")


def test_a_data_finding_is_a_sentence() -> None:
    lines = brief_lines(tables(), {"NVDA": 32}, DAY)
    assert "NVDA: a one-day move above 50 percent. Check for a split that is not adjusted." in lines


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
    assert "Strongest trend: AAPL (12.5), BTC_USD (2.0)." in lines


def test_a_market_is_named_by_its_stored_column_name() -> None:
    # A scan's tables still hold the raw symbol; the board and the stored table say BTC_USD.
    done = {
        "alpha_things": one_row(**{"BTC/USD": 16.0}),
        "alpha_trend": one_row(**{"BTC/USD": 4.3, "BRK.B": 1.0}),
        "alpha_vol_state": one_row(**{"BTC/USD": 4.0}),
        "alpha_crash": one_row(**{"BTC/USD": 1.0}),
    }
    lines = brief_lines(done, {"BRK.B": 32}, DAY)
    assert "Strongest trend: BTC_USD (4.3), BRK_B (1.0)." in lines
    assert "Volatility high or extreme: BTC_USD." in lines
    assert "Crash flag on: BTC_USD." in lines
    assert "BRK_B: a one-day move above 50 percent." in " ".join(lines)
    assert not [line for line in lines if "/" in line.split(":")[0]]


def test_a_value_older_than_four_rows_does_not_count() -> None:
    index = pd.date_range("2026-12-01", periods=6)
    trend = pd.DataFrame({"aapl": [9.0, *[float("nan")] * 5], "btc_usd": [1.0] * 6}, index=index)
    lines = brief_lines({"alpha_trend": trend}, {}, index[-1])
    assert "Strongest trend: BTC_USD (1.0)." in lines


def test_the_label_is_the_one_the_widgets_show() -> None:
    common = Path(__file__).parents[1] / "widgets" / "_common.js"
    found = re.search(r'const ALPHA_LABEL = "(.*)";', common.read_text(encoding="utf-8"))
    assert found is not None
    assert found.group(1) == ALPHA_LABEL


def test_the_document_lays_one_text_block_per_line() -> None:
    doc = brief_document(["A", "B", "C"], NAME)
    assert doc["folder"] == BRIEF_FOLDER == "ALPHA briefs"
    assert doc["name"] == NAME
    assert doc["view"] == {"x": 0, "y": 0, "zoom": 1}
    blocks = doc["blocks"]
    assert [b["y"] for b in blocks] == [40, 116, 172]
    assert [b["id"] for b in blocks] == ["b1", "b2", "b3"]
    assert (blocks[0]["size"], blocks[0]["bold"], blocks[0]["h"]) == (28, True, 60)
    assert (blocks[1]["size"], blocks[1]["h"], "bold" in blocks[1]) == (16, 40, False)
    assert all((b["type"], b["x"], b["w"]) == ("text", 40, 720) for b in blocks)
    assert [b["text"] for b in blocks] == ["A", "B", "C"]


@pytest.fixture()
def api() -> TerminalApi:
    client = TestClient(build_app(), base_url="http://127.0.0.1")
    return TerminalApi(client=client)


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
