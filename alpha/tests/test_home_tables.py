"""write_table, tested through the real terminal in process and through a recording fake."""

from __future__ import annotations

import datetime as dt
from collections.abc import Callable
from pathlib import Path

import httpx
import numpy as np
import pandas as pd
import pytest
from alpha_terminal.home.tables import (
    MAX_ROWS,
    TABLE_FOLDER,
    TableError,
    TableReceipt,
    column_name,
    write_table,
)
from alpha_terminal.launcher import build_app
from alpha_terminal.terminal_api import TerminalApi
from fastapi.testclient import TestClient

DAYS = pd.to_datetime(["2026-12-02", "2026-12-03", "2026-12-04"])


def frame(index: pd.Index = DAYS, **columns: list) -> pd.DataFrame:
    if not columns:
        columns = {"AAPL": [1.5, 2.25, -3.0], "BTC/USD": [100.0, np.nan, 102.5]}
    return pd.DataFrame(columns, index=index)


@pytest.fixture()
def real(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> TerminalApi:
    monkeypatch.setenv("LSE_TERMINAL_CONFIG_DIR", str(tmp_path / "config"))
    monkeypatch.setenv("BRUE_CONNECT_HOME", str(tmp_path / "brue-connect"))
    monkeypatch.delenv("LSE_API_KEY", raising=False)
    return TerminalApi(client=TestClient(build_app(), base_url="http://127.0.0.1"))


def fake(handler: Callable[[httpx.Request], httpx.Response]):
    seen: list[httpx.Request] = []

    def record(request: httpx.Request) -> httpx.Response:
        seen.append(request)
        return handler(request)

    client = httpx.Client(transport=httpx.MockTransport(record), base_url="http://127.0.0.1")
    return TerminalApi(client=client), seen


def refuses_without_a_request(df: pd.DataFrame, name: str = "alpha_test") -> str:
    api, seen = fake(lambda _r: httpx.Response(500))
    with pytest.raises(TableError) as error:
        write_table(api, name, df)
    assert seen == []
    return str(error.value)


def echo(*, nrows: int | None = None, aapl: list | None = None):
    """A terminal that keeps the table but for what the test changes."""
    aapl = aapl or [1.5, 2.25, -3.0]
    dates = ["2026-12-02", "2026-12-03", "2026-12-04"]

    def handler(request: httpx.Request) -> httpx.Response:
        if request.method == "POST":
            return httpx.Response(200, json={"rows": 3, "columns": ["aapl"]})
        rows = [{"time": f"{d} 00:00:00", "aapl": v} for d, v in zip(dates, aapl, strict=True)]
        fields = [{"name": n, "type": "x"} for n in ("time", "aapl")]
        return httpx.Response(
            200,
            json={"fields": fields, "rows": rows, "nrows": nrows or 3, "truncated": False},
        )

    return handler


def test_write_reports_a_receipt_and_the_library_keeps_the_table(real: TerminalApi) -> None:
    receipt = write_table(real, "alpha_test", frame())
    assert receipt == TableReceipt(
        "alpha_test", 3, ("aapl", "btc_usd"), dt.date(2026, 12, 2), dt.date(2026, 12, 4), ()
    )
    # The library also holds their bundled samples; ours must be there exactly once.
    (entry,) = [e for e in real.get("/api/data") if e["symbol"] == "alpha_test"]
    assert (entry["symbol"], entry["kind"], entry["folder"]) == (
        "alpha_test",
        "series",
        TABLE_FOLDER,
    )
    rows = real.get("/api/data/alpha_test/rows")["rows"]
    assert rows[1]["btc_usd"] is None
    assert rows[2]["aapl"] == -3.0
    assert rows[0]["time"] == "2026-12-02 00:00:00"


def test_a_column_without_a_number_is_left_out_and_reported(real: TerminalApi) -> None:
    df = frame(AAPL=[1.0, 2.0, 3.0], dead=[np.nan] * 3)
    receipt = write_table(real, "alpha_test", df)
    assert receipt.columns == ("aapl",)
    assert receipt.empty_columns == ("dead",)


def test_a_second_write_replaces_the_table(real: TerminalApi) -> None:
    write_table(real, "alpha_test", frame())
    write_table(real, "alpha_test", frame().iloc[:2])
    assert real.get("/api/data/alpha_test/rows")["nrows"] == 2


def test_a_utc_index_gives_the_same_receipt(real: TerminalApi) -> None:
    naive = write_table(real, "alpha_test", frame())
    aware = write_table(real, "alpha_test", frame(index=DAYS.tz_localize("UTC")))
    assert aware == naive


def test_two_labels_with_one_stored_name_are_refused() -> None:
    df = frame(**{"BTC/USD": [1.0, 2.0, 3.0], "btc_usd": [1.0, 2.0, 3.0]})
    message = refuses_without_a_request(df)
    assert "BTC/USD" in message
    assert "btc_usd" in message


def test_a_column_that_is_not_a_number_is_named() -> None:
    message = refuses_without_a_request(frame(AAPL=[1.0, 2.0, 3.0], Notes=["x", "y", "z"]))
    assert "Notes" in message


def test_a_time_of_day_is_refused() -> None:
    index = pd.DatetimeIndex(["2026-12-02 12:00", "2026-12-03 00:00", "2026-12-04 00:00"])
    refuses_without_a_request(frame(index=index))


def test_a_repeated_date_is_refused() -> None:
    index = pd.to_datetime(["2026-12-02", "2026-12-02", "2026-12-04"])
    refuses_without_a_request(frame(index=index))


def test_too_many_rows_are_refused() -> None:
    index = pd.date_range("2000-01-01", periods=MAX_ROWS + 1, freq="D")
    refuses_without_a_request(pd.DataFrame({"AAPL": 1.0}, index=index))


def test_a_name_that_is_not_ours_is_refused() -> None:
    assert "Trend" in refuses_without_a_request(frame(), name="Trend")


def test_a_time_column_name_is_refused() -> None:
    message = refuses_without_a_request(frame(date=[1.0, 2.0, 3.0]))
    assert "date" in message


def test_a_plain_index_is_refused() -> None:
    refuses_without_a_request(pd.DataFrame({"AAPL": [1.0, 2.0]}))


def test_a_table_with_no_numeric_column_is_refused() -> None:
    refuses_without_a_request(frame(dead=[np.nan] * 3))


def test_lost_rows_are_reported_with_both_counts() -> None:
    api, _ = fake(echo(nrows=2))
    with pytest.raises(TableError) as error:
        write_table(api, "alpha_test", frame(AAPL=[1.5, 2.25, -3.0]))
    assert "sent 3 rows" in str(error.value)
    assert "kept 2 rows" in str(error.value)


def test_a_changed_value_names_its_column_and_date() -> None:
    api, _ = fake(echo(aapl=[1.5, 2.0, -3.0]))
    with pytest.raises(TableError) as error:
        write_table(api, "alpha_test", frame(AAPL=[1.5, 2.25, -3.0]))
    assert "aapl" in str(error.value)
    assert "2026-12-03" in str(error.value)


def test_column_name_follows_their_rule() -> None:
    assert [column_name(x) for x in ("BTC/USD", " Spy ", "BRK.B", "///")] == [
        "btc_usd",
        "spy",
        "brk_b",
        "value",
    ]
