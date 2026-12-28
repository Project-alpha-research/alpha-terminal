"""Long price history from files on this computer. Every file here is made up."""

from __future__ import annotations

import json
from pathlib import Path

import pandas as pd
import pytest
from alpha_terminal.local_data import LocalDataError, data_dir, read_table
from alpha_terminal.long_history import load_long, long_names

DAYS = pd.to_datetime(["2020-01-02", "2020-01-03", "2020-01-06", "2020-01-07"], utc=True)


@pytest.fixture
def store(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Path:
    """AAA: 100 a day, a 2-for-1 split on 6 January, 1.00 paid before it and 0.40 after it."""
    monkeypatch.setenv("ALPHA_DATA_DIR", str(tmp_path / "data"))
    root = tmp_path / "data" / "main" / "store"
    (root / "bars").mkdir(parents=True)
    (root / "actions").mkdir()
    price = [100.0, 104.0, 52.0, 53.0]
    bars = {"ts": DAYS, **dict.fromkeys(("open", "high", "low", "close"), price)}
    pd.DataFrame({**bars, "volume": [10.0, 10.0, 20.0, 20.0]}).to_parquet(
        root / "bars" / "AAA.parquet", index=False
    )
    rows = [
        {"action_type": "split", "ex_date": "2020-01-06", "ratio": 2.0, "amount": None},
        {"action_type": "dividend", "ex_date": "2020-01-03", "ratio": None, "amount": 1.0},
        {"action_type": "dividend", "ex_date": "2020-01-07", "ratio": None, "amount": 0.4},
    ]
    (root / "actions" / "AAA.json").write_text(json.dumps(rows))
    return root


def test_a_split_halves_the_prices_and_dividends_before_it(store: Path) -> None:
    bars = load_long("aaa")
    assert bars["close"].tolist() == [50.0, 52.0, 52.0, 53.0]
    assert bars["volume"].tolist() == [20.0, 20.0, 20.0, 20.0]
    assert bars["dividend"].tolist() == [0.0, 0.5, 0.0, 0.4]
    assert bars["ts"].tolist() == [1577923200, 1578009600, 1578268800, 1578355200]
    assert "leave dividends out" in bars.attrs["note"]


def test_a_later_split_changes_the_level_and_no_return(store: Path) -> None:
    before = load_long("AAA")["close"].pct_change()
    path = store / "actions" / "AAA.json"
    rows = json.loads(path.read_text())
    rows.append({"action_type": "split", "ex_date": "2020-01-08", "ratio": 4.0, "amount": None})
    path.write_text(json.dumps(rows))
    after = load_long("AAA")
    assert after["close"].tolist() == [12.5, 13.0, 13.0, 13.25]
    pd.testing.assert_series_equal(after["close"].pct_change(), before)


def test_names_and_plain_sentences(store: Path) -> None:
    assert long_names() == ["AAA"]
    assert len(load_long("AAA_LONG")) == 4
    with pytest.raises(LocalDataError, match="No long history of BBB on this computer.*AAA"):
        load_long("BBB")
    (store / "actions" / "AAA.json").write_text("{")
    with pytest.raises(LocalDataError, match="splits and dividends of AAA cannot be read"):
        load_long("AAA")


def test_a_changed_file_is_not_used(store: Path) -> None:
    path = store / "bars" / "AAA.parquet"
    path.with_suffix(".json").write_text(json.dumps({"sha256": "0" * 64}))
    with pytest.raises(LocalDataError, match="changed since it was stored"):
        read_table("main/store/bars/AAA.parquet", checked=True)
    path.write_bytes(b"no table")
    with pytest.raises(LocalDataError, match="cannot be read"):
        read_table("main/store/bars/AAA.parquet")


def test_a_file_outside_the_data_folder_is_not_opened(store: Path, tmp_path: Path) -> None:
    outside = tmp_path / "outside.parquet"
    outside.write_bytes((store / "bars" / "AAA.parquet").read_bytes())
    # The third has no file: the same sentence shows that the name alone decides.
    for name in ("../outside.parquet", str(outside), "../nothing.parquet"):
        with pytest.raises(LocalDataError) as error:
            read_table(name)
        assert str(error.value) == (
            f"The data file {name} is outside the data folder {tmp_path / 'data'}, "
            "so it is not opened."
        )


def test_a_data_folder_that_is_a_link_works(
    store: Path, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    (tmp_path / "link").symlink_to(tmp_path / "data")
    monkeypatch.setenv("ALPHA_DATA_DIR", str(tmp_path / "link"))
    assert len(read_table("main/store/bars/AAA.parquet")) == 4
    missing = tmp_path / "link" / "main" / "none.parquet"
    with pytest.raises(LocalDataError) as error:
        read_table("main/none.parquet")
    assert str(error.value) == f"This computer has no file {missing}."


def test_the_data_folder_is_beside_the_terminals_own(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.delenv("ALPHA_DATA_DIR", raising=False)
    monkeypatch.setenv("LSE_TERMINAL_CONFIG_DIR", str(tmp_path / "home"))
    assert data_dir() == tmp_path / "data"
    with pytest.raises(LocalDataError, match="Names here: none"):
        load_long("SPY")
