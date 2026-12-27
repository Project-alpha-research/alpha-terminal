"""One column for each coin, with those that left. Every file here is made up."""

from __future__ import annotations

import json
from pathlib import Path

import pandas as pd
import pytest
from alpha_terminal.local_data import LocalDataError
from alpha_terminal.paths import state_dir
from alpha_terminal.research.crypto_wide import join_names, wide_panel

LINKS = {
    "added": [
        {"instrument": "AAVEUSDT", "for_old_pair": "LENDUSDT"},
        {"instrument": "FETUSDT", "for_old_pair": "OCEANUSDT"},
    ],
    "already_in_store_as_successor": {"VETUSDT": "VEN"},
}


def rows(pair: str, first: str, closes: list[float]) -> pd.DataFrame:
    days = pd.date_range(first, periods=len(closes), freq="D")
    prices = {name: closes for name in ("open", "high", "low", "close")}
    return pd.DataFrame({"pair": pair, "day": days, **prices, "volume": 100.0})


def closes(bars: pd.DataFrame, coin: str) -> list[float]:
    return bars.loc[bars["coin"] == coin, "close"].tolist()


def test_a_new_name_goes_on_in_one_column_and_one_unit() -> None:
    bars = pd.concat(
        [rows("LENDUSDT", "2020-10-08", [0.5, 0.52]), rows("AAVEUSDT", "2020-10-15", [53.0, 54.0])]
    )
    joined = join_names(bars, {"LENDUSDT": "AAVEUSDT"})
    assert closes(joined, "AAVEUSDT") == pytest.approx([50.0, 52.0, 53.0, 54.0])
    assert joined["volume"].tolist() == [1.0, 1.0, 100.0, 100.0]
    assert set(joined["coin"]) == {"AAVEUSDT"}


def test_the_new_pair_wins_from_its_first_day() -> None:
    old = rows("VENUSDT", "2018-07-23", [2.0, 2.1, 2.2])
    stray = rows("VENUSDT", "2018-10-19", [0.0001])
    joined = join_names(
        pd.concat([old, stray, rows("VETUSDT", "2018-07-25", [0.02, 0.021])]),
        {"VENUSDT": "VETUSDT"},
    )
    assert closes(joined, "VETUSDT") == pytest.approx([0.02, 0.021, 0.02, 0.021])


def test_luna_is_two_coins() -> None:
    bars = pd.concat(
        [rows("LUNAUSDT", "2022-05-12", [1.0, 0.00005]), rows("LUNAUSDT", "2022-05-31", [9.0])]
    )
    joined = join_names(bars, {})
    assert closes(joined, "LUNA-OLD") == [1.0, 0.00005]
    assert closes(joined, "LUNAUSDT") == [9.0]


def test_a_change_of_unit_is_no_return() -> None:
    joined = join_names(rows("DREPUSDT", "2021-04-01", [0.01, 1.01]), {})
    assert closes(joined, "DREPUSDT") == pytest.approx([1.0, 1.01])


@pytest.fixture
def files(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Path:
    monkeypatch.setenv("ALPHA_DATA_DIR", str(tmp_path / "data"))
    root = tmp_path / "data" / "crypto-wide"
    (root / "crypto" / "manifests").mkdir(parents=True)
    (root / "bulk").mkdir()
    (root / "UNIVERSE-ADDITIONS-2026-11-17.json").write_text(json.dumps(LINKS))
    pairs = {
        "BTCUSDT": rows("BTCUSDT", "2024-06-28", [1.0, 2.0, 3.0, 4.0, 5.0]),
        "XMRUSDT": rows("XMRUSDT", "2024-06-28", [7.0, 8.0]),
        "OCEANUSDT": rows("OCEANUSDT", "2024-06-28", [1.0, 1.0, 1.0, 1.0]),
        "FETUSDT": rows("FETUSDT", "2024-06-28", [2.0, 2.0, 2.0, 2.0, 2.0]),
    }
    for pair, table in pairs.items():
        table = table.rename(columns={"day": "open_time", "volume": "base_volume"})
        table["open_time"] = table["open_time"].dt.tz_localize("UTC")
        table.drop(columns="pair").to_parquet(root / "bulk" / f"{pair}.parquet", index=False)
        told = {
            "artifact_kind": "normalized",
            "artifact_key": f"{pair}.parquet",
            "dataset": {"instrument": pair},
        }
        # Some files have two manifests: the bars count once.
        for copy in ("a", "b"):
            path = root / "crypto" / "manifests" / f"{pair}-{copy}.json"
            path.write_text(json.dumps(told))
    (root / "crypto" / "manifests" / "raw.json").write_text('{"artifact_kind": "raw"}')
    return root


def test_the_panel_says_which_coins_left(files: Path) -> None:
    panel = wide_panel()
    assert {name: coin.state for name, coin in panel.coins.items()} == {
        "BTCUSDT": "trading",
        "FETUSDT": "trading",
        "OCEANUSDT": "merged",
        "XMRUSDT": "left",
    }
    assert panel.close.shape == (5, 4)
    assert panel.close["XMRUSDT"].dropna().tolist() == [7.0, 8.0]
    assert str(panel.coins["XMRUSDT"].last.date()) == "2024-06-29"
    assert [market.asset_class for market in panel.markets] == ["crypto"] * 4


def test_the_files_are_joined_once(files: Path) -> None:
    first = wide_panel()
    for path in (files / "bulk").glob("*.parquet"):
        path.unlink()
    pd.testing.assert_frame_equal(wide_panel().close, first.close)
    (state_dir() / "bars" / "crypto-wide.parquet").write_bytes(b"no table")
    with pytest.raises(LocalDataError, match="Delete it; the next call makes it"):
        wide_panel()


def test_no_files_is_one_sentence(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("ALPHA_DATA_DIR", str(tmp_path / "none"))
    with pytest.raises(LocalDataError, match="This computer has no crypto files"):
        wide_panel()
