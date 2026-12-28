"""Which coins left Binance, and the bars of one coin. Every file and price here is made up."""

from __future__ import annotations

import json
from collections.abc import Callable
from pathlib import Path

import pandas as pd
import pytest
from alpha_terminal.engine.ledger import read_rows
from alpha_terminal.local_data import LocalDataError
from alpha_terminal.paths import state_dir
from alpha_terminal.research import coins as module
from alpha_terminal.research.coins import coins, load_coin
from alpha_terminal.research.crypto_wide import JOINED, wide_panel
from alpha_terminal.setup_lab import setup_lab

LINKS = {
    "added": [
        {"for_old_pair": "OCEANUSDT", "instrument": "FETUSDT"},
        {"for_old_pair": "MATICUSDT", "instrument": "POLUSDT"},
        {"for_old_pair": "COCOSUSDT", "instrument": "COMBOUSDT"},
    ],
    "already_in_store_as_successor": {},
}
Pairs = dict[str, tuple[str, list[float]]]
FOUR: Pairs = {
    "BTCUSDT": ("2023-12-30", [1.0, 2.0, 3.0, 4.0, 5.0]),
    "FETUSDT": ("2023-12-30", [2.0] * 5),
    "OCEANUSDT": ("2023-12-30", [1.0, 1.0, 1.0]),
    "XMRUSDT": ("2023-12-30", [10.0, 40.0, 20.0, 4.0]),
}
# MATIC became POL after three days without a bar; the two LUNAs are two coins.
NAMES: Pairs = {
    "BTCUSDT": ("2022-05-10", [1.0] * 30),
    "MATICUSDT": ("2022-05-10", [5.0, 6.0]),
    "POLUSDT": ("2022-05-15", [7.0] * 25),
    "COCOSUSDT": ("2022-05-10", [3.0, 3.0]),
    "COMBOUSDT": ("2022-05-12", [3.0, 1.5]),
    "LUNAUSDT": ("2022-05-12", [80.0, 0.00005]),
    "LUNAUSDT#2": ("2022-05-31", [9.0] * 9),
}


@pytest.fixture
def store(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Callable[..., None]:
    """Writes the files as the owner's Mac has them, up to the day `until`."""
    root = tmp_path / "data" / "crypto-wide"
    monkeypatch.setenv("ALPHA_DATA_DIR", str(root.parent))

    def write(pairs: Pairs, until: str = "2100-01-01") -> None:
        (state_dir() / "bars" / JOINED).unlink(missing_ok=True)
        (root / "crypto" / "manifests").mkdir(parents=True, exist_ok=True)
        (root / "bulk").mkdir(exist_ok=True)
        (root / "UNIVERSE-ADDITIONS-2026-11-17.json").write_text(json.dumps(LINKS))
        for key, (first, closes) in pairs.items():
            days = pd.date_range(first, periods=len(closes), tz="UTC")
            table = pd.DataFrame({"open_time": days, "base_volume": 100.0})
            for name in ("open", "high", "low", "close"):
                table[name] = closes
            table[table["open_time"] <= pd.Timestamp(until, tz="UTC")].to_parquet(
                root / "bulk" / key
            )
            manifest = {"instrument": key.partition("#")[0]}
            (root / "crypto" / "manifests" / f"{key}.json").write_text(
                json.dumps(
                    {"artifact_kind": "normalized", "artifact_key": key, "dataset": manifest}
                )
            )

    return write


def test_the_overview_counts_the_coins_and_shows_how_far_those_that_left_fell(store) -> None:
    store(FOUR)
    text = coins()
    assert "4 coins" in text
    assert "2023-12-30 to 2024-01-03: 2 still trade, 1 left, 1 merged" in text
    assert "OCEANUSDT went into FETUSDT" in text
    assert "XMRUSDT: 2024-01-02, 90%" in text  # from 40 to 4
    # The end of a year is its own last day: XMR and OCEAN ended early in 2024.
    assert "2023: 4, 2024: 2 (to 3 January)" in text
    assert text.endswith(
        "Pairs that began on Binance by August 2020; coins born later are missing. "
        "The files end on 3 January 2024."
    )
    assert read_rows() == []


def test_a_pair_with_a_new_name_is_counted_and_luna_is_not_one(store) -> None:
    store(NAMES)
    text = coins()
    assert "5 coins" in text
    assert "Pairs that got a new name: 2" in text  # MATIC and COCOS
    assert "1 of these coins left later" in text  # COMBO
    # A coin that lost nearly everything did not lose all of it.
    assert "LUNA-OLD: 2022-05-13, more than 99.9%" in text


def test_the_newest_25_that_left_are_named_and_the_rest_counted(store) -> None:
    left = {f"C{i:02}USDT": ("2024-01-01", [2.0] * (i + 1)) for i in range(60)}
    store({"BTCUSDT": ("2024-01-01", [1.0] * 90), **left})
    text = coins()
    named = [
        line.split(":")[0] for line in text.splitlines() if line.startswith("C") and "%" in line
    ]
    assert named == [f"C{i}USDT" for i in range(59, 34, -1)]
    assert "\nand 35 more\n" in text
    assert len(text) < 3000


def test_one_coin_is_found_by_any_of_its_names(store) -> None:
    store(NAMES)
    text = coins("matic")
    assert text == coins("POLUSDT") == coins("MATICUSDT") == coins("POL/USDT")
    assert text.startswith("POLUSDT: 2022-05-10 to 2022-06-08.")
    assert "Earlier names: MATICUSDT" in text
    assert "Highest close: 7 on 2022-05-15. Last close: 7." in text
    assert "Longest stretch without a bar: 3 days, after 2022-05-11." in text
    assert "The files end on 8 June 2022." in text
    old = coins("LUNA-OLD")
    assert "Last close: 0.00005." in old
    assert "left Binance" in old
    assert "Longest stretch without a bar: 0 days." in old


def test_load_coin_gives_the_bars_a_setup_reads(store) -> None:
    store(NAMES)
    bars = load_coin("MATIC")
    assert list(bars) == ["ts", "open", "high", "low", "close", "volume"]
    assert bars.index.equals(pd.RangeIndex(27))  # the three days without a bar are left out
    assert bars["ts"].tolist()[:3] == [1652140800, 1652227200, 1652572800]
    assert bars["close"].tolist()[:3] == [5.0, 6.0, 7.0]
    note = bars.attrs["note"]
    assert "POLUSDT" in note and "MATICUSDT" in note and "Binance" in note
    assert "still trade" in note and "2022-06-08" in note
    result = setup_lab(bars, lambda df: df["close"] > 5, symbol="POL/USDT", horizons=(1,))
    assert note in result.text


def test_a_coin_is_found_by_the_name_the_outside_data_takes(store) -> None:
    store({**FOUR, "BUSDUSDT": ("2023-12-30", [1.0] * 5), "BUSDT": ("2023-12-30", [7.0] * 5)})
    pd.testing.assert_frame_equal(load_coin("BTC/USD"), load_coin("BTC"))
    assert set(load_coin("BUSD")["close"]) == set(load_coin("busd/usd")["close"]) == {1.0}
    with pytest.raises(LocalDataError, match="No coin BTC/EUR"):
        load_coin("BTC/EUR")


def test_the_name_luna_gives_the_coin_that_trades_and_names_the_other(store) -> None:
    store(NAMES)
    bars = load_coin("LUNA")
    assert set(bars["close"]) == {9.0}
    assert "LUNA-OLD" in bars.attrs["note"]
    assert load_coin("LUNA-OLD")["close"].tolist() == [80.0, 0.00005]


def test_a_coin_that_left_or_merged_says_so(store) -> None:
    store(FOUR)
    assert "left Binance; its last day there is 2024-01-02" in load_coin("XMR").attrs["note"]
    assert "went into FETUSDT" in load_coin("OCEAN").attrs["note"]


def test_a_panel_handed_in_is_not_loaded_again(store, monkeypatch: pytest.MonkeyPatch) -> None:
    store(FOUR)
    panel = wide_panel()
    monkeypatch.setattr(module, "wide_panel", lambda: pytest.fail("loaded again"))
    assert load_coin("XMR", panel)["close"].tolist() == [10.0, 40.0, 20.0, 4.0]


@pytest.mark.parametrize("call", [coins, load_coin])
def test_an_unknown_name_is_one_sentence_with_near_names(store, call) -> None:
    store(NAMES)
    with pytest.raises(LocalDataError, match=r"^No coin MATIK in these files\. Near names: MATIC"):
        call("MATIK")
    with pytest.raises(LocalDataError, match=r"^No coin QQQQ in these files\. No name is near it"):
        call("QQQQ")


@pytest.mark.parametrize("until", ["2022-05-11", "2022-05-13", "2022-05-20"])
def test_later_bars_change_nothing_before_them(store, until: str) -> None:
    store(NAMES)
    whole = {name: load_coin(name) for name in ("BTC", "MATIC", "COCOS")}
    store(NAMES, until)
    end = pd.Timestamp(until).timestamp()
    for name, bars in whole.items():
        earlier = bars[bars["ts"] <= end]
        pd.testing.assert_frame_equal(load_coin(name), earlier, check_like=False)
