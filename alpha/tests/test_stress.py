"""`stress(run)`: one recorded run looked at harder, through the app's own backtest route.

Each case makes a real run through the launcher's app, then calls `stress` with its run number and
reads the printed text and the ledger. Expected figures are worked out here from the planted bars.
"""

from __future__ import annotations

import gzip
import itertools
import re
import time
from collections.abc import Callable
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
from alpha_terminal import files
from alpha_terminal.engine import run_store
from alpha_terminal.engine.ledger import append_row, ledger_path, read_rows
from alpha_terminal.engine.runner import AlphaEngine
from alpha_terminal.engine.runs_table import KIND_CODES, runs_frame
from alpha_terminal.engine.trials import earlier_looks
from alpha_terminal.launcher import build_app
from alpha_terminal.reports.words import FORBIDDEN_WORDS, KIND_WORDS
from alpha_terminal.stress import stress
from fastapi.testclient import TestClient

GAP_UP = """trades = [
    {"entry_i": i - 1, "exit_i": i, "entry": df.close[i - 1], "exit": df.open[i]}
    for i in range(1, len(df)) if df.open[i] > df.close[i - 1]]"""
CROSS = """fast = df.close.rolling(int(params.get("fast", 10))).mean()
slow = df.close.rolling(int(params.get("slow", 50))).mean()
trades = []; e = None
for i in range(60, len(df) - 1):
    if e is None and fast[i] > slow[i]: e = i + 1
    elif e is not None and fast[i] < slow[i]:
        trades.append({"entry_i": e, "exit_i": i + 1}); e = None"""
FREE = {"commission_pct": 0}
Run = Callable[..., int]


@pytest.fixture(autouse=True)
def state(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Path:
    folder = tmp_path / "state"
    monkeypatch.setenv("ALPHA_TERMINAL_STATE_DIR", str(folder))
    return folder


@pytest.fixture
def run(walk400: pd.DataFrame) -> Run:
    """Post one backtest to the app on `walk400` and give the run's number."""

    class Bars:
        name = "lse"

        def configured(self) -> bool:
            return True

        def candles(self, symbol: str, timeframe: str, **kwargs: object) -> pd.DataFrame:
            return walk400

    app = build_app()
    app.state.registry.register(Bars())
    client = TestClient(app, base_url="http://127.0.0.1")

    def post(script: str, **options: object) -> int:
        body = {
            "engine": "python",
            "provider": "lse",
            "symbol": "TEST",
            "timeframe": "1d",
            "script": script,
            "limit": 0,
            "options": options,
        }
        answer = client.post("/api/backtest", json=body)
        assert answer.status_code == 200, answer.text
        return answer.json()["stats"]["alphaRunId"]

    return post


def pair(text: str, name: str) -> tuple[float, float]:
    """The figure as tested and the flipped one of the opposite-direction line."""
    found = re.search(name + r" (-?[\d.]+)%? as tested, (-?[\d.]+)%? flipped", text)
    assert found, text
    return float(found[1]), float(found[2])


def test_a_gap_up_buyer_loses_its_sign_when_flipped(run: Run, walk400: pd.DataFrame) -> None:
    text = stress(run(GAP_UP, **FREE))
    ratio = (walk400.open.shift(-1) / walk400.close).to_numpy()[:-1]
    gaps = ratio[ratio > 1]
    # The whole account sold short at the close, bought back at the next open, 400 daily bars.
    worked_out = (np.prod(2 - gaps) ** (365.25 / 400) - 1) * 100
    as_tested, flipped = pair(text, "return a year")
    assert as_tested > 0 > flipped
    assert flipped == pytest.approx(worked_out, abs=0.051)
    sharpe, flipped_sharpe = pair(text, "Sharpe")
    assert sharpe > 0 > flipped_sharpe
    assert "Commission 0% a side: not after costs." in text


def test_the_same_run_number_gives_the_same_noise_figures(run: Run) -> None:
    number = run(CROSS)
    first, second = stress(number), stress(number)
    noise = [line for line in first.split("\n") if line.startswith("Middle Sharpe")]
    assert len(noise) == 1
    assert noise[0] in second
    assert "Commission 0.1% a side." in first


def test_copies_without_noise_equal_the_original(run: Run) -> None:
    number = run(CROSS)
    text = stress(number, sigma=0.0)
    recorded = f"{read_rows()[0]['readings']['sharpeRatio']:.2f}"
    assert (
        f"Middle Sharpe {recorded}; 5th to 95th percentile {recorded} to {recorded}; "
        "sign flipped: 0% of 50 copies." in text
    )
    assert "Copies left out: 0 with no defined Sharpe, 0 with an error, 0 that" in text


def test_every_noisy_bar_still_holds_its_open_and_close(run: Run, tmp_path: Path) -> None:
    seen = tmp_path / "bars.csv"
    number = run(
        f"df.to_csv({str(seen)!r}, mode='a', header=False, index=False)\n"
        'trades = [{"entry_i": 5, "exit_i": 9}]'
    )
    seen.unlink()
    stress(number)
    columns = ["ts", "open", "high", "low", "close", "volume"]
    bars = pd.read_csv(seen, names=columns).to_numpy().reshape(-1, 400, 6)
    assert len(bars) == 53  # as tested, flipped, the recording run, 50 copies
    moved = np.log(bars[3:, :, 1] / bars[0, :, 1])
    assert moved.std() == pytest.approx(0.001, rel=0.05)
    assert len({copy.tobytes() for copy in moved}) == 50
    top, bottom = bars[:, :, [1, 4]].max(axis=2), bars[:, :, [1, 4]].min(axis=2)
    assert (bars[:, :, 2] >= top).all()
    assert (bars[:, :, 3] <= bottom).all()


def test_copies_with_no_sharpe_or_an_error_are_counted_and_left_out(run: Run) -> None:
    # The price at bar 0 of the original is kept in the script, so only a copy differs from it.
    script = (
        "first = df.open[0]\n"
        "import math\n"
        "same = math.isclose(first, {first!r}, rel_tol=1e-12)\n"
        "if not same and first > {first!r}: raise ValueError('price moved up')\n"
        'trades = [{{"entry_i": 5, "exit_i": 90}}] if same else []'
    )
    probe = run('trades = [{"entry_i": 5, "exit_i": 90}]')
    assert probe == 1
    bars = run_store.load_data(read_rows()[0]["data"][0]["sha256"]).decode().split("\n")
    first = float(bars[1].split(",")[1])
    text = stress(run(script.format(first=first)))
    found = re.search(r"Copies left out: (\d+) with no defined Sharpe, (\d+) with an error", text)
    assert found
    assert int(found[1]) + int(found[2]) == 50
    assert min(int(found[1]), int(found[2])) > 5
    assert "the first: ValueError: price moved up" in text
    assert "Middle Sharpe" not in text


def test_two_settings_give_four_reruns(run: Run) -> None:
    text = stress(run(CROSS))
    assert re.search(r"^fast +10 +\S.* at 8 +\S+ +\S.* at 12$", text, re.M), text
    assert re.search(r"^slow +50 +\S.* at 40 +\S+ +\S.* at 60$", text, re.M), text
    look = read_rows()[-1]
    assert look["variants"] == 4


def test_a_moved_setting_reads_as_a_run_of_its_own(run: Run) -> None:
    text = stress(run(CROSS, params={"fast": 20}))
    run(CROSS, params={"fast": 16})
    alone = read_rows()[-1]["readings"]["sharpeRatio"]
    assert re.search(rf"^fast +20 +{alone:.2f} at 16 ", text, re.M), text


def test_the_setting_that_makes_the_profit_moves_the_result_most(run: Run) -> None:
    planted = GAP_UP + (
        "\nif params.get('magic', 10) != 10: trades = []\ntrades = trades[params.get('other', 5):]"
    )
    text = stress(run(planted, **FREE))
    assert "magic moves the result most: " in text
    assert "not defined at 8 (not defined counts as 0)." in text


def test_what_counts_as_a_setting(run: Run) -> None:
    script = (
        "from __future__ import annotations\n"
        "flag = params.get('flag', True); word = params.get('word', 'x')\n"
        "nil = params.get('nil', 0.0); one = params.get('one', 1); half = params.get('half', 0.5)\n"
        "given = params['given']\n"
        'trades = [{"entry_i": 5, "exit_i": 9 + one}]'
    )
    text = stress(run(script, params={"given": 7}))
    for row in (
        r"one +1 .* at 0 .* at 2",
        r"half +0.5 .* at 0.4 .* at 0.6",
        r"given +7 .* at 6 .* at 8",
    ):
        assert re.search(f"^{row}$", text, re.M), text
    assert "Not moved, because 80% and 120% of 0 are 0: nil." in text
    assert "flag" not in text
    assert "word" not in text


def test_no_settings_and_too_many(run: Run) -> None:
    assert "This script has no settings to move." in stress(run(GAP_UP))
    assert read_rows()[-1]["variants"] == 0
    many = "for k in range(9): params.get(f'k{k}', 3)\n" + GAP_UP
    text = stress(run(many))
    assert "Not moved (at most 12 reruns): k6, k7, k8." in text
    assert read_rows()[-1]["variants"] == 12


def test_a_rerun_that_raises_is_named_and_does_not_stop_the_others(run: Run) -> None:
    script = CROSS + "\nif params.get('fast', 10) == 8: raise ValueError('too short')"
    text = stress(run(script))
    assert re.search(r"^fast +10 +error at 8 ", text, re.M), text
    assert "Reruns with an error: 1 (the first: fast at 8: ValueError: too short (line 8))." in text
    assert re.search(r" at 60$", text, re.M)
    assert read_rows()[-1]["variants"] == 3


def test_one_row_is_written_and_the_original_does_not_change(run: Run) -> None:
    number = run(CROSS)
    before = ledger_path().read_bytes()
    text = stress(number)
    after = ledger_path().read_bytes()
    assert after.startswith(before)
    original, look = read_rows()
    assert (look["source"], look["kind"], look["options"]["run"]) == ("stress", "stress", 1)
    for name in ("market", "bars_from", "bars_to", "bar_count", "data", "costs", "labels"):
        assert look[name] == original[name], name
    assert len(look["variant_sharpes"]) == look["variants"] == 4
    assert "Recorded as run 2; nearby settings counted as tries: 4." in text


def test_a_second_look_counts_its_settings_once(run: Run) -> None:
    number = run(CROSS)
    assert "Recorded as run 2; nearby settings counted as tries: 4." in stress(number)
    counted = earlier_looks(read_rows(), "TEST|1d", "")
    again = stress(number)
    assert "Recorded as run 3; the same look was made before, so it adds no try." in again
    assert earlier_looks(read_rows(), "TEST|1d", "") == counted
    _, first, second = read_rows()
    assert first["look_key"] == second["look_key"]
    run(GAP_UP)
    # Its own try, the original run, and the four nearby settings once.
    assert read_rows()[-1]["readings"]["alphaTrialCount"] == 6
    assert "nearby settings counted as tries: 4." in stress(run(CROSS, params={"fast": 20}))


@pytest.mark.parametrize("kind", [float, np.int64])
def test_a_run_number_from_a_table_is_the_same_run(run: Run, kind: type) -> None:
    number = run(CROSS)
    plain, found = stress(number), stress(kind(number))
    assert "Middle Sharpe" in found
    assert found.rsplit("\n", 1)[0] == plain.rsplit("\n", 1)[0]
    _, first, second = read_rows()
    assert first["options"] == second["options"]


def test_a_ledger_that_cannot_be_written_still_gives_the_text(
    run: Run, monkeypatch: pytest.MonkeyPatch
) -> None:
    number = run(CROSS)
    ledger_path().chmod(0o444)
    text = stress(number)
    assert "Not recorded; not in the try count." in text
    assert "Middle Sharpe" in text
    ledger_path().chmod(0o644)
    assert len(read_rows()) == 1


def test_a_missing_or_damaged_copy_asks_for_a_new_run(run: Run, state: Path) -> None:
    number = run(CROSS)
    (copy,) = (state / "data").iterdir()
    asked = "The stored script or bars of run 1 are missing or damaged: run the test again."
    copy.write_bytes(gzip.compress(b"ts,open\n1,2\n"))
    assert stress(number) == asked
    copy.unlink()
    assert stress(number) == asked


def test_a_damaged_result_is_not_blamed_on_the_bars(run: Run, state: Path) -> None:
    number = run(CROSS)
    next((state / "results").iterdir()).unlink()
    text = stress(number)
    assert text.startswith("The stored result ") and "run the test again" in text


def test_a_run_that_is_not_a_plain_backtest_names_the_one_to_use(run: Run, f10: Callable) -> None:
    assert stress(1) == (
        "There is no run 1 in the ledger: run a backtest first, then use its run number."
    )
    number = run(CROSS)
    AlphaEngine().montecarlo(GAP_UP, f10(), runs=20, seed=1)
    stress(number)
    assert stress(2) == (
        "Run 2 is not a plain backtest (its kind is Monte Carlo): "
        "use run 1, the latest plain backtest."
    )
    assert stress(3) == (
        "Run 3 is not a plain backtest (its kind is Harder look): "
        "use run 1, the backtest of that script."
    )
    assert len(read_rows()) == 3


def test_the_time_budget_names_what_did_not_fit(run: Run) -> None:
    number = run(CROSS)
    ticks = itertools.count()
    # Two readings of the clock before the reruns, then one for each rerun that starts.
    text = stress(number, seconds=5.5, clock=lambda: float(next(ticks)))
    assert re.search(r"^fast +10 +\S+ at 8 .* at 12$", text, re.M), text
    assert re.search(r"^slow +50 +no time at 40 .*no time at 60$", text, re.M), text
    assert "50 that did not fit in the time" in text
    assert "Time allowed: 5.5 s." in text
    assert read_rows()[-1]["variants"] == 2


def test_an_endless_rerun_stops_at_the_budget(run: Run) -> None:
    number = run(CROSS + "\nwhile params.get('fast', 10) == 8: pass")
    started = time.monotonic()
    text = stress(number, seconds=3)
    assert time.monotonic() - started < 10
    assert "no time at 8" in text


def test_a_trade_with_its_own_size_keeps_it_when_flipped(run: Run, walk400: pd.DataFrame) -> None:
    text = stress(run('trades = [{"entry_i": 10, "exit_i": 300, "qty": 100}]', **FREE))
    gain = 100 * (walk400.open[300] - walk400.open[10])
    worked_out = [((1 + sign * gain / 1e5) ** (365.25 / 400) - 1) * 100 for sign in (1, -1)]
    assert pair(text, "return a year") == pytest.approx(worked_out, abs=0.051)


def test_side_data_and_the_dates_of_the_run_are_used_again(walk400: pd.DataFrame, tmp_path) -> None:
    side = tmp_path / "side.csv"
    pd.DataFrame({"ts": [1, 2], "go": [20, 200]}).to_csv(side, index=False)
    script = 'go = data["SIDE"].go\ntrades = [{"entry_i": int(go[0]), "exit_i": int(go[1])}]'
    options = {"from": "2010-03-01", "to": "2010-12-01"}
    AlphaEngine().run(script, walk400, "T", "1d", options, {"SIDE": str(side)})
    side.unlink()
    original = read_rows()[0]["readings"]
    text = stress(1)
    assert pair(text, "Sharpe")[0] == round(original["sharpeRatio"], 2)
    assert "2010-03-01 to 2010-12-01" in text


def test_the_text_is_short_and_grades_nothing(
    run: Run, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    script = (
        "print('a line of the script')\n"
        "for k in range(20):\n"
        "    v = params.get(f'a_very_long_setting_name_{k}', 123456.789)\n"
        "    if v != 123456.789: raise ValueError('x' * 500)\n"
        "    params.get(f'zero_{k}_with_a_very_long_name', 0.0)\n"
        "if abs(df.open[0] / df.close[0] - {ratio!r}) > 1e-9: raise ValueError('y' * 500)\n"
    ) + GAP_UP
    run(GAP_UP)
    bars = run_store.load_data(read_rows()[0]["data"][0]["sha256"]).decode().split("\n")
    cells = [float(cell) for cell in bars[1].split(",")]
    number = run(script.replace("{ratio!r}", repr(cells[1] / cells[4])), **FREE)
    monkeypatch.setattr(files, "LOCK_TIMEOUT", 0)
    ledger_path().chmod(0o444)
    capsys.readouterr()  # what the script printed in the run itself
    text = stress(number)
    ledger_path().chmod(0o644)
    assert "with an error (the first" in text
    assert len(text) < 2500
    assert capsys.readouterr().out == ""
    words = set(re.findall(r"[a-z]+", text.lower()))
    assert not words & {*FORBIDDEN_WORDS, "fragile", "robust", "weak", "good", "bad"}


def test_the_kind_has_a_code_and_words() -> None:
    assert list(KIND_CODES.values()).count(KIND_CODES["stress"]) == 1
    assert KIND_WORDS["stress"] == "Harder look"
    row = {"run_index": 1, "kind": "stress", "market": "AAPL|1d", "labels": []}
    assert list(runs_frame([row])["kind"]) == [7]


def test_a_run_number_is_read_in_any_form_here_too(run: Run) -> None:
    number = run(CROSS)
    assert stress(str(number)).startswith(f"A harder look at run {number}: ")
    assert stress(2.5) == stress("two") == "run= takes the number of a run, such as 2."
    assert stress("99").startswith("There is no run 99 in the ledger: use run ")


def test_a_doubt_about_the_run_is_a_sentence_and_no_code_label(run: Run) -> None:
    run(CROSS)
    row = {**read_rows()[0], "labels": ["costs-off", "lookahead-suspected"]}
    row["costs"] = {**row["costs"], "on": False, "pct": 0.0}
    append_row({k: v for k, v in row.items() if k != "run_index"})
    text = stress(2)
    assert "Look-ahead suspected in this run: the figures may use future prices." in text
    assert "not after costs" in text
    assert not re.search("Labels of that run|costs-off|lookahead-suspected", text)
