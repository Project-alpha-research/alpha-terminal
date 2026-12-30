"""The forecast call, with random prices in place of the model: ranges, record, words, ledger."""

from __future__ import annotations

import subprocess
import sys

import numpy as np
import pandas as pd
import pytest
from alpha_terminal.alpha_panel import load_tools
from alpha_terminal.engine.ledger import read_rows
from alpha_terminal.engine.runs_table import runs_frame
from alpha_terminal.forecast import allow_weights, forecast, study, weights, weights_here
from alpha_terminal.research.reading import ResearchError
from scipy.stats import norm

VERDICTS = ("passed", "failed", "supported", "rejected", "significant", "proven", "validated")


def walk(count: int, seed: int = 1, spread: float = 0.01) -> pd.DataFrame:
    close = 100 * np.exp(np.cumsum(np.random.default_rng(seed).normal(0, spread, count)))
    ts = 1262304000 + np.arange(count) * 86400
    flat = {name: close for name in ("open", "high", "low", "close")}
    return pd.DataFrame({"ts": ts, **flat, "volume": 1e3})


def paths_lab(spread: float = 0.01, limit: int | None = None, skipped: int = 0):
    """A lab whose paths are random prices of a known daily spread, seeded by the bar asked."""

    def run(program: str, payload: dict, timeout: float) -> dict:
        assert program == "kronos_paths"
        done = payload["days_asked"][:limit]
        close, closes = payload["bars"]["close"], []
        for at in done:
            rng = np.random.default_rng([at, int(close[at] * 1e6)])
            steps = rng.normal(0, spread, (payload["paths"], payload["days"]))
            closes.append(close[at] * np.exp(np.cumsum(steps, axis=1)))
        dates = [int(payload["bars"]["ts"][-1]) + 86400 * (i + 1) for i in range(payload["days"])]
        return {"done": done, "skipped": [0] * skipped, "closes": np.array(closes), "dates": dates,
                "seconds": 1.0}  # fmt: skip

    return run


@pytest.fixture(autouse=True)
def stand_in(tmp_path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("ALPHA_TERMINAL_STATE_DIR", str(tmp_path / "state"))
    monkeypatch.setattr(study, "run_lab", paths_lab())


def ask(df: pd.DataFrame, **options):
    return forecast("X", df=df, weights="fake", **options)


def test_an_80_percent_range_of_a_perfect_model_holds_80_percent_of_days() -> None:
    """30 paths and the real close from one and the same distribution, 200,000 times over."""
    rng = np.random.default_rng(0)
    found = study._range(rng.normal(size=(study.PATHS, 200_000)))
    real = rng.normal(size=200_000)
    inside = (np.array(found["low"]) <= real) & (real <= np.array(found["high"]))
    assert inside.mean() == pytest.approx(0.80, abs=0.005)


def test_paths_without_their_far_ends_give_a_range_that_holds_72_percent_of_days() -> None:
    """Why the lab program asks for all choices (`top_p` 1.0): a cut of 10% is 5% on each side."""
    rng = np.random.default_rng(0)
    paths = norm.ppf(rng.uniform(0.05, 0.95, (study.PATHS, 200_000)))
    found, real = study._range(paths), rng.normal(size=200_000)
    inside = (np.array(found["low"]) <= real) & (real <= np.array(found["high"]))
    assert inside.mean() == pytest.approx(0.72, abs=0.005)


def test_the_record_of_a_perfect_model_is_near_80_percent() -> None:
    rows = ask(walk(20000), days=5, earlier=3500).data["record"]
    inside = np.mean([row["inside"] for row in rows])
    # The next days of one path move together, so 3,500 days pin the share to about 0.01.
    assert inside == pytest.approx(0.80, abs=0.03)


def test_a_range_that_is_too_narrow_shows_in_its_record(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(study, "run_lab", paths_lab(spread=0.003))
    rows = ask(walk(4000), earlier=300).data["record"]
    assert np.mean([row["inside"] for row in rows]) < 0.45
    assert np.mean([row["plain_inside"] for row in rows]) > 0.70


def test_earlier_days_are_before_today_and_have_all_their_next_closes() -> None:
    asked = study._days_asked(500, 10, 20)
    assert asked[0] == 499
    assert asked[1] + 10 == 499
    assert np.diff(asked[1:]).tolist() == [-10] * 19
    assert min(study._days_asked(100, 10, 20)) >= study.MIN_BARS - 1


def test_later_bars_do_not_change_the_forecast_of_an_earlier_day() -> None:
    bars = walk(700)
    changed = bars.copy()
    changed.loc[601:, ["open", "high", "low", "close"]] *= 2.0
    day = pd.to_datetime(bars["ts"][600], unit="s").strftime("%Y-%m-%d")
    one, two = ask(bars, as_of=day).data, ask(changed, as_of=day).data
    one.pop("recorded"), two.pop("recorded")
    assert one == two


def test_a_changed_bar_changes_only_the_records_that_could_see_it() -> None:
    bars = walk(900)
    changed = bars.copy()
    changed.loc[850:, ["open", "high", "low", "close"]] *= 1.5
    one, two = ask(bars).data["record"], ask(changed).data["record"]
    cut = bars["ts"][840]
    assert [r for r in one if r["ts"] < cut] == [r for r in two if r["ts"] < cut]
    assert one != two


def test_the_plain_range_reads_no_bar_after_its_day() -> None:
    """The latest earlier day is bar 889; only the ten days it is judged on are changed."""
    bars = walk(900)
    changed = bars.copy()
    changed.loc[890:, ["open", "high", "low", "close"]] *= np.linspace(1.1, 2.0, 10)[:, None]
    one, two = (ask(frame).data["record"][-1] for frame in (bars, changed))
    assert one["ts"] == two["ts"] == bars["ts"][889]
    assert one["plain_width"] == two["plain_width"]
    assert one["plain_inside"] != two["plain_inside"]


def test_the_width_is_that_of_the_last_day() -> None:
    bars = walk(200)
    paths = np.linspace(1.0, 3.0, 30)[:, None] * np.array([[10.0, 20.0, 40.0]])
    (row,) = study._track_record(bars, [150], paths[None], 3, 7)
    ends = paths[:, -1]
    low, high = ends[2] + 0.1 * (ends[3] - ends[2]), ends[26] + 0.9 * (ends[27] - ends[26])
    assert row["width"] == pytest.approx((high - low) / bars["close"][150])


def test_the_text_holds_the_forecast_and_its_record_together() -> None:
    text = str(ask(walk(900), days=30))
    assert len(text) < 3000
    for words in ("80% range", "Earlier ranges: 20 earlier days", "no model", "Earlier part",
                  "recent part", "no commission", "extended hours", "survivors only"):  # fmt: skip
        assert words in text
    assert not any(word in text.lower() for word in VERDICTS)


def test_the_text_says_what_the_counts_are_compared_with() -> None:
    said = "An honest 80% range holds near 80% of the days."
    lines = str(ask(walk(900), earlier=3)).splitlines()
    assert lines.count(said) == 1
    assert lines[lines.index(said) - 1].startswith("A plain range from the same bars")
    assert said not in str(ask(walk(900), earlier=0))


def test_each_line_is_the_range_and_the_same_as_a_change() -> None:
    reading = ask(walk(900))
    last, found = reading.data["last_close"], reading.data["range"]
    low, middle, high = (found[name][-1] for name in ("low", "middle", "high"))
    changes = [f"{(value / last - 1) * 100:+.1f}%" for value in (middle, low, high)]
    (line,) = [row for row in str(reading).splitlines() if row.startswith("10 ")]
    assert line.endswith(f"; {changes[0]} ({changes[1]} to {changes[2]})")


def test_very_small_and_very_large_prices_are_written_out() -> None:
    small, large = walk(900), walk(900)
    small[["open", "high", "low", "close"]] *= 1e-7
    large[["open", "high", "low", "close"]] *= 1e5
    for bars in (small, large):
        assert "e-0" not in str(ask(bars)) and "e+0" not in str(ask(bars))


def test_days_the_model_may_have_been_trained_on_are_said(monkeypatch: pytest.MonkeyPatch) -> None:
    assert "2025-08-02" not in str(ask(walk(900)))
    monkeypatch.setattr(study, "_model", lambda _weights: ({"kind": "kronos"}, "Kronos-small"))
    text = str(ask(walk(900)))
    assert "20 of the 20 earlier days are before 2025-08-02, when the model may have been" in text
    later = walk(900).assign(ts=lambda bars: bars["ts"] + 6000 * 86400)
    assert "2025-08-02" not in str(ask(later))


@pytest.mark.parametrize(
    ("limit", "skipped", "want"),
    [
        (4, 0, "asked and 3 done; the time ran out before the other 17."),
        (20, 1, "asked and 19 done; 1 gave a price of zero or less."),
        (3, 1, "asked and 2 done; 1 gave a price of zero or less and the time ran out before the "
               "other 17."),
        (1, 0, "asked and 0 done; the time ran out before the other 20."),
    ],
)  # fmt: skip
def test_each_reason_for_a_short_record_has_its_own_count(
    monkeypatch: pytest.MonkeyPatch, limit: int, skipped: int, want: str
) -> None:
    monkeypatch.setattr(study, "run_lab", paths_lab(limit=limit, skipped=skipped))
    text = str(ask(walk(900)))
    assert f"20 earlier days were {want}" in text
    assert ("Earlier ranges: none could be checked" in text) == (limit == 1)


def test_one_ledger_row_a_call() -> None:
    ask(walk(900))
    (row,) = read_rows()
    assert (row["kind"], row["variants"], row["market"]) == ("forecast", 1, "X|1d")
    assert list(runs_frame([row])["k_forecast"]) == [1.0]
    assert row["options"]["top_p"] == 1.0


def test_missing_weights_are_one_sentence_with_the_way_to_allow_them() -> None:
    assert not weights_here()
    with pytest.raises(ResearchError) as found:
        forecast("X", df=walk(900))
    text = str(found.value)
    assert "115 MB" in text and "allow_weights()" in text and "\n" not in text
    assert read_rows() == []


def test_weights_count_as_here_only_when_every_file_is(monkeypatch: pytest.MonkeyPatch) -> None:
    files = [weights._snapshot(r) / name for r in weights.REPOS for name in r["files"]]
    for file in files:
        assert not weights_here()
        file.parent.mkdir(parents=True, exist_ok=True)
        file.write_text("x")
    assert weights_here()
    monkeypatch.setattr(weights, "run_lab", None)  # a call would fail: nothing is fetched again
    assert "already" in allow_weights()


@pytest.mark.parametrize(
    "options", [{"days": 0}, {"days": 61}, {"days": 2.5}, {"earlier": -1}, {"seconds": -100}]
)
def test_an_impossible_request_is_a_plain_sentence(options: dict) -> None:
    with pytest.raises(ResearchError):
        ask(walk(900), **options)


def test_too_few_bars_is_a_plain_sentence() -> None:
    with pytest.raises(ResearchError, match="at least 60 daily bars; X has 59"):
        ask(walk(59))


def test_one_bad_price_leaves_out_its_bar_and_never_the_forecast() -> None:
    holed = walk(900)
    holed.loc[5, "open"], holed.loc[880, "low"] = 0.0, np.nan
    reading = ask(holed, days=np.int64(5))
    assert "Left out: 2 bars with a missing or zero price (2010-01-06, 2012-05-30)." in str(reading)
    assert reading.data["bar_count"] == 898
    assert len(reading.data["record"]) == 20


@pytest.mark.parametrize("name", ["forecast", "allow_weights"])
def test_the_panel_has_an_entry_that_leaves_the_call_its_time(name: str) -> None:
    (tool,) = [t for t in load_tools() if t.call == f"alpha_terminal.forecast:{name}"]
    assert f"{name}(" in tool.prompt and "from alpha_terminal.forecast" in tool.prompt
    assert "timeout of 600" in tool.prompt  # both may need nearly ten minutes


def test_the_terminal_never_imports_an_engine() -> None:
    code = (
        "import sys, alpha_terminal.forecast\n"
        "print(sorted({'torch', 'huggingface_hub', 'alpha_forecast'} & set(sys.modules)))"
    )
    done = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True, check=True)
    assert done.stdout.strip() == "[]"


def test_a_forecast_is_a_question_about_today_unless_a_day_is_given() -> None:
    said, bars = "The same test was made before on older bars: run 1 on", walk(300)
    for count in (299, 300):
        assert said not in ask(bars.iloc[:count], days=5, earlier=2).text
    for count in (297, 298):
        text = ask(bars.iloc[:count], days=5, earlier=2, as_of="2030-01-01").text
    assert "The same test was made before on older bars: run 3 on" in text
    assert ["settings_key" in row for row in read_rows()] == [False, False, True, True]
