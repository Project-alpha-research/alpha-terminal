"""The formula search in the real lab: skipped where the lab is not installed.

`test_hunt_formulas` plays the lab and tests the hunt around it.
"""

from __future__ import annotations

import json

import numpy as np
import pandas as pd
import pytest
from alpha_terminal import hunt
from alpha_terminal.hunt import bred, formulas, makers, summary, work
from alpha_terminal.hunt.reading import part
from alpha_terminal.hunt.store import Store
from alpha_terminal.lab import lab_installed, run_lab
from alpha_terminal.paths import state_dir
from hunt_world import DAYS, STOCKS, moves, no_skill, panel_of, put_in_place, slow

pytestmark = pytest.mark.skipif(not lab_installed(), reason="the lab is not installed here")
LIMIT = 300


def two_lead(seed: int = 0, days: int = DAYS, markets: int = STOCKS, gain: float = 0.0012):
    """Markets with wild prices and an unsteady volume over 20 days rise more on the next day.

    The leading number is one the formula search can write: the spread of the returns, times the
    spread of the volume beside its own 20-day mean. `gain` a day for one unit of its rank.
    """
    rng = np.random.default_rng(seed)
    made = moves(rng, days, markets) * np.exp(0.4 * slow(rng, days, markets, 0.97))
    wild = 0.3 * np.exp(0.5 * slow(rng, days, markets, 0.97))
    volume = np.exp(13 + wild * rng.standard_normal((days, markets)))
    beside = (pd.DataFrame(volume) / pd.DataFrame(volume).rolling(20).mean()).to_numpy()
    made = np.clip(made, -0.5, 0.5)
    for day in range(40, days):
        leads = made[day - 20 : day].std(0) * beside[day - 20 : day].std(0)
        made[day] += gain * (leads.argsort().argsort() / (markets - 1) - 0.5) * np.sqrt(12)
    return panel_of(50 * np.exp(np.cumsum(made, 0)), volume)


def breed(panel: object, size: int, seed: int, state: dict | None = None) -> dict:
    payload = {"ask": "breed", "inputs": bred.inputs_of(panel), "open": panel.open.to_numpy()}
    payload |= {"horizon": bred.HORIZON, "size": size, "seed": seed, "state": state}
    return run_lab(bred.PROGRAM, payload, LIMIT)


def a_search(monkeypatch: pytest.MonkeyPatch, panel: object) -> dict:
    """A whole hunt that breeds, of which the best formulas alone become ideas."""
    put_in_place(monkeypatch, state_dir(), panel)
    monkeypatch.setattr(makers, "TOSSES", 0)
    monkeypatch.setattr(bred, "KEPT", 20)
    monkeypatch.setattr(bred, "KEPT_RANDOM", 5)
    hunt.start("stocks", families=["formula search"])
    assert work.step().endswith("The hunt is at its end.")
    return json.loads(Store().hunts()[0]["facts"])["formulas"]


def best(cache: dict) -> tuple[str, float]:
    return max(((t, s) for t, s in cache.items() if s is not None), key=lambda pair: pair[1])


def test_a_planted_formula_is_found_better_than_by_chance(monkeypatch: pytest.MonkeyPatch) -> None:
    facts = a_search(monkeypatch, two_lead(seed=1))
    state = bred.load(1)
    text, score = best(state["search"]["cache"])
    assert score > best(state["random"])[1]
    assert facts["best"] > facts["best_random"]
    ideas = summary.ranked(Store().ideas())
    mine = ideas[ideas["name"] == f"{text}, highest third, 20 days"].iloc[0]
    twin = ideas[ideas["number"] == mine["twin"]].iloc[0]
    assert twin["look_t"] > 0


def test_on_noise_the_search_is_like_chance(monkeypatch: pytest.MonkeyPatch) -> None:
    facts = a_search(monkeypatch, no_skill(seed=2))
    assert "The two are alike" in " ".join(bred.words(facts))
    looked = summary.ranked(Store().ideas())["corrected"].dropna()
    assert len(looked) and (looked > 0.10).all()


def test_a_formula_has_the_values_that_pandas_gives() -> None:
    panel = no_skill(seed=3, days=120, markets=12)
    ret = panel.close.pct_change()
    volume = panel.volume / panel.volume.rolling(20).mean()
    known = {
        "Div(Std($close_ret,20d),Mean($volume_rel,20d))": ret.rolling(20).std()
        / volume.rolling(20).mean(),
        "Sub(Max($close_ret,10d),Ref($volume_rel,20d))": ret.rolling(10).max() - volume.shift(20),
    }
    payload = {"ask": "tables", "inputs": bred.inputs_of(panel), "texts": list(known)}
    for table, wanted in zip(
        run_lab(bred.PROGRAM, payload, LIMIT)["tables"], known.values(), strict=True
    ):
        np.testing.assert_allclose(table[60:], wanted.to_numpy()[60:], rtol=1e-5, atol=1e-6)


def test_the_score_is_the_mean_rank_correlation_with_the_next_opens() -> None:
    panel = part(two_lead(seed=1), "search", True)
    cache = breed(panel, 200, 1)["cache"]
    simple = {t: s for t, s in cache.items() if s is not None and t.count("(") == 1}
    text = next(iter(simple))
    asked = {"ask": "tables", "inputs": bred.inputs_of(panel), "texts": [text]}
    value = pd.DataFrame(run_lab(bred.PROGRAM, asked, LIMIT)["tables"][0])
    opens = panel.open.reset_index(drop=True).T.reset_index(drop=True).T
    later = opens.shift(-bred.HORIZON - 1) / opens.shift(-1) - 1
    by_day = value.rank(axis=1).corrwith(later.where(value.notna()).rank(axis=1), axis=1)
    assert simple[text] == pytest.approx(by_day.dropna().mean(), abs=0.004)


def test_a_formula_that_is_too_long_is_counted_without_a_score() -> None:
    cache = breed(no_skill(seed=5, days=300, markets=20), 200, 3)["cache"]
    long = [text for text in cache if text.count("(") + text.count(")") > 20]
    assert long and all(cache[text] is None for text in long)


def test_later_bars_change_no_value_of_random_formulas() -> None:
    panel = no_skill(seed=4, days=300, markets=12)
    texts = [t for t, s in breed(panel, 200, 5)["cache"].items() if s is not None][:50]
    assert len(texts) == 50
    asked = {"ask": "tables", "inputs": bred.inputs_of(panel), "texts": texts}
    before = run_lab(bred.PROGRAM, asked, LIMIT)["tables"]
    for name in ("open", "high", "low", "close", "volume"):
        getattr(panel, name).iloc[200:] *= 7
    after = run_lab(bred.PROGRAM, asked | {"inputs": bred.inputs_of(panel)}, LIMIT)["tables"]
    for text, one, two in zip(texts, before, after, strict=True):
        np.testing.assert_array_equal(one[:200], two[:200], err_msg=text)


def test_the_state_put_back_gives_the_same_generation_again() -> None:
    """A call that is killed is asked again, and must not count or find anything else."""
    panel = no_skill(seed=5, days=300, markets=20)
    first = breed(panel, 60, 3)
    second = breed(panel, 60, 3, first)
    through_the_file = json.loads(json.dumps(first))
    assert breed(panel, 60, 3, through_the_file) == second
    assert second["generation"] == 2 and first["cache"].items() <= second["cache"].items()


def test_a_formula_of_2015_by_hand() -> None:
    """Alpha101 number 12: the sign of the volume's change times the price change turned round, and
    number 101: the way from open to close beside the day's range. Both are beside no price."""
    panel = no_skill(seed=6, days=30, markets=5)
    names = formulas._asked()[0]
    bars = {
        n: getattr(panel, n).to_numpy(float) for n in ("open", "high", "low", "close", "volume")
    }
    numbers = [names.index("alpha012"), names.index("alpha101")]
    block = run_lab("hunt_features", {"bars": bars, "numbers": numbers}, LIMIT)["blocks"][0]
    twelve = -np.sign(np.diff(bars["volume"], axis=0)) * np.diff(bars["close"], axis=0)
    np.testing.assert_allclose(block[1:, :, 0], twelve, rtol=1e-4)
    last = (bars["close"] - bars["open"]) / (bars["high"] - bars["low"] + 0.001)
    np.testing.assert_allclose(block[:, :, 1], last, rtol=1e-4)
