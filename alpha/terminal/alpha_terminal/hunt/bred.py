"""The formula search: the machine breeds formulas on the search part, and the best become ideas.

The lab does the work (`hunt_formulas`), one generation a call, because a call that is stopped
gives nothing back. What it knows stands in `formulas-<hunt>.bin` after each call, so a kill loses
one generation at most. Beside the search stand as many random formulas: when the best of both are
alike, the search found nothing that chance does not find.

Every different formula that got a score is a try, kept or not. The 500 highest and the 100 highest
random ones become ideas, a ranking held 5, 20 and 60 days. A formula says which way it ranks by its
own sign, so there is no second side. The inputs hold no price level, because our prices are divided
by later splits and a level would know them.
"""

from __future__ import annotations

import json
import math
import zlib
from collections.abc import Iterator, Mapping, Sequence
from pathlib import Path

import numpy as np
import pandas as pd

from alpha_terminal.files import write_whole
from alpha_terminal.hunt.formulas import MIN_MARKETS, Tables
from alpha_terminal.hunt.reading import HOLDS
from alpha_terminal.hunt.signals import NONE, Scores
from alpha_terminal.hunt.store import Idea, StoreError, hunt_folder
from alpha_terminal.lab import run_lab

MAKER = FAMILY = "formula search"
PROGRAM = "hunt_formulas"
SIZE, GENERATIONS, HORIZON = 200, 10, 20
KEPT, KEPT_RANDOM, SHOWN = 500, 100, 20
WHY = "No reason is known: the machine found this formula."
WHY_RANDOM = "No reason is known: a random formula, to hold the formula search beside."
_LIMIT = 3600  # seconds for one call
_SECONDS_A_CELL, _SECONDS_A_CALL = 6e-7, 5.0
_VOLUME_DAYS = 20
# What was measured when this was built, said on the page so that nobody expects more of it.
HOW_LITTLE = (
    "The search beats chance only a little. On the test market the best bred formula scored 0.169, "
    "the best of as many random ones 0.164. In four whole made-up hunts it was higher twice and "
    "equal twice, and in one of the four the second look of its look-alike was below zero. The "
    "settings of the search and that made-up market were changed after trials, because the first "
    "planted effect was not reached reliably."
)


def inputs_of(panel: object) -> dict[str, np.ndarray]:
    """What a formula may read: ratios, each known at the close of its day."""
    close, volume = panel.close.where(panel.close > 0), panel.volume

    def beside_its_mean(table: pd.DataFrame) -> pd.DataFrame:
        return table / table.rolling(_VOLUME_DAYS).mean()

    found = {
        "high_close": panel.high / close,
        "low_close": panel.low / close,
        "open_close": panel.open / close,
        "close_ret": close.pct_change(fill_method=None),
        "volume_rel": beside_its_mean(volume),
    }
    money, count, taken = (
        getattr(panel, name, None)
        for name in ("quote_volume", "trade_count", "taker_buy_quote_volume")
    )
    if money is not None:
        found["money_rel"] = beside_its_mean(money)
    if count is not None:
        found["trades_rel"] = beside_its_mean(count)
    if money is not None and taken is not None:
        found["impatient_share"] = taken / money
    return {
        name: table.replace([np.inf, -np.inf], np.nan).to_numpy(dtype=float)
        for name, table in found.items()
    }


# --- the search ------------------------------------------------------------------------------


def asked(families: Sequence[str] | None) -> bool:
    """Only on request: each search is thousands of tries."""
    return families is not None and FAMILY in families


def asked_in(hunt: Mapping) -> bool:
    """Whether a stored hunt asked for the formula search."""
    return asked(json.loads(hunt["families"] or "null"))


def made_in(hunt: Mapping) -> bool:
    """Whether the formula search of a stored hunt is done and counted."""
    return "formulas" in json.loads(hunt["facts"] or "{}")


def path_of(hunt: int) -> Path:
    return hunt_folder() / f"formulas-{hunt}.bin"


def load(hunt: int) -> dict:
    path = path_of(hunt)
    if not path.exists():
        return {"search": None, "random": None}
    try:
        return json.loads(zlib.decompress(path.read_bytes()))
    except (OSError, ValueError, zlib.error) as error:
        raise StoreError(f"{path} cannot be read: {error}. Delete it, and ask again.") from None


def save(hunt: int, state: dict) -> None:
    write_whole(path_of(hunt), zlib.compress(json.dumps(state).encode()))


def texts_of(state: dict) -> list[str]:
    """Every formula that was made, bred or random, also those without a score."""
    return [*state["search"]["cache"], *state["random"]]


def finished(state: dict) -> bool:
    return state["random"] is not None


def next_call(state: dict, panel: object, seed: int) -> dict:
    """One more generation, or after the last one all random formulas at once."""
    payload = {
        "ask": "breed",
        "inputs": inputs_of(panel),
        "open": panel.open.to_numpy(dtype=float),
        "horizon": HORIZON,
        "size": SIZE,
        "seed": seed,
        "state": state["search"],
    }
    if state["search"] is None or state["search"]["generation"] < GENERATIONS:
        return state | {"search": run_lab(PROGRAM, payload, _LIMIT)}
    # Another seed: with the same one the first of them would be the first generation again.
    payload |= {"size": SIZE * GENERATIONS, "state": None, "seed": seed + 1_000_000}
    return state | {"random": run_lab(PROGRAM, payload, _LIMIT)["cache"]}


def minutes(markets: int, days: int) -> float:
    cells = 2 * SIZE * GENERATIONS * markets * days
    return (cells * _SECONDS_A_CELL + (GENERATIONS + 1) * _SECONDS_A_CALL) / 60


# --- what came out ---------------------------------------------------------------------------


def _highest(cache: dict, most: int | None = None) -> list[tuple[str, float]]:
    there = [(text, score) for text, score in cache.items() if score is not None]
    return sorted(there, key=lambda pair: (-pair[1], pair[0]))[:most]


def facts_of(state: dict, panel: object) -> dict:
    """The numbers of the page and of the ledger."""
    bred, random = state["search"]["cache"], state["random"]
    found, chance = _highest(bred), _highest(random)
    both = dict(found) | dict(chance)
    ideas = dict(found[:KEPT]) | dict(chance[:KEPT_RANDOM])
    rest = [score for text, score in both.items() if text not in ideas]
    return {
        "scored": len(both),
        "failed": len((bred | random).keys() - both.keys()),
        "bred": len(found),
        "random": len(chance),
        "best": _mean(found[:SHOWN]),
        "best_random": _mean(chance[:SHOWN]),
        "luck": _luck(panel),
        "rest": len(rest),
        "rest_best": max(rest, default=None),
    }


def _mean(pairs: list[tuple[str, float]]) -> float:
    return float(np.mean([score for _, score in pairs])) if pairs else 0.0


def _luck(panel: object) -> float:
    """How far luck moves the score of one formula: twice its error for that many markets and days.

    The rank correlation of one day has an error of 1 / sqrt(markets - 1), and returns over
    `HORIZON` days that begin on neighbouring days share all days but one, so they count once.
    """
    days, markets = panel.close.shape
    return 2 / math.sqrt(max(markets - 1, 1) * max(days / HORIZON, 1))


def words(facts: dict) -> list[str]:
    """What the page says of one search."""
    apart = facts["best"] - facts["best_random"]
    if apart <= facts["luck"]:
        said = (
            f"The two are alike: luck alone moves the score of one formula by "
            f"{facts['luck']:.3f}. So the search found nothing here that chance does not find."
        )
    else:
        said = (
            f"They are further apart than the {facts['luck']:.3f} that luck gives to one formula."
        )
    rest = (
        f"; the other {facts['rest']:,} had {facts['rest_best']:.3f} at best"
        if facts["rest_best"] is not None
        else ""
    )
    return [
        f"The machine made {facts['scored']:,} different formulas that got a score, "
        f"{facts['bred']:,} by breeding and {facts['random']:,} at random. All of them count as "
        f"tries. {facts['failed']:,} more had no score, because they are too long, look too "
        "far back, cannot be worked out, or name no order of the markets.",
        f"The score is the mean rank correlation with the next {HORIZON} days, in the search only. "
        f"The search's best {SHOWN}: {facts['best']:.3f}. The best {SHOWN} of the random formulas: "
        f"{facts['best_random']:.3f}. {said}",
        f"The {KEPT} highest and the {KEPT_RANDOM} highest random ones are ideas in the table"
        f"{rest}.",
    ]


def start_words(markets: int) -> str:
    if markets < MIN_MARKETS:
        return f"The formula search needs {MIN_MARKETS} markets, and here are {markets}."
    return (
        f"The machine first breeds {SIZE * GENERATIONS:,} formulas and makes as many at random. "
        f"The {KEPT} best and {KEPT_RANDOM} random ones become ideas, each held "
        f"{', '.join(map(str, HOLDS[:-1]))} and {HOLDS[-1]} days. Every formula with a score "
        "counts as a try."
    )


def _code(text: str) -> str:
    return (
        "from alpha_terminal.hunt.bred import table\n\n\n"
        "def factor(p):\n"
        f'    return table(p, "{text}")\n'
    )


def ideas_of(ground: object, state: dict) -> Iterator[Idea]:
    found = dict.fromkeys((text for text, _ in _highest(state["search"]["cache"], KEPT)), WHY)
    chance = (text for text, _ in _highest(state["random"], KEPT_RANDOM))
    reasons = dict.fromkeys(chance, WHY_RANDOM) | found
    for text in [*found, *(text for text in reasons if text not in found)]:
        for hold in HOLDS:
            yield Idea(
                name=f"{text}, highest third, {hold} days",
                kind="rank",
                body=f"{text}\n{_code(text)}",
                ground=ground.name,
                family=FAMILY,
                hold=hold,
                against=ground.against["rank"],
                cost=ground.cost,
                why=reasons[text],
                other_side=NONE,
                maker=MAKER,
            )


# --- the tables ------------------------------------------------------------------------------


def _ask(panel: object, texts: Sequence[str]) -> list[np.ndarray]:
    payload = {"ask": "tables", "inputs": inputs_of(panel), "texts": list(texts)}
    return run_lab(PROGRAM, payload, _LIMIT)["tables"]


def tables_of(scores: Scores) -> Tables:
    if MAKER not in scores.kept:
        scores.kept[MAKER] = Tables(scores.panel, ask=_ask)
    return scores.kept[MAKER]


def formula_of(idea: object) -> str:
    return idea.body.partition("\n")[0]


def idea_table(idea: object, scores: Scores) -> pd.DataFrame:
    return tables_of(scores).of(formula_of(idea))


def table(panel: object, text: str) -> pd.DataFrame:
    """The value of a formula for `panel_test`; the lab works it out."""
    return Tables(panel, ask=_ask).of(text)
