"""Lab program: breed formulas, make random ones, and work formulas out, for the edge hunt.

It is started by `alpha_terminal.lab.run_lab("hunt_formulas", ...)`. The formula language and the
genetic search are AlphaGen's and gplearn's, copied unchanged from FactorBench (`vendor/SOURCE.md`).
gplearn breeds the text of a formula, and AlphaGen works that text out on a table of days by
markets. This file only feeds them and carries the state between two calls.

One call breeds one generation: `run_lab` answers at the end only, so a longer call would lose more
when it is killed. The state goes out as plain lists: each program as its nodes, its score, and
`cache`, the score of every different formula so far (None for one that has none).

What is ours, and why:
- The inputs hold no price level. Our prices are divided by later splits, so a level knows them.
  `Feature` takes any list of names, so `inputs_of` makes one and the copied files stay as they are.
- The score is the mean rank correlation with the return from the next open to the open `horizon`
  days later, because an order goes in at the next open.
- `BACK` empty days stand before the first real one. So a formula has a value from the first day on
  which it knows all it needs, and one that looks further back than `BACK` has no score.

No tree model may be loaded in this program: torch and LightGBM bring two copies of one library.
"""

from __future__ import annotations

import sys
from enum import IntEnum
from pathlib import Path

import numpy as np
import pandas as pd
import torch

sys.path.insert(0, str(Path(__file__).resolve().parent / "vendor"))

import alphagen_qlib.stock_data as stock_data
from alphagen.data.expression import Expression, Operators, OutOfDataRangeError
from alphagen.data.parser import ExpressionParser, ExpressionParsingError
from alphagen_generic.operators import funcs as OPERATORS
from alphagen_qlib.calculator import QLibStockDataCalculator
from gplearn._program import _Program
from gplearn.fitness import make_fitness
from gplearn.functions import make_function
from gplearn.genetic import SymbolicRegressor
from lab_io import ProgramError, serve

BACK = 250
MOST_BRACKETS = 20  # of the original driver: it bounds the length of a formula
# Of the original driver: the part of the days on which a formula has to tell markets apart.
LIVE_DAYS = 0.95
CONSTANTS = (-1.0, 0.5, 2.0)
UNFIT = -1.0
# The shares of each kind of child, and the 20 formulas of which the best one is a parent, are
# gplearn's own defaults. The driver lets 600 of 1,000 stand for one parent: with our 200 formulas a
# generation the same few become all parents, and in trials with a planted formula that search found
# less. The first depth and the share of the days are the driver's.
SETTINGS = {
    "init_depth": (2, 6),
    "stopping_criteria": 1.0,
    "tournament_size": 20,
    "p_crossover": 0.9,
    "p_subtree_mutation": 0.01,
    "p_hoist_mutation": 0.01,
    "p_point_mutation": 0.01,
    "p_point_replace": 0.05,
    "max_samples": 0.9,
    "parsimony_coefficient": 0.0,
    "const_range": None,
    "n_jobs": 1,
    "low_memory": True,
}
stock_data._QLIB_INITIALIZED = True  # the tables come from us; Qlib is never started


class _Given(Expression):
    """A table that is there already, in the place of a formula."""

    def __init__(self, table: np.ndarray) -> None:
        self.table = torch.tensor(table, dtype=torch.float)

    def evaluate(self, data: object, period: slice = slice(0, 1)) -> torch.Tensor:
        return self.table

    @property
    def is_featured(self) -> bool:
        return True


class Bars:
    """The inputs of one part, and the formulas that can be worked out on them."""

    def __init__(self, inputs: dict[str, np.ndarray]) -> None:
        self.names = list(inputs)
        listed = IntEnum("Inputs", {name.upper(): at for at, name in enumerate(self.names)})
        values = np.stack([np.asarray(table, dtype=np.float64) for table in inputs.values()], 1)
        values = np.concatenate([np.full((BACK, *values.shape[1:]), np.nan), values])
        self.days = len(values) - BACK
        table = torch.tensor(values, dtype=torch.float)
        markets = pd.RangeIndex(values.shape[2])
        self.data = stock_data.StockData(
            instrument="ours",
            start_time="",
            end_time="",
            max_backtrack_days=BACK,
            max_future_days=0,
            features=list(listed),
            device=torch.device("cpu"),
            preloaded_data=(table, pd.RangeIndex(len(values)), markets),
        )
        self._parser = ExpressionParser(Operators)
        self._parser._features = dict(zip(self.names, listed, strict=True))

    def formula(self, text: str) -> Expression:
        return self._parser.parse(text)

    def values(self, text: str) -> torch.Tensor:
        found = self.formula(text).evaluate(self.data)
        return torch.where(torch.isfinite(found), found, torch.nan)


def tells_apart(value: torch.Tensor) -> bool:
    """Whether the formula has more than one value on nearly all days (`_live_day_fraction` there).

    The spread is held beside the size of the day's own values: a formula that is always zero picks
    up some noise of the sums, and a yes or no has only two values and is no fault.
    """
    value = value[min(BACK, len(value) // 2) :]
    there = torch.isfinite(value)
    high = torch.where(there, value, -torch.inf).max(dim=1).values
    low = torch.where(there, value, torch.inf).min(dim=1).values
    size = torch.where(there, value.abs(), 0.0).sum(dim=1) / there.sum(dim=1).clamp(min=1)
    alive = (there.sum(dim=1) >= 3) & (high - low > 1e-9 * size.clamp(min=1e-30))
    return float(alive.float().mean()) >= LIVE_DAYS


def target_of(open_: np.ndarray, horizon: int) -> np.ndarray:
    """The return from the next open to the open `horizon` days later; empty where it is unknown."""
    found = np.full(open_.shape, np.nan)
    found[: -horizon - 1] = open_[horizon + 1 :] / open_[1:-horizon] - 1
    return found


class Scorer:
    """The score of a formula's text, each worked out once."""

    def __init__(self, bars: Bars, open_: np.ndarray, horizon: int, cache: dict) -> None:
        if len(open_) <= horizon + 1:
            raise ProgramError(f"{len(open_)} days are too few for a return over {horizon} days.")
        self.bars, self.cache = bars, cache
        self.calculator = QLibStockDataCalculator(bars.data, _Given(target_of(open_, horizon)))

    def __call__(self, text: str) -> float:
        if text.count("(") + text.count(")") > MOST_BRACKETS:
            return UNFIT
        if text not in self.cache:
            self.cache[text] = self._score(text)
        score = self.cache[text]
        return UNFIT if score is None else score

    def _score(self, text: str) -> float | None:
        try:
            formula = self.bars.formula(text)
            if not tells_apart(formula.evaluate(self.bars.data)):
                return None
            score = self.calculator.calc_single_rIC_ret(formula)
        except (OutOfDataRangeError, ExpressionParsingError, RuntimeError):
            return None
        return score if np.isfinite(score) else None


def _search(scorer: Scorer, names: list[str], size: int, generations: int, seed: int):
    def fitness(y_true: object, y_pred: np.ndarray, sample_weight: object) -> float:
        # gplearn first tries a fitness on two plain numbers.
        return scorer(str(y_pred[0])) if isinstance(y_pred[0], str) else UNFIT

    metric = make_fitness(function=fitness, greater_is_better=True)
    functions = [make_function(**one._asdict()) for one in OPERATORS]
    search = SymbolicRegressor(
        population_size=size,
        generations=generations,
        random_state=seed,
        function_set=functions,
        metric=metric,
        warm_start=True,
        **SETTINGS,
    )
    terminals = [*names, *(f"Constant({value})" for value in CONSTANTS)]
    return search, functions, np.array([terminals]), np.array([[1]])


def _put_back(search: SymbolicRegressor, functions: list, state: dict, inputs: int) -> None:
    """The programs of the last generation, as gplearn left them when it made them."""
    arities: dict[int, list] = {}
    for function in functions:
        arities.setdefault(function.arity, []).append(function)
    population = []
    for nodes, score in zip(state["programs"], state["fitness"], strict=True):
        program = _Program(
            function_set=functions,
            arities=arities,
            init_depth=SETTINGS["init_depth"],
            init_method=search.init_method,
            n_features=inputs,
            const_range=None,
            metric=search.metric,
            p_point_replace=SETTINGS["p_point_replace"],
            parsimony_coefficient=0.0,
            random_state=None,
            program=[functions[-1 - node] if node < 0 else node for node in nodes],
        )
        program.raw_fitness_ = program.fitness_ = score
        population.append(program)
    search._programs = [None] * (state["generation"] - 1) + [population]
    names = ("generation", "average_length", "average_fitness", "best_length", "best_fitness")
    search.run_details_ = {name: [] for name in (*names, "best_oob_fitness", "generation_time")}


def breed(request: dict) -> dict:
    """One more generation. A function is written as a number below zero, an input as its place."""
    bars, state = Bars(request["inputs"]), request.get("state")
    cache = dict(state["cache"]) if state else {}
    scorer = Scorer(bars, np.asarray(request["open"]), int(request["horizon"]), cache)
    done = state["generation"] if state else 0
    search, functions, x, y = _search(
        scorer, bars.names, int(request["size"]), done + 1, int(request["seed"])
    )
    if state:
        _put_back(search, functions, state, x.shape[1])
    with torch.no_grad():
        search.fit(x, y)
    place = {id(function): at for at, function in enumerate(functions)}
    population = search._programs[-1]
    return {
        "generation": done + 1,
        "programs": [
            [int(node) if id(node) not in place else -1 - place[id(node)] for node in one.program]
            for one in population
        ],
        "fitness": [float(one.raw_fitness_) for one in population],
        "cache": cache,
    }


def tables(request: dict) -> dict:
    """The value of each text on each day and market."""
    bars = Bars(request["inputs"])
    with torch.no_grad():
        found = [bars.values(text).numpy() for text in request["texts"]]
    return {"tables": found}


def main(request: dict) -> dict:
    # Two threads, so that a night's work leaves the computer to its owner.
    torch.set_num_threads(int(request.get("threads", 2)))
    return {"breed": breed, "tables": tables}[request["ask"]](request)


if __name__ == "__main__":
    serve(main)
