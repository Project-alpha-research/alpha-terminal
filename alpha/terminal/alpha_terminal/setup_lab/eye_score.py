"""How the owner's eye did in the blind test, beside a coin and four simple rules on the same pairs.

Why it is built this way: the outcomes stay hidden until the last answer, because a score on the way
would teach the owner during the test, and a test that ends when the score looks good says nothing.
Everything comes from the key file and no bars are read, so the score is about exactly the pairs he
saw. The first score is the first look at the outcomes: it writes one ledger row, and the key file
keeps the run number, so that asking again is not another try.
"""

from __future__ import annotations

import hashlib
from collections.abc import Sequence

import numpy as np
from scipy.stats import binomtest

from alpha_terminal.engine.clean import contracts_note
from alpha_terminal.engine.split import last_third
from alpha_terminal.setup_lab.eye import all_tests, answered, changing, tests_named
from alpha_terminal.setup_lab.eye_check import lookahead_line
from alpha_terminal.setup_lab.report import percent
from alpha_terminal.setup_lab.study import part, record
from alpha_terminal.text import Reading, cut, day, table
from alpha_validation.proportion import wilson_interval

KIND = "eye_test"
RULE_WORDS = {
    "fall_20": "bigger fall over 20 bars",
    "rise_60": "bigger rise over 60 bars",
    "volatility_20": "higher volatility over 20 bars",
    "range_1": "wider last bar",
}
SHOWN_NAMES = 10
_SIDES = {"L": ("left", "right"), "R": ("right", "left")}


def _coin(right: int, pairs: int) -> float:
    """The chance that a coin gets `right` or more of the pairs right."""
    return float(binomtest(right, pairs, 0.5, alternative="greater").pvalue)


def _chance_count(pairs: int) -> int | None:
    """The smallest count a coin reaches 5 times in 100 or less; None when there is no such one."""
    return next((k for k in range(pairs + 1) if _coin(k, pairs) <= 0.05), None)


def _is_right(pair: dict, side: str) -> bool:
    picked, other = _SIDES[side]
    return pair[picked]["return"] > pair[other]["return"]


def _means(charts: Sequence[dict]) -> dict:
    return part(np.array([chart["return"] for chart in charts]))


def _split(picks: list[dict], others: list[dict]) -> dict:
    """The split reading: the last third of the time between the first match and the last one."""
    days = [chart["ts"] for chart in (*picks, *others)]
    edge = last_third(min(days), max(days))
    both = {"picks": picks, "others": others}
    return {
        "from": edge,
        "earlier": {k: _means([c for c in v if c["ts"] < edge]) for k, v in both.items()},
        "recent": {k: _means([c for c in v if c["ts"] >= edge]) for k, v in both.items()},
    }


def _figures(key: dict) -> dict:
    pairs = [pair for pair in key["pairs"] if pair["answer"] is not None]
    hits = [_is_right(pair, pair["answer"]) for pair in pairs]
    picks, others = ([p[_SIDES[p["answer"]][i]] for p in pairs] for i in (0, 1))
    n, right, half = len(pairs), sum(hits), len(pairs) // 2
    found = wilson_interval(right, n)
    return {
        "answered": n,
        "pairs": len(key["pairs"]),
        "right": right,
        "share": right / n,
        "range": (found.lower, found.upper),
        "coin": _coin(right, n),
        "chance_count": _chance_count(n),
        "picks": _means(picks),
        "others": _means(others),
        "rules": {rule: sum(_is_right(p, p["rules"][rule]) for p in pairs) for rule in RULE_WORDS},
        "halves": [(sum(hits[:half]), half), (sum(hits[half:]), n - half)],
        "split": _split(picks, others),
    }


def _record(test_id: str, key: dict, figures: dict) -> list[str]:
    """Write the ledger row, keep its number in the key, and give what the ledger said."""
    days = [pair[side]["ts"] for pair in key["pairs"] for side in ("left", "right")]
    data = {
        "symbol": "library",
        "bars_from": min(days),
        "bars_to": max(days),
        "bar_count": None,  # the key file does not hold it, nor the warmup
        "warmup": None,
        "seed": key["seed"],
        "commission_pct": key["commission_pct"],
        "commission_from": "default",
        "notes": [],
    }
    options = {k: key[k] for k in ("name", "group", "horizon")} | {"pairs": figures["answered"]}
    look = hashlib.sha256(f"{KIND}|{test_id}".encode()).hexdigest()
    seen = key.get("lookahead")  # a key file of before the check has none
    counts = seen and (seen["checked"], seen["flagged"])
    record(KIND, data, 1 + len(RULE_WORDS), options, look, lookahead=counts)
    key["run"] = data["run_id"]  # 0 when it could not be written: scored, and still to record
    return data["notes"]


def _often(chance: float) -> str:
    if chance < 0.001:
        return "less than once in 1,000 times"
    if chance < 0.01:
        return f"about {chance * 1000:.0f} times in 1,000"
    return f"about {chance * 100:.0f} times in 100"


def _coin_lines(data: dict) -> tuple[str, str]:
    n, count = data["answered"], data["chance_count"]
    if data["right"]:
        own = f"A coin does at least as well {_often(data['coin'])}."
    else:
        own = "A coin always does at least as well."
    pairs = f"With {n} pair{'' if n == 1 else 's'}"
    if count is None:
        return own, (
            f"{pairs}, even all right comes to a coin more than 5 times in 100, so no count "
            "is rare for a coin."
        )
    return own, f"{pairs}, a coin gets {count} or more right {_often(_coin(count, n))}."


def _halves_line(halves: list[tuple[int, int]]) -> str:
    (first, first_n), (second, second_n) = halves
    if not first_n:
        return "One answer has no two halves."
    return (
        f"First half of the answers: {first} of {first_n} right; "
        f"second half: {second} of {second_n} right."
    )


def _split_line(split: dict) -> str:
    earlier, recent = (
        f"your picks {percent(split[k]['picks']['mean'])} (n={split[k]['picks']['n']}), "
        f"the others {percent(split[k]['others']['mean'])} (n={split[k]['others']['n']})"
        for k in ("earlier", "recent")
    )
    return f"Matches before {day(split['from'])}: {earlier}. From then on: {recent}."


def _text(key: dict, data: dict, notes: list[str]) -> str:
    n, pct = data["answered"], key["commission_pct"]
    low, high = data["range"]
    own_coin, chance = _coin_lines(data)
    costs = "after costs" if pct > 0 else "not after costs"
    rules = [[RULE_WORDS[rule], str(count)] for rule, count in data["rules"].items()]
    pairs = [pair for pair in key["pairs"] if pair["answer"] is not None]
    contracts = contracts_note(pair[side]["symbol"] for pair in pairs for side in ("left", "right"))
    lines = [
        f'Eye test "{cut(key["name"], 80)}" ({key["group"]}): {n} of {data["pairs"]} pairs '
        f"answered; returns over {key['horizon']} bars after the match.",
        *notes,
        *lookahead_line(key),
        f"You picked the chart with the higher return {data['right']} times out of {n}: "
        f"{data['share']:.1%} (95% range {low:.1%} to {high:.1%}).",
        own_coin,
        chance,
        f"Mean return {costs} (commission {pct:.2f}% a side): your picks "
        f"{percent(data['picks']['mean'])}, the other charts {percent(data['others']['mean'])}.",
        f"Four simple rules on the same pairs, right out of {n}:",
        table(rules),
        "If a simple rule does as well as you, your eye may be using that rule.",
        _halves_line(data["halves"]),
        _split_line(data["split"]),
        "Matches on the same days move together, so the true range is somewhat wider.",
        "Survivors only; daily bars are UTC days with extended hours.",
        *([contracts] if contracts else []),
        f"Earlier tests with this name that were scored: {data['earlier_scored']}.",
    ]
    if key["run"]:
        lines.append(f"Recorded as run {key['run']}: 5 tries, your eye and the four rules.")
    return "\n".join(lines)


def _unknown(name: str) -> str:
    said = f'There is no eye test named "{cut(name, 80)}"'
    # One name counts once, as its newest test writes it.
    names: dict[str, str] = {}
    for _, key in reversed(all_tests()):
        names.setdefault(key["name"].casefold(), key["name"])
    if not names:
        return f"{said}; make one with eye_test."
    listed = ", ".join(f'"{cut(one, 80)}"' for one in list(names.values())[:SHOWN_NAMES])
    return f"{said}. There are: {listed}."


def eye_score(name: str, *, stop: bool = False) -> Reading:
    """How the owner's picks did in the newest eye test with this name.

    For the request "How did my eye do on the pullback charts?":
    `from alpha_terminal.setup_lab import eye_score; print(eye_score("pullback"))`. The score comes
    after the last answer; capitals in the name do not count. `stop=True` ends the
    test now and scores the pairs answered so far.
    """
    name = " ".join(name.split())
    tests = tests_named(name)
    if not tests:
        return Reading(_unknown(name), {})
    test_id = tests[-1][0]
    # Held to the end, so that no answer comes in between and two calls write one row.
    with changing(test_id) as key:
        done, count = answered(key), len(key["pairs"])
        progress = {"answered": done, "pairs": count}
        if not done:
            made = cut(key["name"], 80)
            said = f'No pair of the eye test "{made}" is answered yet; pick on its page.'
            return Reading(said, progress)
        if done < count and not (stop or key.get("stopped")):
            return Reading(
                f"{done} of {count} answered. The score comes after the last pair. "
                "Send stop=True to end now.",
                progress,
            )
        if done < count:
            key["stopped"] = True
        data = _figures(key)
        data["earlier_scored"] = sum("run" in earlier for _, earlier in tests[:-1])
        notes = [] if key.get("run") else _record(test_id, key, data)
        data["run_id"] = key["run"]
        return Reading(_text(key, data, notes), data)
