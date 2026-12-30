"""Which market the words of an answer give a run, and whether the ledger has that run there.

Why it is built this way: with two runs on two markets both names are right somewhere, so a name is
compared with the market of the run beside it. Only plain shapes are judged: "run 1 on SPY", "SPY
(run 1)", "SPY made 4.6% in run 1", and a table with one run and one market in a row or in a
column. A clause with two markets, or one that only compares ("run 1 did better than QQQ"), says
nothing about the market of a run and is left alone.
"""

from __future__ import annotations

import re
from collections.abc import Collection, Iterator, Mapping, Sequence

from alpha_terminal.answers.direction import COMPARED
from alpha_terminal.answers.owners import (
    OWN_END,
    RUN,
    SENTENCE_END,
    numbers_of_runs,
    sentence_after,
    sentence_before,
)
from alpha_terminal.answers.parties import clause_at
from alpha_terminal.answers.tables import cell_at, table_rows
from alpha_terminal.reports.words import market_parts

_COMPARES = re.compile(
    rf"{COMPARED}|\bthan\b|\bcompared\b|\b(?:un)?like\b|\bsimilar\s+to\b", re.IGNORECASE
)
_RUN_HEAD = re.compile(r"\W*runs?(?:\s+(?:number|no\.?|#))?\W*", re.IGNORECASE)


def _name(market: str) -> str:
    return rf"(?<![\w/]){re.escape(market)}(?![\w/])"


def markets_in(text: str, markets: Collection[str]) -> set[str]:
    """The markets of the ledger that these words name."""
    return {market for market in markets if re.search(_name(market), text)}


def _in_a_list(sentence: str, market: str, markets: Collection[str]) -> bool:
    """Whether the market stands in "SPY and QQQ": such a clause is about both."""
    others = "|".join(_name(other) for other in markets if other != market)
    if not others:
        return False
    joined = r"\s*(?:,|(?:,\s*)?\b(?:and|or|against|versus|vs)\b)\s*(?:(?:on|in|for)\s+)?"
    own = _name(market)
    return bool(re.search(rf"{own}{joined}(?:{others})|(?:{others}){joined}{own}", sentence))


def _only_market(clause: str, sentence: str, markets: Collection[str]) -> str:
    """The one market that a clause is about, or "" when it is not judged."""
    named = markets_in(clause, markets)
    if len(named) != 1 or _COMPARES.search(clause):
        return ""
    (market,) = named
    return "" if _in_a_list(sentence, market, markets) else market


def _in_sentences(text: str, markets: Collection[str]) -> Iterator[tuple[int, str]]:
    for sentence in SENTENCE_END.split(text):
        for clause in re.split(rf"{OWN_END.pattern}|\|", sentence, flags=re.IGNORECASE):
            market = _only_market(clause, sentence, markets)
            if not market or len(numbers_of_runs(clause)) != 1:
                continue
            name = _name(market)
            found = re.search(
                rf"\b(?i:run)\s+(\d+)\s*(?:\s(?:is\s+|was\s+)?(?:on|for)\s+|\(\s*){name}"
                rf"|{name}\s*\(\s*(?i:run)\s+(\d+)|{name}.*?\s(?i:in)\s+(?i:run)\s+(\d+)",
                clause,
            )
            if found:
                yield int(next(filter(None, found.groups()))), market


def _in_tables(text: str, markets: Collection[str]) -> Iterator[tuple[int, str]]:
    for head, cells in table_rows(text):
        # Without a "|" at its end a line has no empty last cell.
        pairs = [(head[k] if k < len(head) else "", cell) for k, cell in enumerate(cells)]
        in_row = numbers_of_runs(" ; ".join(cells))
        in_row |= {
            int(cell) for name, cell in pairs if _RUN_HEAD.fullmatch(name) and cell.isdigit()
        }
        for name, cell in pairs:
            market = _only_market(cell, "", markets)
            runs = numbers_of_runs(name) or in_row
            # A cell with a figure is a result, and its market is read with the figure.
            if market and len(runs) == 1 and not re.search(r"\d", cell.replace(market, "")):
                yield min(runs), market


def wrong_markets(text: str, rows: Sequence[Mapping], own: Collection[str]) -> list[str]:
    """A note for each run that stands under the market of another. `own` are the markets of the
    runs that were sent; any other name has its own note."""
    markets = {market_parts(row)[0] for row in rows}
    notes = []
    for run, market in [*_in_sentences(text, markets), *_in_tables(text, markets)]:
        if not 1 <= run <= len(rows) or market not in own:
            continue
        right = market_parts(rows[run - 1])[0]
        if right != market:
            notes.append(f"{market}: run {run} is on {right}.")
    return list(dict.fromkeys(notes))


def market_of_figure(
    visible: str, scanned: str, start: int, end: int, markets: Collection[str]
) -> str:
    """The market that the clause of a number names without a run, or ""."""
    _, words = clause_at(visible, scanned, start, end)
    if RUN.search(words):
        return ""
    around = f"{sentence_before(visible, start)}#{sentence_after(visible, end)}"
    return _only_market(words, "" if cell_at(visible, start) else around, markets)
