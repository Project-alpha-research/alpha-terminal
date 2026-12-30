"""What the words around a number call it: a Sharpe, a win rate, a number of losing trades.

Why it is built this way: a right figure under a wrong name is a wrong answer, so each number gets
the topic its words give it. A unit right after the number speaks first, then the nearest name
before it. The names of the trade figures are read more narrowly than the older ones: such a name
belongs to the first number after it only, because a name read too widely makes a false note. The
commission is read like them. A number in words is found here too: it cannot be compared.
"""

from __future__ import annotations

import re

from alpha_terminal.answers.owners import sentence_before
from alpha_terminal.answers.trades import TRADE_TOPICS

# What an amount of money can never be.
_NO_MONEY = (
    *("sharpe", "deflated", "fall", "factor", "return", "winrate"),
    *("trades", "peryear", "tries", "bars"),
)
NUMBER_WORD = (
    r"(?:one|two|three|four|five|six|seven|eight|nine|ten|eleven|twelve|thirteen|fourteen|fifteen|"
    r"sixteen|seventeen|eighteen|nineteen|twenty|thirty|forty|fifty|sixty|seventy|eighty|ninety|"
    r"hundred|thousand|million)"
)
# "One trade at a time", "two trades a year" and "two trades in ten" are ordinary language.
SPELLED = re.compile(
    rf"\b(?!one\s+trade\b){NUMBER_WORD}(?:[\s-]+(?:and[\s-]+)?{NUMBER_WORD})*"
    r"(?=\s+(?:trades?|tries|percent)\b)"
    rf"(?!\s+trades\s+(?:a\s+(?:year|month)|(?:in|out\s+of)\s+(?:\d{{1,3}}|{NUMBER_WORD}))\b)",
    re.IGNORECASE,
)
EXPOSURE = "exposure"  # a name without a fact: the ledger does not keep the time in the market
_AFTER = (
    (r"\s*trades?\s+(?:a|per|each|every)\s+year\b", "peryear"),
    (r"\s*trades?\b", "trades"),
    (r"\s*(?:tries|trials)\b", "tries"),
    (r"\s*bars\b", "bars"),
    (r"\s*(?:a side|(?:in )?commission)\b", "commission"),
    (r"\s*a year\b(?!,? after)", "return"),
)
_BIGGEST = r"(?:largest|biggest|greatest|worst|best)\s+(?:single\s+)?"
_ONE_WIN = r"(?:win\b|winner\b|winning trade\b)"
_ONE_LOSS = r"(?:loss\b|loser\b|losing trade\b)"
_COUNT = r"(?:\s*[|:]|\s+(?:was|were|is|are)\b)"
_BEFORE = (
    (r"deflated sharpe", "deflated"),
    (r"sharpe", "sharpe"),
    (r"worst fall|drawdown|deepest fall", "fall"),
    (r"profit factor", "factor"),
    (r"net profit", "profit"),
    (r"returns?\b", "return"),
    (r"commission", "commission"),
    (r"\bwin(?:ning)?[ -]rate\b", "winrate"),
    (r"\baverage trade\b", "avgtrade"),
    (rf"\baverage {_ONE_WIN}", "avgwin"),
    (rf"\baverage {_ONE_LOSS}", "avgloss"),
    (rf"\b{_BIGGEST}{_ONE_WIN}", "maxwin"),
    (rf"\b{_BIGGEST}{_ONE_LOSS}", "maxloss"),
    (r"\b(?:wins|winning trades) in a row\b|\bwinning streak\b|\brun of wins\b", "winstreak"),
    (r"\b(?:losses|losing trades) in a row\b|\blosing streak\b|\brun of losses\b", "losestreak"),
    # "Profit factor (gross profit divided by gross loss)" explains the factor.
    (r"\bgross profit\b(?! (?:divided by|over)\b)", "grossprofit"),
    (r"(?<!divided by )(?<!over )\bgross loss\b", "grossloss"),
    # In a table and in "Trades: 42" the count stands after its name.
    (rf"\bwinning trades{_COUNT}", "winners"),
    (rf"\blosing trades{_COUNT}", "losers"),
    (r"\btrades\s*[|:]", "trades"),
    # "Fewer trades (41 against 57)", but not "15 more trades (Sharpe 0.84)".
    (r"(?<!\d )\b(?:more|fewer)\s+trades\s*\((?=[^)]*$)", "trades"),
    (r"\btries\s*[|:]", "tries"),
    # "The profit of $6,148" ends an earlier name and gives none. It stands last: "net profit" and
    # "gross profit" win.
    (r"\bprofit(?=\s+of(?:\s+(?:about|around|nearly|almost|only|some))?\s*$)", ""),
)
# "$3,120 in commission": the word belongs to the amount before it.
_PAID_IN = re.compile(r"\d\s+in\s+$", re.IGNORECASE)
_JOINED = re.compile(r"[\s,/&]*(?:and|or)?\s*(?:the\s+)?", re.IGNORECASE)
# Read on the words before and after a number with "#" in its place.
_WON = r"\b(?:won|made money|made a profit)"
_LOST = r"\b(?:lost|lost money)"
_ABOUT = r"(?:\s+(?:on|in|only|just|about|all|(?:no\s+)?more\s+than|at\s+most|up\s+to))*"
_NOT_OF = r"(?<!\bof )(?<!\bof the )(?<!\bof its )"
_CLAUSE_END = r"(?=\s*(?:[,.;)]|and\b|$))"
_OF = r"of\s+(?:\w+\s+)?(?:\d+\s+)?trades?\b"
_TRADE_COUNTS = tuple(
    (re.compile(pattern, re.IGNORECASE), topic)
    for did, adjective, noun, count, streak in (
        (_WON, "winning", "(?:wins|winners)", "winners", "winstreak"),
        (_LOST, "losing", "(?:losses|losers)", "losers", "losestreak"),
    )
    for pattern, topic in (
        (rf"#\s*(?:{adjective} trades|trades {did}|{noun}) in a row\b", streak),
        (rf"#\s*(?:consecutive|straight) (?:{adjective} trades|{noun})\b", streak),
        (rf"{did}{_ABOUT}\s+#\s*(?:trades?\s+)?in a row\b", streak),
        (rf"#\s*(?:{adjective} trades?|{noun})\b", count),
        (rf"{did}{_ABOUT}\s+#\s*(?:trades?\b|{_OF})", count),
        (rf"#\s*{_OF}\s+{did}\b", count),
        # Not "72% of the 46 trades won", and not "7 trades lost 40 in total".
        (rf"{_NOT_OF}#\s*(?:trades? )?{did}{_CLAUSE_END}", count),
    )
)
# "The longest losing streak was 3 trades": the name wins over the word after the number.
_STREAK_IS = re.compile(
    rf"(?:\b(?:was|is|of|lasted|came\s+to){_ABOUT}|[|:]|\bstreak)\s*$", re.IGNORECASE
)
_STREAK_OF = re.compile(r"\s*(?:trades?|loss(?:es)?|wins?)\b", re.IGNORECASE)
# "The highest Sharpe of the 20." But "it won 3 out of 7" counts trades.
_OF_THE_TRIES = re.compile(rf"\b(?:of the|out of)\s+#{_CLAUSE_END}", re.IGNORECASE)
_TELLS_TRADES = re.compile(r"\b(?:trades?|won|lost|wins|losses|winners|losers)\b", re.IGNORECASE)
_IN_MARKET = re.compile(
    r"\bin the market\b[^\d.]{0,20}#\s*of the time\b"
    r"|\b(?:time in the market|exposure)\b[^\d.]{0,20}#"
    r"|#\s*(?:of the time in the market|time in the market|exposure)\b",
    re.IGNORECASE,
)
_OTHER_UNIT = re.compile(
    r"\s*(?:(?:points?\s+)?(?:an?|per|each|every)\s+(?:month|day|week|quarter|hour|bar|trade)\b"
    r"|(?:monthly|daily|weekly|quarterly)\b)",
    re.IGNORECASE,
)


def has_other_unit(text: str, end: int) -> bool:
    """The number has another unit of time, as in "2.6% a month", so it is no return a year."""
    return bool(_OTHER_UNIT.match(text, end))


def counts_tries(text: str, start: int, end: int) -> bool:
    """The number ends a clause after "of the" or "out of", as in "the best of the 20"."""
    before, after = sentence_before(text, start), text[end:].partition("\n")[0]
    if not text[start:end].isdigit() or _TELLS_TRADES.search(before):
        return False
    return bool(_OF_THE_TRIES.search(f"{before}#{after}"))


def _trade_count(around: str, percent: bool) -> str:
    """The count of winning or losing trades, or of a streak, that these words name."""
    for pattern, topic in _TRADE_COUNTS:
        if pattern.search(around):
            return "winrate" if percent and topic == "winners" else topic
    return ""


def _name_before(before: str, percent: bool) -> str:
    """The nearest name before the number, or "" when it is too far or belongs to another."""
    found = [
        (match.end(), -order, match.start(), topic)
        for order, (pattern, topic) in enumerate(_BEFORE)
        for match in re.finditer(pattern, before, re.IGNORECASE)
    ]
    if not found:
        return ""
    end, _, start, topic = max(found)
    # The word belongs to the nearest number after it; "Sharpe 0.84 to 1.20" and a list share it.
    between = before[end:]
    if len(re.findall(r"[a-z]{4,}", between, re.IGNORECASE)) > 4:
        return ""
    used = re.search(r"\d", between) and "|" not in between
    if topic == "commission" and (used or _PAID_IN.search(before[:start])):
        return ""
    if topic in TRADE_TOPICS:
        # The stored trade figures are money, so "the largest loss was 18%" is no such figure.
        if percent and topic != "winrate" or used:
            return ""
        # "The average win and the average loss were 53 and 30": the first is not the nearest.
        if any(_JOINED.fullmatch(before[other[0] : start]) for other in found if other[0] <= start):
            return ""
    return topic


def topic_of(text: str, start: int, end: int, written: str, money: bool = False) -> str:
    """The topic the words give this number, or "" when they give none. `money`: a "$" stands
    before it, so a name such as "worst fall" belongs to an earlier number."""
    topic = _topic_in_words(text, start, end, written)
    return "" if money and topic in _NO_MONEY else topic


def _topic_in_words(text: str, start: int, end: int, written: str) -> str:
    before, after = sentence_before(text, start)[-60:], text[end:]
    percent = written.endswith("%")
    around = f"{before}#{after[:60].partition(chr(10))[0]}"
    # Without a percent sign it may be a setting of the script.
    if percent and _IN_MARKET.search(around):
        return EXPOSURE
    if _STREAK_IS.search(before) and _STREAK_OF.match(after):
        name = _name_before(before, percent)
        if name in ("winstreak", "losestreak"):
            return name
    if count := _trade_count(around, percent):
        return count
    if counts_tries(text, start, end):
        return "tries"
    for pattern, topic in _AFTER:
        # "Sharpe 0.84 a year" is a Sharpe: only a percentage is a return a year.
        if topic == "return" and not percent:
            continue
        if re.match(pattern, after, re.IGNORECASE):
            return topic
    return _name_before(before, percent)
