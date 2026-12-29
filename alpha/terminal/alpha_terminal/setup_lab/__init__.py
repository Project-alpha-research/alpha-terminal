"""Setup Lab: what happened after a setup on one market, beside random dates on the same market.

`scan_setup` asks the bars library which markets show the setup now, and `setup_many` pools what
happened after it on all of them, each class of market apart, or on all coins with those that left;
both leave out the small stocks, which are read once a week. `trade_setup` trades the setup with a
stop, a target and a time limit. `when_it_works` reads the matches of one market over fixed slices,
each beside ordinary dates of the same slice, and `compare_setup` puts five fair comparisons beside
one setup. `event_days` reads what the market did around scheduled releases such as Fed days, or
after a company's own earnings reports or purchases by its insiders, and `show_setup` draws the
matches as small charts on a Notebook page. `when_trades` asks of a recorded run what was different
at entry when its trades won or lost. `confirm_setup` comes before all of them: it shows what a rule
of named conditions marks and just misses, with the outcome hidden. `answer_setup` keeps the owner's
yes and no to those pictures. `take_apart` removes the parts of such a rule one at a time, to show
which of them do any work. `eye_test` shows pairs of charts of a setup without name or date, and the
owner picks the better one; `eye_score` says how those picks did beside a coin and four simple
rules. `candle_table` tests 18 common candles as one family, corrected for their number.
"""

from __future__ import annotations

from alpha_terminal.setup_lab.apart import take_apart
from alpha_terminal.setup_lab.candle_table import candle_table
from alpha_terminal.setup_lab.compare import compare_setup
from alpha_terminal.setup_lab.confirm import confirm_setup
from alpha_terminal.setup_lab.confirm_answers import answer_setup
from alpha_terminal.setup_lab.events import event_days
from alpha_terminal.setup_lab.eye import eye_test
from alpha_terminal.setup_lab.eye_score import eye_score
from alpha_terminal.setup_lab.load import SetupLabError, load_bars
from alpha_terminal.setup_lab.many import setup_many
from alpha_terminal.setup_lab.pictures import show_setup
from alpha_terminal.setup_lab.scan import scan_setup
from alpha_terminal.setup_lab.study import SetupLabResult, setup_lab
from alpha_terminal.setup_lab.trade import trade_setup
from alpha_terminal.setup_lab.when import when_it_works
from alpha_terminal.setup_lab.when_trades import when_trades

__all__ = [
    "SetupLabError",
    "SetupLabResult",
    "answer_setup",
    "candle_table",
    "compare_setup",
    "confirm_setup",
    "event_days",
    "eye_score",
    "eye_test",
    "load_bars",
    "scan_setup",
    "setup_lab",
    "setup_many",
    "show_setup",
    "take_apart",
    "trade_setup",
    "when_it_works",
    "when_trades",
]
