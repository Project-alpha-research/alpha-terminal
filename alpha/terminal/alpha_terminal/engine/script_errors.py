"""What a rerun of a script on other bars can raise, for the looks that count it and go on.

One list, so that no look ends on a failure that another one counts. `owner_code` has the wider list
for code that is called directly; here their runner turns most errors into `BacktestError` first.
"""

from lse_terminal.backtest.contract import BacktestError

# The built-in kinds: their reader of trades raises them on a bar or a price it cannot read (a
# script that finds no entry on shuffled bars, or leaves no bar). SystemExit: a guard such as
# `if len(df) < 100: sys.exit()` fires when a rerun has fewer bars, and their runner
# catches only Exception.
FAILURES = (BacktestError, ValueError, TypeError, KeyError, IndexError, OverflowError, SystemExit)
