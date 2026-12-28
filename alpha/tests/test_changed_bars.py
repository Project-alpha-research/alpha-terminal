"""Changed closes are found; new days, lost days and splits are not changes."""

from __future__ import annotations

import pandas as pd
from alpha_terminal.engine.changed_bars import ChangedBars, changed_closes


def test_the_same_bars_have_no_change(walk400: pd.DataFrame) -> None:
    assert changed_closes(walk400, walk400) == ChangedBars(400, ())
    # The first 5 days are gone and the last 10 are new.
    assert changed_closes(walk400.iloc[:390], walk400.iloc[5:]) == ChangedBars(385, ())


def test_a_corrected_close_is_named_by_its_day(walk400: pd.DataFrame) -> None:
    new = walk400.copy()
    new.loc[[7, 200], "close"] *= 1.01
    day = walk400["ts"]
    assert changed_closes(walk400, new).changed == (day[7], day[200])
    assert changed_closes(walk400, new, tolerance=0.02).changed == ()


def test_a_split_is_not_a_change(walk400: pd.DataFrame) -> None:
    after = walk400.copy()
    after["close"] /= 2  # the split came after both copies ended
    assert changed_closes(walk400, after).changed == ()
    inside = walk400.copy()
    inside.loc[:299, "close"] /= 2  # it came on day 300, and the old copy was not adjusted yet
    assert changed_closes(walk400, inside).changed == ()
    inside.loc[50, "close"] *= 1.01
    assert changed_closes(walk400, inside).changed == (walk400["ts"][50],)


def test_two_markets_without_a_common_day(walk400: pd.DataFrame) -> None:
    later = walk400.assign(ts=walk400["ts"] + 400 * 86400)
    assert changed_closes(walk400, later) == ChangedBars(0, ())
