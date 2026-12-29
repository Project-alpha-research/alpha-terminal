"""What the caller of `run_idea` asked for: whether it can be run, and the call to ask it again.

Why it is built this way: a way to run an idea that cannot use a setting says so in one sentence
before anything is read, and a hint must name the call the user made, `run_idea`, because the tool
that ran underneath is never seen.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import dataclass

from alpha_terminal.ideas.library import Record, Run
from alpha_terminal.setup_lab.load import MyData, not_asked, which_files, written


@dataclass(frozen=True)
class Asked:
    """What the caller of `run_idea` named; `many` is true for a list of markets."""

    markets: list[str]
    many: bool
    version: int | float | str | None
    params: Mapping | None
    seconds: float
    since: str | None  # a day; the bars then come from the long files
    group: str | None
    my_data: MyData = False

    def again(self, id: str, names: Sequence[str]) -> str:
        """The same call on these files of My Data."""
        # A list gives the short table, one market the full text: the hint keeps what was asked.
        one = not self.many and len(names) == 1
        parts = [written(id), f"symbol={written(names[0] if one else list(names))}"]
        if self.version is not None:
            parts.append(f"version={written(self.version)}")
        if self.params:
            parts.append(f"params={dict(self.params)!r}")
        return f"run_idea({', '.join(parts)}, my_data=True)"


def _my_data_not_possible(run: Run, asked: Asked) -> str:
    if asked.since:
        return "since= reads the long files of this computer, so my_data= has no use. Drop one."
    if asked.group:
        return "group= reads the bars library, so my_data= has no use. Drop one."
    if run.run_with == "panel_test":
        return "This idea ranks many markets and reads the bars library, so it takes no my_data=."
    markets = asked.markets or (run.markets if run.run_with == "sweep" else run.markets[:1])
    if markets:
        return not_asked(asked.my_data, markets)
    return which_files("symbol") if asked.my_data is True else ""


def not_possible(run: Run, asked: Asked) -> str:
    """A sentence when the idea cannot be run in the way that was asked, else nothing."""
    if asked.since and asked.group:
        return "since= reads the long files and group= the bars library. Use one of them."
    if asked.group and run.run_with != "setup_lab":
        return "This idea is not a setup, and group= works for setups only."
    if asked.params and run.run_with != "sweep":
        return "This idea takes no settings. Only an idea that sweep runs takes params."
    if asked.my_data and (said := _my_data_not_possible(run, asked)):
        return said
    if asked.version is None or asked.version in run.versions:
        return ""
    if not run.versions:
        return "This idea has no versions, so ask for it without one."
    listed = ", ".join(map(str, run.versions))
    return f"This idea has no version {asked.version}. Its versions are: {listed}."


def no_market(record: Record) -> str:
    return f'This idea names no market. Name one: run_idea("{record.id}", symbol="SPY").'
