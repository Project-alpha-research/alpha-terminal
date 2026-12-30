"""The hunt as a program of its own: it ends its work alone, and a kill leaves a whole store."""

from __future__ import annotations

import os
import subprocess
import sys
import time
from pathlib import Path

import pandas as pd
import pytest
from alpha_terminal import hunt
from alpha_terminal.engine.ledger import read_rows
from alpha_terminal.engine.trials import earlier_looks
from alpha_terminal.hunt import ask, makers, work
from alpha_terminal.hunt.store import Store, hunt_folder
from alpha_terminal.markets.universe import Market
from alpha_terminal.research import bars_store
from hunt_world import no_skill, put_in_place


def tried(kind: str) -> int:
    return earlier_looks(read_rows(), f"PANEL:{kind}|1d", "another look")[0]


def test_a_program_killed_from_outside_leaves_a_store_to_go_on_from(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    """The kill of the system, which runs no line after it: in the middle of a write of ideas."""
    code = (
        "import os, signal, sys, pytest\n"
        "from pathlib import Path\n"
        f"sys.path.insert(0, {str(Path(__file__).parent / 'oracles')!r})\n"
        "from hunt_world import no_skill, put_in_place\n"
        "from alpha_terminal.hunt import work\n"
        "from alpha_terminal.hunt.store import Store\n"
        "put_in_place(pytest.MonkeyPatch(), Path(sys.argv[1]), no_skill(seed=1, markets=60))\n"
        "class Rows(list):\n"
        "    def __iter__(self):\n"
        "        yield from self[:20]\n"
        "        os.kill(os.getpid(), signal.SIGKILL)\n"
        "whole = Store.write_search\n"
        "Store.write_search = lambda self, rows: whole(self, Rows(rows))\n"
        "work.step()\n"
    )
    monkeypatch.setattr(makers, "TOSSES", 6)
    folder = tmp_path / "state"
    put_in_place(monkeypatch, folder, no_skill(seed=1, markets=60))
    hunt.start("stocks", families=["calm"])
    done = subprocess.run([sys.executable, "-c", code, str(folder)], capture_output=True, text=True)
    assert done.returncode == -9, done.stderr
    assert set(Store().ideas()["state"]) == {"waiting"}  # all of a write, or nothing
    assert Store().told == ""
    assert read_rows() == []
    work.step()
    assert Store().hunts()[0]["state"] == "done"
    assert tried("stock") == 36


def test_the_program_that_start_starts_ends_its_work_alone(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A real child: 18 funds on disk, and a caller that is gone before the work is done."""
    monkeypatch.setenv("ALPHA_TERMINAL_STATE_DIR", str(tmp_path / "state"))
    world, rows = no_skill(seed=2, days=1100, markets=18), {}
    for name in world.close:
        frame = pd.DataFrame(
            {n: getattr(world, n)[name] for n in ("open", "high", "low", "close", "volume")}
        )
        bars_store._write_bars(name, frame)
        rows[name] = {"symbol": name, "asset_class": "etf", "rows": len(frame), "last": "x"}
    bars_store._write_index(rows)
    assert Market("SPY", "etf").asset_class == makers.GROUNDS["funds"].asset_class
    programs = tmp_path / "bin"
    programs.mkdir()
    (programs / "memory_pressure").write_text("#!/bin/sh\necho 'free percentage: 90%'\n")
    (programs / "memory_pressure").chmod(0o755)
    env = {**os.environ, "PATH": f"{programs}{os.pathsep}{os.environ['PATH']}"}
    code = "from alpha_terminal import hunt; print(hunt.start('funds', families=['calm']))"
    done = subprocess.run(
        [sys.executable, "-c", code], env=env, capture_output=True, text=True, timeout=60
    )
    ideas = Store().ideas()
    signals = ideas[ideas["maker"] == "signals"]
    # No VIX file is here, so of the four switches only the two on the group are left.
    assert len(signals) == 3 * 36, done.stderr
    assert "Left out: the two switches on the VIX." in done.stdout
    assert "split by years only" in done.stdout
    for _ in range(900):  # it ends at once when it is done; a busy computer needs longer
        # The page is written last.
        if Store().hunts()[0]["state"] == "done" and (hunt_folder() / "page.html").exists():
            break
        time.sleep(0.2)
    log = (hunt_folder() / "step.log").read_text()
    assert Store().hunts()[0]["state"] == "done", log
    assert (tried("etf"), len(ideas)) == (3 * 36, 3 * 36 + 100), log
    assert "Hunt 1 on funds: 208 of 208 ideas searched" in ask.status()
    assert (hunt_folder() / "page.html").exists()
