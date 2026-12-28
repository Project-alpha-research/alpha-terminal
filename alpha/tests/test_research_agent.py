"""The research agent without RD-Agent: jobs, restarts, caps, words. No network, key or worker.

The worker and the gateway are small stand-in scripts, so the real supervisor starts, watches and
ends real processes. What RD-Agent itself does is proven by hand (`workers/rdagent/README.md`).
"""

from __future__ import annotations

import json
import os
import signal
import subprocess
import sys
import threading
import time
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pandas as pd
import pytest
from alpha_terminal.research import agent, agent_judge, agent_report, agent_supervisor, bars_store
from alpha_terminal.research import agent_files as files

GATEWAY = """
import json, os, sys, time, pathlib
sys.path.insert(0, {worker!r}); from parent import end_with_parent; end_with_parent(9, group=False)
folder = pathlib.Path({root!r}) / "model-gateway"; folder.mkdir(exist_ok=True)
said = {{"base_url": "http://127.0.0.1:1", "token": "t"}}
(folder / f"session-{{os.getpid()}}.json").write_text(json.dumps(said))
time.sleep(60)
"""
WORKER = """
import json, os, pathlib, sys, time
sys.path.insert(0, {worker!r}); from parent import end_with_parent; end_with_parent(9, group=True)
job = pathlib.Path(os.environ["ALPHA_RDAGENT_JOB"]); sys.stdin.readline()
assert not [name for name in os.environ if "KEY" in name and name != "ARTIFACT_SIGNING_KEY_PATH"]
plan = json.loads((job / "plan.json").read_text()); turn = plan.pop(0)
(job / "plan.json").write_text(json.dumps(plan))
if "step" in turn:
    step = job / "work/log/__session__/0" / turn["step"]
    step.parent.mkdir(parents=True, exist_ok=True); step.touch()
if "cap" in turn: (job / "cap.json").write_text(json.dumps({{"cap": turn["cap"]}}))
if "say" in turn: print(turn["say"], flush=True)
time.sleep(turn.get("sleep", 0)); sys.exit(turn["code"])
"""


@pytest.fixture
def desk(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> SimpleNamespace:
    """A state folder with a route, and stand-ins for the worker's folder and its Python."""
    monkeypatch.setenv("ALPHA_TERMINAL_STATE_DIR", str(tmp_path / "state"))
    real = files.worker_folder()
    fake = tmp_path / "worker"
    fake.mkdir()
    words = {"worker": str(real), "root": str(tmp_path / "state" / "research-agent")}
    (fake / "serve_gateway.py").write_text(GATEWAY.format(**words))
    (fake / "worker.py").write_text(WORKER.format(**words))
    (fake / "factor_data.py").write_text("")
    monkeypatch.setattr(files, "worker_folder", lambda: fake)
    monkeypatch.setattr(files, "worker_python", lambda: Path(sys.executable))
    monkeypatch.setattr(agent_supervisor, "judge_command", lambda: [sys.executable, "-c", ""])
    monkeypatch.setattr(agent_supervisor, "ollama_answers", lambda: True)
    monkeypatch.setattr(agent_supervisor, "WAIT_SECONDS", (0, 0, 0))
    route = {"model": "m", "price_in": 1.0, "price_out": 1.0, "key_file": "/nowhere"}
    files.write_json(files.root() / "route.json", route)
    return SimpleNamespace(route=route, state=tmp_path / "state")


def make_job(plan: list[dict], **asked: object) -> Path:
    facts = {"theme": "calm", "asset_class": "stock", "horizon": 5, "runs": 3, "rounds": None}
    job = files.new_job({**facts, **asked})
    files.write_json(job / "plan.json", plan)
    return job


def supervise(job: Path) -> dict:
    agent_supervisor.Supervisor(job).supervise()
    return files.read_json(job / "state.json")


def test_a_run_cap_starts_the_next_run_and_the_last_run_ends_the_job(desk):
    cap = {"code": 75, "cap": "run_max_calls"}
    state = supervise(make_job([cap, cap, cap]))
    assert (state["state"], state["run"]) == ("finished", 3)
    assert state["reason"] == "All 3 runs are used."


def test_the_month_cap_stops_the_job_and_it_can_go_on_later(desk):
    job = make_job([{"code": 75, "cap": "run_max_usd"}, {"code": 75, "cap": "month_max_usd"}])
    state = supervise(job)
    assert (state["state"], state["run"]) == ("stopped", 2)
    assert "The month's 50 USD are used." in state["reason"]


@pytest.mark.parametrize(
    ("cap", "says"),
    [("price_too_low", "Correct price_in"), ("provider_cost_unknown", "OpenRouter")],
)
def test_a_cost_the_caps_cannot_hold_stops_the_job_and_not_only_the_run(desk, cap, says):
    state = supervise(make_job([{"code": 75, "cap": cap}, {"code": 0}]))
    assert (state["state"], state["run"]) == ("stopped", 1)
    assert says in state["reason"] and "start the same theme again" in state["reason"]


def test_a_dead_worker_is_started_again_in_the_same_run(desk):
    steps = [{"code": 1, "step": f"{n}_x"} for n in range(5)]
    state = supervise(make_job([*steps, {"code": 0}], rounds=1))
    assert (state["state"], state["run"]) == ("finished", 1)


def test_the_same_step_that_fails_three_times_stops_the_job_with_its_error(desk):
    bad = {"code": 1, "say": "ValueError: no such thing"}
    state = supervise(make_job([bad, bad, bad, {"code": 0}]))
    assert state["state"] == "stopped"
    assert "The same step failed 3 times." in state["reason"]
    assert "ValueError: no such thing" in state["reason"]


def test_a_stop_request_ends_the_worker_and_the_gateway(desk):
    seen = []

    class StoppedSoon(agent_supervisor.Supervisor):
        def start(self, command, **options):
            seen.append(super().start(command, **options))
            if command[-1].endswith("worker.py"):
                (self.job / "stop").touch()
            return seen[-1]

    job = make_job([{"code": 0, "sleep": 60}])
    StoppedSoon(job).supervise()
    assert files.read_json(job / "state.json")["reason"] == "You stopped it."
    assert len(seen) == 4 and all(child.poll() is not None for child in seen)


def test_the_worker_gets_no_key_and_no_token(desk, monkeypatch):
    monkeypatch.setenv("ALPHA_GATEWAY_API_KEY", "secret-one")
    monkeypatch.setenv("LSE_API_KEY", "secret-two")
    given = agent_supervisor.worker_environment(make_job([]))
    assert "secret" not in json.dumps(given)
    assert not {"LM_STUDIO_API_KEY", "LM_STUDIO_API_BASE"} & set(given)


def test_a_process_ends_when_the_one_that_started_it_is_killed(tmp_path):
    folder = Path(__file__).resolve().parents[1] / "workers" / "rdagent"
    child = (
        f"import sys, time, signal; sys.path.insert(0, {str(folder)!r}); import parent; "
        "parent.end_with_parent(signal.SIGKILL, group=False); print('up', flush=True); "
        "time.sleep(60)"
    )
    middle = (
        "import subprocess, sys, time; "
        f"c = subprocess.Popen([sys.executable, '-c', {child!r}], stdout=subprocess.PIPE); "
        "c.stdout.readline(); print(c.pid, flush=True); time.sleep(60)"
    )
    boss = subprocess.Popen([sys.executable, "-c", middle], stdout=subprocess.PIPE, text=True)
    pid = int(boss.stdout.readline())
    boss.send_signal(signal.SIGKILL)
    boss.wait()
    for _ in range(50):
        try:
            os.kill(pid, 0)
        except ProcessLookupError:
            return
        time.sleep(0.1)
    os.kill(pid, signal.SIGKILL)
    raise AssertionError("the child outlived the process that started it")


def test_the_supervisor_is_nobodys_child_so_an_update_of_the_terminal_need_not_wait(
    desk, tmp_path, monkeypatch
):
    job = make_job([])
    program = tmp_path / "python"  # called as: python -m <the supervisor> <job folder>
    program.write_text(
        '#!/bin/sh\nsleep 0.5; ps -o ppid= -p $$ > "$3/parent"; echo "$2" > "$3/state.json"\n'
    )
    program.chmod(0o755)
    monkeypatch.setattr(agent.sys, "executable", str(program))
    agent._launch(job)  # it returns when the supervisor has written its first state
    assert (job / "state.json").read_text().strip() == "alpha_terminal.research.agent_supervisor"
    assert int((job / "parent").read_text()) != os.getpid()


def test_start_says_what_is_missing(desk):
    with pytest.raises(agent.AgentError, match="Give a theme"):
        agent.start("  ")
    with pytest.raises(agent.AgentError, match="from 1 to 10"):
        agent.start("calm", runs=11)
    files.write_json(files.root() / "route.json", {**desk.route, "price_out": 0})
    with pytest.raises(agent.AgentError, match="has no price_out"):
        agent.start("calm")
    (files.root() / "route.json").unlink()
    with pytest.raises(agent.AgentError, match="No model is set"):
        agent.start("calm")


def test_start_goes_on_with_a_stopped_job_and_makes_a_new_one_otherwise(desk, monkeypatch):
    launched = []
    monkeypatch.setattr(agent, "_launch", launched.append)
    agent.start("calm")
    first = files.latest_job()
    files.write_json(first / "state.json", {"state": "stopped", "run": 2, "reason": "x"})
    assert "Going on with the last job" in agent.start("calm")
    agent.start("other words")
    second = files.latest_job()
    files.write_json(second / "state.json", {"state": "finished", "run": 1, "reason": "x"})
    agent.start("other words")
    assert launched == [first, first, second, files.latest_job()]
    assert files.latest_job() not in (first, second)


def test_a_second_job_waits_and_a_cut_off_job_is_started_again(desk, monkeypatch):
    launched = []
    monkeypatch.setattr(agent, "_launch", launched.append)
    job = make_job([])
    with files.supervisor_lock(job):
        with pytest.raises(agent.AgentError, match="A job is running on 'calm'"):
            agent.start("another")
        assert agent.resume() == ""
    assert "It goes on now" in agent.status()
    assert launched == [job]
    assert "It was not running." in agent.stop()
    assert agent.resume() == ""


def test_two_starts_at_the_same_moment_make_one_job(desk, monkeypatch):
    held, said = [], []

    def launch(job: Path) -> None:
        time.sleep(0.3)  # what a program needs to start; the second call must wait for it
        lock = files.supervisor_lock(job)
        lock.__enter__()
        held.append(lock)

    monkeypatch.setattr(agent, "_launch", launch)

    def ask(theme: str) -> None:
        try:
            said.append(agent.start(theme))
        except agent.AgentError as error:
            said.append(str(error))

    threads = [threading.Thread(target=ask, args=(theme,)) for theme in ("one", "two")]
    for thread in threads:
        thread.start()
    for thread in threads:
        thread.join()
    held[0].__exit__(None, None, None)
    assert len(held) == 1
    assert len(list((files.root() / "jobs").iterdir())) == 1
    assert sorted(text.split()[0] for text in said) == ["A", "Started."]


def test_a_reading_whose_look_ahead_check_said_nothing_says_so(desk):
    found = [reading(0.1) | {"lookaheadUnsure": 5}, reading(0.2), reading(0.3)]
    found[1]["readings"]["alphaPanelLookaheadErrors"] = 5
    lines = [agent_report._factor_line(1, one) for one in found]
    assert ["could not be ruled out" in line for line in lines] == [True, True, False]


def reading(ic: float, flags: int = 0) -> dict:
    values = {"alphaPanelIcMean": ic, "alphaPanelLookaheadFlags": flags}
    return {"name": f"f{ic}", "text": f"the whole reading {ic}", "readings": values, "runId": 1}


def test_the_short_text_stays_short_and_hides_no_factor(desk):
    job = make_job([])
    for number in range(60):
        key = f"k{number}"
        found = reading(number / 1000, flags=number % 2)
        files.write_json(job / "factors" / key / "reading.json", found)
        entry = {"round": number + 1, "hypothesis": "h", "why": "w", "names": ["f"]}
        entry |= {"factors": [key], "observations": "o", "next_idea": "n", "built_on": False}
        files.write_json(job / "rounds" / f"{number:04d}.json", entry)
    text = agent.short_text(job)
    assert len(text) < 3000
    shown = text.count("rank correlation")
    assert f"{60 - shown} older factors are not shown here" in text
    assert "Look-ahead suspected." in text
    assert "Factors tried: 60" in text
    agent.write_report(job)
    page = (job / "report.md").read_text()
    assert all(f"the whole reading {number / 1000}" in page for number in range(60))


def panel_frame() -> pd.DataFrame:
    days = pd.date_range("2024-01-01", periods=4)
    return pd.DataFrame(np.ones((4, 2)), index=days, columns=["A", "B"])


def test_judge_sends_the_table_the_code_and_the_check_and_reads_each_factor_once(desk, monkeypatch):
    calls = []

    class PanelTestError(RuntimeError):
        pass

    def panel_test(factor, **options):
        calls.append((factor, options))
        if options["name"] == "bad":
            raise PanelTestError("Too few markets.")
        return {"text": "read", "readings": {}, "runId": 7}

    stand_in = SimpleNamespace(panel_test=panel_test, PanelTestError=PanelTestError)
    monkeypatch.setitem(sys.modules, "alpha_terminal.research.panel_test", stand_in)
    frames = {name: panel_frame() for name in agent_judge.FIELDS}
    panel = bars_store.ResearchPanel(**frames, markets=(), missing=(), short=())
    monkeypatch.setattr(agent_judge, "load_panel", lambda asset_class: panel)
    job = make_job([])
    agent_judge.freeze(job)
    assert files.read_json(job / "job.json")["markets"] == 2
    for name in ("good", "bad"):
        folder = job / "factors" / name
        asked = {"name": name, "lookahead": [5, 1, 0], "unsure": 2}
        files.write_json(folder / "request.json", asked)
        (folder / "factor.py").write_text("the code")
        panel_frame().to_parquet(folder / "values.parquet")
    assert agent_judge.main(["judge", str(job), "good", "bad"]) == 0
    table, options = calls[0]
    pd.testing.assert_frame_equal(table, panel_frame(), check_freq=False)
    assert (options["source"], options["lookahead"]) == ("the code", (5, 1, 0))
    assert (options["horizon"], options["asset_class"]) == (5, "stock")
    good = files.read_json(job / "factors/good/reading.json")
    assert (good["runId"], good["lookaheadUnsure"]) == (7, 2)
    assert good["text"].startswith("read\nLook-ahead could not be ruled out: the code gives other")
    assert files.read_json(job / "factors/bad/reading.json")["error"] == "Too few markets."
