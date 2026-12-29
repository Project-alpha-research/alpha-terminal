"""Keep one research job going until its runs are used up, whatever dies on the way.

It is a process group of its own, started by `agent.start`, so a restart of the terminal does not
touch it. For each run it starts the gateway (which holds the key and counts the money) and
RD-Agent's worker, and it starts them again when one of them dies. A run is only a budget: 60 calls
and 10 USD. RD-Agent goes on from its last checkpoint, also from one run into the next, so nothing
of its history is lost. When this process itself is killed, both children end within a second and
the next `agent.status()`, `agent.resume()` or start of the terminal starts it again.

    python -m alpha_terminal.research.agent_supervisor <job folder>
"""

from __future__ import annotations

import json
import os
import shlex
import shutil
import signal
import subprocess
import sys
import time
import urllib.error
import urllib.request
from datetime import UTC, datetime
from pathlib import Path

import filelock

from alpha_terminal.paths import state_dir
from alpha_terminal.research import agent_files as files
from alpha_terminal.research.agent_files import AgentError, read_json, run_id, tail, write_json
from alpha_terminal.research.agent_report import write_report

CAP_REACHED = 75  # `loop.BUDGET_STOP` in the worker
SAME_STEP_FAILURES = 3  # then a person has to look: each try can cost money
WAIT_SECONDS = (0, 5, 60)
# At most 5 factors (6 from a paper) x 4 calls x 2 tries fit in one run's 60 calls (Project-ALPHA's
# setting).
CODER_TRIES = 2
# Reserved for each reply before it is asked, so a long reply cannot pass a cap unseen.
RESERVED_REPLY_TOKENS = 65536
OLLAMA = "http://127.0.0.1:11434"
# The gateway's two other reasons to stop paying (`serve_gateway.py`). More runs would not help.
CAPS_CANNOT_HOLD = {
    "provider_cost_unknown": (
        "The model provider did not say what a call cost, so the money caps cannot be kept. "
        "Use an OpenRouter key and address in the key file, then start the same theme again."
    ),
    "price_too_low": (
        "A model call cost more than was held back for it, so the next one could pass a money cap. "
        "Correct price_in and price_out in route.json, then start the same theme again."
    ),
}


class Stopped(Exception):
    """Someone asked the job to stop."""


class Supervisor:
    def __init__(self, job: Path) -> None:
        self.job = job
        self.facts = read_json(job / "job.json")
        self.state = {"state": "running", "run": 1, "reason": ""}
        self.state |= read_json(job / "state.json", {})
        self.children: list[subprocess.Popen] = []

    # -- the job ------------------------------------------------------------------------------

    def save(self, **changes: object) -> None:
        self.state |= {**changes, "updated": datetime.now(UTC).isoformat(timespec="seconds")}
        write_json(self.job / "state.json", self.state)

    def supervise(self) -> None:
        self.save(state="running", reason="")
        try:
            self.prepare()
            while self.state["run"] <= self.facts["runs"]:
                if self.one_run():
                    self.finish("finished", f"All {self.facts['rounds']} rounds are done.")
                    return
                self.save(run=self.state["run"] + 1)
            self.save(run=self.facts["runs"])
            self.finish("finished", f"All {self.facts['runs']} runs are used.")
        except Stopped:
            self.finish("stopped", "You stopped it.")
        except AgentError as error:
            self.finish("stopped", str(error))
        finally:
            self.end_children()

    def finish(self, state: str, reason: str) -> None:
        self.end_children()
        if state == "finished":  # the data files are large and `panel/` can make them again
            shutil.rmtree(self.job / "factor_data", ignore_errors=True)
        self.save(state=state, reason=reason)
        write_report(self.job)

    def prepare(self) -> None:
        """Freeze the bars, then let the worker's Python write RD-Agent's data files."""
        (self.job / "work" / "home").mkdir(parents=True, exist_ok=True)
        data = files.worker_folder() / "factor_data.py"
        for command in (
            [*judge_command(), "freeze", str(self.job)],
            [str(files.worker_python()), str(data), str(self.job)],
        ):
            with (self.job / "prepare.log").open("ab") as log:
                child = self.start(command, stdout=log, stderr=log)
            if self.wait(child):
                raise AgentError(
                    f"The data was not prepared. {last_error(self.job, 'prepare.log')}"
                )

    # -- one run ------------------------------------------------------------------------------

    def one_run(self) -> bool:
        """True when the asked rounds are done, False when this run's budget is used."""
        failures = 0
        while True:
            before = self.progress()
            (self.job / "cap.json").unlink(missing_ok=True)
            code = self.attempt()
            if code == 0:
                return True
            if code == CAP_REACHED:
                cap = read_json(self.job / "cap.json", {}).get("cap", "")
                if cap in CAPS_CANNOT_HOLD:
                    raise AgentError(CAPS_CANNOT_HOLD[cap])
                if cap.startswith("month"):
                    raise AgentError(
                        f"The month's {files.MONTH_USD:.0f} USD are used. "
                        "Start the same theme again next month and it goes on from here."
                    )
                return False
            failures = 1 if self.progress() != before else failures + 1
            if failures >= SAME_STEP_FAILURES:
                raise AgentError(
                    f"The same step failed {failures} times. {last_error(self.job, 'worker.log')}"
                )
            self.pause(WAIT_SECONDS[failures])

    def progress(self) -> int:
        """The count of RD-Agent's checkpoints: it grows with every finished step."""
        return len(list((self.job / "work" / "log" / "__session__").glob("*/*_*")))

    def attempt(self) -> int:
        """Start the gateway and the worker once; the worker's exit code."""
        self.start_ollama()
        try:
            access = self.start_gateway()
            with (self.job / "worker.log").open("ab") as log:
                worker = self.start(
                    [str(files.worker_python()), str(files.worker_folder() / "worker.py")],
                    cwd=self.job / "work",
                    env=worker_environment(self.job),
                    stdin=subprocess.PIPE,
                    stdout=log,
                    stderr=log,
                )
            worker.stdin.write((json.dumps(access) + "\n").encode())
            worker.stdin.close()
            return self.wait(worker)
        except BrokenPipeError:
            return 1
        finally:
            self.end_children()

    def start_gateway(self) -> dict:
        route = files.route()
        run = run_id(self.job, self.state["run"])
        command = [
            *(sys.executable, str(files.worker_folder() / "serve_gateway.py"), route["key_file"]),
            *("serve", "--data-dir", str(files.root()), "--run-id", run),
            *("--run-max-calls", str(files.RUN_CALLS), "--run-max-usd", str(files.RUN_USD)),
            *("--month-max-usd", str(files.MONTH_USD), "--month-max-calls", "1000000"),
            *("--chat-route", "api", "--api-model", route["model"]),
            *("--api-price-in-per-mtok", str(route["price_in"])),
            *("--api-price-out-per-mtok", str(route["price_out"])),
            *("--api-reserve-output-tokens", str(RESERVED_REPLY_TOKENS), "--api-timeout", "600"),
            *("--ollama-url", OLLAMA),
        ]
        with (self.job / "gateway.log").open("ab") as log:
            gateway = self.start(command, stdout=log, stderr=log)
        session = files.root() / "model-gateway" / f"session-{gateway.pid}.json"
        for _ in range(150):
            if gateway.poll() is not None:
                break
            try:
                found = json.loads(session.read_text())
                return {"base": f"{found['base_url']}/v1", "token": found["token"]}
            except (FileNotFoundError, ValueError):
                self.pause(0.2)
        raise AgentError(f"The gateway did not start. {last_error(self.job, 'gateway.log')}")

    def start_ollama(self) -> None:
        """The embedding server. One that runs already is used, and it is left running."""
        if ollama_answers():
            return
        program = shutil.which("ollama") or "/opt/homebrew/bin/ollama"
        if not Path(program).exists():
            raise AgentError("Ollama is not installed. RD-Agent's memory needs it.")
        with (self.job / "ollama.log").open("ab") as log:
            guard = [sys.executable, str(files.worker_folder() / "parent.py")]
            self.start([*guard, program, "serve"], stdout=log, stderr=log)
        for _ in range(100):
            if ollama_answers():
                return
            self.pause(0.3)
        raise AgentError(f"Ollama did not start. {last_error(self.job, 'ollama.log')}")

    # -- processes ----------------------------------------------------------------------------

    def start(self, command: list[str], **options: object) -> subprocess.Popen:
        options.setdefault("stdin", subprocess.DEVNULL)
        child = subprocess.Popen(command, start_new_session=True, **options)
        self.children.append(child)
        return child

    def pause(self, seconds: float) -> None:
        until = time.monotonic() + seconds
        while True:
            if (self.job / "stop").exists():
                raise Stopped
            if time.monotonic() >= until:
                return
            time.sleep(min(0.2, seconds))

    def wait(self, child: subprocess.Popen) -> int:
        while child.poll() is None:
            self.pause(0.5)
        return child.returncode

    def end_children(self) -> None:
        """End each child with everything it started; a killed worker can leave factor code."""
        for child in reversed(self.children):
            for sent in (signal.SIGTERM, signal.SIGKILL):
                try:
                    os.killpg(child.pid, sent)
                    child.wait(timeout=5)
                except subprocess.TimeoutExpired:
                    continue
                except (ProcessLookupError, PermissionError):
                    break
            child.wait()
        self.children.clear()


def judge_command() -> list[str]:
    """ALPHA's panel test in ALPHA's Python. The variable is for a rehearsal with another judge."""
    own = os.environ.get("ALPHA_RDAGENT_JUDGE")
    return shlex.split(own) if own else [
        sys.executable, "-m", "alpha_terminal.research.agent_judge"
    ]  # fmt: skip


def worker_environment(job: Path) -> dict[str, str]:
    """The worker's whole environment: only these names, nothing inherited, no key, no token."""
    data, work = job / "factor_data", job / "work"
    python = files.worker_python()
    sandbox = [str(python), "-I", str(files.worker_folder() / "sandbox.py"), str(data)]
    judge = {
        "command": judge_command(),
        "env": {
            "HOME": str(Path.home()),
            "PATH": "/usr/bin:/bin",
            "ALPHA_TERMINAL_STATE_DIR": str(state_dir()),
        },
    }
    return {
        "HOME": str(work / "home"),
        "PATH": f"{python.parent}:/usr/bin:/bin",
        "LANG": "en_US.UTF-8",
        "TERM": "dumb",
        "ALPHA_RDAGENT_JOB": str(job),
        "ALPHA_RDAGENT_JUDGE": json.dumps(judge),
        "BACKEND": "loop.AlphaBackend",
        "CHAT_MODEL": "lm_studio/alpha-chat",
        "EMBEDDING_MODEL": "lm_studio/alpha-embed",
        "LITELLM_LOCAL_MODEL_COST_MAP": "True",
        "MAX_RETRY": "2",
        "DUMP_CHAT_CACHE": "True",
        "PROMPT_CACHE_PATH": str(work / "chat-cache.db"),
        "LOG_LLM_CHAT_CONTENT": "False",
        "LOG_TRACE_PATH": str(work / "log"),
        "ARTIFACT_SIGNING_KEY_PATH": str(work / "signing.key"),
        "FACTOR_CoSTEER_python_bin": shlex.join(sandbox),
        "FACTOR_CoSTEER_data_folder": str(data / "full"),
        "FACTOR_CoSTEER_data_folder_debug": str(data / "debug"),
        "FACTOR_CoSTEER_max_loop": str(CODER_TRIES),
        "QLIB_FACTOR_SCEN": "plugins.PanelScenario",
        "QLIB_FACTOR_CODER": "plugins.PanelCoder",
        "QLIB_FACTOR_RUNNER": "plugins.PanelRunner",
        "QLIB_FACTOR_SUMMARIZER": "plugins.PanelFeedback",
    }


def ollama_answers() -> bool:
    try:
        with urllib.request.urlopen(f"{OLLAMA}/api/version", timeout=2):
            return True
    except (urllib.error.URLError, TimeoutError, ConnectionError):
        return False


def last_error(job: Path, log: str) -> str:
    """The last line of a log that names an error, else its last line."""
    lines = [line.strip() for line in tail(job / log).splitlines() if line.strip()]
    named = [line for line in lines if "Error" in line or "error" in line]
    return f"Last message: {(named or lines or ['none'])[-1][:300]} (log: {job / log})"


def main() -> int:
    job = Path(sys.argv[1])
    try:
        with files.supervisor_lock(job, wait=2):  # `is_supervised` holds it for a moment
            Supervisor(job).supervise()
    except filelock.Timeout:
        pass  # another supervisor has this job
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
