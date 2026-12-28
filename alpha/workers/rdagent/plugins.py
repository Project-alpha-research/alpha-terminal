"""The classes RD-Agent's own factor loop loads through its settings; its files stay unchanged.

Adapted from Project-ALPHA `workers/rdagent/alpha_factor_{scenario,coder,runner,feedback}.py`. The
judge is ALPHA's cross-market panel test. It gives readings, and all of them go back to RD-Agent
in full; no status, no refused idea, no shortened history. RD-Agent alone decides which idea it
builds on ("Replace Best Result" is its own search choice, not ALPHA's word on a factor).
"""

from __future__ import annotations

import hashlib
import json
import os
import re
import subprocess
import sys
from pathlib import Path
from typing import Any

import pandas as pd
from rdagent.components.coder.factor_coder import FactorCoSTEER
from rdagent.core.developer import Developer
from rdagent.core.exception import FactorEmptyError
from rdagent.core.proposal import Experiment2Feedback, HypothesisFeedback
from rdagent.oai.llm_utils import APIBackend
from rdagent.scenarios.qlib.experiment.factor_experiment import QlibFactorScenario
from rdagent.scenarios.shared import get_runtime_info
from rdagent.utils import convert2bool
from rdagent.utils.agent.tpl import T

import factor_data
from market_words import market_words

JOB = Path(os.environ["ALPHA_RDAGENT_JOB"])
JUDGE_SECONDS = 1800


def job_facts() -> dict[str, Any]:
    return json.loads((JOB / "job.json").read_text())


class PanelScenario(QlibFactorScenario):
    """Tells RD-Agent what data it has and how a factor is read, in place of the Qlib text."""

    def get_runtime_environment(self) -> str:
        # RD-Agent's own probe, run with this Python: its default asks conda for one.
        script = Path(get_runtime_info.__file__).with_name("runtime_info.py")
        done = subprocess.run(
            [sys.executable, str(script)], capture_output=True, text=True, check=True, timeout=120
        )
        return json.dumps(
            json.loads(re.search(r"\{.*\}", done.stdout, re.DOTALL).group()), indent=2
        )

    @property
    def simulator(self) -> str:
        job = job_facts()
        return (
            "ALPHA's cross-market panel test reads each factor on its own. No model is trained and "
            f"Qlib is not used. The panel holds {job['markets']} {job['asset_class']} markets, "
            f"{job['first']} to {job['last']}, daily UTC bars. "
            f"{market_words(job['asset_class'])} "
            "Rule: rank the markets by the factor at the close of day t, buy at the next open, "
            f"sell at the open {job['horizon']} days later, every {job['horizon']}th day. "
            "A higher factor value must mean 'expected to do better': put the sign into the "
            "factor. The test reports the rank correlation with the next return, the return of "
            "the top, middle and bottom third, how much of the top third changes, and the top "
            "third's return a year and its lead over all markets after a commission of 0.10% a "
            "side, each for the earlier and the recent part. A value on day t may use data up to "
            "the close of day t only; the code is run again with later days removed, and a value "
            "that moves is flagged. The user is a retail swing trader: positions held for days to "
            "weeks, small size, never high frequency. These are readings; there is no pass mark."
        )

    @property
    def experiment_setting(self) -> str:
        return self.simulator


class PanelCoder(FactorCoSTEER):
    """RD-Agent's own coder with one counter put back to 0, and no factor held back.

    The counter: RD-Agent 1.0.0 starts a new coding trace for each experiment but keeps the count
    of steps it has learned from, so later experiments teach its memory little or nothing
    (`CoSTEERRAGStrategyV2.current_generated_trace_count`; found in Project-ALPHA, 2026-11-15).
    Held back: upstream drops the whole round when its own reviewer accepts no factor, also when
    the code ran. The runner below reads each factor that gives values and names the rest.
    """

    def develop(self, exp: Any) -> Any:
        self.rag.current_generated_trace_count = 0
        return super().develop(exp)

    def _exp_postprocess_by_feedback(self, evo: Any, feedback: Any) -> Any:
        return evo


def reading_folder(name: str, code: str) -> Path:
    return JOB / "factors" / hashlib.sha256(f"{name}\0{code}".encode()).hexdigest()[:16]


def _last_line(text: str) -> str:
    lines = [line.strip() for line in str(text).splitlines() if line.strip()]
    errors = [line for line in lines if re.match(r"[\w.]*(Error|Exception)\b", line)]
    return (errors or lines or ["no output"])[-1][:300]


def save(path: Path, value: Any) -> None:
    partial = path.with_name(f".{path.name}.partial")
    partial.write_text(json.dumps(value, indent=1))
    os.replace(partial, path)


class PanelRunner(Developer):
    """Sends each factor's values to the panel test in ALPHA's environment."""

    def develop(self, exp: Any) -> Any:
        asked, notes = [], []
        for index, (task, workspace) in enumerate(
            zip(exp.sub_tasks, exp.sub_workspace_list, strict=True)
        ):
            code = (getattr(workspace, "file_dict", None) or {}).get("factor.py", "")
            folder = reading_folder(task.factor_name, code)
            asked.append(folder)
            opinion = None if exp.prop_dev_feedback is None else exp.prop_dev_feedback[index]
            unsure = opinion is not None and not opinion.final_decision
            notes.append("RD-Agent's own code reviewer did not accept this code." if unsure else "")
            if not (folder / "reading.json").exists():
                self._prepare(task, workspace, code, folder)
        waiting = [folder.name for folder in asked if not (folder / "reading.json").exists()]
        if waiting:
            self._judge(waiting)
        readings = [json.loads((folder / "reading.json").read_text()) for folder in asked]
        texts = []
        for task, reading, note in zip(exp.sub_tasks, readings, notes, strict=True):
            task.factor_implementation = "text" in reading
            words = reading.get("text") or f"{task.factor_name}: no reading. {reading['error']}"
            texts.append("\n".join(filter(None, [words, note])))
        exp.alpha_factors = [folder.name for folder in asked]
        exp.stdout = "\n\n".join(texts)
        # exp.result stays None: RD-Agent's three Qlib numbers do not exist here, and its prompts
        # leave them out then. The full readings travel in stdout and in the observations.
        if not any("text" in reading for reading in readings):
            raise FactorEmptyError(exp.stdout)
        return exp

    def _prepare(self, task: Any, workspace: Any, code: str, folder: Path) -> None:
        """Run the code on all days, check it for look-ahead, and leave the values for the judge."""
        folder.mkdir(parents=True, exist_ok=True)
        (folder / "factor.py").write_text(code)
        request: dict[str, Any] = {"name": task.factor_name}
        if not code:
            save(folder / "reading.json", {**request, "error": "RD-Agent wrote no code."})
            return
        said, values = workspace.execute("All")
        try:
            if not isinstance(values, pd.DataFrame):
                raise ValueError(_last_line(said))
            table = factor_data.wide_values(values)
        except (ValueError, TypeError) as error:
            sentence = f"The code gave no usable values: {error}."
            save(folder / "reading.json", {**request, "error": sentence})
            return
        cuts = JOB / "factor_data" / "cuts"
        *counts, unsure = factor_data.look_ahead(code, table, cuts, Path.cwd())
        request |= {"lookahead": counts, "unsure": unsure}
        table.to_parquet(folder / "values.parquet")
        save(folder / "request.json", request)

    def _judge(self, names: list[str]) -> None:
        judge = json.loads(os.environ["ALPHA_RDAGENT_JUDGE"])
        done = subprocess.run(
            [*judge["command"], "judge", str(JOB), *names],
            env=judge["env"],
            capture_output=True,
            text=True,
            timeout=JUDGE_SECONDS,
            check=False,
        )
        if done.returncode:
            raise RuntimeError(f"The panel test did not run: {_last_line(done.stderr)}")


class PanelFeedback(Experiment2Feedback):
    """RD-Agent's own feedback prompt, with the panel readings where the Qlib numbers were."""

    def generate_feedback(self, exp: Any, trace: Any, exception: Exception | None = None) -> Any:
        best = exp.based_experiments[-1].stdout or "none yet"
        prompts = "scenarios.qlib.prompts:factor_feedback_generation"
        system = T(f"{prompts}.system").r(scenario=self.scen.get_scenario_all_desc())
        user = T(f"{prompts}.user").r(
            hypothesis_text=exp.hypothesis.hypothesis,
            task_details=[
                t.get_task_information_and_implementation_result() for t in exp.sub_tasks
            ],
            combined_result=f"Current result:\n{exp.stdout}\n\nSOTA result:\n{best}",
        )
        reply = json.loads(
            APIBackend().build_messages_and_create_chat_completion(
                user_prompt=user,
                system_prompt=system,
                json_mode=True,
                json_target_type=dict[str, str | bool | int],
            )
        )
        said = reply.get("Observations", "No observations provided")
        return HypothesisFeedback(
            # RD-Agent shows the observations of every earlier round to its next proposal, so the
            # readings are put there whole.
            observations=f"{said}\nReadings:\n{exp.stdout}",
            hypothesis_evaluation=reply.get("Feedback for Hypothesis", "No feedback provided"),
            new_hypothesis=reply.get("New Hypothesis", "No new hypothesis provided"),
            reason=reply.get("Reasoning", "No reasoning provided"),
            decision=convert2bool(reply.get("Replace Best Result", "no")),
        )
