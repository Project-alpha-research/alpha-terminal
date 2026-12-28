"""RD-Agent's factor loop with safe checkpoints, and its model client with a budget stop.

Both are thin subclasses that RD-Agent loads through its own settings. They live in a module of
their own because RD-Agent pickles the loop, and a pickle needs a stable import name.
"""

from __future__ import annotations

import hashlib
import json
import os
import re
import shutil
import sys
from pathlib import Path
from typing import Any, ClassVar

from rdagent.app.qlib_rd_loop.factor import FactorRDLoop
from rdagent.oai.backend.litellm import LiteLLMAPIBackend

from plugins import JOB, save

BUDGET_STOP = 75  # the exit code that tells the supervisor "a cap is reached"


class AlphaLoop(FactorRDLoop):
    def record(self, prev_out: dict[str, Any]) -> None:
        """RD-Agent's own last step, then this round as a small file for ALPHA's report."""
        super().record(prev_out)
        exp, feedback = self.trace.hist[-1]
        loop = prev_out[self.LOOP_IDX_KEY]
        (JOB / "rounds").mkdir(exist_ok=True)
        save(
            JOB / "rounds" / f"{loop:04d}.json",
            {
                "round": loop + 1,
                "hypothesis": exp.hypothesis.hypothesis,
                "why": exp.hypothesis.reason,
                "names": [task.factor_name for task in exp.sub_tasks],
                "factors": getattr(exp, "alpha_factors", []),
                "observations": feedback.observations or feedback.reason,
                "next_idea": feedback.new_hypothesis,
                "built_on": bool(feedback.decision),
            },
        )
        # A factor's values are about 20 MB in each of four places. The readings are kept.
        shutil.rmtree("pickle_cache", ignore_errors=True)
        for pattern in ("git_ignore_folder/RD-Agent_workspace/*/result.*",):
            for path in Path().glob(pattern):
                path.unlink()
        for path in (JOB / "factors").glob("*/values.parquet"):
            path.unlink()

    def dump(self, path: str | Path) -> None:
        """A checkpoint appears whole or not at all, so a kill never leaves a broken last one."""
        path, partial = Path(path), self.session_folder / "partial"
        path.parent.mkdir(parents=True, exist_ok=True)
        super().dump(partial)
        os.replace(partial, path)


class AlphaBackend(LiteLLMAPIBackend):
    """RD-Agent's own client, with two changes.

    1. When the gateway says that a cap is reached, the process ends at once. RD-Agent would retry
       and then count the idea as failed. The last checkpoint stays, so the next run goes on.
    2. RD-Agent's chat cache gives back a reply that was already paid for, but only the first time
       a process asks a question. So a step that was cut off is repeated without new cost, and a
       retry inside one process still gets a new reply.
    """

    _asked: ClassVar[set[str]] = set()

    def _create_chat_completion_auto_continue(
        self, messages: list[dict[str, Any]], *args: Any, **kwargs: Any
    ) -> str:
        question = hashlib.sha256(json.dumps(messages).encode()).hexdigest()
        self.use_chat_cache = question not in self._asked
        self._asked.add(question)
        return super()._create_chat_completion_auto_continue(messages, *args, **kwargs)

    def _create_chat_completion_inner_function(self, *args: Any, **kwargs: Any) -> Any:
        try:
            return super()._create_chat_completion_inner_function(*args, **kwargs)
        except Exception as error:
            stop_at_cap(error)
            raise

    def _create_embedding_inner_function(self, *args: Any, **kwargs: Any) -> Any:
        try:
            return super()._create_embedding_inner_function(*args, **kwargs)
        except Exception as error:
            stop_at_cap(error)
            raise


def stop_at_cap(error: Exception) -> None:
    text = str(error)
    if "budget exhausted" not in text and "budget_exhausted" not in text:
        return
    # A cap, or one of the two reasons of `serve_gateway.stop_paying`.
    named = re.search(r"budget exhausted: (\w+)", text)
    save(JOB / "cap.json", {"cap": named[1] if named else ""})
    sys.stdout.flush()
    os._exit(BUDGET_STOP)  # RD-Agent catches every exception, also SystemExit, in some steps
