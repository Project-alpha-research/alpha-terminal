"""Run RD-Agent's own factor loop on one job, from its last checkpoint when there is one.

The supervisor (`alpha_terminal.research.agent_supervisor`) starts this file with a small
environment of settings and sends the gateway's address and token through standard input, so they
are in no start-up environment that another process could read. The real key never comes here.
"""

from __future__ import annotations

import asyncio
import json
import os
import signal
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

from parent import end_with_parent  # noqa: E402


def main() -> None:
    access = json.loads(sys.stdin.readline())
    os.environ["LM_STUDIO_API_BASE"] = access["base"]
    os.environ["LM_STUDIO_API_KEY"] = access["token"]
    end_with_parent(signal.SIGKILL, group=True)

    # RD-Agent reads its settings while it is imported, so it comes after them.
    import pandas
    from rdagent.app.qlib_rd_loop.conf import FACTOR_PROP_SETTING
    from rdagent.components.coder.factor_coder import factor
    from rdagent.log.conf import LOG_SETTINGS

    import sandbox
    from instruction import instruction
    from plugins import JOB, job_facts

    job = job_facts()
    # Before the checkpoint is loaded, because the checkpoint names the class.
    if job.get("paper"):
        from paper import PaperLoop as Loop
    else:
        from loop import AlphaLoop as Loop

    class SafePandas:
        """pandas, except that a factor's result file is read from the sandbox's parquet copy."""

        read_hdf = staticmethod(sandbox.read_result)

        def __getattr__(self, name: str) -> object:
            return getattr(pandas, name)

    factor.pd = SafePandas()
    session = Path(LOG_SETTINGS.trace_path) / "__session__"
    if any(session.glob("*/*_*")):
        loop = Loop.load(session, checkout=True)
    else:
        loop = Loop(FACTOR_PROP_SETTING)
        loop.plan["user_instruction"] = instruction(JOB, job["theme"])
    asyncio.run(loop.run(loop_n=job["rounds"]))


if __name__ == "__main__":
    main()
