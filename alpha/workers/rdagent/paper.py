"""RD-Agent reads a paper: its own report reader makes the first round, its factor loop goes on.

Why it is built this way: RD-Agent 1.0.0 opens a PDF with packages this environment does not have
(PyMuPDF, Azure, LangChain). Only two of its functions need them. The terminal has already taken
the text out of the file (`paper.txt` in the job folder), so a small module with these two names
stands in for `document_reader` and the rest of the report reader is RD-Agent's own.

Upstream's `FactorReportLoop` reads one report a round and stops. Here the paper gives round one,
and every later round is RD-Agent's normal proposal, which sees the first round's readings.
"""

from __future__ import annotations

import sys
from pathlib import Path
from types import ModuleType
from typing import Any

from plugins import JOB

MODULE = "rdagent.components.document_reader.document_reader"


def paper_text(path: str) -> dict[str, str]:
    """What upstream's reader gives: the text under the file's name. The name must end in .pdf."""
    return {f"{Path(path).stem}.pdf": Path(path).read_text(encoding="utf-8")}


def stand_in() -> None:
    module = ModuleType(MODULE)
    module.load_and_process_pdfs_by_langchain = paper_text
    module.extract_first_page_screenshot_from_pdf = lambda path: None
    sys.modules[MODULE] = module


stand_in()

from rdagent.app.qlib_rd_loop.conf import FACTOR_FROM_REPORT_PROP_SETTING  # noqa: E402
from rdagent.app.qlib_rd_loop.factor_from_report import (  # noqa: E402
    extract_hypothesis_and_exp_from_reports,
)
from rdagent.scenarios.qlib.experiment.factor_experiment import QlibFactorExperiment  # noqa: E402

from loop import AlphaLoop  # noqa: E402


class PaperLoop(AlphaLoop):
    async def direct_exp_gen(self, prev_out: dict[str, Any]) -> dict[str, Any]:
        if self.trace.hist or self.loop_idx:
            return await super().direct_exp_gen(prev_out)
        exp = extract_hypothesis_and_exp_from_reports(str(JOB / "paper.txt"))
        if exp is None:  # no factor in it that daily prices can make: the theme goes on alone
            (JOB / "paper-empty").touch()
            return await super().direct_exp_gen(prev_out)
        most = FACTOR_FROM_REPORT_PROP_SETTING.max_factors_per_exp
        exp.sub_tasks = exp.sub_tasks[:most]
        exp.sub_workspace_list = exp.sub_workspace_list[:most]
        exp.based_experiments = [QlibFactorExperiment(sub_tasks=[], hypothesis=exp.hypothesis)]
        exp.base_features = exp.based_experiments[-1].base_features = self.plan["features"]
        exp.base_feature_codes = self.plan["feature_codes"]
        exp.based_experiments[-1].base_feature_codes = self.plan["feature_codes"]
        return {"propose": exp.hypothesis, "exp_gen": exp}
