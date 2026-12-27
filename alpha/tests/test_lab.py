"""The door to the lab: arrays both ways, plain sentences, and nothing left running."""

from __future__ import annotations

import os
import shutil
import subprocess
import sys
import textwrap
import time
from pathlib import Path

import numpy as np
import pytest
from alpha_terminal import lab
from alpha_terminal.lab import LabError, run_lab


@pytest.fixture
def program(tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    """Write a lab program and let our own Python play the lab's."""
    folder = tmp_path / "lab"
    folder.mkdir()
    shutil.copy(lab.LAB_FOLDER / "lab_io.py", folder)
    monkeypatch.setattr(lab, "LAB_FOLDER", folder)
    monkeypatch.setattr(lab, "lab_python", lambda: Path(sys.executable))

    def write(body: str, name: str = "job") -> str:
        code = "import os, sys, time\nfrom lab_io import ProgramError, serve\n"
        code += (
            f"def main(payload):\n{textwrap.indent(textwrap.dedent(body), '    ')}\nserve(main)\n"
        )
        (folder / f"{name}.py").write_text(code)
        return name

    return write


def _alive(pid: int) -> bool:
    try:
        os.kill(pid, 0)
    except ProcessLookupError:
        return False
    return True


def _gone_soon(pid: int, seconds: float = 8.0) -> bool:
    end = time.monotonic() + seconds
    while time.monotonic() < end:
        if not _alive(pid):
            return True
        time.sleep(0.05)
    return False


def _pid(file: Path, seconds: float = 8.0) -> int:
    end = time.monotonic() + seconds
    while time.monotonic() < end:
        if file.exists() and file.read_text():
            return int(file.read_text())
        time.sleep(0.05)
    raise AssertionError("the program never started")


def test_arrays_and_plain_values_go_both_ways(program) -> None:
    job = program("return {'twice': [payload['x'] * 2], 'name': payload['name']}")
    answer = run_lab(job, {"x": np.arange(6.0).reshape(2, 3), "name": "a|b"}, 20)
    assert answer["name"] == "a|b"
    assert answer["twice"][0].tolist() == [[0, 2, 4], [6, 8, 10]]


def test_a_number_of_numpy_is_sent_as_a_plain_one(program) -> None:
    job = program("return {'got': [payload['n'] + 1, payload['x']]}")
    assert run_lab(job, {"n": np.int64(4), "x": np.float64(0.5)}, 20) == {"got": [5, 0.5]}


def test_what_an_engine_prints_never_reaches_the_answer(program) -> None:
    job = program("print('hello'); os.system('echo from a child'); return {'ok': 1}")
    assert run_lab(job, {}, 20) == {"ok": 1}


def test_a_sentence_of_the_program_is_the_error(program) -> None:
    with pytest.raises(LabError, match="^Too few bars.$"):
        run_lab(program("raise ProgramError('Too few bars.')"), {}, 20)


def test_a_crash_is_one_sentence_with_its_last_line(program) -> None:
    with pytest.raises(LabError, match="job did not finish: KeyError: 'missing'") as found:
        run_lab(program("return payload['missing']"), {}, 20)
    assert "\n" not in str(found.value)


def test_the_time_limit_stops_the_program_and_what_it_started(program, tmp_path: Path) -> None:
    child = tmp_path / "child"
    job = program(
        f"""
        import subprocess
        p = subprocess.Popen(['sleep', '60'])
        open({str(child)!r}, 'w').write(str(p.pid))
        time.sleep(60)
        """
    )
    began = time.monotonic()
    with pytest.raises(LabError, match="job was stopped after 3 seconds"):
        run_lab(job, {}, 3)
    assert time.monotonic() - began < 10
    assert _gone_soon(_pid(child))


def test_the_program_and_its_folder_go_when_the_caller_is_killed(program, tmp_path: Path) -> None:
    file, own = tmp_path / "pid", tmp_path / "temporary"
    own.mkdir()
    job = program(f"open({str(file)!r}, 'w').write(str(os.getpid())); time.sleep(60)")
    code = (
        "import sys; from pathlib import Path; from alpha_terminal import lab\n"
        f"lab.LAB_FOLDER = Path({str(lab.LAB_FOLDER)!r}); lab.lab_python = lambda: "
        f"Path(sys.executable); lab.run_lab({job!r}, {{}}, 60)"
    )
    caller = subprocess.Popen([sys.executable, "-c", code], env=os.environ | {"TMPDIR": str(own)})
    pid = _pid(file, 20)
    assert len(list(own.glob("alpha-lab-*"))) == 1
    caller.kill()
    caller.wait()
    assert _gone_soon(pid)
    assert list(own.iterdir()) == []


def test_no_key_of_ours_reaches_the_lab(program, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("LSE_API_KEY", "a-made-up-value")
    names = run_lab(program("return {'names': sorted(os.environ)}"), {}, 20)["names"]
    assert "LSE_API_KEY" not in names


def test_an_unknown_program_and_a_missing_lab_are_plain_sentences(
    program, monkeypatch: pytest.MonkeyPatch
) -> None:
    with pytest.raises(LabError, match="The lab has no program named nothing"):
        run_lab("nothing", {}, 5)
    job = program("return {}")
    monkeypatch.setattr(lab, "lab_python", lambda: Path("/nowhere/python"))
    with pytest.raises(LabError, match="not installed.*uv sync --frozen --project"):
        run_lab(job, {}, 5)


def test_the_terminal_never_imports_an_engine() -> None:
    code = (
        "import sys, alpha_terminal.lab\n"
        "print(sorted({'torch','stumpy','numba','qlib','nautilus_trader'} & set(sys.modules)))"
    )
    done = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True, check=True)
    assert done.stdout.strip() == "[]"
