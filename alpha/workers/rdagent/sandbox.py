"""Run one generated factor script on its own: no network, no key, no other file, a time limit.

RD-Agent starts factor code as `<python_bin> factor.py` in the factor's folder, with its own
environment. This file is that `python_bin`. It gives the code a clean environment and macOS's
own sandbox (`factor.sb`), so the code cannot read the gateway's address or token, another
process's environment, or a file outside its folder and its data.

Second reason: an HDF file can carry a pickle, and reading a pickle runs code. So `result.h5` is
turned into `result.parquet`, which holds plain values, inside the same sandbox. The worker reads
only the parquet file (`read_result`).

Nothing of the code goes on after it. The sandbox refuses a second process, and the one process is
watched by a guard in a session of its own: it ends the code at the time limit, and also when the
worker is killed, which the code could otherwise survive by leaving the worker's group.

    python -I sandbox.py <data folder> factor.py        # in the factor's folder
"""

from __future__ import annotations

import os
import subprocess
import sys
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent
TIMEOUT = 600  # seconds for one script
TO_PARQUET = (
    "import pandas as pd; f = pd.read_hdf('result.h5'); "
    "f = f.to_frame() if isinstance(f, pd.Series) else f; "
    "f.columns = [str(c) for c in f.columns]; f.to_parquet('result.parquet')"
)


def sandboxed(work: Path, data: Path, *arguments: str) -> list[str]:
    params = {
        "PYTHON_HOME": Path(sys.base_prefix).resolve(),
        "VENV": Path(sys.prefix).resolve(),
        "DATA": data.resolve(),
        "WORK": work.resolve(),
    }
    named = [part for key, value in params.items() for part in ("-D", f"{key}={value}")]
    profile = ["/usr/bin/sandbox-exec", *named, "-f", str(HERE / "factor.sb")]
    return [*profile, sys.executable, "-B", *arguments]


def read_result(path: Path):
    """The factor's output; `path` is the result.h5 that RD-Agent asks for, never opened here."""
    import pandas as pd

    values = Path(path).with_suffix(".parquet")
    if values.is_symlink():
        raise ValueError("the output is a link to another file")
    return pd.read_parquet(values)


def guard(asker: int, command: list[str]) -> int:
    """Run `command` and end it at the time limit or when process `asker`, our parent, is gone."""
    child = subprocess.Popen(command)
    until = time.monotonic() + TIMEOUT
    while True:
        try:
            return child.wait(timeout=0.5)
        except subprocess.TimeoutExpired:
            late = time.monotonic() > until
            if late or os.getppid() != asker:
                child.kill()
                child.wait()
                if late:
                    print(f"The factor code was stopped after {TIMEOUT} seconds.", file=sys.stderr)
                return 1


def run(work: Path, data: Path, script: str, *, quiet: bool = False) -> int:
    work = work.resolve()
    (work / "result.parquet").unlink(missing_ok=True)
    clean = {
        "HOME": str(work),
        "TMPDIR": str(work),
        "LANG": "en_US.UTF-8",
        "PATH": f"{Path(sys.executable).parent}:/usr/bin:/bin",
    }
    guarded = [sys.executable, "-I", str(HERE / "sandbox.py"), "--guard", str(os.getpid())]
    for arguments in ((script,), ("-c", TO_PARQUET)):
        if arguments[0] == "-c" and not (work / "result.h5").exists():
            return 0  # RD-Agent itself says that the output file is missing
        done = subprocess.run(
            [*guarded, *sandboxed(work, data, *arguments)],
            cwd=work,
            env=clean,
            check=False,
            capture_output=quiet,
            start_new_session=True,
        )
        if done.returncode:
            return done.returncode
    return 0


if __name__ == "__main__":
    if sys.argv[1] == "--guard":
        raise SystemExit(guard(int(sys.argv[2]), sys.argv[3:]))
    raise SystemExit(run(Path.cwd(), Path(sys.argv[1]), sys.argv[2]))
