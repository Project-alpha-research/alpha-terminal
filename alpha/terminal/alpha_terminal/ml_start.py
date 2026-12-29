"""Start one script of the Machine Learning tab, with the lab's libraries when it is a model's.

Why it is built this way: the terminal must not load the lab, and the script of the page starts the
script of the model as a second program. So each script starts through this file, which gives the
next one the same start. Only a script of their catalogue whose library we do not have gets the
lab's folder, at the end of the path, so that our own libraries stay first. Every other script runs
as `python script.py` would run it.

It is started as a file: `python ml_start.py <site-packages of the lab> script.py [arguments]`. It
loads light modules only, because each RUN of the page waits for it.
"""

from __future__ import annotations

import importlib.util
import os
import runpy
import sys
from functools import partial
from pathlib import Path


def argv(site: str, script: str | Path, *args: str) -> list[str]:
    """The command that runs `script` through this file."""
    return [sys.executable, os.path.abspath(__file__), site, str(script), *args]


def _needs_lab(script: str) -> bool:
    from lse_terminal.ml import catalog

    scripts = Path(catalog.__file__).parent / "scripts"
    return any(
        importlib.util.find_spec(name) is None
        for model in catalog.MODELS
        if os.path.realpath(scripts / model["script"]) == script
        for name in model.get("dep_imports", [])
    )


def _main() -> None:
    site, script = sys.argv[1:3]
    # Python put our own folder first. It goes before anything else is loaded, because a module of
    # ours there could stand in front of a library with the same name.
    del sys.path[0]
    from lse_terminal.ml import env

    env.python_argv = partial(argv, site)
    real = os.path.realpath(script)
    if _needs_lab(real):
        sys.path.append(site)
    sys.path.insert(0, os.path.dirname(real))
    sys.argv = sys.argv[2:]
    runpy.run_path(script, run_name="__main__")


if __name__ == "__main__":
    _main()
