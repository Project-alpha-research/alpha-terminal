"""The Machine Learning models use the lab's libraries, and a run with an empty figure ends."""

from __future__ import annotations

import asyncio
import importlib
import json
import logging
import subprocess
import sys
import textwrap
import time
from importlib import metadata
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
from alpha_terminal import lab
from alpha_terminal.launcher import build_app
from fastapi import FastAPI
from fastapi.testclient import TestClient
from lse_terminal.engine import server
from lse_terminal.ml import blueprint, catalog, env, runner
from lse_terminal.providers import userdata

NO_LAB = (
    "ALPHA takes these libraries from its lab, which is not installed on this computer. "
    'Ask the assistant: "Install ALPHA\'s lab." It is a download of several GB.'
)
NOT_FINITE = '{"metrics": {"a": NaN, "b": 1.5}, "list": [Infinity, 2]}'


@pytest.fixture(autouse=True)
def _their_names_come_back(monkeypatch: pytest.MonkeyPatch) -> None:
    """`build_app` replaces names in their modules; each test starts from theirs, and gives back."""
    for module, names in (
        (
            env,
            (
                "python_argv",
                "dep_installed",
                "dep_status",
                "gpu_info",
                "packages_dir_str",
                "_gpu_cache",
            ),
        ),
        (runner, ("python_argv",)),
        (blueprint, ("python_argv",)),
    ):
        for name in names:
            monkeypatch.setattr(module, name, getattr(module, name))
    importlib.reload(env)
    runner.python_argv = blueprint.python_argv = env.python_argv


@pytest.fixture
def no_lab(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Path:
    folder = tmp_path / "lab"
    monkeypatch.setattr(lab, "LAB_FOLDER", folder)
    return folder


@pytest.fixture
def site(no_lab: Path) -> Path:
    """A made-up lab that holds one library, scikit-learn 9.9."""
    python = f"python{sys.version_info.major}.{sys.version_info.minor}"
    folder = no_lab / ".venv" / "lib" / python / "site-packages"
    _package(folder, "sklearn", "scikit_learn", "9.9")
    return folder


def _package(site: Path, name: str, record: str, version: str) -> None:
    (site / name).mkdir(parents=True)
    (site / name / "__init__.py").write_text('WHERE = "lab"\n')
    info = site / f"{record}-{version}.dist-info"
    info.mkdir()
    (info / "METADATA").write_text(f"Metadata-Version: 2.1\nName: {record}\nVersion: {version}\n")


def client(app: FastAPI) -> TestClient:
    return TestClient(app, base_url="http://127.0.0.1")


def ended(app: FastAPI, job: runner.MLJob) -> runner.MLJob:
    end = time.monotonic() + 60
    cursor, finished = 0, False
    while not finished:
        assert time.monotonic() < end, list(job.lines)
        _, cursor, finished = app.state.ml_jobs.wait_lines(job, cursor, timeout=1)
    return job


def run_code(app: FastAPI, code: str) -> runner.MLJob:
    return ended(app, app.state.ml_jobs.start_code(textwrap.dedent(code)))


def bars(volume: int = 1000) -> pd.DataFrame:
    close = 100 + np.cumsum(np.random.default_rng(7).normal(0, 1, 250))
    return pd.DataFrame(
        {
            "ts": pd.date_range("2020-01-01", periods=250, freq="D").as_unit("s").astype("int64"),
            "open": close,
            "high": close + 1 + np.arange(250) % 3,
            "low": close - 1,
            "close": close,
            "volume": volume,
        }
    )


def test_the_page_shows_what_the_lab_holds(site: Path) -> None:
    before = list(sys.path)
    page = client(build_app())
    shown = page.get("/api/ml/env").json()
    assert shown["packages_dir"] == (
        f"this Python environment (site-packages) and ALPHA's lab ({site})"
    )
    deps = shown["deps"]
    assert (deps["scikit-learn"]["installed"], deps["scikit-learn"]["version"]) == (True, "9.9")
    assert (deps["torch"]["installed"], deps["torch"]["version"]) == (False, None)
    assert deps["scipy"]["version"] == metadata.version("scipy")
    ready = {m["key"]: m["ready"] for m in page.get("/api/ml/models").json()["models"]}
    assert ready["random_forest"] and not ready["xgboost_price"]
    assert "sklearn" not in sys.modules
    assert sys.path == before


def test_the_badge_asks_the_python_of_the_lab(
    site: Path, no_lab: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    page = client(build_app())
    assert page.get("/api/ml/env").json()["gpu"]["torch"] is None
    _package(site, "torch", "torch", "9.1")
    python = no_lab / ".venv" / "bin" / "python"
    python.parent.mkdir()
    asked = no_lab / "asked"
    python.write_text(
        f'#!/bin/sh\necho "$LSE_API_KEY." >> "{asked}"\n'
        'echo \'{"torch": "9.1", "cuda": false, "mps": true}\'\n'
    )
    python.chmod(0o755)
    monkeypatch.setenv("LSE_API_KEY", "made-up")
    for query in ("", "", "?refresh=1"):
        gpu = page.get(f"/api/ml/env{query}").json()["gpu"]
        assert gpu == {"torch": "9.1", "cuda": False, "mps": True}
    assert asked.read_text() == ".\n.\n"  # kept until a refresh, and never given the key
    python.write_text("#!/bin/sh\nexit 1\n")
    gpu = page.get("/api/ml/env?refresh=1").json()["gpu"]
    assert (gpu["torch"], gpu["cuda"]) == ("unknown", False)


def test_only_a_model_without_its_library_gets_the_lab(
    site: Path, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    script = tmp_path / "needs.py"
    script.write_text(
        "import sys, numpy, sklearn\n"
        "print(sklearn.WHERE)\nprint(numpy.__file__)\nprint(sys.path[-1])\n"
        "print('[RESULTS_JSON]\\n{}\\n[/RESULTS_JSON]')\n"
    )
    plain = tmp_path / "plain.py"
    plain.write_text(
        "import sys\nprint(sys.path)\nprint('[RESULTS_JSON]\\n{}\\n[/RESULTS_JSON]')\n"
    )
    models = [
        {"key": "needs", "name": "Needs", "script": str(script), "dep_imports": ["sklearn"]},
        {"key": "plain", "name": "Plain", "script": str(plain), "dep_imports": ["scipy"]},
    ]
    # The program that starts has a catalogue of its own, so the made-up models are put into it.
    start = tmp_path / "start"
    start.mkdir()
    (start / "sitecustomize.py").write_text(
        f"from lse_terminal.ml import catalog\ncatalog.MODELS += {models!r}\n"
    )
    monkeypatch.setenv("PYTHONPATH", str(start))
    app = build_app()
    needs, without = (
        ended(app, app.state.ml_jobs.start(model, bars(), "made up", {})) for model in models
    )
    assert needs.status == "done", needs.error
    assert list(needs.lines) == ["lab", np.__file__, str(site)]
    assert without.status == "done", without.error
    assert str(site) not in without.lines[0]


def test_a_script_of_the_page_starts_as_python_starts_it(site: Path, tmp_path: Path) -> None:
    app = build_app()
    code = "import sys\nprint(sys.argv)\nprint(__name__)\nprint(sys.path[0])\nprint(sys.path)\n"
    job = run_code(app, code)
    script = tmp_path / "plain" / "blueprint_run.py"
    script.parent.mkdir()
    script.write_text(code)
    plain = subprocess.run(
        [sys.executable, str(script)], capture_output=True, text=True, check=True
    ).stdout.splitlines()
    folder = str(app.state.ml_jobs.jobs_dir / job.id)
    assert [line.replace(folder, str(script.parent)) for line in job.lines][:3] == plain[:3]
    assert str(site) not in job.lines[3]


def test_a_script_that_fails_ends_with_its_own_line(site: Path) -> None:
    job = run_code(build_app(), "x = 1\nraise ValueError('mine')\n")
    assert (job.status, job.returncode) == ("error", 1)
    assert job.lines[-1] == "ValueError: mine"
    assert any('blueprint_run.py", line 2' in line for line in job.lines)


def test_the_script_of_the_page_starts_the_script_of_the_model(site: Path) -> None:
    userdata.import_csv("RIVER", bars().rename(columns={"ts": "time"}).to_csv(index=False))
    call = """
        from lse_terminal.ml import blueprint, env
        print(env.python_argv("model.py"))
        blueprint.train(model="{}", dataset="RIVER", timeframe="1d", bars=250)
    """
    app = build_app()
    job = run_code(app, call.format("kalman"))
    assert job.status == "done", list(job.lines)
    assert job.results
    assert str(site) in job.lines[0]
    # The made-up library is empty, so the model that needs it fails inside it, not before it.
    failed = run_code(app, call.format("random_forest"))
    assert any("sklearn.ensemble" in line for line in failed.lines), list(failed.lines)
    assert not any("No module named 'sklearn'" in line for line in failed.lines)


def _strict(text: str) -> dict:
    def refuse(name: str) -> None:
        raise ValueError(f"{name} is not JSON")

    return json.loads(text, parse_constant=refuse)


def _end_frame(page: TestClient, job_id: str) -> dict:
    with page.websocket_connect(f"ws://127.0.0.1/api/ml/jobs/{job_id}/stream") as socket:
        while True:
            frame = _strict(socket.receive_text())
            if frame["type"] != "line":
                return frame


def test_a_figure_that_is_no_number_is_empty(no_lab: Path) -> None:
    app = build_app()
    page = client(app)
    job = app.state.ml_jobs.start_code(
        f"print('''[RESULTS_JSON]\n{NOT_FINITE}\n[/RESULTS_JSON]''')"
    )
    clean = {"metrics": {"a": None, "b": 1.5}, "list": [None, 2]}
    frame = _end_frame(page, job.id)
    assert (frame["type"], frame["status"], frame["results"]) == ("end", "done", clean)
    answer = page.get(f"/api/ml/jobs/{job.id}")
    assert (answer.status_code, _strict(answer.text)["results"]) == (200, clean)


def test_a_result_kept_on_disk_is_cleaned_too(no_lab: Path) -> None:
    app = build_app()
    (app.state.ml_jobs.jobs_dir / "old.json").write_text(
        f'{{"id": "old", "results": {NOT_FINITE}}}'
    )
    answer = client(app).get("/api/ml/jobs/old")
    assert answer.status_code == 200
    assert _strict(answer.text)["results"]["metrics"] == {"a": None, "b": 1.5}
    assert client(app).get("/api/ml/jobs/none").status_code == 404


def test_the_copula_model_ends_on_a_file_without_volume(no_lab: Path) -> None:
    app = build_app()
    model = catalog.get_model("copula")
    job = app.state.ml_jobs.start(model, bars(volume=0), "index", {}, timeframe="1d")
    frame = _end_frame(client(app), job.id)
    assert frame["status"] == "done", frame["error"]
    assert frame["results"]["metrics"]["correlation_price_volume"] is None


def test_without_the_lab_the_page_is_theirs_and_the_button_says_what_to_do(
    no_lab: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    theirs = client(server.create_app()).get("/api/ml/env").json()
    page = client(build_app())
    assert page.get("/api/ml/env").json() == theirs
    assert env.python_argv("a.py", "--b") == [sys.executable, "a.py", "--b"]

    def refuse(*_args: object, **_kwargs: object) -> None:
        raise AssertionError("a program was started")

    monkeypatch.setattr(subprocess, "Popen", refuse)
    monkeypatch.setattr(asyncio, "create_subprocess_exec", refuse)
    with page.websocket_connect("ws://127.0.0.1/api/ml/install?packages=torch") as socket:
        assert socket.receive_json() == {"type": "error", "message": NO_LAB}
        assert socket.receive()["type"] == "websocket.close"


def test_the_start_goes_on_when_one_of_their_names_is_gone(
    site: Path, monkeypatch: pytest.MonkeyPatch, caplog: pytest.LogCaptureFixture
) -> None:
    monkeypatch.delattr(env, "python_argv")
    with caplog.at_level(logging.WARNING, logger="alpha_terminal.ml_lab"):
        page = client(build_app())
    said = [r.getMessage() for r in caplog.records if r.name == "alpha_terminal.ml_lab"]
    assert len(said) == 1
    assert "lse_terminal.ml.env.python_argv" in said[0]
    assert page.get("/api/ml/env").json()["deps"]["scikit-learn"]["installed"] is False
