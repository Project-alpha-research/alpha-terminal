"""The two Kronos programs of the lab: what the model is given, the time, and the download's checks.

Most of it runs here, with the test double of the carried package and a pretend hub library, so a
check without the lab still catches a break. The last part needs the lab's environment
(`uv sync --frozen --project alpha/workers/lab`): the real code with tiny untrained weights made
here, so its paths are real output and mean nothing. Nothing is ever fetched from the internet.
"""

from __future__ import annotations

import hashlib
import http.server
import importlib.util
import subprocess
import sys
import threading
from pathlib import Path
from types import ModuleType, SimpleNamespace

import numpy as np
import pandas as pd
import pytest
from alpha_terminal.forecast import allow_weights, forecast, weights, weights_here
from alpha_terminal.lab import LAB_FOLDER, LabError, lab_installed, lab_python, run_lab

from alpha_core import DataError

CARRIED = LAB_FOLDER.parents[1] / "packages" / "alpha-forecast" / "src"
real_lab = pytest.mark.skipif(not lab_installed(), reason="the lab is not installed here")


@pytest.fixture(autouse=True)
def state(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("ALPHA_TERMINAL_STATE_DIR", str(tmp_path / "state"))
    for name in ("HF_HUB_OFFLINE", "HF_HOME", "HF_HUB_DISABLE_TELEMETRY"):
        monkeypatch.setenv(name, "")  # a program sets these; the old value comes back after a test


def _program(name: str, monkeypatch: pytest.MonkeyPatch) -> ModuleType:
    monkeypatch.syspath_prepend(LAB_FOLDER)
    monkeypatch.syspath_prepend(CARRIED)
    monkeypatch.setattr("importlib.metadata.version", lambda _name: "0")  # not installed here
    spec = importlib.util.spec_from_file_location(f"lab_{name}", LAB_FOLDER / f"{name}.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def _question(frame: pd.DataFrame, asked: list[int], **more) -> dict:
    return {"symbol": "X", "days_asked": asked, "days": 5, "context": 200, "paths": 4, "seed": 7,
            "seconds": 60, "model": {"kind": "fake"},
            "bars": {c: frame[c].to_numpy(float) for c in frame}} | more  # fmt: skip


def test_the_model_never_sees_a_bar_after_the_day_it_is_asked_for(
    walk400: pd.DataFrame, monkeypatch: pytest.MonkeyPatch
) -> None:
    program = _program("kronos_paths", monkeypatch)
    changed = walk400.copy()
    changed.loc[390:, ["open", "high", "low", "close"]] *= 1.5
    one = program.main(_question(walk400, [399, 389]))["closes"]
    two = program.main(_question(changed, [399, 389]))["closes"]
    assert np.array_equal(one[1], two[1])  # the double's paths change with any bar it is given
    assert not np.array_equal(one[0], two[0])


def test_the_model_is_given_the_context_and_no_more(
    walk400: pd.DataFrame, monkeypatch: pytest.MonkeyPatch
) -> None:
    program = _program("kronos_paths", monkeypatch)
    bars = program._window(_question(walk400, [399]), 389)
    assert len(bars) == 200
    assert bars[-1].ts.timestamp() == walk400["ts"][389]


def test_the_model_is_asked_without_cutting_its_far_choices(
    walk400: pd.DataFrame, monkeypatch: pytest.MonkeyPatch
) -> None:
    program, calls = _program("kronos_paths", monkeypatch), []

    class Double:
        def forecast(self, bars, **more):
            calls.append((bars[-1].ts.timestamp(), more))
            return program.FakeForecaster().forecast(bars, **more)

    monkeypatch.setattr(program, "_forecaster", lambda _model: Double())
    assert program.main(_question(walk400, [399, 389]))["done"] == [399, 389]
    assert [day for day, _ in calls] == [walk400["ts"][399], walk400["ts"][389]]
    seeds = [more.pop("seed") for _, more in calls]
    assert len(set(seeds)) == 2
    assert [more for _, more in calls] == [{"horizon": 5, "sample_count": 4, "top_p": 1.0}] * 2


def test_earlier_days_stop_when_the_seconds_are_used(
    walk400: pd.DataFrame, monkeypatch: pytest.MonkeyPatch
) -> None:
    program = _program("kronos_paths", monkeypatch)
    ticks = iter(range(10_000))
    monkeypatch.setattr(program, "time", SimpleNamespace(monotonic=lambda: float(next(ticks))))
    asked = list(range(399, 299, -5))
    some = program.main(_question(walk400, asked, seconds=10))
    assert 1 < len(some["done"]) < 10
    assert some["done"] == asked[: len(some["done"])]
    assert program.main(_question(walk400, asked, seconds=0))["done"] == [399]  # today, always
    assert program.main(_question(walk400, asked, seconds=9_000))["done"] == asked


def test_a_day_without_a_usable_path_is_skipped_and_named(
    walk400: pd.DataFrame, monkeypatch: pytest.MonkeyPatch
) -> None:
    program = _program("kronos_paths", monkeypatch)
    bad = {walk400["ts"][394]}

    class Double(program.FakeForecaster):
        def forecast(self, bars, **more):
            if bars[-1].ts.timestamp() in bad:
                raise DataError("SampledPath.close must be > 0, got -1.0")
            return super().forecast(bars, **more)

    monkeypatch.setattr(program, "FakeForecaster", Double)
    found = program.main(_question(walk400, [399, 394, 389]))
    assert (found["done"], found["skipped"]) == ([399, 389], [394])
    bad.add(walk400["ts"][399])
    with pytest.raises(program.ProgramError, match="^Kronos sampled a price of zero or less, so"):
        program.main(_question(walk400, [399, 394]))


FILES = {"config.json": b'{"a": 1}', "model.safetensors": b"numbers"}


def _repo(name: str, files: dict[str, bytes]) -> dict:
    git = subprocess.run(["git", "hash-object", "--stdin"], input=files["config.json"],
                         capture_output=True, check=True)  # fmt: skip
    large = hashlib.sha256(files["model.safetensors"]).hexdigest()
    return {"id": name, "revision": "abc", "bytes": 1, "files": {
        "config.json": ("git", git.stdout.decode().strip()),
        "model.safetensors": ("sha256", large)}}  # fmt: skip


@pytest.fixture
def hub(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> SimpleNamespace:
    """The download program, with a pretend hub library that writes down how it was asked."""
    sent, asked = dict(FILES), []

    def hf_hub_download(repo_id: str, name: str, **options) -> str:
        asked.append({"id": repo_id, "name": name, **options})
        blob, link = tmp_path / f"blob-{len(asked)}", tmp_path / f"link-{len(asked)}"
        blob.write_bytes(sent[name])
        link.symlink_to(blob)
        return str(link)

    library, errors = ModuleType("huggingface_hub"), ModuleType("huggingface_hub.errors")
    library.hf_hub_download, errors.HfHubHTTPError = hf_hub_download, ConnectionError
    monkeypatch.setitem(sys.modules, "huggingface_hub", library)
    monkeypatch.setitem(sys.modules, "huggingface_hub.errors", errors)
    program = _program("kronos_weights", monkeypatch)
    question = {"repos": [_repo("a/model", FILES)], "cache": str(tmp_path), "endpoint": None}
    return SimpleNamespace(program=program, question=question, sent=sent, asked=asked)


def test_the_download_asks_for_a_fixed_revision_and_sends_no_token(hub: SimpleNamespace) -> None:
    kept = hub.program.main(hub.question)["files"]
    assert [Path(path).read_bytes() for path in kept] == list(FILES.values())
    assert [(a["name"], a["revision"], a["token"]) for a in hub.asked] == [
        ("config.json", "abc", False),
        ("model.safetensors", "abc", False),
    ]


@pytest.mark.parametrize("name", list(FILES))
def test_a_file_that_is_not_the_expected_one_is_refused_and_removed(
    hub: SimpleNamespace, tmp_path: Path, name: str
) -> None:
    hub.sent[name] = b"something else"
    with pytest.raises(hub.program.ProgramError, match=f"^The file {name} .* so it was removed.$"):
        hub.program.main(hub.question)
    assert b"something else" not in [path.read_bytes() for path in tmp_path.glob("blob-*")]


def test_every_file_of_the_real_weights_has_a_checksum() -> None:
    for repo in weights.REPOS:
        assert {name: kind for name, (kind, _) in repo["files"].items()} == {
            "config.json": "git",
            "model.safetensors": "sha256",
        }
        assert [len(value) for _, value in repo["files"].values()] == [40, 64]
        assert len(repo["revision"]) == 40


# From here on: the real engines.

_TINY = """
import sys, torch
from alpha_forecast._vendor.kronos import Kronos, KronosTokenizer
torch.manual_seed(0)
drop = dict(ffn_dropout_p=0.0, resid_dropout_p=0.0)
size = dict(d_model=32, n_heads=2, ff_dim=64, attn_dropout_p=0.0)
Kronos(s1_bits=4, s2_bits=4, n_layers=1, token_dropout_p=0.0, learn_te=True, **size,
       **drop).save_pretrained(sys.argv[1] + "/model")
KronosTokenizer(d_in=6, n_enc_layers=2, n_dec_layers=2, s1_bits=4, s2_bits=4, beta=0.05, gamma0=1.0,
                gamma=1.1, zeta=0.05, group_size=4, **size, **drop
                ).save_pretrained(sys.argv[1] + "/tokenizer")
"""


@pytest.fixture(scope="module")
def tiny(tmp_path_factory: pytest.TempPathFactory) -> Path:
    folder = tmp_path_factory.mktemp("tiny")
    subprocess.run([str(lab_python()), "-c", _TINY, str(folder)], check=True)
    return folder


@real_lab
def test_kronos_code_gives_30_different_paths_and_the_same_ones_again(
    tiny: Path, walk400: pd.DataFrame
) -> None:
    one = forecast("X", df=walk400, weights=tiny, earlier=3).data
    two = forecast("X", df=walk400, weights=tiny, earlier=1).data
    assert one["range"] == two["range"]
    assert one["record"][-1] == two["record"][-1]
    assert all(low < high for low, high in zip(one["range"]["low"], one["range"]["high"],
                                               strict=True))  # fmt: skip
    assert len(one["record"]) == 3


@real_lab
def test_the_real_model_never_sees_a_later_bar(tiny: Path, walk400: pd.DataFrame) -> None:
    changed = walk400.copy()
    changed.loc[390:, ["open", "high", "low", "close"]] *= 1.5
    model = {"kind": "kronos", "model": f"{tiny}/model", "tokenizer": f"{tiny}/tokenizer",
             "model_revision": "", "tokenizer_revision": "", "cache": None}  # fmt: skip
    one, two = (
        run_lab("kronos_paths", _question(frame, [389, 399], model=model), 90)["closes"]
        for frame in (walk400, changed)
    )
    assert np.array_equal(one[0], two[0])
    assert not np.array_equal(one[1], two[1])


@real_lab
def test_weights_that_are_not_here_are_an_error_and_never_a_download(
    walk400: pd.DataFrame, tmp_path: Path
) -> None:
    model = {"kind": "kronos", "model": "nobody/none", "tokenizer": "nobody/none",
             "model_revision": "main", "tokenizer_revision": "main",
             "cache": str(tmp_path)}  # fmt: skip
    with pytest.raises(LabError, match="^The Kronos weights are not on this computer.$"):
        run_lab("kronos_paths", _question(walk400, [399], model=model), 90)


@pytest.fixture
def local_hub(tiny: Path):
    """A pretend huggingface.co on this computer that serves the tiny weights."""
    folders = {r["id"]: tiny / name for r, name in zip(weights.REPOS, ("model", "tokenizer"),
                                                       strict=True)}  # fmt: skip
    revisions, seen = {r["id"]: r["revision"] for r in weights.REPOS}, []

    class Hub(http.server.BaseHTTPRequestHandler):
        def log_message(self, *_) -> None:
            seen.append(self.headers.get("authorization"))

        def do_HEAD(self) -> None:
            parts = self.path.split("?")[0].strip("/").split("/")  # owner/name/resolve/rev/file
            name = "/".join(parts[:2])
            data = (folders[name] / parts[4]).read_bytes()
            self.send_response(200)
            self.send_header("Content-Length", str(len(data)))
            self.send_header("ETag", f'"{hashlib.sha256(data).hexdigest()}"')
            self.send_header("X-Repo-Commit", revisions[name])
            self.end_headers()
            if self.command == "GET":
                self.wfile.write(data)

        do_GET = do_HEAD

    server = http.server.ThreadingHTTPServer(("127.0.0.1", 0), Hub)
    threading.Thread(target=server.serve_forever, daemon=True).start()
    yield SimpleNamespace(url=f"http://127.0.0.1:{server.server_port}", folders=folders, seen=seen)
    server.shutdown()


@real_lab
def test_the_real_hub_library_fetches_checks_and_then_works_offline(
    local_hub: SimpleNamespace, walk400: pd.DataFrame, monkeypatch: pytest.MonkeyPatch
) -> None:
    with pytest.raises(LabError, match="is not the expected one, so it was removed"):
        allow_weights(endpoint=local_hub.url)  # the tiny files are not the published ones
    assert not weights_here()
    tiny_repos = tuple(
        repo | {"files": _repo("", {f: (local_hub.folders[repo["id"]] / f).read_bytes()
                                    for f in repo["files"]})["files"]}
        for repo in weights.REPOS
    )  # fmt: skip
    monkeypatch.setattr(weights, "REPOS", tiny_repos)
    (weights.weights_folder() / "token").write_text("a-made-up-token")
    assert "are on this computer" in allow_weights(endpoint=local_hub.url)
    assert weights_here()
    assert local_hub.seen and not any(local_hub.seen)  # no request carried a token
    assert "sampled by Kronos-small" in str(forecast("X", df=walk400, earlier=1))
