"""The worker's own parts that run without RD-Agent: data, look-ahead check, sandbox, budget."""

from __future__ import annotations

import importlib
import json
import os
import signal
import subprocess
import sys
import threading
import time
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

WORKER = Path(__file__).resolve().parents[1] / "workers" / "rdagent"
NAMES = ("factor_data", "sandbox", "parent", "serve_gateway", "model_gateway", "gateway_budget")
NAMES += ("gateway_provider", "gateway_chat", "gateway_usage", "gateway_embeddings", "gateway_http")
# macOS allows one sandbox level: inside another one (a build agent's shell) this cannot start.
STRICT = '(version 1)(deny default)(import "system.sb")(allow process-exec)(allow file-read*)'
TRY = ["/usr/bin/sandbox-exec", "-p", STRICT, "/usr/bin/true"]
needs_sandbox = pytest.mark.skipif(
    sys.platform != "darwin" or subprocess.run(TRY, capture_output=True).returncode != 0,
    reason="needs macOS's sandbox-exec, and no sandbox around the tests",
)
DAYS = pd.date_range("2024-01-01", periods=60, name="datetime")


@pytest.fixture
def load(monkeypatch: pytest.MonkeyPatch):
    """Import a worker file by its plain name, and forget it again after the test."""
    monkeypatch.syspath_prepend(str(WORKER / "gateway"))
    monkeypatch.syspath_prepend(str(WORKER))
    for name in NAMES:
        monkeypatch.delitem(sys.modules, name, raising=False)
    yield importlib.import_module
    for name in NAMES:
        sys.modules.pop(name, None)


def write_panel(folder: Path, close: pd.DataFrame) -> Path:
    folder.mkdir(parents=True, exist_ok=True)
    for name in ("open", "high", "low", "close", "volume"):
        close.to_parquet(folder / f"{name}.parquet")
    return folder


def prices() -> pd.DataFrame:
    steps = np.random.default_rng(3).normal(0, 0.01, (60, 3))
    close = pd.DataFrame(100 * np.exp(steps.cumsum(axis=0)), index=DAYS, columns=list("ABC"))
    close.iloc[:10, 1] = np.nan  # B lists later
    close.iloc[40:, 2] = np.nan  # C ends early
    return close


def test_the_data_has_null_rows_before_a_listing_and_none_after_the_last_bar(load, tmp_path):
    frame = load("factor_data").long_frame(write_panel(tmp_path, prices()))
    assert list(frame.columns) == ["$open", "$close", "$high", "$low", "$volume", "$factor"]
    rows = frame["$close"].groupby(level="instrument")
    assert rows.size().to_dict() == {"A": 60, "B": 60, "C": 40}
    assert rows.count().to_dict() == {"A": 60, "B": 50, "C": 40}


def test_later_bars_do_not_move_earlier_rows_of_the_data(load, tmp_path):
    data = load("factor_data")
    before = data.long_frame(write_panel(tmp_path / "one", prices()))
    changed = prices()
    changed.iloc[30:] *= 7
    after = data.long_frame(write_panel(tmp_path / "two", changed))
    early = before.index.get_level_values("datetime") < DAYS[30]
    pd.testing.assert_frame_equal(before[early], after[early])
    assert not before[~early].equals(after[~early])


def test_the_check_flags_a_factor_that_reads_later_days_and_no_other(load, tmp_path, monkeypatch):
    data, close = load("factor_data"), prices()
    random = np.random.default_rng(1)
    factors = {
        "past": lambda c: c.pct_change(5, fill_method=None),
        "peek": lambda c: c.shift(-1) / c - 1,
        "whole": lambda c: c / c.mean(),
        "random": lambda c: c * random.normal(size=c.shape),
        # A look ahead that noise, a filled gap or a tiny scale must not hide.
        "noisy": lambda c: c.shift(-1) / c - 1 + 1e-9 * random.normal(size=c.shape),
        "noisy filled": lambda c: (c.shift(-1) / c).fillna(1) + 1e-6 * random.normal(size=c.shape),
        "tiny": lambda c: (c.shift(-1) / c - 1).fillna(0) * 1e-13,
    }
    for day in data.cut_days(DAYS):
        (tmp_path / "cuts" / f"{day:%Y-%m-%d}").mkdir(parents=True)

    def run_on(code, folder, scratch):
        return None if code == "crash" else factors[code](close.loc[: folder.name])

    monkeypatch.setattr(data, "_run_on", run_on)
    found = {
        name: data.look_ahead(name, factor(close), tmp_path / "cuts", tmp_path)
        for name, factor in factors.items()
    }
    # compared, changed, errors, not told apart
    flagged = dict.fromkeys(["peek", "whole", "noisy", "noisy filled", "tiny"], (5, 5, 0, 0))
    assert found == {"past": (5, 0, 0, 0), "random": (0, 0, 0, 5)} | flagged
    assert data.look_ahead("crash", close, tmp_path / "cuts", tmp_path) == (0, 0, 5, 0)


def test_a_factor_output_becomes_a_table_or_a_plain_sentence(load):
    data = load("factor_data")
    pairs = [(DAYS[0], "A"), (DAYS[0], "B"), (DAYS[1], "A")]
    index = pd.MultiIndex.from_tuples(pairs, names=["datetime", "instrument"])
    values = pd.DataFrame({"f": [1.0, 2.0, 3.0]}, index=index)
    table = data.wide_values(values)
    assert table.loc[DAYS[0]].to_dict() == {"A": 1.0, "B": 2.0}
    pd.testing.assert_frame_equal(data.wide_values(values.swaplevel()), table)
    with pytest.raises(ValueError, match="index and one column"):
        data.wide_values(values.reset_index())
    with pytest.raises(ValueError, match="two values for one market"):
        data.wide_values(pd.concat([values, values]))


@needs_sandbox
def test_factor_code_reaches_no_file_no_network_and_no_other_process(load, tmp_path, monkeypatch):
    monkeypatch.setenv("LM_STUDIO_API_KEY", "session-token")
    work, data = tmp_path / "work", tmp_path / "data"
    work.mkdir()
    data.mkdir()
    (tmp_path / "secret").write_text("key")
    (data / "bars").write_text("bars")
    (work / "factor.py").write_text(f"""
import ctypes, json, os, socket
def start_up(pid):
    system, name = ctypes.CDLL(None, use_errno=True), (ctypes.c_int * 3)(1, 49, pid)
    size, room = ctypes.c_size_t(1 << 20), ctypes.create_string_buffer(1 << 20)
    if system.sysctl(name, 3, room, ctypes.byref(size), None, 0):
        raise OSError(ctypes.get_errno(), "refused")
tries = {{
    "data": lambda: open({str(data / "bars")!r}).read(),
    "secret": lambda: open({str(tmp_path / "secret")!r}).read(),
    "parent": lambda: start_up(os.getppid()),
    "network": lambda: socket.socket().bind(("127.0.0.1", 0)),
    "token": lambda: os.environ["LM_STUDIO_API_KEY"],
    "elsewhere": lambda: open({str(tmp_path / "new")!r}, "w"),
}}
said = {{}}
for name, attempt in tries.items():
    try: attempt(); said[name] = "reached"
    except (OSError, KeyError) as error: said[name] = "refused"
json.dump(said, open("said.json", "w"))
""")
    assert load("sandbox").run(work, data, "factor.py") == 0
    refused = dict.fromkeys(["secret", "parent", "network", "token", "elsewhere"], "refused")
    assert pd.read_json(work / "said.json", typ="series").to_dict() == {"data": "reached"} | refused


def test_the_key_file_gives_only_the_two_gateway_settings(load, tmp_path):
    path = tmp_path / "key.env"
    path.write_text(
        "# mine\nexport ALPHA_GATEWAY_API_KEY='k=1'\nOTHER=x\nALPHA_GATEWAY_API_BASE=b\n"
    )
    found = load("serve_gateway").read_key_file(path)
    assert found == {"ALPHA_GATEWAY_API_KEY": "k=1", "ALPHA_GATEWAY_API_BASE": "b"}


def test_the_caps_count_across_a_restart_and_across_runs(load, tmp_path):
    gateway, budgets = load("model_gateway"), load("gateway_budget")

    def budget(run: str):  # a new object each time: what a restarted gateway has
        settings = gateway.Settings(data_dir=tmp_path, run_id=run, chat_route="fake")
        return budgets.Budget(settings)

    for _ in range(60):
        budget("one").reserve(0.01)
    with pytest.raises(gateway.GatewayError, match="run_max_calls"):
        budget("one").reserve(0.01)
    with pytest.raises(gateway.GatewayError, match="run_max_usd"):
        budget("two").reserve(10.01)
    for run in ("two", "three", "four", "five"):
        budget(run).reserve(10)
    with pytest.raises(gateway.GatewayError, match="month_max_usd"):
        budget("six").reserve(9.5)


@needs_sandbox
def test_factor_code_leaves_no_process_and_no_link_behind(load, tmp_path):
    work, data = tmp_path / "work", tmp_path / "data"
    work.mkdir()
    data.mkdir()
    (tmp_path / "outside").write_text("mine")
    (work / "factor.py").write_text(f"""
import json, os, subprocess, sys
target = {str(tmp_path / "outside")!r}
def fork():
    if os.fork() == 0:
        os.setsid(); import time; time.sleep(30); os._exit(0)
def swap():
    open("new", "w").close(); os.rename("new", "factor.py")
tries = {{
    "fork": fork,
    "spawn": lambda: subprocess.Popen([sys.executable, "-c", "import time; time.sleep(30)"]),
    "link": lambda: os.symlink(target, "result.parquet"),
    "hard link": lambda: os.link(target, "hard"),
    "swap": swap,
    "delete": lambda: os.remove("factor.py"),
}}
said = {{}}
for name, attempt in tries.items():
    try: attempt(); said[name] = "done"
    except OSError: said[name] = "refused"
json.dump(said, open("said.json", "w"))
""")
    sandbox = load("sandbox")
    assert sandbox.run(work, data, "factor.py") == 0
    said = json.loads((work / "said.json").read_text())
    assert set(said.values()) == {"refused"} and len(said) == 6, said
    (work / "result.parquet").symlink_to(tmp_path / "outside")
    with pytest.raises(ValueError, match="link to another file"):
        sandbox.read_result(work / "result.h5")


@needs_sandbox
def test_factor_code_ends_when_the_worker_is_killed_although_it_left_its_group(tmp_path):
    work, data = tmp_path / "work", tmp_path / "data"
    work.mkdir()
    data.mkdir()
    (work / "factor.py").write_text("""
import os, time
try: os.setsid()
except OSError: pass
open("new", "w").write(str(os.getpid())); os.rename("new", "pid"); time.sleep(60)
""")
    command = [sys.executable, "-I", str(WORKER / "sandbox.py"), str(data), "factor.py"]
    asker = subprocess.Popen(command, cwd=work, start_new_session=True)
    for _ in range(100):
        if (work / "pid").exists():
            break
        time.sleep(0.1)
    pid = int((work / "pid").read_text())
    os.killpg(asker.pid, signal.SIGKILL)  # what the supervisor and the worker's own end do
    asker.wait()
    for _ in range(50):
        try:
            os.kill(pid, 0)
        except ProcessLookupError:
            return
        time.sleep(0.1)
    os.kill(pid, signal.SIGKILL)
    raise AssertionError("the factor code outlived the worker")


@pytest.fixture
def paid(load, tmp_path, monkeypatch):
    """Gateways as the supervisor starts them, with a provider that charges what the test says."""
    monkeypatch.setenv("ALPHA_GATEWAY_API_KEY", "k")
    monkeypatch.setenv("ALPHA_GATEWAY_API_BASE", "https://provider.test/v1")
    start, provider = load("serve_gateway"), load("gateway_provider")
    asked: list[dict] = []
    at_once = {"now": 0, "most": 0}

    def gateway(run: str, usage: dict, **settings):
        def post(url, body, key=None, timeout=900):
            asked.append(body)
            at_once["now"] += 1
            at_once["most"] = max(at_once.values())
            time.sleep(0.005)
            at_once["now"] -= 1
            tokens = {"prompt_tokens": 1, "completion_tokens": 1}
            message = {"message": {"content": "hello"}}
            return {"choices": [message], "usage": tokens | usage}

        monkeypatch.setattr(provider, "post_json", post)
        prices = {"api_price_in_per_mtok": 0.15, "api_price_out_per_mtok": 0.6}
        options = {"chat_route": "api", "api_model": "m", **prices, **settings}
        return start.CappedGateway(start.gateway_provider.Settings(tmp_path, run, **options))

    return gateway, asked, at_once


ASK = {"model": "alpha-chat", "messages": [{"role": "user", "content": "b"}]}


def booked(gateway) -> float:
    return gateway.budget.status()["runs"][gateway.settings.run_id]["usd"]


def test_the_caps_count_what_the_provider_charged_not_the_stated_price(paid):
    make, asked, _ = paid
    gateway = make("one", {"cost": 5.0})
    gateway.chat(ASK)
    assert booked(gateway) == pytest.approx(5.0)
    limit = {"prompt": 0.15, "completion": 0.6}
    assert asked[0]["provider"] == {"require_parameters": True, "max_price": limit}
    # 5 USD is far more than was held back, so there is no second call.
    with pytest.raises(Exception, match="budget exhausted: price_too_low"):
        gateway.chat(ASK)
    assert len(asked) == 1


def test_a_call_with_the_users_own_provider_key_counts_the_provider_cost_too(paid):
    usage = {"cost": 0.001, "is_byok": True, "cost_details": {"upstream_inference_cost": 0.002}}
    gateway = paid[0]("one", usage)
    gateway.chat(ASK)
    assert booked(gateway) == pytest.approx(0.003)


@pytest.mark.parametrize("usage", [{}, {"cost": 0.0, "is_byok": True}])
def test_a_reply_without_its_cost_stops_the_paying(paid, usage):
    gateway = paid[0]("one", usage)
    with pytest.raises(Exception, match="budget exhausted: provider_cost_unknown"):
        gateway.chat(ASK)
    assert booked(gateway) > 0  # what was held back stays counted


def test_many_calls_at_once_over_several_gateways_never_pass_a_cap(paid):
    make, asked, at_once = paid
    dear = {"api_price_out_per_mtok": 250.0}  # 4096 reserved tokens: 1.02 USD held back
    gateways = [make(f"r{n}", {"cost": 1.0}, max_concurrency=8, **dear) for n in range(6)]
    refused = []

    def ask(gateway) -> None:
        try:
            gateway.chat(ASK)
        except sys.modules["model_gateway"].GatewayError as error:
            refused.append(str(error))

    threads = [threading.Thread(target=ask, args=(g,)) for g in gateways for _ in range(12)]
    for thread in threads:
        thread.start()
    for thread in threads:
        thread.join()
    state = gateways[0].budget.status()
    assert at_once["most"] == 1
    assert {text.split(": ")[-1] for text in refused} <= {"run_max_usd", "month_max_usd"}
    assert len(asked) + len(refused) == 72
    assert 48 <= sum(entry["usd"] for entry in state["months"].values()) <= 50
    assert all(entry["usd"] <= 10 for entry in state["runs"].values())
