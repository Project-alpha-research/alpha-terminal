"""The leak label of each machine-learning script, and planted proofs of nine of them.

No training library is installed, so no model is trained here. A proof runs lines taken from the
script itself on small arrays, changes the test rows only, and looks at what training would see.
"""

from __future__ import annotations

import hashlib
import shutil
import textwrap
import tomllib
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import numpy as np
import pandas as pd
import pytest
from alpha_terminal import ml_leaks
from alpha_terminal.ml_leaks import leak_label, leak_table
from lse_terminal.ml.catalog import MODELS
from lse_terminal.ml.runner import SCRIPTS_DIR

RECORD = tomllib.loads(Path(ml_leaks.__file__).with_suffix(".toml").read_text(encoding="utf-8"))
NOT_CHECKED = "not checked for leaks"
DOWN = (
    "The newest bars, as many as the prediction horizon, count as 'down' in the test score, "
    "although their outcome is not known yet."
)
BEWARE = {
    "arima_forecast": "Its forecast starts where the training part ends, not at the newest bar, "
    "so do not read it as a forecast from today.",
    "garch_volatility": "Its forecast and its loss figures start where the training part ends, "
    "not at the newest bar. EGARCH works only with a forecast horizon of 1.",
    "xgboost_price": DOWN,
    "random_forest": DOWN,
}


def _sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _copy(tmp_path: Path) -> Path:
    return Path(shutil.copytree(SCRIPTS_DIR, tmp_path / "scripts"))


def test_every_script_of_the_catalogue_has_an_entry() -> None:
    assert {key: entry["path"] for key, entry in RECORD["scripts"].items()} == {
        model["key"]: model["script"] for model in MODELS
    }


def test_every_recorded_hash_equals_its_file() -> None:
    recorded = {entry["path"]: entry["sha256"] for entry in RECORD["scripts"].values()}
    recorded["utils.py"] = RECORD["utils_sha256"]
    changed = [path for path, sha256 in recorded.items() if _sha256(SCRIPTS_DIR / path) != sha256]
    assert not changed, f"Read these scripts again, then update ml_leaks.toml: {changed}"


def test_every_entry_shows_its_line() -> None:
    for key, entry in RECORD["scripts"].items():
        lines = (SCRIPTS_DIR / entry["path"]).read_text(encoding="utf-8").splitlines()
        assert lines[entry["line"] - 1].strip() == entry["code"], key
        assert entry["reason"], key


@pytest.mark.parametrize(
    "name",
    [
        "xgboost_price",
        "XGBoost Price Predictor",
        "xgboost_classifier",
        "xgboost_classifier.py",
        "xgboost price predictor",
        "XGBoost-Price",
    ],
)
def test_one_script_answers_to_all_its_names(name: str) -> None:
    reason = RECORD["scripts"]["xgboost_price"]["reason"]
    assert leak_label(name) == f"leak found: {reason} Beware: {DOWN}"


def test_a_script_without_a_leak_says_what_was_checked() -> None:
    label = leak_label("prophet_forecast")
    assert label == "no leak found: " + RECORD["scripts"]["prophet_forecast"]["reason"]


def test_a_script_with_wrong_numbers_says_so_under_each_of_its_names() -> None:
    for model in MODELS:
        entry = RECORD["scripts"][model["key"]]
        for name in (model["key"], model["name"], Path(model["script"]).name):
            label = leak_label(name)
            if model["key"] in BEWARE:
                assert label.endswith(f"{entry['reason']} Beware: {BEWARE[model['key']]}"), name
            else:
                assert label.endswith(entry["reason"]) and "Beware:" not in label, name


def test_a_script_changed_by_one_byte_shows_no_beware(tmp_path: Path) -> None:
    scripts = _copy(tmp_path)
    script = scripts / RECORD["scripts"]["arima_forecast"]["path"]
    raw = script.read_bytes()
    script.write_bytes(raw[:-1] + bytes([raw[-1] ^ 1]))
    assert leak_label("arima_forecast", scripts) == NOT_CHECKED


def test_a_script_without_a_test_part_says_so() -> None:
    assert leak_label("wavelet").startswith(
        "no test score: this script has no separate test part, "
        "so its numbers say nothing about new data"
    )
    assert "later bars" in leak_label("wavelet")


def test_an_unknown_name_says_so_and_gives_near_names() -> None:
    assert leak_label("nope") == (
        'There is no Machine Learning script named "nope". leak_table() lists them all.'
    )
    near = leak_label("lstm price forcast")
    head = 'There is no Machine Learning script named "lstm price forcast". Near names: '
    assert near.startswith(f"{head}LSTM Price Forecast")
    assert leak_label("lstm price forecast").startswith("leak found: ")


def test_a_changed_script_is_not_checked(tmp_path: Path) -> None:
    scripts = _copy(tmp_path)
    assert leak_label("mlp", scripts) == leak_label("mlp") != NOT_CHECKED
    with (scripts / "classification/mlp_classifier.py").open("a") as file:
        file.write("# changed\n")
    assert leak_label("mlp", scripts) == NOT_CHECKED
    assert leak_label("lightgbm", scripts) != NOT_CHECKED


def test_a_missing_script_is_not_checked(tmp_path: Path) -> None:
    scripts = _copy(tmp_path)
    (scripts / "classification/mlp_classifier.py").unlink()
    assert leak_label("mlp", scripts) == NOT_CHECKED


def test_a_changed_utils_leaves_every_script_unchecked(tmp_path: Path) -> None:
    scripts = _copy(tmp_path)
    with (scripts / "utils.py").open("a") as file:
        file.write("# changed\n")
    assert {leak_label(model["key"], scripts) for model in MODELS} == {NOT_CHECKED}


def test_the_table_prints_key_name_and_label(capsys: pytest.CaptureFixture[str]) -> None:
    leak_table()
    assert capsys.readouterr().out.splitlines() == [
        f"{model['key']} ({model['name']}): {leak_label(model['key'])}" for model in MODELS
    ]


def _run(key: str, first: str, last: str, names: dict[str, Any]) -> dict[str, Any]:
    """Run the script's own lines, from the one that starts with `first` to the next `last`."""
    lines = (SCRIPTS_DIR / RECORD["scripts"][key]["path"]).read_text(encoding="utf-8").splitlines()
    start = next(i for i, line in enumerate(lines) if line.strip().startswith(first))
    stop = next(i for i in range(start, len(lines)) if lines[i].strip().startswith(last))
    names = {"np": np, **names}
    exec(textwrap.dedent("\n".join(lines[start : stop + 1])), names)
    return names


def _walk(bars: int) -> np.ndarray:
    return 100.0 + np.random.default_rng(7).normal(size=bars).cumsum()


def _with_tail(values: np.ndarray, start: int, value: float) -> np.ndarray:
    changed = values.copy()
    changed[start:] = value
    return changed


def _classifier_split(key: str, close: np.ndarray) -> dict[str, Any]:
    """105 bars and a horizon of 5 give 100 rows: 80 to train on, and bar 80 opens the test."""
    names = {
        "df": pd.DataFrame({"close": close}),
        "feature_names": ["close"],
        "args": SimpleNamespace(target_horizon=5, test_size=20),
    }
    return _run(key, "close = df", "y_train, y_test =", names)


def test_leak_mlp_scales_training_rows_with_test_rows() -> None:
    assert leak_label("mlp").startswith("leak found")
    close = _walk(105)
    before = _classifier_split("mlp", close)["X_train"]
    after = _classifier_split("mlp", _with_tail(close, 80, 500.0))["X_train"]
    assert len(before) == 80
    assert np.all(before != after)


def test_leak_lightgbm_training_labels_read_test_prices() -> None:
    assert leak_label("lightgbm").startswith("leak found")
    close = _walk(105)
    low = _classifier_split("lightgbm", _with_tail(close, 80, 0.0))["y_train"]
    high = _classifier_split("lightgbm", _with_tail(close, 80, 500.0))["y_train"]
    assert low[:75].tolist() == high[:75].tolist()
    assert (low[75:].tolist(), high[75:].tolist()) == ([0] * 5, [1] * 5)


def test_leak_cnn_training_labels_read_test_prices() -> None:
    assert leak_label("cnn_pattern").startswith("leak found")

    def labels(tail: float) -> list[int]:
        # Windows of 10 bars: 100 rows, 80 to train on, and the first test row stands at bar 90.
        names = {"close": _with_tail(_walk(115), 90, tail), "ws": 10, "horizon": 5}
        found = _run("cnn_pattern", "windows, labels =", "y_train, y_test =", names)
        return found["y_train"].tolist()

    assert labels(0.0)[:75] == labels(500.0)[:75]
    assert (labels(0.0)[75:], labels(500.0)[75:]) == ([0] * 5, [1] * 5)


class _Model:
    """Stands in for ARIMA and arch: its forecast moves with every value it was fitted on."""

    def __init__(self, history: Any, **_: Any) -> None:
        self.level = float(np.sum(np.square(history)))
        self.variance = SimpleNamespace(values=np.array([[self.level]]))

    def fit(self, **_: Any) -> _Model:
        return self

    def forecast(self, steps: int = 0, horizon: int = 0) -> Any:
        return [self.level] if steps else self


def test_no_leak_arima_fits_on_earlier_prices_only() -> None:
    assert leak_label("arima_forecast").startswith("no leak found")

    def evaluate(series: np.ndarray) -> dict[str, Any]:
        names = {"series": series, "test_size_pct": 0.2, "forecast_horizon": 30, "ARIMA": _Model}
        names |= {"p": 2, "d": 1, "q": 2, "trend": "t"}
        names = _run("arima_forecast", "split_idx =", "test = series", names)
        names = _run("arima_forecast", "diffed = train", "coeffs = np.zeros", names)
        last = "predictions.append(float(history[-1]))"
        return _run("arima_forecast", "predictions = []", last, names)

    # Bar 80 opens the test; the change starts at bar 90, which is test step 10.
    before, after = evaluate(_walk(100)), evaluate(_with_tail(_walk(100), 90, 500.0))
    assert before["train"].tolist() == after["train"].tolist() == _walk(100)[:80].tolist()
    assert before["coeffs"].tolist() == after["coeffs"].tolist()
    assert before["predictions"][:11] == after["predictions"][:11]
    assert before["predictions"][15] != after["predictions"][15]


def test_no_leak_garch_fits_on_earlier_returns_only() -> None:
    assert leak_label("garch_volatility").startswith("no leak found")

    def evaluate(returns: np.ndarray) -> dict[str, Any]:
        names = {"returns": returns, "test_size_pct": 0.2, "arch_model": _Model}
        names |= {"vol_model": "GARCH", "p_order": 1, "o_order": 0, "q_order": 1}
        names |= {"mean_model": "Constant", "distribution": "t", "rescale": True}
        names = _run("garch_volatility", "split_idx =", "test_returns =", names)
        return _run("garch_volatility", "realized_vol = []", "predicted_vol.append", names)

    returns = np.random.default_rng(7).normal(size=100)
    before, after = evaluate(returns), evaluate(_with_tail(returns, 90, 50.0))
    assert before["train_returns"].tolist() == after["train_returns"].tolist()
    assert len(before["train_returns"]) == 80
    assert before["predicted_vol"][:11] == after["predicted_vol"][:11]
    assert before["predicted_vol"][15] != after["predicted_vol"][15]


def test_beware_arima_forecasts_from_the_end_of_the_training_part() -> None:
    def forecast(series: np.ndarray) -> list[float]:
        names = {"series": series, "test_size_pct": 0.2, "forecast_horizon": 30, "ARIMA": _Model}
        names |= {"p": 2, "d": 1, "q": 2, "trend": "t"}
        names = _run("arima_forecast", "split_idx =", "test = series", names)
        for line in ("model = ARIMA(train, order=(p", "fit_result = model.fit()"):
            names = _run("arima_forecast", line, line, names)
        last = "forecast_values ="
        return _run("arima_forecast", "forecast = fit_result", last, names)["forecast_values"]

    # Bar 80 opens the test: the newest 10 prices move nothing, the last training price does.
    before = forecast(_walk(100))
    assert forecast(_with_tail(_walk(100), 90, 500.0)) == before
    assert forecast(_with_tail(_walk(100), 79, 500.0)) != before


def test_beware_garch_forecasts_from_the_end_of_the_training_part() -> None:
    def forecast(returns: np.ndarray) -> list[float]:
        names = {"returns": returns, "test_size_pct": 0.2, "arch_model": _Model}
        names |= {"vol_model": "GARCH", "p_order": 1, "o_order": 0, "q_order": 1}
        names |= {"mean_model": "Constant", "distribution": "t", "rescale": True}
        names = _run("garch_volatility", "split_idx =", "test_returns =", names)
        names = _run("garch_volatility", "am = arch_model(", "result = am.fit(", names)
        names["forecast_horizon"] = 30
        last = "forecast_vol ="
        return _run("garch_volatility", "forecast_result =", last, names)["forecast_vol"]

    returns = np.random.default_rng(7).normal(size=100)
    before = forecast(returns)
    assert forecast(_with_tail(returns, 90, 50.0)) == before
    assert forecast(_with_tail(returns, 79, 50.0)) != before


@pytest.mark.parametrize(("key", "quote"), [("xgboost_price", "'"), ("random_forest", '"')])
def test_beware_the_newest_bars_count_as_down(key: str, quote: str) -> None:
    names = {"df": pd.DataFrame({"close": 1.01 ** np.arange(100)})}
    names |= {"horizon": 5, "target_horizon": 5}
    found = _run(key, f"df[{quote}future_close{quote}] =", "df = df.drop(", names)
    assert found["df"]["target"].tolist() == [1] * 95 + [0] * 5


def test_no_leak_prophet_fits_on_bars_before_the_holdout() -> None:
    assert leak_label("prophet_forecast").startswith("no leak found")

    def evaluate(close: np.ndarray) -> dict[str, Any]:
        names = {"data": {"close": close}, "args": SimpleNamespace(forecast_horizon=20)}
        return _run("prophet_forecast", "close = data", "pred_holdout =", names)

    before, after = evaluate(_walk(200)), evaluate(_with_tail(_walk(200), 180, 500.0))
    assert before["holdout"] == 20
    assert before["test_close"].tolist() != after["test_close"].tolist()
    assert before["t_train"].tolist() == after["t_train"].tolist()
    assert before["pred_holdout"].tolist() == after["pred_holdout"].tolist()
