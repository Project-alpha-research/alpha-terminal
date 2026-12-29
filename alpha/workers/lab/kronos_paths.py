"""Lab program: sampled price paths from Kronos, for one or more days of the same market.

The model, its sampling and its future dates are the carried `alpha_forecast`; this file cuts the
bars and keeps the time. For the day at bar t the model is given bars t-context+1 to t and nothing
after them. Each day has its own seed, made from its date, so its paths do not depend on which other
days were asked. The first day in the list is always done; the others until `seconds` are used, and
the answer says which were done. It never fetches anything: weights that are not here are an error.
"""

from __future__ import annotations

import os
import time
from datetime import UTC, datetime
from pathlib import Path

os.environ["HF_HUB_OFFLINE"] = "1"  # read by the hub library when it is first imported

import numpy as np
from alpha_forecast import FakeForecaster, KronosForecaster
from lab_io import ProgramError, serve

from alpha_core import Bar, DataError

DEVICE = "cpu"  # the only device on which the same seed gives the same paths


def _forecaster(model: dict) -> FakeForecaster | KronosForecaster:
    if model["kind"] == "fake":
        return FakeForecaster()
    return KronosForecaster(
        model_id=model["model"],
        model_revision=model["model_revision"],
        tokenizer_id=model["tokenizer"],
        tokenizer_revision=model["tokenizer_revision"],
        device=DEVICE,
        cache_dir=Path(model["cache"]) if model["cache"] else None,
        local_files_only=True,
    )


def _window(payload: dict, at: int) -> list[Bar]:
    first = max(0, at - payload["context"] + 1)
    cut = {name: payload["bars"][name][first : at + 1] for name in payload["bars"]}
    return [
        Bar(
            symbol=payload["symbol"],
            ts=datetime.fromtimestamp(int(ts), UTC),
            open=o,
            # A daily bar can come with an open or close a hair outside its range; `Bar` refuses it.
            high=max(o, h, low, c),
            low=min(o, h, low, c),
            close=c,
            volume=v if np.isfinite(v) and v >= 0 else 0.0,
        )
        for ts, o, h, low, c, v in zip(
            *(cut[k].tolist() for k in ("ts", "open", "high", "low", "close", "volume")),
            strict=True,
        )
    ]


def main(payload: dict) -> dict:
    forecaster, started = _forecaster(payload["model"]), time.monotonic()
    done, closes, skipped, dates, longest = [], [], [], [], 0.0
    for at in payload["days_asked"]:
        began = time.monotonic()
        if done and began - started + longest > payload["seconds"]:
            break
        bars = _window(payload, at)
        seed = np.random.SeedSequence([payload["seed"], int(bars[-1].ts.timestamp())])
        try:
            found = forecaster.forecast(
                bars,
                horizon=payload["days"],
                sample_count=payload["paths"],
                seed=int(seed.generate_state(1)[0]),
                top_p=1.0,  # a cut takes the far days away and makes the range too narrow
            )
        except (DataError, ValueError) as error:
            if type(error.__cause__).__name__ == "LocalEntryNotFoundError":
                raise ProgramError("The Kronos weights are not on this computer.") from None
            if not done and "SampledPath" in str(error):
                raise ProgramError(
                    "Kronos sampled a price of zero or less, so there is no range for this day. "
                    "Another seed samples other paths."
                ) from None
            if not done:
                raise ProgramError(f"Kronos gave no usable forecast: {error}.") from None
            skipped.append(at)
            continue
        done.append(at)
        closes.append([path.close for path in found.samples])
        dates = dates or [int(ts.timestamp()) for ts in found.step_ts]
        longest = max(longest, time.monotonic() - began)
    return {
        "done": done,
        "skipped": skipped,
        "closes": np.asarray(closes, dtype=np.float64),
        "dates": dates,
        "seconds": time.monotonic() - started,
    }


if __name__ == "__main__":
    serve(main)
