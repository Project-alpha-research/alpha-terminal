"""The gateway's monthly and per-run call and dollar ledger; standard library only."""

from __future__ import annotations

import fcntl
import importlib
import json
import math
import os
import sys
import tempfile
from collections.abc import Iterator
from contextlib import contextmanager
from datetime import UTC, datetime
from pathlib import Path
from typing import TYPE_CHECKING, Any

if TYPE_CHECKING:
    from . import gateway_embeddings as embeddings_impl
    from .gateway_provider import Settings
else:
    if not __package__:
        sys.path.insert(0, str(Path(__file__).resolve().parent))
    embeddings_impl = importlib.import_module(
        f"{__package__}.gateway_embeddings" if __package__ else "gateway_embeddings"
    )

GatewayError = embeddings_impl.GatewayError


def month() -> str:
    return datetime.now(UTC).strftime("%Y-%m")


class Budget:
    def __init__(self, settings: Settings) -> None:
        self.settings = settings
        settings.validate()
        self.path = settings.state_dir / "budget.json"
        self.lock_path = settings.state_dir / "budget.lock"

    @contextmanager
    def locked(self) -> Iterator[None]:
        try:
            with self.lock_path.open("a") as lock:
                fcntl.flock(lock, fcntl.LOCK_EX)
                try:
                    yield
                finally:
                    fcntl.flock(lock, fcntl.LOCK_UN)
        except OSError as exc:
            raise GatewayError(503, "budget_state_unreadable", "budget lock is unreadable") from exc

    def read(self) -> dict[str, Any]:
        try:
            try:
                raw = self.path.read_text(encoding="utf-8")
            except FileNotFoundError:
                return {"schema_version": 1, "months": {}, "runs": {}}
            state = json.loads(raw)
            if (
                not isinstance(state, dict)
                or set(state) != {"schema_version", "months", "runs"}
                or type(state["schema_version"]) is not int
                or state["schema_version"] != 1
            ):
                raise ValueError("invalid budget schema")
            for group in ("months", "runs"):
                if not isinstance(state[group], dict):
                    raise ValueError("invalid budget group")
                for key, entry in state[group].items():
                    if (
                        not key
                        or not isinstance(entry, dict)
                        or not embeddings_impl.valid_counters(entry)
                        or type(entry["calls"]) is not int
                        or entry["calls"] < 0
                        or type(entry["usd"]) not in (int, float)
                        or not math.isfinite(entry["usd"])
                        or entry["usd"] < 0
                    ):
                        raise ValueError("invalid budget counters")
            return state
        except (OSError, UnicodeError, ValueError, OverflowError) as exc:
            raise GatewayError(
                503, "budget_state_unreadable", "budget state is unreadable"
            ) from exc

    def write(self, state: dict[str, Any]) -> None:
        temp_name: str | None = None
        try:
            with tempfile.NamedTemporaryFile(mode="w", dir=self.path.parent, delete=False) as file:
                temp_name = file.name
                json.dump(state, file, allow_nan=False)
                file.flush()
                os.fsync(file.fileno())
            os.replace(temp_name, self.path)
        except (OSError, ValueError) as exc:
            raise GatewayError(
                503, "budget_state_unreadable", "budget state cannot be written"
            ) from exc
        finally:
            if temp_name and Path(temp_name).exists():
                Path(temp_name).unlink()

    def status(self) -> dict[str, Any]:
        with self.locked():
            state = self.read()
            for group in ("runs", "months"):
                for entry in state[group].values():
                    entry.update(counted_calls=entry["calls"])
                    embeddings_impl.counter_defaults(entry)
            return state

    def reserve(self, usd: float, *, local_embedding: bool = False) -> tuple[str, str, float]:
        if local_embedding:
            if usd != 0:
                raise ValueError("local embeddings must have zero provider cost")
            return embeddings_impl.reserve_embedding(self, 0, provider=False)
        current_month, run = month(), self.settings.run_id
        with self.locked():
            state = self.read()
            for group, key, prefix in (("runs", run, "run"), ("months", current_month, "month")):
                entry = state[group].setdefault(key, {"calls": 0, "usd": 0.0})
                entry.setdefault("local_embedding_calls", 0)
                for field, increment in (("calls", 1), ("usd", usd)):
                    cap = f"{prefix}_max_{field}"
                    if entry[field] + increment > getattr(self.settings, cap):
                        raise GatewayError(429, "budget_exhausted", f"budget exhausted: {cap}")
                entry["calls"] += 1
                entry["usd"] += usd
            self.write(state)
        return current_month, run, usd

    def settle(self, ticket: tuple[str, str, float], actual: float) -> None:
        if not math.isfinite(actual) or actual < 0:
            raise GatewayError(502, "invalid_usage", "provider cost is invalid")
        current_month, run, reserved = ticket
        with self.locked():
            state = self.read()
            for group, key in (("months", current_month), ("runs", run)):
                if key not in state[group]:
                    raise GatewayError(503, "budget_state_unreadable", "reservation is missing")
                state[group][key]["usd"] = max(0.0, state[group][key]["usd"] + actual - reserved)
            self.write(state)
