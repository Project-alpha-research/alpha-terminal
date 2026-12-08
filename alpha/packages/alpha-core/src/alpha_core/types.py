"""Frozen domain value types shared across all packages."""

from __future__ import annotations

import math
from collections.abc import Mapping
from typing import Literal

from pydantic import AwareDatetime, BaseModel, ConfigDict, model_validator


class Bar(BaseModel):  # type: ignore[explicit-any]
    """A single OHLCV bar for one instrument.

    ``ts`` is the tz-aware bar timestamp; daily bars are date-keyed and stamped at the session
    date at 00:00 UTC (see ``alpha_data`` ingestion), not an intraday close instant.
    """

    model_config = ConfigDict(frozen=True)

    symbol: str
    ts: AwareDatetime
    open: float
    high: float
    low: float
    close: float
    volume: float

    @model_validator(mode="after")
    def _check_invariants(self) -> Bar:
        prices = {"open": self.open, "high": self.high, "low": self.low, "close": self.close}
        for name, v in {**prices, "volume": self.volume}.items():
            if math.isnan(v) or math.isinf(v):
                raise ValueError(f"Bar.{name} must be finite, got {v!r}")
        if self.volume < 0:
            raise ValueError(f"Bar.volume must be >= 0, got {self.volume}")
        for name, v in prices.items():
            if v <= 0:
                raise ValueError(f"Bar.{name} must be > 0, got {v}")
        if not (self.low <= self.open <= self.high and self.low <= self.close <= self.high):
            raise ValueError(
                f"OHLC inconsistent: low={self.low} open={self.open}"
                f" high={self.high} close={self.close}"
            )
        return self


class DecisionTrace(BaseModel):  # type: ignore[explicit-any]
    """One observed strategy decision at the close-time event that produced a target."""

    model_config = ConfigDict(frozen=True)

    ts: AwareDatetime
    instrument_id: str
    signal: int | None
    target_quantity: float
    reason: str

    @model_validator(mode="after")
    def _check_decision(self) -> DecisionTrace:
        if self.signal not in (-1, 0, 1, None):
            raise ValueError(f"DecisionTrace.signal must be -1, 0, 1, or None, got {self.signal}")
        if not math.isfinite(self.target_quantity):
            raise ValueError("DecisionTrace.target_quantity must be finite")
        if not self.instrument_id or not self.reason:
            raise ValueError("DecisionTrace instrument_id and reason must be non-empty")
        return self


class ExecutionRejectionTrace(BaseModel):  # type: ignore[explicit-any]
    """A causal opening-quote affordability rejection for an otherwise valid target order."""

    model_config = ConfigDict(frozen=True)

    ts: AwareDatetime
    instrument_id: str
    side: str
    requested_quantity: float
    reference_price: float
    available_cash: float
    estimated_fee: float
    required_cash: float
    reason: str

    @model_validator(mode="after")
    def _check_rejection(self) -> ExecutionRejectionTrace:
        values = (
            self.requested_quantity,
            self.reference_price,
            self.available_cash,
            self.estimated_fee,
            self.required_cash,
        )
        if any(not math.isfinite(value) for value in values):
            raise ValueError("execution rejection amounts must be finite")
        if (
            self.side != "BUY"
            or self.requested_quantity <= 0
            or self.reference_price <= 0
            or self.available_cash < 0
            or self.estimated_fee < 0
            or self.required_cash <= self.available_cash
        ):
            raise ValueError("execution rejection must describe an unaffordable CASH buy")
        if not self.instrument_id or not self.reason:
            raise ValueError("execution rejection instrument_id and reason must be non-empty")
        return self


class IndicatorTrace(BaseModel):  # type: ignore[explicit-any]
    """One causal indicator value emitted from the prefix available at a decision timestamp."""

    model_config = ConfigDict(frozen=True)

    ts: AwareDatetime
    instrument_id: str
    name: str
    value: float
    unit: str

    @model_validator(mode="after")
    def _check_indicator(self) -> IndicatorTrace:
        if not self.instrument_id or not self.name or not self.unit:
            raise ValueError("IndicatorTrace instrument_id, name, and unit must be non-empty")
        if not math.isfinite(self.value):
            raise ValueError("IndicatorTrace.value must be finite")
        return self


class ChartAnchor(BaseModel):  # type: ignore[explicit-any]
    """One causal point in a deterministic vector chart annotation."""

    model_config = ConfigDict(frozen=True)

    ts: AwareDatetime
    value: float

    @model_validator(mode="after")
    def _check_anchor(self) -> ChartAnchor:
        if not math.isfinite(self.value):
            raise ValueError("ChartAnchor.value must be finite")
        return self


class ChartAnnotationTrace(BaseModel):  # type: ignore[explicit-any]
    """A vector annotation emitted by strategy code at decision time, never reconstructed."""

    model_config = ConfigDict(frozen=True)

    decision_ts: AwareDatetime
    instrument_id: str
    kind: Literal["line", "polyline", "zone"]
    label: str
    unit: str
    reason: str
    anchors: tuple[ChartAnchor, ...]

    @model_validator(mode="after")
    def _check_annotation(self) -> ChartAnnotationTrace:
        if not self.instrument_id or not self.label or not self.unit or not self.reason:
            raise ValueError(
                "ChartAnnotationTrace instrument_id, label, unit, and reason must be non-empty"
            )
        if len(self.anchors) < 2:
            raise ValueError("ChartAnnotationTrace requires at least two anchors")
        if any(anchor.ts > self.decision_ts for anchor in self.anchors):
            raise ValueError("ChartAnnotationTrace anchors cannot occur after decision_ts")
        return self


class ValidationOutcome(BaseModel):  # type: ignore[explicit-any]
    """The result of a single validation gate."""

    model_config = ConfigDict(frozen=True)

    name: str
    passed: bool
    detail: Mapping[str, float] = {}
