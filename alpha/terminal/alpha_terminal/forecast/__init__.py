"""Forecast: sampled price paths from Kronos, with how its earlier ranges did beside them."""

from __future__ import annotations

from alpha_terminal.forecast.study import forecast
from alpha_terminal.forecast.weights import allow_weights, weights_here

__all__ = ["allow_weights", "forecast", "weights_here"]
