"""LSE's screener values, kept day by day from the first scan on.

LSE gives option volatility, insider buys, earnings dates and margins for today only, so a day that
is not kept cannot be had again. The daily scan keeps a copy (`store`), and two calls read it back
(`read`): `kept_since` as text and `kept_on` as columns on bars. Neither tests anything, so neither
writes a ledger row.

Example prompt: "How has NVDA's option price changed since we started keeping it?"

    from alpha_terminal.kept import kept_since
    print(kept_since("NVDA", ["opt_atm_iv", "opt_iv_rank"]))
"""

from __future__ import annotations

from alpha_terminal.kept.read import KeptError, kept_on, kept_since

__all__ = ["KeptError", "kept_on", "kept_since"]
