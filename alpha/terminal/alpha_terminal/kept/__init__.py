"""What LSE gives for today only, kept day by day from the first scan on.

LSE gives option volatility, insider buys, earnings dates, margins and the news for today only, so a
day that is not kept cannot be had again. The daily scan keeps a copy of the screener (`store`) and
of the headlines (`headlines`), and three calls read them back: `kept_since` as text, `kept_on` as
columns on bars, and `kept_headlines`. A post that the owner pastes is kept beside them (`posts`).
Nothing here tests anything, so nothing here writes a ledger row.

Example prompts: "How has NVDA's option price changed since we started keeping it?", "Which
headlines did we keep on NVDA?", "Keep this post as an idea."

    from alpha_terminal.kept import kept_since
    print(kept_since("NVDA", ["opt_atm_iv", "opt_iv_rank"]))
"""

from __future__ import annotations

from alpha_terminal.kept.headlines import kept_headlines
from alpha_terminal.kept.posts import keep_post, kept_posts
from alpha_terminal.kept.read import KeptError, kept_on, kept_since

__all__ = ["KeptError", "keep_post", "kept_headlines", "kept_on", "kept_posts", "kept_since"]
