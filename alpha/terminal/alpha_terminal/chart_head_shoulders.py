"""Each head and shoulders as a trader first saw it, for the chart indicator.

The carried detector answers for the whole series it is given, so its answer for a head can change
when bars are added. This finds the first answer. It is apart from `chart_patterns_more`, which
draws it, because it is a search of its own and not glue.
"""

from __future__ import annotations

from collections.abc import Iterator

from alpha_patterns import OHLCV, HSConfig, HSEvent, detect_head_shoulders, find_swings


def head_shoulders_as_seen(bars: OHLCV, cfg: HSConfig) -> Iterator[tuple[int, HSEvent]]:
    """`(offset, event)` for each head, on the bar where it was first known; indices need `offset`.

    The detector keeps the most symmetric pair of shoulders for each head, so a later right
    shoulder replaces the one a trader saw first. For each head it finds, it is asked again with
    only the bars up to each possible right shoulder in turn, until it finds that head. Asking is
    the slow part, so it is not asked where the answer is known: a shoulder too close to the
    head's price can never count, and at the last right shoulder the answer is the first one.
    """
    anchors = find_swings(bars, lookback=cfg.lookback, kind=cfg.anchor_kind)
    bullish = cfg.direction == "bullish"
    margin = 1.0 - cfg.head_prominence if bullish else 1.0 + cfg.head_prominence
    # In head order: of two heads that share a right shoulder, the newer one is always drawn.
    for last in sorted(detect_head_shoulders(bars, cfg), key=lambda event: event.head_index):
        head = last.head_index
        for shoulder in anchors:
            right, limit = shoulder.index, shoulder.price * margin
            if not head + cfg.gap_min <= right <= last.rs_index:
                continue
            if last.head_price > limit if bullish else last.head_price < limit:
                continue
            if right == last.rs_index:
                yield 0, last
                break
            # The left leg is at most the right leg over the time symmetry: older bars cannot count.
            left = min(cfg.gap_max, int((right - head) / cfg.time_symmetry_tol))
            start = max(0, head - left - cfg.lookback)
            known = bars.slice(start, right + cfg.lookback + 1)
            seen = [e for e in detect_head_shoulders(known, cfg) if start + e.head_index == head]
            if seen:
                yield start, seen[0]
                break
