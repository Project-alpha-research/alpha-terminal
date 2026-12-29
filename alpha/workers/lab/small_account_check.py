"""The trades of a small account booked once more by vectorbt, as a second opinion.

It gets each trade's prices, side and share of the account, and works out by itself how many whole
shares fit, what the orders cost and what cash is left. `engine/small_account.py` does the same with
code of our own; when both say the same, a slip in the booking is unlikely.

Each trade is two rows, the entry and the exit, so an exit and the next entry on one bar keep their
order. vectorbt knows a percent and a fixed amount as fees and no smallest fee, so the larger of the
two is picked for each order. Trades that overlap are not for this program: the share is one of the
closed equity, which vectorbt does not keep apart from the cash in use.
"""

from __future__ import annotations

import numpy as np
from lab_io import ProgramError, serve
from numba import njit
from vectorbt import Portfolio
from vectorbt.portfolio import nb

_NOTHING = 1e-9  # of the account; the same as in `engine/small_account.py`


@njit
def _order(c, share, side, price, rate, least, step):  # noqa: ANN001, ANN202 - numba reads no types
    at = price[c.i]
    if c.i % 2:  # the exit: all of it
        size, filled, step = -c.position_now, abs(c.position_now), np.nan
    elif share[c.i] <= _NOTHING:
        return nb.order_nothing_nb()
    else:
        wanted = share[c.i] * c.cash_now / at
        # What fits beside the percent fee: with all cash in use, the fee itself lowers the size.
        size, filled = side[c.i] * wanted, min(wanted, c.cash_now / (at * (1 + rate[c.i])))
        if not np.isnan(step):
            filled = np.floor(filled + _NOTHING)
    if size == 0.0:
        return nb.order_nothing_nb()
    by_value = filled * at * rate[c.i] >= least
    return nb.order_nb(
        size=size,
        price=at,
        fees=rate[c.i] if by_value else 0.0,
        fixed_fees=0.0 if by_value else least,
        size_granularity=step,
        lock_cash=True,
    )


def main(payload: dict) -> dict:
    entry, leave = (np.asarray(payload[name], dtype=float) for name in ("entry", "exit"))
    if not len(entry):
        raise ProgramError("There is no trade to book.")
    price = np.column_stack([entry, leave]).ravel()
    share, side = (np.repeat(np.asarray(payload[n], dtype=float), 2) for n in ("share", "side"))
    per_share = payload["per_share"]
    rate = np.full(len(price), payload["pct"] / 100) if per_share is None else per_share / price
    step = 1.0 if payload["whole"] else np.nan
    done = Portfolio.from_order_func(
        price, _order, share, side, price, rate, payload["min_fee"], step,
        init_cash=payload["account"],
    )  # fmt: skip
    orders = done.orders.records
    entries = orders[orders["idx"] % 2 == 0]
    return {
        "final": float(done.cash().iloc[-1]),
        "fees": float(orders["fees"].sum()),
        "trades": (entries["idx"] // 2).tolist(),
        "shares": entries["size"].tolist(),
    }


if __name__ == "__main__":
    serve(main)
