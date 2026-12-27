"""What code written by hand, a rule or a factor, can raise when it is run on the bars.

One list for the places that catch such an error: the look-ahead reruns, the library scan and
`panel_test`. The first, full run of a rule on one market in `setup_lab` does not catch it: that
error is the owner's to see. This module imports nothing of this package, so any module can use it
without an import circle.
"""

from __future__ import annotations

from pandas.errors import DataError, IndexingError, InvalidIndexError, SpecificationError

# What a rule written by hand can raise. An interrupt or an exit is not in it and stops the scan.
# The last four are pandas' own: they derive from Exception alone, so no built-in kind covers them.
RULE_ERRORS = (
    ArithmeticError,
    AssertionError,
    AttributeError,
    ImportError,
    LookupError,
    NameError,
    RuntimeError,
    TypeError,
    ValueError,
    DataError,
    IndexingError,
    InvalidIndexError,
    SpecificationError,
)
