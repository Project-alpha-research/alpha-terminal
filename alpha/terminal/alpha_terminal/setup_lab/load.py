"""The daily bars of one market, cleaned as Home cleans them, in the shape a rule reads.

The columns and the fresh RangeIndex are those of the engine's `df`, so one rule works in a
backtest and here.

The owner's own files in My Data are read when a call names them with `my_data=`. The choice between
a file and LSE (`from_file`), and each sentence on it, stand here once for every call that takes the
name of a market, so that no two of them can choose or speak differently.
"""

from __future__ import annotations

import inspect
import json
from collections.abc import Callable, Iterable, Mapping, Sequence
from datetime import UTC, datetime

import pandas as pd
from lse_terminal.providers import userdata

from alpha_terminal.engine.clean import STAMP_AT_MIDNIGHT, UNKNOWN_CLASS, drop_sentence, needs_class
from alpha_terminal.markets.bars import CleanBars, Pacer, clean_daily_bars, fetch_daily_bars
from alpha_terminal.markets.universe import classify
from alpha_terminal.terminal_api import TerminalApi, TerminalApiError

# True: every market of the call is a file in My Data. A name or a list of names: only these are.
type MyData = bool | str | Sequence[str]
FILES_SHOWN = 10


class SetupLabError(ValueError):
    """Setup Lab cannot answer; the message is a plain sentence that says what to change."""


def _is_price_file(entry: Mapping | None) -> bool:
    return entry is not None and entry.get("kind", "ohlcv") == "ohlcv"


def in_my_data(symbol: str) -> bool:
    """My Data holds a file of prices with this name; a file of other figures gives no bars."""
    return _is_price_file(userdata.load_manifest().get(symbol))


def _named(my_data: MyData) -> list[str]:
    if isinstance(my_data, str):
        return [my_data]  # one name, not a list of letters
    return [] if isinstance(my_data, bool) else list(my_data)


def from_file(symbol: str, my_data: MyData) -> bool:
    """Whether the bars come from My Data. The source is never switched by itself: the sample files
    there carry real market names and end months ago. Only `import_long` makes names that end in
    `_LONG`, so those are read there.
    """
    asked = my_data is True or symbol in _named(my_data)
    return asked or (symbol.endswith("_LONG") and in_my_data(symbol))


# --- the sentences on My Data ----------------------------------------------------------------


def _quoted(symbols: Iterable[str]) -> str:
    return ", ".join(f"'{symbol}'" for symbol in symbols)


def file_line(symbols: Sequence[str]) -> str:
    """Where the bars of these markets came from; empty without a market."""
    if not symbols:
        return ""
    if len(symbols) == 1:
        return f"Data: My Data file {_quoted(symbols)}, a local file and not LSE market data."
    return f"Data: My Data files {_quoted(symbols)}, local files and not LSE market data."


def line_of(symbols: Iterable[str], my_data: MyData) -> str:
    """`file_line` for those of the markets read that came from My Data."""
    return file_line([symbol for symbol in symbols if from_file(symbol, my_data)])


def no_file(symbol: str) -> str:
    return f"My Data has no price file named {symbol}."


def _held(names: Sequence[str]) -> str:
    files = "a file" if len(names) == 1 else "files"
    return f"My Data has {files} named {', '.join(names)}"


def files_named(symbols: Iterable[str], call: Callable[[list[str]], str]) -> str:
    """The call that reads the files of these names; `call` gets only the names My Data has."""
    names = [symbol for symbol in dict.fromkeys(symbols) if in_my_data(symbol)]
    if not names:
        return ""
    return f"{_held(names)}: {call(names)} reads {'it' if len(names) == 1 else 'them'}."


def not_in_a_ranking(missing: Iterable[str]) -> str:
    """For markets a ranking did not find in the bars library, although My Data has them."""
    names = [symbol for symbol in dict.fromkeys(missing) if in_my_data(symbol)]
    return f"{_held(names)}, but a ranking reads the bars library only." if names else ""


def not_asked(my_data: MyData, markets: Iterable[str]) -> str:
    """The sentence on names in `my_data` that the call does not read; LSE would be read instead."""
    held = set(markets)
    names = [name for name in dict.fromkeys(_named(my_data)) if name not in held]
    if not names:
        return ""
    are = "is" if len(names) == 1 else "are"
    return f"my_data names {', '.join(names)}, which {are} not among the markets of this call."


def which_files(argument: str) -> str:
    """The question for names when `my_data=True` came without any."""
    held = [symbol for symbol, entry in userdata.load_manifest().items() if _is_price_file(entry)]
    if not held:
        return "my_data=True reads price files in My Data, and there is none."
    more = f" and {len(held) - FILES_SHOWN} more" if len(held) > FILES_SHOWN else ""
    return (
        f"my_data=True needs the names of your files in {argument}=. My Data has these price "
        f"files: {', '.join(held[:FILES_SHOWN])}{more}."
    )


def silent(error: Exception) -> bool:
    """The terminal did not answer (no status), so it cannot read a file either."""
    return isinstance(error, TerminalApiError) and error.status is None


def offer(
    errors: Mapping[str, Exception], my_data: MyData, call: Callable[[list[str]], str]
) -> str:
    """`files_named` for the markets that could not be read and were not asked of My Data."""
    unread = [s for s, e in errors.items() if not silent(e) and not from_file(s, my_data)]
    return files_named(unread, call)


def with_hint(error: Exception, symbol: str, my_data: MyData, call: str) -> str:
    """The error of one market, ended by the call that reads its file when there is one."""
    hint = offer({symbol: error}, my_data, lambda _: call)
    return f"{str(error).rstrip('.')}. {hint}" if hint else str(error)


def written(value: object) -> str:
    """A name, a list of names or a setting as the user writes it in a call."""
    return json.dumps(value, ensure_ascii=False) if isinstance(value, str | list) else repr(value)


def call_text(function: Callable, *given: object, **options: object) -> str:
    """The call as the user writes it; an option that is at its default is left out."""
    known = inspect.signature(function).parameters
    changed = [f"{k}={written(v)}" for k, v in options.items() if v != known[k].default]
    return f"{function.__name__}({', '.join([*map(written, given), *changed])})"


# --- the bars --------------------------------------------------------------------------------


def _file_class(api: TerminalApi, symbol: str) -> str | None:
    """The class LSE gives this name; a file on this computer is read also when LSE is silent."""
    try:
        return classify(api, symbol)
    except TerminalApiError:
        return None


def _shaped(raw: pd.DataFrame, cleaned: CleanBars, unknown: bool, source: str = "") -> pd.DataFrame:
    bars = cleaned.frame.reset_index(drop=True)
    bars.insert(0, "ts", cleaned.frame.index.as_unit("s").asi8)
    note = [source, drop_sentence(cleaned.dropped)]
    if unknown and needs_class(raw.index):
        note.append(UNKNOWN_CLASS)
    bars.attrs["note"] = " ".join(s for s in note if s)
    return bars


def _file_bars(api: TerminalApi, symbol: str, now: datetime) -> pd.DataFrame:
    # A long history has more rows than one request for LSE's bars gives; 0 asks for all of them.
    raw = fetch_daily_bars(api, symbol, Pacer(), limit=0, provider="userdata")
    found = _file_class(api, symbol)
    cleaned = clean_daily_bars(raw, found or "", now)
    if cleaned.frame.empty:
        todo = STAMP_AT_MIDNIGHT if cleaned.dropped["misplaced"] else ""
        said = [f"My Data file '{symbol}' gives no completed daily bar.", todo]
        raise SetupLabError(" ".join(s for s in said if s))
    return _shaped(raw, cleaned, found is None, file_line([symbol]))


def _lse_bars(api: TerminalApi, symbol: str, now: datetime) -> pd.DataFrame:
    raw = fetch_daily_bars(api, symbol, Pacer())
    found = classify(api, symbol)
    cleaned = clean_daily_bars(raw, found or "", now)
    if cleaned.frame.empty:
        raise SetupLabError(f"LSE sent no daily bars for {symbol}.")
    return _shaped(raw, cleaned, found is None)


def read_bars(
    symbol: str, *, my_data: MyData, api: TerminalApi | None, now: datetime | None, call: str
) -> pd.DataFrame:
    """The bars of `load_bars`. `call` is what the user writes to read the file in My Data instead;
    an empty text gives no hint, for a caller that prints one for many markets."""
    api, now = api or TerminalApi(), now or datetime.now(UTC)
    if from_file(symbol, my_data):
        try:
            return _file_bars(api, symbol, now)
        except TerminalApiError as error:
            if silent(error) or in_my_data(symbol):
                raise
            raise SetupLabError(no_file(symbol)) from error
    try:
        return _lse_bars(api, symbol, now)
    except (SetupLabError, TerminalApiError) as error:
        said = with_hint(error, symbol, my_data, call) if call else str(error)
        if said == str(error):
            raise
        if isinstance(error, TerminalApiError):
            raise TerminalApiError(said, error.status) from error
        raise SetupLabError(said) from error


def load_bars(
    symbol: str,
    *,
    my_data: MyData = False,
    call: str | None = None,
    api: TerminalApi | None = None,
    now: datetime | None = None,
) -> pd.DataFrame:
    """Completed daily bars of `symbol` from LSE; `attrs["note"]` says which bars were dropped.

    With `my_data` they come from the file of that name in My Data, and the note says so. `call` is
    the call that an error names for such a file, for a function that has its own.
    """
    call = f'load_bars("{symbol}", my_data=True)' if call is None else call
    return read_bars(symbol, my_data=my_data, api=api, now=now, call=call)
