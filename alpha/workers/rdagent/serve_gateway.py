"""Start the model gateway: the one process that holds the key and counts the money.

The gateway itself (folder `gateway/`) is carried from Project-ALPHA byte for byte. This file adds
what makes its caps hold on real charges, not on the prices someone typed:

- the budget is settled with the cost OpenRouter reports, and a reply without a cost ends the job;
- OpenRouter is told the highest price it may route to, so a dearer provider is never asked;
- one paid call at a time, over all gateways on this state folder, so no two calls can pass a cap
  together; and a call that cost more than was held back for it is the last one.

It also reads the key file itself, so the key is in no command line, no start-up environment and no
other process. And it ends when the supervisor ends.

    python serve_gateway.py <key file> serve --data-dir ... --run-id ... --chat-route api ...
"""

from __future__ import annotations

import fcntl
import os
import signal
import sys
from collections.abc import Iterator
from contextlib import contextmanager
from pathlib import Path
from typing import Any

HERE = Path(__file__).resolve().parent
sys.path[:0] = [str(HERE), str(HERE / "gateway")]

import gateway_budget  # noqa: E402
import gateway_provider  # noqa: E402
import model_gateway  # noqa: E402

from parent import end_with_parent  # noqa: E402

NAMES = ("ALPHA_GATEWAY_API_KEY", "ALPHA_GATEWAY_API_BASE")


def stop_paying(reason: str) -> model_gateway.GatewayError:
    """The same refusal as a cap: the worker ends at once and the supervisor reads the reason."""
    return model_gateway.GatewayError(429, "budget_exhausted", f"budget exhausted: {reason}")


class OpenRouterChat(gateway_provider.ApiChat):
    def complete(self, request: dict[str, Any], *others: Any) -> Any:
        limit = {
            "prompt": self.settings.api_price_in_per_mtok,
            "completion": self.settings.api_price_out_per_mtok,
        }
        routed = {"provider": {"require_parameters": True, "max_price": limit}}
        result = super().complete({**request, **routed, "usage": {"include": True}}, *others)
        usage, charged = result.response["usage"], result.charged_usd
        if charged is not None and usage.get("is_byok"):
            # With the user's own provider key, `cost` is only OpenRouter's fee.
            upstream = (usage.get("cost_details") or {}).get("upstream_inference_cost")
            charged = None if upstream is None else charged + float(upstream)
        if charged is None:
            raise stop_paying("provider_cost_unknown")
        result.usd = charged
        return result


class CappedBudget(gateway_budget.Budget):
    too_dear = False

    def reserve(self, usd: float, *, local_embedding: bool = False) -> tuple[str, str, float]:
        if self.too_dear and not local_embedding:
            raise stop_paying("price_too_low")
        return super().reserve(usd, local_embedding=local_embedding)

    def settle(self, ticket: tuple[str, str, float], actual: float) -> None:
        super().settle(ticket, actual)
        self.too_dear = self.too_dear or actual > ticket[2]


class CappedGateway(model_gateway.Gateway):
    def __init__(self, settings: gateway_provider.Settings) -> None:
        super().__init__(settings, chat_backend=OpenRouterChat(settings))
        self.budget = CappedBudget(settings)

    @contextmanager
    def slot(self, row: dict[str, Any]) -> Iterator[None]:
        """Held from the reservation to the settlement; the system frees it when we are killed."""
        with super().slot(row):
            if row["endpoint"] != "/v1/chat/completions":
                yield
                return
            with (self.settings.state_dir / "paid-call.lock").open("a") as lock:
                fcntl.flock(lock, fcntl.LOCK_EX)
                yield


def read_key_file(path: Path) -> dict[str, str]:
    """The two gateway settings from a `NAME=value` file; other lines are left alone."""
    found = {}
    for line in path.read_text().splitlines():
        name, separator, value = line.strip().removeprefix("export ").partition("=")
        if separator and name.strip() in NAMES:
            found[name.strip()] = value.strip().strip("'\"")
    return found


def main() -> int:
    key_file, *arguments = sys.argv[1:]
    try:
        os.environ.update(read_key_file(Path(key_file).expanduser()))
    except OSError as error:
        print(f"The key file {key_file} cannot be read: {error.strerror}.", file=sys.stderr)
        return 1
    end_with_parent(signal.SIGTERM, group=False)
    model_gateway.Gateway = CappedGateway  # the name its `main` looks up
    return model_gateway.main(arguments)


if __name__ == "__main__":
    raise SystemExit(main())
