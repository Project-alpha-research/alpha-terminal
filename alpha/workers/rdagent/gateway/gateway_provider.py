"""Gateway settings, the provider HTTP call and the API chat backend; standard library only."""

from __future__ import annotations

import importlib
import json
import math
import os
import sys
import threading
import urllib.error
import urllib.parse
import urllib.request
from dataclasses import dataclass
from pathlib import Path
from typing import TYPE_CHECKING, Any

if TYPE_CHECKING:
    from . import gateway_chat as chat_impl
    from . import gateway_embeddings as embeddings_impl
    from . import gateway_usage as usage_impl
else:
    if not __package__:
        sys.path.insert(0, str(Path(__file__).resolve().parent))
    embeddings_impl = importlib.import_module(
        f"{__package__}.gateway_embeddings" if __package__ else "gateway_embeddings"
    )
    chat_impl = importlib.import_module(
        f"{__package__}.gateway_chat" if __package__ else "gateway_chat"
    )
    usage_impl = importlib.import_module(
        f"{__package__}.gateway_usage" if __package__ else "gateway_usage"
    )

GatewayError = embeddings_impl.GatewayError
loopback_url = embeddings_impl.loopback_url


@dataclass
class Settings:
    data_dir: Path
    run_id: str
    chat_route: str = "codex"
    embedding_route: str = "local"
    provider_embed_model: str | None = None
    provider_embed_usd_per_mtok: float | None = None
    chat_model_alias: str = "alpha-chat"
    embedding_model_alias: str = "alpha-embed"
    codex_bin: str = "codex"
    codex_model: str = "gpt-6.1-sol"
    codex_effort: str = "medium"
    codex_timeout: float = 900
    json_retries: int = 2
    # Total paid-call deadline; retries reserve against every cap (ADR-0055).
    api_timeout: float = 180
    provider_retries: int = 1
    coding_reasoning_tokens: int | None = None
    # Retry refused long embeddings as averaged sentence chunks, never truncated (ADR-0055).
    embed_max_chars: int = 2000
    accept_unhonoured: tuple[str, ...] = ()
    api_model: str | None = None
    api_price_in_per_mtok: float | None = None
    api_price_out_per_mtok: float | None = None
    api_reserve_output_tokens: int = 4096
    api_openrouter: bool = False
    no_router_session: bool = False
    ollama_url: str = "http://127.0.0.1:11434"
    ollama_embed_model: str = "nomic-embed-text"
    run_max_calls: int = 60
    month_max_calls: int = 3000
    month_max_usd: float = 50.0
    run_max_usd: float = 10.0
    max_concurrency: int = 2
    queue_timeout: float = 600
    log_content: bool = False

    def post_json(
        self, url: str, body: dict[str, Any], key: str | None = None, timeout: float | None = None
    ) -> dict[str, Any]:
        if key is None and timeout is None:
            return post_json(url, body)
        return post_json(url, body, key, timeout=900 if timeout is None else timeout)

    @property
    def state_dir(self) -> Path:
        return self.data_dir / "model-gateway"

    def validate(self) -> None:
        if self.coding_reasoning_tokens is not None:
            raise ValueError(
                "coding_reasoning_tokens cannot be sent: provider request field is unconfirmed"
            )
        if not self.data_dir.is_absolute() or not self.data_dir.is_dir():
            raise ValueError("data-dir must be an existing absolute directory")
        root = self.data_dir.resolve()
        if any((p / ".git").exists() for p in (root, *root.parents)):
            raise ValueError("state is stored under the data directory, never in git")
        if self.month_max_usd > 50:
            raise ValueError("the owner's ceiling is 50 USD a month")
        if not 0 < self.run_max_usd <= self.month_max_usd:
            raise ValueError("run_max_usd must be positive and at most month_max_usd")
        for name in (
            "run_max_calls",
            "month_max_calls",
            "max_concurrency",
            "codex_timeout",
            "api_timeout",
            "queue_timeout",
            "month_max_usd",
            "run_max_usd",
        ):
            value = getattr(self, name)
            if not math.isfinite(value) or value <= 0:
                raise ValueError(f"{name} must be positive and finite")
        if self.json_retries < 0 or self.api_reserve_output_tokens < 0:
            raise ValueError("json_retries and api_reserve_output_tokens must be nonnegative")
        if type(self.provider_retries) is not int or not 0 <= self.provider_retries <= 3:
            raise ValueError("provider_retries must be 0, 1, 2 or 3")
        if type(self.embed_max_chars) is not int or self.embed_max_chars < 100:
            raise ValueError("embed_max_chars must be an integer of at least 100")
        if not loopback_url(self.ollama_url):
            raise ValueError("ollama-url must be loopback")
        if self.chat_route not in ("codex", "api", "fake"):
            raise ValueError("invalid chat route")
        embeddings_impl.validate_settings(self)
        if self.codex_effort not in ("low", "medium", "high"):
            raise ValueError("invalid codex effort")
        if self.chat_route == "api" or self.embedding_route == "provider":
            for key in ("ALPHA_GATEWAY_API_KEY", "ALPHA_GATEWAY_API_BASE"):
                if not os.environ.get(key):
                    raise ValueError(f"missing {key}")
            base = os.environ["ALPHA_GATEWAY_API_BASE"]
            parsed = urllib.parse.urlsplit(base)
            local = parsed.scheme == "http" and parsed.hostname in ("127.0.0.1", "localhost")
            if (
                not parsed.hostname
                or parsed.username
                or parsed.password
                or parsed.query
                or parsed.fragment
                or not (parsed.scheme == "https" or local)
            ):
                raise ValueError("ALPHA_GATEWAY_API_BASE must be HTTPS or local HTTP")
        if self.chat_route == "api":
            if not self.api_model:
                raise ValueError("missing api_model (--api-model)")
            for name in ("api_price_in_per_mtok", "api_price_out_per_mtok"):
                price = getattr(self, name)
                if price is None or not math.isfinite(price) or price <= 0:
                    raise ValueError(f"missing or invalid {name}")
        self.state_dir.mkdir(mode=0o700, exist_ok=True)


def post_json(
    url: str, body: dict[str, Any], key: str | None = None, timeout: float = 900
) -> dict[str, Any]:
    """Bound the whole call; abandon its daemon thread at the deadline.
    The connection closes when the process ends or the reply arrives."""
    box: dict[str, Any] = {}

    def call() -> None:
        try:
            box["result"] = _post_json(url, body, key, timeout)
        except BaseException as exc:  # re-raised in the caller's thread
            box["error"] = exc

    worker = threading.Thread(target=call, name="provider-call", daemon=True)
    worker.start()
    worker.join(timeout)
    if worker.is_alive():
        raise GatewayError(
            504, "provider_timeout", f"provider gave no complete reply within {timeout:g} s"
        )
    if "error" in box:
        raise box["error"]
    result: dict[str, Any] = box["result"]
    return result


def _post_json(url: str, body: dict[str, Any], key: str | None, timeout: float) -> dict[str, Any]:
    headers = {"Content-Type": "application/json"}
    if key is not None:
        headers["Authorization"] = f"Bearer {key}"
    request = urllib.request.Request(url, data=json.dumps(body).encode(), headers=headers)
    try:
        with urllib.request.urlopen(request, timeout=timeout) as response:
            result = json.load(response)
    except urllib.error.HTTPError as exc:
        try:
            payload = json.loads(exc.read())
        except (ValueError, UnicodeError):
            payload = None
        if isinstance(payload, dict) and isinstance(payload.get("error"), dict):
            error = payload["error"]
            raise GatewayError(
                exc.code,
                str(error.get("code") or "provider_error"),
                str(error.get("message", "provider error")),
                payload=payload,
            ) from exc
        message = payload.get("error") if isinstance(payload, dict) else None
        raise GatewayError(
            exc.code,
            "provider_error",
            message if isinstance(message, str) else "provider returned an HTTP error",
        ) from exc
    except TimeoutError as exc:
        raise GatewayError(504, "provider_timeout", "provider read timed out") from exc
    except (OSError, urllib.error.URLError) as exc:
        if isinstance(getattr(exc, "reason", None), TimeoutError):
            raise GatewayError(504, "provider_timeout", "provider connection timed out") from exc
        raise GatewayError(502, "provider_unavailable", "model provider unavailable") from exc
    except (ValueError, UnicodeError) as exc:
        raise GatewayError(
            502, "invalid_provider_response", "provider returned invalid JSON"
        ) from exc
    if not isinstance(result, dict):
        raise GatewayError(502, "invalid_provider_response", "provider response must be an object")
    return result


class ApiChat:
    def __init__(self, settings: Settings) -> None:
        self.settings = settings
        self.base = os.environ["ALPHA_GATEWAY_API_BASE"].rstrip("/")
        self.key = os.environ["ALPHA_GATEWAY_API_KEY"]

    def complete(
        self,
        request: dict[str, Any],
        prompt: str,
        instructions: str,
        effort: str,
        schema: dict[str, Any] | None,
    ) -> chat_impl.ChatResult:
        s = self.settings
        response = post_json(
            self.base + "/chat/completions",
            {
                **{k: v for k, v in request.items() if k not in ("stream_options", "session_id")},
                "model": s.api_model,
                "stream": False,
                **(
                    {"session_id": s.run_id}
                    if s.chat_route == "api" and not s.no_router_session
                    else {}
                ),
                # Require parameter fidelity and the provider's charged cost in usage.
                **(
                    {"provider": {"require_parameters": True}, "usage": {"include": True}}
                    if s.api_openrouter
                    else {}
                ),
            },
            self.key,
            timeout=s.api_timeout,
        )
        try:
            text = response["choices"][0]["message"]["content"]
            usage = response["usage"]
            incoming, outgoing = usage["prompt_tokens"], usage["completion_tokens"]
            if (
                not isinstance(text, str)
                or type(incoming) is not int
                or type(outgoing) is not int
                or min(incoming, outgoing) < 0
            ):
                raise ValueError("invalid usage or text")
            assert s.api_price_in_per_mtok is not None and s.api_price_out_per_mtok is not None
            estimate = (
                incoming * s.api_price_in_per_mtok + outgoing * s.api_price_out_per_mtok
            ) / 1e6
            cost = estimate
            charged = usage.get("cost")
            if s.api_openrouter:
                # The provider's charged cost settles the budget; a missing or invalid one fails.
                if type(charged) not in (int, float) or not math.isfinite(charged) or charged < 0:
                    raise ValueError("provider omitted its charged cost")
                cost = float(charged)
            facts = usage_impl.response_facts(response)
        except (KeyError, IndexError, TypeError, ValueError) as exc:
            raise GatewayError(
                502, "invalid_provider_response", "provider omitted text or usage"
            ) from exc
        response["model"] = s.api_model
        return chat_impl.ChatResult(
            text,
            s.api_model or "",
            incoming,
            completion_tokens=outgoing,
            usd=cost,
            response=response,
            estimated_usd=estimate,
            **facts,
        )
