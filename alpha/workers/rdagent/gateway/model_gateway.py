"""Local RD-Agent model boundary; run directly without importing RD-Agent or ALPHA."""

from __future__ import annotations

import argparse
import importlib
import json
import os
import secrets
import signal
import sys
import threading
import time
from collections.abc import Iterator
from contextlib import contextmanager
from dataclasses import dataclass, fields
from datetime import UTC, datetime
from pathlib import Path
from typing import TYPE_CHECKING, Any

if TYPE_CHECKING:
    from . import gateway_budget as budget_impl
    from . import gateway_chat as chat_impl
    from . import gateway_embeddings as embeddings_impl
    from . import gateway_http as http_impl
    from . import gateway_provider as provider_impl
    from . import gateway_usage as usage_impl
else:
    if not __package__:
        sys.path.insert(0, str(Path(__file__).resolve().parent))
    chat_impl = importlib.import_module(
        f"{__package__}.gateway_chat" if __package__ else "gateway_chat"
    )
    embeddings_impl = importlib.import_module(
        f"{__package__}.gateway_embeddings" if __package__ else "gateway_embeddings"
    )
    provider_impl = importlib.import_module(
        f"{__package__}.gateway_provider" if __package__ else "gateway_provider"
    )

    usage_impl = importlib.import_module(
        f"{__package__}.gateway_usage" if __package__ else "gateway_usage"
    )
    http_impl = importlib.import_module(
        f"{__package__}.gateway_http" if __package__ else "gateway_http"
    )
    budget_impl = importlib.import_module(
        f"{__package__}.gateway_budget" if __package__ else "gateway_budget"
    )

GatewayError = embeddings_impl.GatewayError
EmbeddingResult = embeddings_impl.EmbeddingResult
EmbeddingBackend = embeddings_impl.EmbeddingBackend
FakeEmbeddings = embeddings_impl.FakeEmbeddings
OllamaEmbeddings = embeddings_impl.OllamaEmbeddings
ProviderEmbeddings = embeddings_impl.ProviderEmbeddings
EMBEDDING_CALLS_PER_RUN = embeddings_impl.EMBEDDING_CALLS_PER_RUN
digest = embeddings_impl.digest
loopback_url = embeddings_impl.loopback_url
unsupported = embeddings_impl.unsupported
split_for_embedding = embeddings_impl.split_for_embedding
mean_by_owner = embeddings_impl.mean_by_owner
Settings = provider_impl.Settings
ApiChat = provider_impl.ApiChat


def now() -> str:
    return datetime.now(UTC).isoformat()


PROVIDER_RETRYABLE = ("provider_timeout", "invalid_provider_response")


@dataclass
class ChatPlan:
    prompt: str
    instructions: str
    effort: str
    schema: dict[str, Any] | None
    json_required: bool


class Gateway:
    def __init__(
        self,
        settings: Settings,
        chat_backend: chat_impl.ChatBackend | None = None,
        embedding_backend: EmbeddingBackend | None = None,
    ) -> None:
        self.settings = settings
        self.budget = budget_impl.Budget(settings)
        self.chat_backend: chat_impl.ChatBackend
        if chat_backend is not None:
            self.chat_backend = chat_backend
        elif settings.chat_route == "codex":
            self.chat_backend = chat_impl.CodexChat(settings)
        elif settings.chat_route == "api":
            self.chat_backend = ApiChat(settings)
        else:
            self.chat_backend = chat_impl.FakeChat()
        self.embedding_backend = embedding_backend or (
            ProviderEmbeddings(settings)
            if settings.embedding_route == "provider"
            else FakeEmbeddings()
            if settings.embedding_route == "fake"
            else OllamaEmbeddings(settings)
        )
        self.slots = threading.BoundedSemaphore(settings.max_concurrency)
        self.log_lock = threading.Lock()
        self.log_path = settings.state_dir / "calls.jsonl"
        self.session_token = ""
        self.embedding_cache: dict[tuple[str, str, str], list[float]] = {}
        self.embedding_cache_lock = threading.Lock()

    def record(self, endpoint: str, request: dict[str, Any]) -> dict[str, Any]:
        chat = endpoint == "/v1/chat/completions"
        s = self.settings
        route = s.chat_route if chat else s.embedding_route
        model = (
            s.codex_model
            if route == "codex"
            else s.api_model
            if route == "api"
            else s.ollama_embed_model
            if route in ("local", "ollama")
            else s.provider_embed_model
            if route == "provider"
            else "fake"
        )
        return dict(
            **(usage_impl.record_defaults() if chat else {}),
            ts=now(),
            run_id=s.run_id,
            endpoint=endpoint,
            route=route,
            local_embedding=False,
            requested_model=request.get("model"),
            model_used=model,
            effort=None,
            honoured=[],
            enforced=[],
            waived=[],
            refused=[],
            attempts=0,
            timeout_retry_attempts=0,
            provider_errors=[],
            chunked_inputs=0,
            chunks=0,
            json_valid=None,
            prompt_tokens=None,
            cached_tokens=None,
            completion_tokens=None,
            reasoning_tokens=None,
            usd=0.0,
            estimated_usd=None,
            queue_ms=0.0,
            latency_ms=0.0,
            status=200,
            error_code=None,
            prompt_sha256=None,
            reply_sha256=None,
            prompt_chars=0,
            reply_chars=0,
            tool_events=0,
        )

    def log_json(self, value: dict[str, Any]) -> str:
        line = json.dumps(value, allow_nan=False)
        for secret in (
            self.session_token,
            os.environ.get("ALPHA_GATEWAY_API_KEY", ""),
            getattr(getattr(self, "chat_backend", None), "key", ""),
            getattr(getattr(self, "embedding_backend", None), "key", ""),
        ):
            if secret:
                line = line.replace(json.dumps(secret)[1:-1], "[redacted]")
        return line

    def log(
        self, row: dict[str, Any], prompt: str = "", reply: str = "", instructions: str = ""
    ) -> None:
        line = self.log_json(row)
        with self.log_lock, self.log_path.open("a", encoding="utf-8") as file:
            file.write(line + "\n")
            print(line, file=sys.stderr)
            if self.settings.log_content:
                with (self.settings.state_dir / "content.jsonl").open(
                    "a", encoding="utf-8"
                ) as content:
                    content.write(
                        self.log_json(
                            {
                                "ts": row["ts"],
                                "instructions": instructions,
                                "prompt": prompt,
                                "reply": reply,
                            }
                        )
                        + "\n"
                    )

    def check_model(self, request: dict[str, Any], alias: str) -> None:
        if request.get("model") != alias:
            raise GatewayError(
                400, "model_not_served", "model is not served by this endpoint", "model"
            )

    def chat_plan(self, request: dict[str, Any], row: dict[str, Any]) -> ChatPlan:
        self.check_model(request, self.settings.chat_model_alias)
        api = self.settings.chat_route == "api"
        effort = request.get("reasoning_effort", self.settings.codex_effort)
        schema = None
        json_required = False
        if api:
            # The provider is called without streaming; the reply is replayed as a stream.
            enforced = ("stream", "stream_options", "session_id")
            row["honoured"] = [k for k in request if k not in enforced]
            row["enforced"] += [k for k in request if k in enforced]
            fmt = request.get("response_format", {})
            json_required = isinstance(fmt, dict) and fmt.get("type") == "json_object"
            if json_required:
                row["enforced"].append("response_format")
        else:
            for key, value in request.items():
                category = "honoured"
                if key in ("model", "messages"):
                    pass
                elif key == "stream":
                    if type(value) is not bool:
                        raise unsupported(key, "must be a boolean")
                    category = "enforced"
                elif key == "stream_options":
                    if (
                        not isinstance(value, dict)
                        or set(value) - {"include_usage"}
                        or type(value.get("include_usage", False)) is not bool
                    ):
                        raise unsupported(key, "only include_usage boolean is supported")
                    category = "enforced"
                elif key == "response_format":
                    if not isinstance(value, dict) or value.get("type") not in (
                        "json_object",
                        "json_schema",
                    ):
                        raise unsupported(key, "only json_object and json_schema are supported")
                    if value["type"] == "json_schema":
                        detail = value.get("json_schema")
                        if not isinstance(detail, dict) or not isinstance(
                            detail.get("schema"), dict
                        ):
                            raise unsupported(key, "json_schema.schema must be an object")
                        schema = detail["schema"]
                    json_required = True
                    category = "enforced"
                elif key == "reasoning_effort":
                    if value not in ("low", "medium", "high"):
                        raise unsupported(key, "must be low, medium or high")
                elif (
                    key == "n"
                    and type(value) is int
                    and value == 1
                    or key in ("frequency_penalty", "presence_penalty")
                    and value == 0
                ):
                    pass
                elif key in ("max_tokens", "max_completion_tokens") and value is None:
                    continue
                elif key in (
                    "temperature",
                    "top_p",
                    "seed",
                    "frequency_penalty",
                    "presence_penalty",
                    "max_tokens",
                    "max_completion_tokens",
                ):
                    if key not in self.settings.accept_unhonoured:
                        raise unsupported(key, "codex exec cannot honour this parameter")
                    category = "waived"
                else:
                    raise unsupported(key, "parameter is not supported by the codex route")
                row[category].append(key)
        messages = request.get("messages")
        if not isinstance(messages, list) or not messages:
            if api:
                return ChatPlan(
                    "" if messages == [] else json.dumps(messages),
                    "",
                    effort,
                    schema,
                    json_required,
                )
            raise unsupported("messages", "must be a nonempty list")
        systems: list[str] = []
        conversation: list[tuple[str, str]] = []
        for message in messages:
            if not isinstance(message, dict) or not isinstance(message.get("role"), str):
                if api:
                    return ChatPlan(json.dumps(messages), "", effort, schema, json_required)
                raise unsupported("messages", "each message needs a role and text content")
            if not api and set(message) - {"role", "content"}:
                raise unsupported(
                    "messages", "message fields other than role and content cannot be honoured"
                )
            role, content = message["role"], message.get("content")
            if isinstance(content, list) and not api:
                if any(
                    not isinstance(part, dict)
                    or set(part) != {"type", "text"}
                    or part.get("type") != "text"
                    or not isinstance(part.get("text"), str)
                    for part in content
                ):
                    raise unsupported("messages", "only text parts can be honoured")
                content = "".join(part["text"] for part in content)
            if not isinstance(content, str):
                if not api:
                    raise unsupported("messages", "content must be text")
                content = json.dumps(content)
            if role == "system":
                systems.append(content)
            else:
                conversation.append((role, content))
        if not systems and not api:
            raise unsupported("messages", "codex route needs a system message")
        if len(conversation) == 1 and conversation[0][0] == "user":
            prompt = conversation[0][1]
        else:
            prompt = "".join(f"[{role}]\n{content}\n" for role, content in conversation)
            if not api:
                row["enforced"].append("messages_rendered_as_transcript")
        return ChatPlan(prompt, "\n\n".join(systems), effort, schema, json_required)

    @contextmanager
    def slot(self, row: dict[str, Any]) -> Iterator[None]:
        start = time.monotonic()
        acquired = self.slots.acquire(timeout=self.settings.queue_timeout)
        row["queue_ms"] += (time.monotonic() - start) * 1000
        if not acquired:
            raise GatewayError(503, "gateway_busy", "timed out waiting for a model slot")
        try:
            yield
        finally:
            self.slots.release()

    def chat(self, request: dict[str, Any]) -> dict[str, Any]:
        row = self.record("/v1/chat/completions", request)
        start = time.monotonic()
        prompt = reply = instructions = ""
        try:
            plan = self.chat_plan(request, row)
            prompt, instructions = plan.prompt, plan.instructions
            row.update(
                effort=plan.effort,
                prompt_sha256=digest(prompt),
                prompt_chars=len(prompt),
                total_prompt_chars=len(prompt) + len(instructions),
            )
            json_failures = 0
            timeout_retry = False
            while True:
                with self.slot(row):
                    reserve = 0.0
                    if self.settings.chat_route == "api":
                        s = self.settings
                        assert (
                            s.api_price_in_per_mtok is not None
                            and s.api_price_out_per_mtok is not None
                        )
                        reserve = (
                            (len(prompt) + len(plan.instructions)) / 4 * s.api_price_in_per_mtok
                            + s.api_reserve_output_tokens * s.api_price_out_per_mtok
                        ) / 1e6
                    ticket = self.budget.reserve(reserve)
                    row["attempts"] += 1
                    row["timeout_retry_attempts"] += int(timeout_retry)
                    timeout_retry = False
                    row["usd"] += reserve
                    row["router_session_sent"] = (
                        self.settings.chat_route == "api" and not self.settings.no_router_session
                    )
                    try:
                        result = self.chat_backend.complete(
                            request, prompt, plan.instructions, plan.effort, plan.schema
                        )
                    except GatewayError as exc:
                        # The reservation stays charged: a provider may bill an abandoned call.
                        usage_impl.record_attempt(row, error=exc.code, reserved_usd=reserve)
                        row["provider_errors"].append(exc.code)
                        retried = len(row["provider_errors"]) <= self.settings.provider_retries
                        if exc.code in PROVIDER_RETRYABLE and retried:
                            timeout_retry = exc.code == "provider_timeout"
                            continue
                        raise
                    usage_impl.record_attempt(row, result)
                    self.budget.settle(ticket, result.usd)
                    row["usd"] += result.usd - reserve
                    if result.estimated_usd is not None:
                        row["estimated_usd"] = (row["estimated_usd"] or 0.0) + result.estimated_usd
                reply = result.text
                row.update(
                    model_used=result.model,
                    tool_events=result.tool_events,
                    reply_sha256=digest(reply),
                    reply_chars=len(reply),
                )
                for field in (
                    "prompt_tokens",
                    "cached_tokens",
                    "completion_tokens",
                    "reasoning_tokens",
                ):
                    value = getattr(result, field)
                    if value is not None:
                        row[field] = (row[field] or 0) + value
                if plan.json_required:
                    try:
                        row["json_valid"] = isinstance(json.loads(reply), dict)
                    except ValueError:
                        row["json_valid"] = False
                    if not row["json_valid"]:
                        json_failures += 1
                        if json_failures > self.settings.json_retries:
                            break
                        continue
                return (
                    result.response
                    if result.response is not None
                    else {
                        "id": "chatcmpl-" + secrets.token_hex(12),
                        "object": "chat.completion",
                        "created": int(time.time()),
                        "model": result.model,
                        "choices": [
                            {
                                "index": 0,
                                "message": {"role": "assistant", "content": reply},
                                "finish_reason": "stop",
                            }
                        ],
                        "usage": {
                            "prompt_tokens": result.prompt_tokens,
                            "completion_tokens": result.completion_tokens,
                            "total_tokens": (
                                result.prompt_tokens + result.completion_tokens
                                if result.prompt_tokens is not None
                                and result.completion_tokens is not None
                                else None
                            ),
                        },
                    }
                )
            raise GatewayError(502, "invalid_json_from_model", "model did not return a JSON object")
        except GatewayError as exc:
            row.update(status=exc.status, error_code=exc.code, tool_events=exc.tool_events)
            if exc.param:
                row["refused"].append(exc.param)
            raise
        finally:
            row["latency_ms"] = (time.monotonic() - start) * 1000
            self.log(row, prompt, reply, instructions)

    def chunked(self, inputs: list[str], row: dict[str, Any]) -> tuple[list[str], list[int]]:
        return embeddings_impl.chunked(self, inputs, row)

    def embedding_attempt(self, inputs: list[str], row: dict[str, Any]) -> EmbeddingResult:
        return embeddings_impl.embedding_attempt(self, inputs, row)

    def embeddings(self, request: dict[str, Any]) -> dict[str, Any]:
        return embeddings_impl.cached_embeddings(self, request)


def parser() -> argparse.ArgumentParser:
    root = argparse.ArgumentParser(description=__doc__)
    sub = root.add_subparsers(dest="command", required=True)
    for name in ("serve", "status"):
        p = sub.add_parser(name)
        p.add_argument("--data-dir", type=Path, required=True)
        p.add_argument("--run-id", required=name == "serve", default="")
        p.add_argument("--run-max-calls", type=int, default=60)
        p.add_argument("--month-max-calls", type=int, default=3000)
        p.add_argument("--month-max-usd", type=float, default=50)
        p.add_argument("--run-max-usd", type=float, default=10)
        if name == "status":
            continue
        p.add_argument("--port", type=int, default=0)
        p.add_argument("--chat-route", choices=("codex", "api", "fake"), default="codex")
        p.add_argument(
            "--embedding-route", choices=("local", "provider", "ollama", "fake"), default="local"
        )
        p.add_argument("--provider-embed-model")
        p.add_argument("--provider-embed-usd-per-mtok", type=float)
        p.add_argument("--chat-model-alias", default="alpha-chat")
        p.add_argument("--embedding-model-alias", default="alpha-embed")
        p.add_argument("--codex-bin", default="codex")
        p.add_argument("--codex-model", default="gpt-6.1-sol")
        p.add_argument("--codex-effort", choices=("low", "medium", "high"), default="medium")
        p.add_argument("--codex-timeout", type=float, default=900)
        p.add_argument("--json-retries", type=int, default=2)
        p.add_argument("--api-timeout", type=float, default=180)
        p.add_argument("--provider-retries", type=int, default=1)
        p.add_argument("--coding-reasoning-tokens", type=int, default=None)
        p.add_argument("--embed-max-chars", type=int, default=2000)
        p.add_argument("--accept-unhonoured", default="")
        p.add_argument("--api-model")
        p.add_argument("--api-price-in-per-mtok", type=float)
        p.add_argument("--api-price-out-per-mtok", type=float)
        p.add_argument("--api-reserve-output-tokens", type=int, default=4096)
        p.add_argument("--api-openrouter", action="store_true")
        p.add_argument("--no-router-session", action="store_true")
        p.add_argument("--ollama-url", default="http://127.0.0.1:11434")
        p.add_argument("--ollama-embed-model", default="nomic-embed-text")
        p.add_argument("--max-concurrency", type=int, default=2)
        p.add_argument("--queue-timeout", type=float, default=600)
        p.add_argument("--log-content", action="store_true")
    return root


def main(argv: list[str] | None = None) -> int:
    cli = parser()
    parsed = cli.parse_args(argv)
    options = {
        field.name: getattr(parsed, field.name)
        for field in fields(Settings)
        if hasattr(parsed, field.name)
    }
    command = parsed.command
    port = getattr(parsed, "port", 0)
    if "accept_unhonoured" in options:
        options["accept_unhonoured"] = tuple(filter(None, options["accept_unhonoured"].split(",")))
    try:
        settings = Settings(**options)
        settings.validate()
        if command == "status":
            state = budget_impl.Budget(settings).status()
            state["caps"] = {
                key: getattr(settings, key)
                for key in ("run_max_calls", "month_max_calls", "month_max_usd", "run_max_usd")
            }
            print(json.dumps(state))
            return 0
        gateway = Gateway(settings)
        token = secrets.token_urlsafe(32)
        with http_impl.GatewayServer(port, gateway, token) as server:
            actual_port = server.server_address[1]
            # Runs share one state folder so the monthly cap covers them all; each gateway also
            # publishes under its own pid so a launcher finds its own when several start at once.
            latest = settings.state_dir / "session.json"
            session = settings.state_dir / f"session-{os.getpid()}.json"
            session_data = dict(
                port=actual_port,
                token=token,
                pid=os.getpid(),
                base_url=f"http://127.0.0.1:{actual_port}",
                chat_route=settings.chat_route,
                chat_model_alias=settings.chat_model_alias,
                embedding_model_alias=settings.embedding_model_alias,
                started_at=now(),
            )
            try:
                for path in (session, latest):
                    fd = os.open(path, os.O_WRONLY | os.O_CREAT | os.O_TRUNC, 0o600)
                    os.fchmod(fd, 0o600)
                    with os.fdopen(fd, "w") as file:
                        json.dump(session_data, file)

                def stop(signum: int, frame: Any) -> None:
                    raise KeyboardInterrupt

                previous = signal.signal(signal.SIGTERM, stop)
                try:
                    server.serve_forever()
                except KeyboardInterrupt:
                    return 0
                finally:
                    signal.signal(signal.SIGTERM, previous)
            finally:
                session.unlink(missing_ok=True)
                # Remove the shared pointer only while it is still ours, never another run's.
                try:
                    if json.loads(latest.read_text()).get("pid") == os.getpid():
                        latest.unlink(missing_ok=True)
                except (OSError, ValueError):
                    pass
    except (ValueError, OSError, GatewayError) as exc:
        print(str(exc), file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
