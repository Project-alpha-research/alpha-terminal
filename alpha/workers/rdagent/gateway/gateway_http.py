"""The gateway's loopback HTTP server and request handler; standard library only."""

from __future__ import annotations

import importlib
import json
import secrets
import sys
import time
from collections.abc import Iterator
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import TYPE_CHECKING, Any

if TYPE_CHECKING:
    from . import gateway_embeddings as embeddings_impl
    from .model_gateway import Gateway
else:
    if not __package__:
        sys.path.insert(0, str(Path(__file__).resolve().parent))
    embeddings_impl = importlib.import_module(
        f"{__package__}.gateway_embeddings" if __package__ else "gateway_embeddings"
    )

GatewayError = embeddings_impl.GatewayError

MAX_BODY = 4 * 1024 * 1024


def sse_chunks(response: dict[str, Any], include_usage: bool) -> Iterator[bytes]:
    base = {key: response[key] for key in ("id", "created", "model")}
    base["object"] = "chat.completion.chunk"
    for delta, finish in (
        ({"role": "assistant", "content": response["choices"][0]["message"]["content"]}, None),
        ({}, "stop"),
    ):
        chunk = {**base, "choices": [{"index": 0, "delta": delta, "finish_reason": finish}]}
        yield ("data: " + json.dumps(chunk) + "\n\n").encode()
    if include_usage:
        yield (
            "data: " + json.dumps({**base, "choices": [], "usage": response["usage"]}) + "\n\n"
        ).encode()
    yield b"data: [DONE]\n\n"


class GatewayServer(ThreadingHTTPServer):
    def __init__(self, port: int, gateway: Gateway, token: str) -> None:
        self.gateway = gateway
        self.token = token
        gateway.session_token = token
        super().__init__(("127.0.0.1", port), Handler)


class Handler(BaseHTTPRequestHandler):
    server: GatewayServer

    def log_message(self, format: str, *args: Any) -> None:
        """The gateway writes a structured record instead of HTTP access logs."""

    def do_GET(self) -> None:
        self.dispatch()

    do_POST = do_PUT = do_DELETE = do_PATCH = do_HEAD = do_OPTIONS = do_GET

    def dispatch(self) -> None:
        gateway = self.server.gateway
        start = time.monotonic()
        row = gateway.record(self.path, {})
        delegated = False
        response: dict[str, Any]
        try:
            if self.command == "GET" and self.path == "/health":
                response = {"status": "ok"}
            else:
                auth = self.headers.get("Authorization", "")
                if not secrets.compare_digest(auth, "Bearer " + self.server.token):
                    raise GatewayError(401, "unauthorized", "a valid bearer token is required")
                if self.command == "GET" and self.path == "/v1/models":
                    response = {
                        "object": "list",
                        "data": [
                            {"id": alias, "object": "model", "owned_by": "alpha"}
                            for alias in (
                                gateway.settings.chat_model_alias,
                                gateway.settings.embedding_model_alias,
                            )
                        ],
                    }
                elif self.command == "POST" and self.path in (
                    "/v1/chat/completions",
                    "/v1/embeddings",
                ):
                    try:
                        length = int(self.headers.get("Content-Length", "0"))
                    except ValueError as exc:
                        raise GatewayError(
                            400, "invalid_request", "invalid Content-Length"
                        ) from exc
                    if length > MAX_BODY:
                        raise GatewayError(413, "request_too_large", "request body exceeds 4 MiB")
                    if length < 0 or self.headers.get("Transfer-Encoding"):
                        raise GatewayError(
                            400, "invalid_request", "a nonnegative Content-Length is required"
                        )
                    try:
                        request = json.loads(self.rfile.read(length))
                    except (ValueError, UnicodeError) as exc:
                        raise GatewayError(
                            400, "invalid_json", "request body must be JSON"
                        ) from exc
                    if not isinstance(request, dict):
                        raise GatewayError(400, "invalid_request", "request body must be an object")
                    delegated = True
                    response = (
                        gateway.chat(request)
                        if self.path == "/v1/chat/completions"
                        else gateway.embeddings(request)
                    )
                    if self.path == "/v1/chat/completions" and request.get("stream"):
                        options = request.get("stream_options") or {}
                        body = b"".join(sse_chunks(response, options.get("include_usage", False)))
                        self.send_body(200, body, "text/event-stream")
                        return
                else:
                    raise GatewayError(404, "not_found", "endpoint not found")
            self.send_body(200, json.dumps(response).encode(), "application/json")
        except GatewayError as exc:
            row.update(status=exc.status, error_code=exc.code)
            self.send_body(exc.status, json.dumps(exc.body()).encode(), "application/json")
        finally:
            if not delegated:
                row["latency_ms"] = (time.monotonic() - start) * 1000
                gateway.log(row)

    def send_body(self, status: int, body: bytes, content_type: str) -> None:
        self.send_response(status)
        self.send_header("Content-Type", content_type)
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        if self.command != "HEAD":
            self.wfile.write(body)
