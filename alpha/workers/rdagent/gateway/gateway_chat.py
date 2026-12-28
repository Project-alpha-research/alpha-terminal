"""Chat backends for the local model gateway: the fake and the Codex CLI."""

from __future__ import annotations

import importlib
import json
import os
import re
import signal
import subprocess
import sys
import tempfile
import threading
from dataclasses import dataclass
from pathlib import Path
from typing import TYPE_CHECKING, Any, Protocol

if TYPE_CHECKING:
    from . import gateway_embeddings as embeddings_impl
    from .gateway_provider import Settings
else:
    if not __package__:
        sys.path.insert(0, str(Path(__file__).resolve().parent))
    embeddings_impl = importlib.import_module(
        f"{__package__}.gateway_embeddings" if __package__ else "gateway_embeddings"
    )

GatewayError = embeddings_impl.GatewayError
digest = embeddings_impl.digest

GATEWAY_DISABLED_FEATURES = (
    "shell_tool",
    "unified_exec",
    "apps",
    "plugins",
    "remote_plugin",
    "browser_use",
    "browser_use_external",
    "computer_use",
    "image_generation",
    "multi_agent",
    "multi_agent_v2",
    "memories",
    "hooks",
    "view_image",
    "sleep_tool",
    "goals",
    "skill_search",
    "tool_suggest",
    "in_app_browser",
    "workspace_dependencies",
    "code_mode_host",
)


@dataclass
class ChatResult:
    text: str
    model: str
    prompt_tokens: int | None = None
    cached_tokens: int | None = None
    completion_tokens: int | None = None
    reasoning_tokens: int | None = None
    tool_events: int = 0
    usd: float = 0.0
    response: dict[str, Any] | None = None
    estimated_usd: float | None = None
    provider: str | None = None
    id: str | None = None
    cache_write_tokens: int | None = None
    cache_discount: float | None = None
    charged_usd: float | None = None


class ChatBackend(Protocol):
    def complete(
        self,
        request: dict[str, Any],
        prompt: str,
        instructions: str,
        effort: str,
        schema: dict[str, Any] | None,
    ) -> ChatResult: ...


class FakeChat:
    def __init__(self) -> None:
        script = os.environ.get("ALPHA_GATEWAY_FAKE_SCRIPT")
        self.script = json.loads(Path(script).read_text()) if script else []
        if not isinstance(self.script, list) or any(
            not isinstance(entry, dict)
            or not isinstance(entry.get("contains"), str)
            or not isinstance(entry.get("reply"), str)
            for entry in self.script
        ):
            raise ValueError(
                "ALPHA_GATEWAY_FAKE_SCRIPT must contain a list of contains/reply strings"
            )
        self.remaining_bad = int(os.environ.get("ALPHA_GATEWAY_FAKE_BAD_JSON_FIRST", "0"))
        self.lock = threading.Lock()

    def complete(
        self,
        request: dict[str, Any],
        prompt: str,
        instructions: str,
        effort: str,
        schema: dict[str, Any] | None,
    ) -> ChatResult:
        for entry in self.script:
            if entry["contains"] in instructions + "\n" + prompt:
                reply = entry["reply"]
                return ChatResult(
                    reply, "fake", len(prompt) // 4, completion_tokens=len(reply) // 4
                )
        with self.lock:
            bad = self.remaining_bad > 0
            self.remaining_bad -= int(bad)
        reply = "not json" if bad else json.dumps({"fake": True, "prompt_sha256": digest(prompt)})
        return ChatResult(reply, "fake", len(prompt) // 4, completion_tokens=len(reply) // 4)


def sanitise(message: str, sensitive: tuple[str, ...] = ()) -> str:
    for value in (*sensitive, os.environ.get("ALPHA_GATEWAY_API_KEY", "")):
        if value:
            message = message.replace(value, "[redacted]")
    message = re.sub(r"sk-[A-Za-z0-9_-]+", "[redacted]", message)
    return " ".join(message.split())[:300]


class CodexChat:
    def __init__(self, settings: Settings) -> None:
        self.settings = settings

    def complete(
        self,
        request: dict[str, Any],
        prompt: str,
        instructions: str,
        effort: str,
        schema: dict[str, Any] | None,
    ) -> ChatResult:
        s = self.settings
        with tempfile.TemporaryDirectory(prefix="alpha-gateway-") as directory:
            temp = Path(directory)
            work = temp / "work"
            work.mkdir()
            instruction_path = temp / "instructions.md"
            instruction_path.write_text(instructions, encoding="utf-8")
            last = temp / "last.txt"
            cmd = [
                s.codex_bin,
                "exec",
                "--ignore-user-config",
                "--skip-git-repo-check",
                "--ephemeral",
                "-s",
                "read-only",
                "-C",
                str(work),
                "-m",
                s.codex_model,
            ]
            for config in (
                f"model_reasoning_effort={json.dumps(effort)}",
                'approval_policy="never"',
                'web_search="disabled"',
                f"model_instructions_file={json.dumps(str(instruction_path))}",
                "include_environment_context=false",
                "include_permissions_instructions=false",
                "include_collaboration_mode_instructions=false",
                "include_apps_instructions=false",
                "skills.include_instructions=false",
                "skills.bundled.enabled=false",
                "agents.enabled=false",
            ):
                cmd += ["-c", config]
            for feature in GATEWAY_DISABLED_FEATURES:
                cmd += ["--disable", feature]
            if schema is not None:
                schema_path = temp / "schema.json"
                schema_path.write_text(json.dumps(schema), encoding="utf-8")
                cmd += ["--output-schema", str(schema_path)]
            cmd += ["--json", "-o", str(last), "--color", "never", "-"]
            env = {
                k: os.environ[k]
                for k in ("PATH", "HOME", "LANG", "LC_ALL", "TMPDIR", "CODEX_HOME")
                if k in os.environ
            }
            try:
                process = subprocess.Popen(
                    cmd,
                    cwd=work,
                    env=env,
                    stdin=subprocess.PIPE,
                    stdout=subprocess.PIPE,
                    stderr=subprocess.PIPE,
                    text=True,
                    start_new_session=True,
                )
            except OSError as exc:
                raise GatewayError(502, "codex_failed", "codex could not start") from exc
            try:
                stdout, stderr = process.communicate(prompt, timeout=s.codex_timeout)
            except subprocess.TimeoutExpired as exc:
                os.killpg(process.pid, signal.SIGKILL)
                process.communicate()
                raise GatewayError(504, "codex_timeout", "codex exceeded its timeout") from exc
            usage: dict[str, Any] = {}
            tool_events = 0
            failures: list[str] = []
            try:
                # An "error" item is a CLI notice (e.g. code mode failing closed), not a tool.
                for line in stdout.splitlines():
                    event = json.loads(line)
                    kind = event.get("type")
                    if kind in ("item.started", "item.completed") and event.get("item", {}).get(
                        "type"
                    ) not in ("agent_message", "reasoning", "error"):
                        tool_events += 1
                    if kind == "turn.completed":
                        usage = event.get("usage") or {}
                    if kind in ("turn.failed", "error"):
                        error = event.get("error", event)
                        failures.append(
                            str(error.get("message", "codex failed"))
                            if isinstance(error, dict)
                            else str(error)
                        )
            except (ValueError, AttributeError, TypeError) as exc:
                raise GatewayError(
                    502, "codex_failed", "codex emitted invalid JSON events"
                ) from exc
            if tool_events:
                raise GatewayError(
                    502, "codex_used_a_tool", "codex used a tool", tool_events=tool_events
                )
            if failures or process.returncode:
                raw_message = " ".join(failures) or stderr or "codex failed"
                message = sanitise(raw_message, (prompt, instructions))
                limited = re.search(
                    r"usage limit|usageLimitExceeded|rate limit|429|quota|purchase more credits",
                    raw_message,
                    re.IGNORECASE,
                )
                raise GatewayError(
                    429 if limited else 502,
                    "codex_usage_limit" if limited else "codex_failed",
                    message,
                )
            try:
                reply = last.read_text(encoding="utf-8")
            except (OSError, UnicodeError) as exc:
                raise GatewayError(
                    502, "codex_failed", "codex output file is missing or unreadable"
                ) from exc
            if not reply.strip():
                raise GatewayError(502, "codex_failed", "codex output is empty")
            if not isinstance(usage, dict) or any(
                value is not None and (type(value) is not int or value < 0)
                for value in (
                    usage.get(field)
                    for field in (
                        "input_tokens",
                        "cached_input_tokens",
                        "output_tokens",
                        "reasoning_output_tokens",
                    )
                )
            ):
                raise GatewayError(502, "codex_failed", "codex returned invalid token usage")
            return ChatResult(
                reply,
                s.codex_model,
                usage.get("input_tokens"),
                usage.get("cached_input_tokens"),
                usage.get("output_tokens"),
                usage.get("reasoning_output_tokens"),
                tool_events,
            )
