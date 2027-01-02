#!/usr/bin/env python3
"""Local dual-model review workflow engine (zero third-party dependencies).

Supports:
- OpenAI Official API and OpenAI-compatible relay APIs (`/v1/chat/completions`
  and `/v1/responses`) with streaming, retry, reasoning-model parameter
  compatibility (`max_completion_tokens`, automatic fallback), and swappable
  reviewer model profiles.
- Official subscription CLI backends (no API key required):
  - `codex_cli`: OpenAI ChatGPT Plus / Pro / Business / Enterprise (`codex exec`)
  - `claude_cli`: Anthropic Claude Pro / Max / Team / Enterprise (`claude -p`)
  - `gemini_cli`: Google AI Pro / Ultra / Google OAuth (`gemini -p`)
  - `copilot_cli`: GitHub Copilot Pro / Business / Enterprise (`copilot -p`)
  - `custom_cli`: Generic template-driven CLI adapter for other subscription tools
- Code development milestone loop with local-only temporary commits
  (`wip(review-stage-N): ...`) and safe automatic `git reset --soft` on final pass.
- Post-finalization architecture/technical document review with explicit separation
  between auto-fixable objective defects and human-arbitrated direction tradeoffs
  (requiring rationale, pros, and cons).
- Default-on, toggleable Markdown communication transcript written directly to
  `<project>/.dual-model-review/` (auto-excluded via `.git/info/exclude`, never
  staged/committed/pushed, and never echoed back into LLM context).
"""

from __future__ import annotations

import argparse
import codecs
import datetime as dt
import difflib
import errno
import hashlib
import http.client
import json
import os
import queue
import re
import secrets
import shutil
import stat
import subprocess
import sys
import tempfile
import threading
import time
import urllib.error
import urllib.parse
import urllib.request
from contextlib import contextmanager
from pathlib import Path
from typing import Any, Iterator

try:
    import tomllib  # Python 3.11+
except ImportError:  # pragma: no cover - Python 3.10 fallback
    tomllib = None  # type: ignore[assignment]

# Ensure clean UTF-8 output on Windows consoles
if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")
if hasattr(sys.stderr, "reconfigure"):
    sys.stderr.reconfigure(encoding="utf-8", errors="replace")

PLUGIN_ROOT = Path(__file__).resolve().parent.parent


def _load_plugin_version() -> str:
    manifest = PLUGIN_ROOT / "plugin.json"
    try:
        if manifest.is_file():
            data = json.loads(manifest.read_text(encoding="utf-8"))
            ver = str(data.get("version") or "").strip()
            if ver:
                return ver
    except Exception:
        pass
    return "1.2.0"


PLUGIN_VERSION = _load_plugin_version()
USER_AGENT = f"dual-model-review/{PLUGIN_VERSION}"
CONFIG_PATH = Path(os.environ.get("DUAL_REVIEW_CONFIG_PATH") or (PLUGIN_ROOT / "config.json"))
SECRETS_PATH = Path(os.environ.get("DUAL_REVIEW_SECRETS_PATH") or (PLUGIN_ROOT / "secrets.local.json"))
STATE_SUBDIR = ".state"
EXCLUDE_COMMENT = "# dual-model-review local transcripts & state (auto-managed, never commit)"
ENV_NAME_RE = re.compile(r"^[A-Za-z_][A-Za-z0-9_]*$")
VALID_REASONING_EFFORTS = ("none", "minimal", "low", "medium", "high", "xhigh", "max")
CLEAR_REASONING_VALUES = ("default", "unset", "clear", "auto")
SUPPORTED_PROVIDERS = (
    "openai_compatible",
    "codex_cli",
    "claude_cli",
    "gemini_cli",
    "copilot_cli",
    "custom_cli",
)
CLI_PROVIDERS = ("codex_cli", "claude_cli", "gemini_cli", "copilot_cli", "custom_cli")
VALID_API_STYLES = ("chat_completions", "responses")
VALID_MAX_TOKENS_PARAMS = ("auto", "max_tokens", "max_completion_tokens", "omit")
DEFAULT_REVIEW_STRICTNESS = "engineering"
REVIEW_STRICTNESS_ALIASES: dict[str, str] = {
    "balanced": "engineering",
}
REVIEW_STRICTNESS_PROFILES: dict[str, dict[str, Any]] = {
    "hobby": {
        "id": "hobby",
        "label": "个人兴趣软件开发",
        "summary": "个人小工具、Side Project、Demo 与快速迭代，聚焦主流程可用与严重故障拦截。",
        "is_primary": True,
        "default_max_rounds": 2,
        "adversarial_role": False,
        "convergence_mode": "fast_convergence",
        "code_calibration": (
            "Review tier: HOBBY (Personal Interest / Side-Project / Rapid Prototype Development).\n"
            "- Prioritize shipping a working primary flow with fast feedback; do NOT apply enterprise/production bureaucracy.\n"
            "- Severity calibration:\n"
            "  * P0 (Critical blocker): Crash or startup failure, completely broken core user flow, deterministic data loss/corruption, real secret/credential leakage, or syntax/runtime incompatibility.\n"
            "  * P1 (Blocking defect — STRICTLY NARROW): Only concrete bugs that ordinary users will likely hit on the primary path, clearly missing explicitly requested core deliverables/goal items, or unhandled exceptions causing obvious failure during normal use.\n"
            "  * P2 (Non-blocking suggestion): Unrequested unit/integration tests, low test coverage, architectural refactoring, style/naming nitpicks, non-critical edge-case hardening, rare concurrency races, unrequested production-operations infrastructure (HA, DR, failover, telemetry/observability), or minor UX/doc polish.\n"
            "- Precedence & anti-escalation rules:\n"
            "  * Explicit core deliverables ALWAYS take precedence: if the milestone goal explicitly asks to build a test suite, recovery/failover tool, telemetry collector, or specific safeguard and that requested deliverable is missing or broken, treat it as a missing core goal (P1 / `spec_compliance.passed: false`), NOT as an unrequested extra.\n"
            "  * For UNREQUESTED extras only: NEVER classify missing unit tests, low coverage, style nitpicks, architectural refactoring, rare concurrency races, or missing unrequested production-ops features (HA, DR, failover, telemetry/observability) as P0/P1 or use them to set `spec_compliance.passed: false`.\n"
            "  * For `testing` axis: do not block over missing or failing unrequested extra tests by themselves; block on `testing` only when tests were explicitly part of the requested core deliverable and omitted/broken. If a failing test exposes an independently valid hobby P0/P1 core-flow defect, report that actual functional defect directly.\n"
            "  * For `spec_compliance.passed`: set `false` ONLY when an explicitly requested core primary goal/deliverable is unimplemented or broken. Put minor omissions, unrequested extras, or polish items in P2 with `spec_compliance.passed: true`."
        ),
        "doc_calibration": (
            "Review tier: HOBBY (Personal Interest / Side-Project / Rapid Prototype Design).\n"
            "- Focus strictly on whether the primary user flow is feasible and internally coherent.\n"
            "- Severity calibration:\n"
            "  * P0 (Critical blocker): Impossible logical contradiction that breaks the core flow, real secret/credential/PII leak, or clear runtime/environment incompatibility.\n"
            "  * P1 (Blocking defect — STRICTLY NARROW): Concrete, high-impact omission or error that directly prevents implementing the explicitly requested primary goal/deliverables.\n"
            "  * P2 (Non-blocking suggestion): Unrequested HA/DR, multi-region failover, observability/telemetry, extreme concurrency specs, enterprise compliance checklists, or editorial polish.\n"
            "- Precedence rule: Do NOT block approval over unrequested production-operations specs (HA, DR, telemetry, stress-level concurrency). However, if any of those capabilities IS itself an explicitly requested core deliverable of the project/document, treat its omission or broken design as a normal core-goal defect (P1)."
        ),
    },
    "engineering": {
        "id": "engineering",
        "label": "正经软件工程开发",
        "summary": "生产级服务、开源发布与长期维护工程，执行务实严谨的高级工程师交付标准。",
        "is_primary": True,
        "default_max_rounds": 3,
        "adversarial_role": False,
        "convergence_mode": "anti_scope_creep",
        "code_calibration": (
            "Review tier: ENGINEERING (Production / Open-Source / Team Software Engineering).\n"
            "- Apply pragmatic senior-engineer standards calibrated to real-world shipping quality and maintainability:\n"
            "  * P0 (Critical blocker): Crash or startup failure, broken core user flow, deterministic or irreversible data/state corruption, real secret leakage, exploitable security vulnerability (e.g., injection, path traversal, auth bypass), syntax/runtime incompatibility, or fatal contract break.\n"
            "  * P1 (Blocking defect): Reproducible logic bug under normal or common failure paths, missing error/rollback handling, realistic boundary or concurrency defect, API/schema/doc contract mismatch, missing regression test for core or high-risk logic, or clear security/performance defect.\n"
            "  * P2 (Non-blocking suggestion): Style/naming polish, optional structural cleanup, busywork coverage padding, OR ultra-low-probability second-order/theoretical hardening (e.g., crash-on-crash stacking during a single syscall or microsecond fault-injection windows).\n"
            "- Do NOT invent nitpicks or inflate low-probability theoretical hardening into blocking P1s just to look thorough."
        ),
        "doc_calibration": (
            "Review tier: ENGINEERING (Production / Open-Source / Team Architecture Design).\n"
            "- Apply pragmatic principal-architect standards focused on concrete implementation and operational risk:\n"
            "  * P0 (Critical blocker): Fatal architectural contradiction, exploitable security or privacy/secret leak, broken compatibility, or impossible design invariant.\n"
            "  * P1 (Blocking defect): Concrete correctness flaw, missing common failure/rollback handling, inconsistent API/data schema or contract, unaddressed realistic boundary/concurrency risk, or violated explicit constraint.\n"
            "  * P2 (Non-blocking suggestion): Editorial clarity polish OR extreme second-order/theoretical fault-injection hardening (e.g., stacked crashes during tiny atomic windows or hypothetical concurrent recovery chains).\n"
            "- Do NOT invent nitpicks or inflate theoretical P2 hardening into blocking P1s just to look thorough."
        ),
    },
    "strict": {
        "id": "strict",
        "label": "高可靠工程模式（高阶兼容）",
        "summary": "面向高可靠性核心模块的严格工程审阅。",
        "is_primary": False,
        "default_max_rounds": 3,
        "adversarial_role": False,
        "convergence_mode": "strict",
        "code_calibration": (
            "Strictness profile: STRICT (high-reliability engineering review).\n"
            "- P0: Critical blocker (crash, data loss/corruption, security vulnerability, broken core requirement).\n"
            "- P1: Major reproducible defect (logic bug, missing error/rollback handling, realistic race condition, spec gap, missing test for critical behavior).\n"
            "- P2: Non-blocking polish OR ultra-low-probability theoretical hardening (e.g., double-stacked crash during a single syscall, microsecond fault-injection races not plausible under normal operation).\n"
            "- Do NOT escalate low-probability theoretical edge cases to P1 just to appear thorough."
        ),
        "doc_calibration": (
            "Strictness profile: STRICT (high-reliability design/release review).\n"
            "- P0: Fatal architectural flaw, security/privacy leak, broken compatibility, or impossible design contradiction.\n"
            "- P1: Significant omission, concrete correctness/operational bug, or realistic concurrency/recovery flaw.\n"
            "- P2: Minor polish, clarity enhancement, OR ultra-low-probability theoretical fault-injection hardening (e.g., double-stacked crash mid-syscall).\n"
            "- Do NOT invent nitpicks or escalate theoretical P2 hardening to P1 just to appear thorough."
        ),
    },
    "paranoid": {
        "id": "paranoid",
        "label": "极限对抗审计模式（高阶兼容）",
        "summary": "最高强度对抗式安全与可靠性审计，不启用 Round 2+ 收敛冻结。",
        "is_primary": False,
        "default_max_rounds": 3,
        "adversarial_role": True,
        "convergence_mode": "none",
        "code_calibration": (
            "Strictness profile: PARANOID (maximum adversarial security/reliability audit).\n"
            "- Scrutinize every concurrency window, crash-interruption point, protocol edge case, and defense-in-depth gap.\n"
            "- Still reserve P0 for real critical blockers, P1 for concrete defects or exploitable/corrupting edge cases, and P2 for stylistic polish."
        ),
        "doc_calibration": (
            "Strictness profile: PARANOID (maximum adversarial architecture/release audit).\n"
            "- Probe every failure mode, crash-recovery corner case, protocol edge case, and specification inconsistency rigorously.\n"
            "- Still keep P2 for purely cosmetic/editorial polish."
        ),
    },
}
VALID_REVIEW_STRICTNESS = tuple(REVIEW_STRICTNESS_PROFILES.keys())
PRIMARY_REVIEW_TIERS = tuple(k for k, v in REVIEW_STRICTNESS_PROFILES.items() if v["is_primary"])
VALID_DOC_DIFF_MODES = ("auto", "full", "delta")
DOC_DELTA_MIN_CHARS = 16000
DOC_MANIFEST_MAX_CHARS = 8000
PLACEHOLDER_BASE_URL_MARKERS = (
    "your-relay-endpoint.example",
    "your-openai-compatible-relay.example",
    "your-relay.example",
)
OPENAI_REASONING_MODEL_RE = re.compile(r"^(?:o[134](?:[-.]|$)|gpt-[5-9](?:[-.]|$))", re.IGNORECASE)
PROVIDER_REASONING_EFFORTS: dict[str, tuple[str, ...]] = {
    "openai_compatible": ("none", "minimal", "low", "medium", "high", "xhigh"),
    "codex_cli": ("minimal", "low", "medium", "high", "xhigh"),
    "claude_cli": ("low", "medium", "high", "xhigh", "max"),
    "gemini_cli": (),
    "copilot_cli": (),
    "custom_cli": (),
}
WINDOWS_CMD_UNSAFE_ARG_RE = re.compile(r'[\r\n&|<>^%!"]')
NPM_CMD_SHIM_JS_RE = re.compile(r'"%dp0%\\([^"\r\n]+\.(?:js|mjs|cjs))"', re.IGNORECASE)

CLI_PROVIDER_DEFAULTS: dict[str, dict[str, Any]] = {
    "codex_cli": {
        "binary": "codex",
        "subscription_label": "ChatGPT Plus / Pro / Business / Enterprise (Codex CLI)",
        "install_hint": "Install OpenAI Codex CLI (`npm i -g @openai/codex`) and sign in with your ChatGPT subscription (`codex login`).",
        "strip_env_keys": ("CODEX_API_KEY", "OPENAI_API_KEY", "OPENAI_BASE_URL"),
        "recommended_models": [
            {"id": "gpt-5.4", "owned_by": "openai-subscription"},
            {"id": "gpt-5.4-mini", "owned_by": "openai-subscription"},
            {"id": "gpt-5.3-codex", "owned_by": "openai-subscription"},
            {"id": "gpt-5.2-codex", "owned_by": "openai-subscription"},
            {"id": "o3", "owned_by": "openai-subscription"},
        ],
    },
    "claude_cli": {
        "binary": "claude",
        "subscription_label": "Claude Pro / Max / Team / Enterprise (Claude Code CLI)",
        "install_hint": "Install Claude Code CLI (`npm i -g @anthropic-ai/claude-code` or native installer) and sign in with your Claude subscription (`claude auth login` or `/login`).",
        "strip_env_keys": ("ANTHROPIC_API_KEY", "ANTHROPIC_AUTH_TOKEN", "ANTHROPIC_BASE_URL"),
        "strip_env_prefixes": ("ANTHROPIC_",),
        "recommended_models": [
            {"id": "claude-opus-4-6", "owned_by": "anthropic-subscription"},
            {"id": "claude-sonnet-4-6", "owned_by": "anthropic-subscription"},
            {"id": "claude-haiku-4-5", "owned_by": "anthropic-subscription"},
            {"id": "opus", "owned_by": "anthropic-subscription"},
            {"id": "sonnet", "owned_by": "anthropic-subscription"},
        ],
    },
    "gemini_cli": {
        "binary": "gemini",
        "subscription_label": "Google AI Pro / Ultra / Google OAuth (Gemini CLI)",
        "install_hint": "Install Gemini CLI (`npm i -g @google/gemini-cli`) and run `gemini` once to complete Google OAuth sign-in.",
        "strip_env_keys": ("GEMINI_API_KEY", "GOOGLE_API_KEY"),
        "recommended_models": [
            {"id": "pro", "owned_by": "google-subscription"},
            {"id": "flash", "owned_by": "google-subscription"},
            {"id": "gemini-2.5-pro", "owned_by": "google-subscription"},
            {"id": "gemini-2.5-flash", "owned_by": "google-subscription"},
            {"id": "auto", "owned_by": "google-subscription"},
        ],
    },
    "copilot_cli": {
        "binary": "copilot",
        "subscription_label": "GitHub Copilot Pro / Pro+ / Business / Enterprise (Copilot CLI)",
        "install_hint": "Install GitHub Copilot CLI (`npm i -g @github/copilot` or `winget install GitHub.Copilot`) and authenticate with your Copilot subscription (`copilot` / `gh auth login`).",
        "strip_env_keys": (),
        "recommended_models": [
            {"id": "gpt-5.4", "owned_by": "github-copilot-subscription"},
            {"id": "gpt-5.2", "owned_by": "github-copilot-subscription"},
            {"id": "claude-opus-4.6", "owned_by": "github-copilot-subscription"},
            {"id": "claude-sonnet-4.6", "owned_by": "github-copilot-subscription"},
            {"id": "gemini-2.5-pro", "owned_by": "github-copilot-subscription"},
        ],
    },
    "custom_cli": {
        "binary": "",
        "subscription_label": "Custom Subscription CLI Adapter",
        "install_hint": "Configure `command` (argv list) and optional `cli_binary` in this profile inside config.json.",
        "strip_env_keys": (),
        "recommended_models": [],
    },
}

PROFILE_PRESETS: dict[str, dict[str, Any]] = {
    "codex-subscription": {
        "provider": "codex_cli",
        "display_name": "ChatGPT Subscription (Codex CLI)",
        "cli_binary": "codex",
        "model": "gpt-5.4",
        "timeout_sec": 300,
        "max_retries": 1,
        "strip_api_key_env": True,
        "extra_args": [],
        "extra_body": {
            "reasoning_effort": "medium",
        },
    },
    "claude-subscription": {
        "provider": "claude_cli",
        "display_name": "Claude Subscription (Claude Code CLI)",
        "cli_binary": "claude",
        "model": "claude-opus-4-6",
        "timeout_sec": 300,
        "max_retries": 1,
        "strip_api_key_env": True,
        "extra_args": [],
        "extra_body": {
            "reasoning_effort": "high",
        },
    },
    "gemini-subscription": {
        "provider": "gemini_cli",
        "display_name": "Gemini Subscription (Gemini CLI)",
        "cli_binary": "gemini",
        "model": "pro",
        "timeout_sec": 300,
        "max_retries": 1,
        "strip_api_key_env": True,
        "extra_args": [],
        "extra_body": {},
    },
    "copilot-subscription": {
        "provider": "copilot_cli",
        "display_name": "GitHub Copilot Subscription (Copilot CLI)",
        "cli_binary": "copilot",
        "model": "gpt-5.4",
        "timeout_sec": 300,
        "max_retries": 1,
        "strip_api_key_env": False,
        "extra_args": [],
        "extra_body": {},
    },
    "openai-official": {
        "provider": "openai_compatible",
        "display_name": "OpenAI Official API (GPT-5.4)",
        "base_url": "https://api.openai.com/v1",
        "api_style": "chat_completions",
        "max_tokens_param": "auto",
        "model": "gpt-5.4",
        "api_key_env": "OPENAI_API_KEY",
        "timeout_sec": 240,
        "max_retries": 2,
        "stream": True,
        "temperature": None,
        "extra_body": {
            "reasoning_effort": "medium",
        },
    },
    "openai-responses": {
        "provider": "openai_compatible",
        "display_name": "OpenAI Official Responses API (GPT-5.4 Pro)",
        "base_url": "https://api.openai.com/v1",
        "api_style": "responses",
        "max_tokens_param": "auto",
        "model": "gpt-5.4-pro",
        "api_key_env": "OPENAI_API_KEY",
        "timeout_sec": 300,
        "max_retries": 2,
        "stream": True,
        "temperature": None,
        "extra_body": {
            "reasoning_effort": "medium",
        },
    },
    "custom-cli": {
        "provider": "custom_cli",
        "display_name": "Custom Subscription CLI",
        "cli_binary": "",
        "command": [],
        "stdin_mode": "combined",
        "output_mode": "stdout",
        "output_json_field": "result",
        "model": "default",
        "timeout_sec": 300,
        "max_retries": 0,
        "strip_api_key_env": False,
        "extra_body": {},
    },
    "openai-relay": {
        "provider": "openai_compatible",
        "display_name": "OpenAI-Compatible Relay (Optional Candidate)",
        "base_url": "https://your-openai-compatible-relay.example/v1",
        "api_style": "chat_completions",
        "max_tokens_param": "auto",
        "model": "gpt-5.4",
        "api_key_env": "DUAL_REVIEW_API_KEY",
        "timeout_sec": 240,
        "max_retries": 2,
        "stream": True,
        "temperature": None,
        "extra_body": {
            "reasoning_effort": "medium",
        },
    },
}

RECOMMENDED_OFFICIAL_PRESETS = (
    "codex-subscription",
    "claude-subscription",
    "gemini-subscription",
    "copilot-subscription",
    "openai-official",
    "openai-responses",
)


def now_iso() -> str:
    return dt.datetime.now().astimezone().isoformat(timespec="seconds")


def now_compact() -> str:
    return dt.datetime.now().strftime("%Y%m%d-%H%M%S")


def slugify(text: str, max_len: int = 40) -> str:
    cleaned = re.sub(r"[^a-zA-Z0-9\u4e00-\u9fff_-]+", "-", text.strip()).strip("-_")
    if not cleaned:
        cleaned = "session"
    return cleaned[:max_len]


def load_json(path: Path, default: Any = None) -> Any:
    if not path.exists():
        return default
    with path.open("r", encoding="utf-8") as f:
        return json.load(f)


_FSYNC_IGNORABLE_ERRNOS = frozenset(
    e for e in (getattr(errno, "EINVAL", None), getattr(errno, "EROFS", None), getattr(errno, "ENOTSUP", None), getattr(errno, "EBADF", None))
    if e is not None
)


def save_json(path: Path, data: Any) -> None:
    """Atomically write JSON via serialize -> temp file -> fsync -> os.replace (propagates real I/O fsync errors)."""
    serialized = json.dumps(data, ensure_ascii=False, indent=2) + "\n"
    path.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp_name = tempfile.mkstemp(prefix=f".{path.name}.", suffix=".tmp", dir=str(path.parent))
    tmp_path = Path(tmp_name)
    try:
        with os.fdopen(fd, "w", encoding="utf-8", newline="\n") as f:
            f.write(serialized)
            f.flush()
            try:
                os.fsync(f.fileno())
            except OSError as exc:
                if exc.errno not in _FSYNC_IGNORABLE_ERRNOS:
                    raise
        os.replace(str(tmp_path), str(path))
    except Exception:
        try:
            tmp_path.unlink(missing_ok=True)
        except OSError:
            pass
        raise


def _require_strict_bool(value: Any, field_path: str) -> bool:
    if not isinstance(value, bool):
        raise RuntimeError(f"Invalid config value at '{field_path}': expected boolean, got {type(value).__name__}.")
    return value


def _require_int_in_range(
    value: Any,
    field_path: str,
    *,
    min_value: int,
    max_value: int | None = None,
) -> int:
    if isinstance(value, bool) or not isinstance(value, int):
        raise RuntimeError(f"Invalid config value at '{field_path}': expected integer, got {type(value).__name__}.")
    if value < min_value or (max_value is not None and value > max_value):
        bound = f">= {min_value}" if max_value is None else f"in [{min_value}, {max_value}]"
        raise RuntimeError(f"Invalid config value at '{field_path}': {value} must be {bound}.")
    return value


def _validate_profile_schema(name: str, profile: Any) -> dict[str, Any]:
    if not isinstance(profile, dict):
        raise RuntimeError(f"Invalid config value at 'profiles.{name}': expected object, got {type(profile).__name__}.")
    provider = resolve_provider(profile)
    if "stream" in profile:
        _require_strict_bool(profile["stream"], f"profiles.{name}.stream")
    if "strip_api_key_env" in profile:
        _require_strict_bool(profile["strip_api_key_env"], f"profiles.{name}.strip_api_key_env")
    if "timeout_sec" in profile:
        _require_int_in_range(profile["timeout_sec"], f"profiles.{name}.timeout_sec", min_value=1, max_value=3600)
    if "max_retries" in profile:
        _require_int_in_range(profile["max_retries"], f"profiles.{name}.max_retries", min_value=0, max_value=10)
    if "extra_body" in profile and profile["extra_body"] is not None:
        if not isinstance(profile["extra_body"], dict):
            raise RuntimeError(
                f"Invalid config value at 'profiles.{name}.extra_body': expected object, got {type(profile['extra_body']).__name__}."
            )
        for tok_field in ("max_tokens", "max_completion_tokens", "max_output_tokens"):
            if tok_field in profile["extra_body"] and profile["extra_body"][tok_field] is not None:
                _require_int_in_range(
                    profile["extra_body"][tok_field],
                    f"profiles.{name}.extra_body.{tok_field}",
                    min_value=1,
                )
    if not is_cli_provider(provider):
        raw_model = profile.get("model")
        if not isinstance(raw_model, str) or not raw_model.strip():
            raise RuntimeError(f"Invalid config value at 'profiles.{name}.model': required non-empty string for HTTP profile.")
        if "api_style" in profile:
            if not isinstance(profile["api_style"], str):
                raise RuntimeError(f"Invalid config value at 'profiles.{name}.api_style': expected string.")
            resolve_api_style(profile)
        if "max_tokens_param" in profile:
            if not isinstance(profile["max_tokens_param"], str):
                raise RuntimeError(f"Invalid config value at 'profiles.{name}.max_tokens_param': expected string.")
            mtp = profile["max_tokens_param"].strip().lower()
            if mtp not in VALID_MAX_TOKENS_PARAMS:
                raise RuntimeError(
                    f"Invalid config value at 'profiles.{name}.max_tokens_param': '{mtp}'. Allowed: {', '.join(VALID_MAX_TOKENS_PARAMS)}"
                )
    elif provider == "copilot_cli" and profile.get("working_dir"):
        raise RuntimeError(
            f"Invalid config value at 'profiles.{name}.working_dir': copilot_cli always runs in an isolated temporary "
            "directory for read-only @review_prompt.md sandboxing and does not support custom working_dir."
        )
    return profile


def _validate_config(cfg: dict[str, Any]) -> dict[str, Any]:
    if "active_profile" in cfg and cfg["active_profile"] is not None:
        if not isinstance(cfg["active_profile"], str) or not cfg["active_profile"].strip():
            raise RuntimeError("Invalid config value at 'active_profile': expected non-empty string.")
    if "save_transcript" in cfg:
        _require_strict_bool(cfg["save_transcript"], "save_transcript")
    if "max_rounds" in cfg and cfg["max_rounds"] is not None:
        _require_int_in_range(cfg["max_rounds"], "max_rounds", min_value=1, max_value=20)
    if "review_strictness" in cfg and cfg["review_strictness"] is not None:
        _resolve_review_strictness(cfg["review_strictness"], "review_strictness")
    for limit_field in ("max_diff_chars", "max_context_file_chars", "max_context_total_chars"):
        if limit_field in cfg:
            _require_int_in_range(cfg[limit_field], limit_field, min_value=1)
    profiles = cfg.get("profiles")
    if profiles is not None:
        if not isinstance(profiles, dict):
            raise RuntimeError(f"Invalid config value at 'profiles': expected object, got {type(profiles).__name__}.")
        for pname, pval in profiles.items():
            _validate_profile_schema(str(pname), pval)
    return cfg


def load_config() -> dict[str, Any]:
    cfg = load_json(CONFIG_PATH)
    if not isinstance(cfg, dict):
        raise RuntimeError(f"Invalid or missing config file: {CONFIG_PATH}")
    return _validate_config(cfg)


def resolve_profile(cfg: dict[str, Any], profile_name: str | None) -> tuple[str, dict[str, Any]]:
    profiles = cfg.get("profiles")
    if not isinstance(profiles, dict):
        raise RuntimeError(f"Invalid config file '{CONFIG_PATH}': 'profiles' must be an object.")
    raw_name = profile_name if profile_name is not None else cfg.get("active_profile")
    if not isinstance(raw_name, str) or not raw_name.strip() or raw_name not in profiles:
        available = ", ".join(profiles.keys()) or "(none)"
        raise RuntimeError(f"Reviewer profile '{raw_name}' not found. Available: {available}")
    return raw_name, _validate_profile_schema(raw_name, profiles[raw_name])


def resolve_provider(profile: dict[str, Any]) -> str:
    provider = str(profile.get("provider") or "openai_compatible").strip().lower()
    if provider not in SUPPORTED_PROVIDERS:
        allowed = ", ".join(SUPPORTED_PROVIDERS)
        raise RuntimeError(f"Unsupported provider '{provider}'. Allowed: {allowed}")
    return provider


def is_cli_provider(provider: str) -> bool:
    return provider in CLI_PROVIDERS


def resolve_api_style(profile: dict[str, Any]) -> str:
    style = str(profile.get("api_style") or "chat_completions").strip().lower()
    if style not in VALID_API_STYLES:
        allowed = ", ".join(VALID_API_STYLES)
        raise RuntimeError(f"Unsupported api_style '{style}'. Allowed: {allowed}")
    return style


def get_safe_env_var_name(profile: dict[str, Any]) -> tuple[str, bool]:
    base_url = str(profile.get("base_url") or "").strip()
    default_env = "OPENAI_API_KEY" if _is_official_openai_host(base_url) else "DUAL_REVIEW_API_KEY"
    raw = str(profile.get("api_key_env") or "").strip()
    if not raw:
        return default_env, True
    if ENV_NAME_RE.match(raw):
        return raw, True
    return default_env, False


def _is_reserved_env_name(env_name: str, target_upper: str) -> bool:
    """Case-insensitive reserved env check so Windows case folding cannot bypass credential isolation."""
    return env_name.strip().upper() == target_upper


def resolve_api_key(profile_name: str, profile: dict[str, Any]) -> str:
    secrets = load_json(SECRETS_PATH, default={}) or {}
    env_name, env_valid = get_safe_env_var_name(profile)
    base_url = str(profile.get("base_url") or "").strip()
    is_official = _is_official_openai_host(base_url)
    per_profile = (secrets.get("profiles") or {}).get(profile_name, "")

    if is_official:
        # Strict credential isolation: official OpenAI endpoints never read legacy `default`
        # or generic relay `DUAL_REVIEW_API_KEY` (any casing), and ignore invalid api_key_env strings.
        candidates = [per_profile]
        if env_valid and not _is_reserved_env_name(env_name, "DUAL_REVIEW_API_KEY"):
            candidates.append(os.environ.get(env_name, ""))
    elif not _is_reserved_env_name(env_name, "DUAL_REVIEW_API_KEY"):
        # Non-official endpoints must never read the official OPENAI_API_KEY env var (any casing)
        candidates = [per_profile]
        if env_valid and not _is_reserved_env_name(env_name, "OPENAI_API_KEY"):
            candidates.append(os.environ.get(env_name, ""))
        candidates.extend([
            secrets.get("default", ""),
            os.environ.get("DUAL_REVIEW_API_KEY", ""),
        ])
    else:
        candidates = [
            per_profile,
            secrets.get("default", ""),
            os.environ.get(env_name, ""),
            os.environ.get("DUAL_REVIEW_API_KEY", ""),
        ]
    for candidate in candidates:
        if isinstance(candidate, str) and candidate.strip() and not candidate.strip().startswith("YOUR_"):
            return candidate.strip()
    return ""


def _strip_endpoint_suffix(base_url: str) -> str:
    url = base_url.strip().rstrip("/")
    for suffix in ("/chat/completions", "/responses", "/models"):
        if url.endswith(suffix):
            return url[: -len(suffix)]
    return url


def build_completions_url(base_url: str) -> str:
    return f"{_strip_endpoint_suffix(base_url)}/chat/completions"


def build_responses_url(base_url: str) -> str:
    return f"{_strip_endpoint_suffix(base_url)}/responses"


def build_models_url(base_url: str) -> str:
    return f"{_strip_endpoint_suffix(base_url)}/models"


def _is_official_openai_host(base_url: str) -> bool:
    try:
        host = (urllib.parse.urlparse(base_url).hostname or "").lower()
    except Exception:
        return False
    return host == "api.openai.com" or host.endswith(".openai.com")


def _is_reasoning_or_new_openai_model(model: str, reasoning_effort: str | None) -> bool:
    if reasoning_effort and str(reasoning_effort).strip().lower() not in {"", "none"}:
        return True
    bare = model.strip().rsplit("/", 1)[-1]
    return bool(OPENAI_REASONING_MODEL_RE.match(bare))


def _is_loopback_host(host: str) -> bool:
    return host.lower() in {"127.0.0.1", "localhost", "::1"}


def _validate_http_base_url(base_url: str, profile_name: str) -> None:
    """Enforce HTTPS for all non-loopback HTTP API endpoints to prevent plaintext API key leakage."""
    parsed = urllib.parse.urlparse(base_url)
    scheme = (parsed.scheme or "").lower()
    host = (parsed.hostname or "").lower()
    if not host or scheme not in {"https", "http"}:
        raise RuntimeError(
            f"Invalid base_url for profile '{profile_name}': must be a valid https:// URL."
        )
    if scheme == "http" and not _is_loopback_host(host):
        raise RuntimeError(
            f"Refused insecure plaintext HTTP base_url for profile '{profile_name}' (host '{host}'). "
            "Use https:// to protect API credentials (plain http:// is allowed only for loopback testing)."
        )


def _require_relay_credentials(profile_name: str, profile: dict[str, Any]) -> tuple[str, str]:
    base_url = str(profile.get("base_url") or "").strip()
    if not base_url or any(marker in base_url for marker in PLACEHOLDER_BASE_URL_MARKERS):
        raise RuntimeError(
            f"API base_url for profile '{profile_name}' is still a placeholder. "
            f"Please update {CONFIG_PATH}."
        )
    _validate_http_base_url(base_url, profile_name)
    api_key = resolve_api_key(profile_name, profile)
    if not api_key:
        default_env = "OPENAI_API_KEY" if _is_official_openai_host(base_url) else "DUAL_REVIEW_API_KEY"
        _, env_valid = get_safe_env_var_name(profile)
        hint = (
            ""
            if env_valid
            else " (Warning: api_key_env in config.json is not a valid env var name; store raw API keys in secrets.local.json.)"
        )
        raise RuntimeError(
            f"Missing API key for profile '{profile_name}'. "
            f"Please set it in {SECRETS_PATH} (under profiles.{profile_name}) or via the environment variable "
            f"configured in config.json's api_key_env (default: {default_env}).{hint}"
        )
    return base_url, api_key


def read_text_arg(inline: str | None, file_path: str | None) -> str:
    if file_path:
        p = Path(file_path)
        if not p.exists():
            raise RuntimeError(f"File not found: {p}")
        return p.read_text(encoding="utf-8", errors="replace").strip()
    return (inline or "").strip()


# ---------------------------------------------------------------------------
# Git helpers (STRICTLY local-only; NEVER push, fetch, or allow remote access)
# ---------------------------------------------------------------------------

def _safe_git_env(base_env: dict[str, str] | None = None) -> dict[str, str]:
    """Return a hardened, locale-stable Git subprocess environment blocking lazy fetches and all network protocols."""
    env = dict(base_env) if base_env is not None else os.environ.copy()
    env["GIT_NO_LAZY_FETCH"] = "1"
    env["GIT_TERMINAL_PROMPT"] = "0"
    env["GIT_ALLOW_PROTOCOL"] = "none"
    env["LC_ALL"] = "C"
    env["LANGUAGE"] = "C"
    return env


def _reject_remote_git_args(args: list[str]) -> None:
    if args and args[0].lower() in {"push", "remote", "fetch", "pull", "clone", "ls-remote"}:
        raise RuntimeError(f"Refused forbidden remote git operation: git {' '.join(args)}")


def run_git(repo: Path, args: list[str], check: bool = True) -> subprocess.CompletedProcess[str]:
    _reject_remote_git_args(args)
    proc = subprocess.run(
        ["git", *args],
        cwd=str(repo),
        env=_safe_git_env(),
        capture_output=True,
        text=True,
        encoding="utf-8",
        errors="replace",
    )
    if check and proc.returncode != 0:
        raise RuntimeError(f"git {' '.join(args)} failed (code {proc.returncode}): {proc.stderr.strip()}")
    return proc


def run_git_bytes(repo: Path, args: list[str], check: bool = True) -> subprocess.CompletedProcess[bytes]:
    _reject_remote_git_args(args)
    proc = subprocess.run(
        ["git", *args],
        cwd=str(repo),
        env=_safe_git_env(),
        capture_output=True,
    )
    if check and proc.returncode != 0:
        err = proc.stderr.decode("utf-8", errors="replace").strip()
        raise RuntimeError(f"git {' '.join(args)} failed (code {proc.returncode}): {err}")
    return proc


def _decode_git_nul_paths(raw: bytes) -> list[str]:
    """Losslessly decode NUL-delimited Git path output without stripping leading/trailing spaces."""
    if not raw:
        return []
    paths: list[str] = []
    for entry in raw.split(b"\x00"):
        if not entry:
            continue
        if os.name == "nt":
            paths.append(entry.decode("utf-8", errors="replace"))
        else:
            paths.append(os.fsdecode(entry))
    return paths


def _kill_and_reap_process(proc: subprocess.Popen[Any]) -> None:
    try:
        proc.kill()
    except OSError:
        pass
    try:
        proc.wait(timeout=2.0)
    except Exception:
        pass


def _run_git_diff_bounded(repo: Path, args: list[str], max_chars: int, timeout_sec: float = 60.0) -> tuple[str, bool]:
    """Stream `git` stdout up to `max_chars` with non-blocking threaded deadline and strictly bounded 8 KiB stderr."""
    _reject_remote_git_args(args)
    deadline = time.monotonic() + max(timeout_sec, 0.2)
    proc = subprocess.Popen(
        ["git", *args],
        cwd=str(repo),
        env=_safe_git_env(),
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
    )
    assert proc.stdout is not None and proc.stderr is not None

    out_q: queue.Queue[bytes] = queue.Queue(maxsize=16)
    stop_ev = threading.Event()
    reader_done = threading.Event()
    reader_err: list[BaseException] = []
    stderr_cap = bytearray()
    stderr_max = 8192

    def _drain_stdout() -> None:
        try:
            while not stop_ev.is_set():
                chunk = proc.stdout.read(16384)
                if not chunk:
                    break
                while not stop_ev.is_set():
                    try:
                        out_q.put(chunk, timeout=0.05)
                        break
                    except queue.Full:
                        continue
        except OSError as exc:
            if not stop_ev.is_set():
                reader_err.append(exc)
        finally:
            reader_done.set()
            try:
                proc.stdout.close()
            except OSError:
                pass

    def _drain_stderr() -> None:
        try:
            while True:
                chunk = proc.stderr.read(8192)
                if not chunk:
                    break
                rem = stderr_max - len(stderr_cap)
                if rem > 0:
                    stderr_cap.extend(chunk[:rem])
        except OSError:
            pass
        finally:
            try:
                proc.stderr.close()
            except OSError:
                pass

    t_out = threading.Thread(target=_drain_stdout, daemon=True)
    t_err = threading.Thread(target=_drain_stderr, daemon=True)
    t_out.start()
    t_err.start()

    chunks: list[str] = []
    collected_chars = 0
    truncated = False
    decoder = codecs.getincrementaldecoder("utf-8")(errors="replace")
    try:
        while True:
            remaining = deadline - time.monotonic()
            if remaining <= 0:
                stop_ev.set()
                _kill_and_reap_process(proc)
                raise RuntimeError(f"git {' '.join(args)} timed out after {timeout_sec}s while streaming output.")
            try:
                raw = out_q.get(timeout=min(remaining, 0.1))
            except queue.Empty:
                if reader_done.is_set() and out_q.empty():
                    tail = decoder.decode(b"", final=True)
                    if tail:
                        remain = max_chars - collected_chars
                        if remain > 0:
                            chunks.append(tail[:remain])
                            collected_chars += min(len(tail), remain)
                        if len(tail) > remain:
                            truncated = True
                    break
                continue
            piece = decoder.decode(raw, final=False)
            if not piece:
                continue
            remain = max_chars - collected_chars
            if len(piece) > remain:
                if remain > 0:
                    chunks.append(piece[:remain])
                    collected_chars += remain
                truncated = True
                stop_ev.set()
                _kill_and_reap_process(proc)
                break
            chunks.append(piece)
            collected_chars += len(piece)

        if not truncated:
            rem_wait = max(0.05, deadline - time.monotonic())
            try:
                proc.wait(timeout=rem_wait)
            except subprocess.TimeoutExpired:
                stop_ev.set()
                _kill_and_reap_process(proc)
                raise RuntimeError(f"git {' '.join(args)} timed out after {timeout_sec}s waiting for process exit.")
    except Exception:
        stop_ev.set()
        _kill_and_reap_process(proc)
        raise
    finally:
        stop_ev.set()
        t_out.join(timeout=0.5)
        t_err.join(timeout=0.5)

    if not truncated and reader_err:
        raise RuntimeError(f"Failed reading stdout from git {' '.join(args)}: {reader_err[0]}")
    if not truncated and proc.returncode != 0:
        err = bytes(stderr_cap).decode("utf-8", errors="replace").strip()
        raise RuntimeError(f"git {' '.join(args)} failed (code {proc.returncode}): {err}")
    return "".join(chunks), truncated


def _run_git_nul_tokens_bounded(
    repo: Path,
    args: list[str],
    max_tokens: int,
    timeout_sec: float = 30.0,
    env: dict[str, str] | None = None,
) -> tuple[list[bytes], bool]:
    """Stream NUL-delimited Git stdout stopping immediately once `max_tokens` non-empty tokens are exceeded."""
    _reject_remote_git_args(args)
    deadline = time.monotonic() + max(timeout_sec, 0.2)
    proc = subprocess.Popen(
        ["git", *args],
        cwd=str(repo),
        env=_safe_git_env(env),
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
    )
    assert proc.stdout is not None and proc.stderr is not None

    out_q: queue.Queue[bytes] = queue.Queue(maxsize=16)
    stop_ev = threading.Event()
    reader_done = threading.Event()
    reader_err: list[BaseException] = []
    stderr_cap = bytearray()

    def _drain_stdout() -> None:
        try:
            while not stop_ev.is_set():
                chunk = proc.stdout.read(16384)
                if not chunk:
                    break
                while not stop_ev.is_set():
                    try:
                        out_q.put(chunk, timeout=0.05)
                        break
                    except queue.Full:
                        continue
        except OSError as exc:
            if not stop_ev.is_set():
                reader_err.append(exc)
        finally:
            reader_done.set()
            try:
                proc.stdout.close()
            except OSError:
                pass

    def _drain_stderr() -> None:
        try:
            while True:
                chunk = proc.stderr.read(8192)
                if not chunk:
                    break
                rem = 8192 - len(stderr_cap)
                if rem > 0:
                    stderr_cap.extend(chunk[:rem])
        except OSError:
            pass
        finally:
            try:
                proc.stderr.close()
            except OSError:
                pass

    t_out = threading.Thread(target=_drain_stdout, daemon=True)
    t_err = threading.Thread(target=_drain_stderr, daemon=True)
    t_out.start()
    t_err.start()

    tokens: list[bytes] = []
    buf = bytearray()
    truncated = False
    try:
        while True:
            remaining = deadline - time.monotonic()
            if remaining <= 0:
                stop_ev.set()
                _kill_and_reap_process(proc)
                raise RuntimeError(f"git {' '.join(args)} timed out after {timeout_sec}s while enumerating paths.")
            try:
                raw = out_q.get(timeout=min(remaining, 0.1))
            except queue.Empty:
                if reader_done.is_set() and out_q.empty():
                    if buf:
                        tokens.append(bytes(buf))
                        buf.clear()
                        if len(tokens) > max_tokens:
                            truncated = True
                            tokens = tokens[:max_tokens]
                    break
                continue
            buf.extend(raw)
            while True:
                nul_pos = buf.find(0)
                if nul_pos == -1:
                    break
                tok = bytes(buf[:nul_pos])
                del buf[: nul_pos + 1]
                if tok:
                    tokens.append(tok)
                    if len(tokens) > max_tokens:
                        truncated = True
                        tokens = tokens[:max_tokens]
                        stop_ev.set()
                        _kill_and_reap_process(proc)
                        break
            if truncated:
                break

        if not truncated:
            rem_wait = max(0.05, deadline - time.monotonic())
            try:
                proc.wait(timeout=rem_wait)
            except subprocess.TimeoutExpired:
                stop_ev.set()
                _kill_and_reap_process(proc)
                raise RuntimeError(f"git {' '.join(args)} timed out after {timeout_sec}s waiting for exit.")
    except Exception:
        stop_ev.set()
        _kill_and_reap_process(proc)
        raise
    finally:
        stop_ev.set()
        t_out.join(timeout=0.5)
        t_err.join(timeout=0.5)

    if not truncated and reader_err:
        raise RuntimeError(f"Failed reading stdout from git {' '.join(args)}: {reader_err[0]}")
    if not truncated and proc.returncode != 0:
        err = bytes(stderr_cap).decode("utf-8", errors="replace").strip()
        raise RuntimeError(f"git {' '.join(args)} failed (code {proc.returncode}): {err}")
    return tokens, truncated


def _decode_git_single_path(raw: bytes) -> str:
    """Decode a single-line Git path stripping ONLY protocol line endings (never leading/trailing spaces)."""
    trimmed = raw.rstrip(b"\r\n")
    if not trimmed:
        return ""
    return trimmed.decode("utf-8", errors="replace") if os.name == "nt" else os.fsdecode(trimmed)


def _has_git_marker_in_ancestors(start_dir: Path) -> bool:
    cur = start_dir.resolve()
    for candidate in (cur, *cur.parents):
        if (candidate / ".git").exists():
            return True
    return False


def find_git_dir(repo: Path) -> Path | None:
    try:
        proc = run_git_bytes(repo, ["rev-parse", "--git-dir"], check=False)
    except FileNotFoundError as exc:
        if _has_git_marker_in_ancestors(repo):
            raise RuntimeError(
                f"Detected a .git marker for '{repo}', but `git` executable is not installed on PATH; "
                "cannot verify Git repository ignore/safety rules."
            ) from exc
        return None
    if proc.returncode != 0:
        err = proc.stderr.decode("utf-8", errors="replace").strip()
        if "not a git repository" in err.lower():
            return None
        raise RuntimeError(f"git rev-parse --git-dir failed (code {proc.returncode}): {err}")
    raw = _decode_git_single_path(proc.stdout)
    if not raw:
        return None
    git_dir = Path(raw)
    if not git_dir.is_absolute():
        git_dir = (repo / git_dir).resolve()
    return git_dir


def find_git_toplevel(repo: Path) -> Path | None:
    try:
        proc = run_git_bytes(repo, ["rev-parse", "--show-toplevel"], check=False)
    except FileNotFoundError as exc:
        if _has_git_marker_in_ancestors(repo):
            raise RuntimeError(
                f"Detected a .git marker for '{repo}', but `git` executable is not installed on PATH."
            ) from exc
        return None
    if proc.returncode != 0:
        err = proc.stderr.decode("utf-8", errors="replace").strip()
        if "not a git repository" in err.lower():
            return None
        raise RuntimeError(f"git rev-parse --show-toplevel failed (code {proc.returncode}): {err}")
    raw = _decode_git_single_path(proc.stdout)
    if not raw:
        return None
    return Path(raw).resolve()


def get_git_branch_ref(repo: Path) -> str | None:
    """Return symbolic HEAD ref (e.g. refs/heads/main), or None ONLY when detached (propagates Git errors)."""
    proc = run_git(repo, ["symbolic-ref", "--quiet", "HEAD"], check=False)
    if proc.returncode == 0:
        ref = proc.stdout.rstrip("\r\n")
        if not ref:
            raise RuntimeError("git symbolic-ref HEAD returned empty output.")
        return ref
    if proc.returncode == 1:
        # Exit code 1 with --quiet is Git's documented signal for detached HEAD
        return None
    raise RuntimeError(f"git symbolic-ref HEAD failed (code {proc.returncode}): {proc.stderr.strip()}")


def get_git_head_state(repo: Path) -> tuple[str | None, bool, str | None]:
    """Return (head_sha, is_unborn, branch_ref), raising on corrupt/unreadable git state."""
    branch_ref = get_git_branch_ref(repo)
    proc = run_git(repo, ["rev-parse", "--verify", "--quiet", "HEAD"], check=False)
    if proc.returncode == 0:
        sha = proc.stdout.strip()
        if not sha:
            raise RuntimeError("git rev-parse --verify HEAD returned empty output.")
        return sha, False, branch_ref
    # Distinguish a legitimate unborn HEAD from repository corruption or git failures
    if branch_ref is not None:
        ref_check = run_git(repo, ["show-ref", "--verify", "--quiet", branch_ref], check=False)
        if ref_check.returncode == 1:
            return None, True, branch_ref
    err_detail = proc.stderr.strip() or f"exit code {proc.returncode}"
    raise RuntimeError(f"Failed to resolve Git HEAD state: {err_detail}")


def get_head_sha(repo: Path) -> str | None:
    """Return HEAD SHA, or None ONLY on a verified unborn repository (propagates Git errors)."""
    sha, is_unborn, _ = get_git_head_state(repo)
    return None if is_unborn else sha


def get_empty_tree_hash(repo: Path) -> str:
    """Return the empty tree object hash matching this repository's hash algorithm (never silently falls back)."""
    proc = subprocess.run(
        ["git", "hash-object", "-t", "tree", "--stdin"],
        input=b"",
        cwd=str(repo),
        env=_safe_git_env(),
        capture_output=True,
    )
    if proc.returncode != 0:
        err = proc.stderr.decode("utf-8", errors="replace").strip()
        raise RuntimeError(f"git hash-object -t tree failed (code {proc.returncode}): {err}")
    oid = proc.stdout.decode("ascii", errors="strict").strip()
    if not re.fullmatch(r"[0-9a-fA-F]{40}|[0-9a-fA-F]{64}", oid):
        raise RuntimeError(f"git hash-object -t tree returned invalid object id: {oid!r}")
    return oid


def ensure_local_exclude(repo: Path, dir_name: str) -> dict[str, Any]:
    git_dir = find_git_dir(repo)
    if not git_dir:
        return {"is_git_repo": False, "exclude_updated": False, "exclude_path": None}

    # For linked worktrees, info/exclude lives in git-common-dir
    common_proc = run_git_bytes(repo, ["rev-parse", "--git-common-dir"], check=False)
    common_raw = _decode_git_single_path(common_proc.stdout) if common_proc.returncode == 0 else ""
    if common_raw:
        common_dir = Path(common_raw)
        if not common_dir.is_absolute():
            common_dir = (repo / common_dir).resolve()
    else:
        common_dir = git_dir

    clean_dir = _normalize_rel_path(dir_name.strip())
    if not clean_dir:
        raise RuntimeError("transcript_dir_name cannot be empty.")

    exclude_file = common_dir / "info" / "exclude"
    exclude_file.parent.mkdir(parents=True, exist_ok=True)
    entry = f"{clean_dir}/"
    existing = exclude_file.read_text(encoding="utf-8", errors="replace") if exclude_file.exists() else ""
    lines = [line.strip() for line in existing.splitlines()]
    updated = False
    if entry not in lines and clean_dir not in lines:
        prefix = "" if (not existing or existing.endswith("\n")) else "\n"
        with exclude_file.open("a", encoding="utf-8") as f:
            f.write(f"{prefix}{EXCLUDE_COMMENT}\n{entry}\n")
        updated = True

    # Verify no files inside the human-only audit directory are already tracked by Git
    tracked_audit = run_git_bytes(repo, ["ls-files", "-z", "--", clean_dir], check=True)
    tracked_paths = _decode_git_nul_paths(tracked_audit.stdout)
    if tracked_paths:
        raise RuntimeError(
            f"Human-only audit directory '{clean_dir}' already contains tracked Git file(s): "
            f"{', '.join(tracked_paths[:5])}. Untrack them locally with `git rm -r --cached {clean_dir}` before continuing."
        )

    # Verify effective Git ignore status (detects overriding .gitignore negation rules like `!/.dual-model-review/**`)
    for probe in (f"{clean_dir}/__probe__.md", f"{clean_dir}/.state/__probe__.json"):
        chk = run_git(repo, ["check-ignore", "-q", "--", probe], check=False)
        if chk.returncode != 0:
            raise RuntimeError(
                f"Git is NOT ignoring '{probe}' despite '{exclude_file}' (likely overridden by a negation rule in .gitignore). "
                "Remove the overriding ignore rule before writing human-only session files."
            )

    return {"is_git_repo": True, "exclude_updated": updated, "exclude_path": str(exclude_file)}


def _normalize_rel_path(rel_path: str) -> str:
    """Normalize slash separators and leading `./` without stripping legitimate filename spaces."""
    norm = rel_path.replace("\\", "/")
    while norm.startswith("./"):
        norm = norm[2:]
    return norm.lstrip("/").rstrip("/")


def is_excluded_path(rel_path: str, transcript_dir_name: str) -> bool:
    norm = _normalize_rel_path(rel_path)
    prefix = _normalize_rel_path(transcript_dir_name.strip())
    if not prefix:
        return False
    return norm == prefix or norm.startswith(f"{prefix}/")


def is_protected_secret_path(rel_path: str, repo: Path | None = None) -> bool:
    norm = _normalize_rel_path(rel_path)
    if not norm:
        return False
    name = norm.rsplit("/", 1)[-1].lower()
    if name == "secrets.local.json" or (name.endswith(".local.json") and not name.endswith(".example.json")):
        return True
    if name == ".env" or (
        name.startswith(".env.")
        and name not in {".env.example", ".env.sample", ".env.template"}
    ):
        return True
    if repo is not None:
        try:
            sec_rel = SECRETS_PATH.resolve().relative_to(repo.resolve()).as_posix()
            if _normalize_rel_path(sec_rel) == norm:
                return True
        except Exception:
            pass
    return False


def is_excluded_or_protected_path(rel_path: str, transcript_dir_name: str, repo: Path | None = None) -> bool:
    return is_excluded_path(rel_path, transcript_dir_name) or is_protected_secret_path(rel_path, repo)


def _build_git_exclude_pathspecs(repo: Path, transcript_dir_name: str) -> list[str]:
    prefix = _normalize_rel_path(transcript_dir_name.strip())
    specs = [
        f":(exclude){prefix}",
        ":(exclude)secrets.local.json",
        ":(exclude)**/secrets.local.json",
        ":(exclude)*.local.json",
        ":(exclude)**/*.local.json",
        ":(exclude).env",
        ":(exclude)**/.env",
    ]
    try:
        sec_rel = _normalize_rel_path(SECRETS_PATH.resolve().relative_to(repo.resolve()).as_posix())
        if sec_rel and f":(exclude){sec_rel}" not in specs:
            specs.append(f":(exclude){sec_rel}")
    except Exception:
        pass
    return specs


def _read_bounded_file(full_path: Path, max_bytes: int) -> tuple[bytes, bool, int]:
    """Read at most `max_bytes` from a file, returning (data, was_truncated, total_size)."""
    st = full_path.stat()
    total_size = st.st_size
    with full_path.open("rb") as f:
        data = f.read(max_bytes + 1)
    truncated = len(data) > max_bytes
    if truncated:
        data = data[:max_bytes]
    return data, truncated, total_size


def _hash_file_streaming(full_path: Path) -> str:
    h = hashlib.sha256()
    with full_path.open("rb") as f:
        while True:
            chunk = f.read(65536)
            if not chunk:
                break
            h.update(chunk)
    return h.hexdigest()


MAX_ENUMERATED_FILES = 5000
MAX_DIFF_STAT_CHARS = 16000


def _is_sparse_checkout_enabled(repo: Path) -> bool:
    """Strictly inspect core.sparseCheckout: only exit code 1 (missing key) or explicit 'false' returns False."""
    proc = run_git(repo, ["config", "--bool", "--get", "core.sparseCheckout"], check=False)
    if proc.returncode == 1:
        return False
    if proc.returncode == 0:
        val = proc.stdout.strip().lower()
        if val == "true":
            return True
        if val == "false":
            return False
        raise RuntimeError(f"Unexpected non-boolean output for core.sparseCheckout: {val!r}")
    err_msg = (proc.stderr or proc.stdout or "").strip()[:200]
    raise RuntimeError(f"Failed to read core.sparseCheckout config (exit {proc.returncode}): {err_msg}")


def _parse_git_raw_diff_z(raw: bytes) -> list[dict[str, str]]:
    """Parse `git diff --raw --no-renames -z` entries into structured {old_mode, new_mode, old_oid, new_oid, status, path}."""
    if not raw:
        return []
    tokens = raw.split(b"\x00")
    entries: list[dict[str, str]] = []
    i = 0
    n = len(tokens)
    while i < n:
        meta_b = tokens[i]
        i += 1
        if not meta_b:
            continue
        meta = meta_b.decode("utf-8", errors="replace")
        if not meta.startswith(":") or i >= n:
            continue
        parts = meta[1:].split()
        if len(parts) < 5:
            continue
        path_b = tokens[i]
        i += 1
        path_str = path_b.decode("utf-8", errors="replace") if os.name == "nt" else os.fsdecode(path_b)
        entries.append({
            "old_mode": parts[0],
            "new_mode": parts[1],
            "old_oid": parts[2],
            "new_oid": parts[3],
            "status": parts[4][:1].upper(),
            "path": path_str,
        })
    return entries


def _build_candidate_tree(
    repo: Path,
    base_ref: str | None,
    transcript_dir_name: str,
) -> tuple[str | None, list[str], bool]:
    """Build an immutable Git tree SHA in an isolated temporary GIT_INDEX_FILE with bounded enumeration.

    Returns (tree_sha_or_None_if_truncated, staged_files, was_truncated).
    """
    if _is_sparse_checkout_enabled(repo):
        raise RuntimeError(
            "Repository uses core.sparseCheckout=true, which is not supported for automated temporary-index staging."
        )
    effective_base = base_ref
    is_unborn = False
    if effective_base is None:
        head_sha, is_unborn, _ = get_git_head_state(repo)
        effective_base = None if is_unborn else head_sha

    with tempfile.TemporaryDirectory(prefix="dmr-cand-index-") as tmp_idx_dir:
        tmp_index = Path(tmp_idx_dir) / "index"
        git_env = _safe_git_env()
        git_env["GIT_INDEX_FILE"] = str(tmp_index)
        if effective_base is not None:
            _run_git_with_env(repo, ["read-tree", effective_base], git_env, check=True)
        _run_git_with_env(repo, ["add", "-A"], git_env, check=True)

        list_args = (
            ["diff", "--no-ext-diff", "--no-textconv", "--ignore-submodules=none", "--cached", "--no-renames", "--name-only", "-z", effective_base]
            if effective_base is not None
            else ["ls-files", "--cached", "-z"]
        )
        toks, trunc = _run_git_nul_tokens_bounded(repo, list_args, max_tokens=MAX_ENUMERATED_FILES, env=git_env)
        staged_files = [
            (t.decode("utf-8", errors="replace") if os.name == "nt" else os.fsdecode(t))
            for t in toks
        ]
        if trunc:
            return None, staged_files, True

        leaked = [f for f in staged_files if is_excluded_or_protected_path(f, transcript_dir_name, repo)]
        if leaked:
            for leaked_path in leaked:
                if effective_base is not None:
                    _run_git_with_env(repo, ["reset", effective_base, "--", leaked_path], git_env, check=False)
                else:
                    _run_git_with_env(repo, ["rm", "--cached", "--quiet", "--", leaked_path], git_env, check=False)
            re_toks, re_trunc = _run_git_nul_tokens_bounded(repo, list_args, max_tokens=MAX_ENUMERATED_FILES, env=git_env)
            staged_files = [
                (t.decode("utf-8", errors="replace") if os.name == "nt" else os.fsdecode(t))
                for t in re_toks
            ]
            if re_trunc:
                return None, staged_files, True
            still_leaked = [f for f in staged_files if is_excluded_or_protected_path(f, transcript_dir_name, repo)]
            if still_leaked:
                raise RuntimeError(
                    f"Refused to include protected or excluded paths in candidate tree: {', '.join(still_leaked)}"
                )
        tree_sha = _run_git_with_env(repo, ["write-tree"], git_env, check=True).stdout.strip()
        if not re.fullmatch(r"[0-9a-fA-F]{40}|[0-9a-fA-F]{64}", tree_sha):
            raise RuntimeError(f"git write-tree returned invalid tree SHA: {tree_sha!r}")
        return tree_sha, staged_files, False


def _parse_git_numstat_binary_tokens(tokens: list[bytes]) -> set[str]:
    """Return paths marked as binary (`-\\t-\\t<path>`) from bounded NUL tokens of `git diff --numstat --no-renames -z`."""
    binaries: set[str] = set()
    for entry in tokens:
        if not entry:
            continue
        parts = entry.split(b"\t", 2)
        if len(parts) == 3 and parts[0] == b"-" and parts[1] == b"-":
            path_b = parts[2]
            path_str = path_b.decode("utf-8", errors="replace") if os.name == "nt" else os.fsdecode(path_b)
            if path_str:
                binaries.add(path_str)
    return binaries


def _parse_git_raw_tokens(tokens: list[bytes]) -> list[dict[str, str]]:
    """Parse NUL token pairs from `git diff --raw --no-renames -z`."""
    entries: list[dict[str, str]] = []
    i = 0
    n = len(tokens)
    while i < n:
        meta = tokens[i].decode("utf-8", errors="replace")
        i += 1
        if not meta.startswith(":") or i >= n:
            continue
        parts = meta[1:].split()
        if len(parts) < 5:
            continue
        path_b = tokens[i]
        i += 1
        path_str = path_b.decode("utf-8", errors="replace") if os.name == "nt" else os.fsdecode(path_b)
        entries.append({
            "old_mode": parts[0],
            "new_mode": parts[1],
            "old_oid": parts[2],
            "new_oid": parts[3],
            "status": parts[4][:1].upper(),
            "path": path_str,
        })
    return entries


def compute_snapshot_fingerprint(
    repo: Path,
    base_ref: str | None,
    transcript_dir_name: str,
) -> tuple[str, list[str]]:
    """Compute a bounded deterministic fingerprint over non-excluded working-tree changes relative to base_ref."""
    exclude_specs = _build_git_exclude_pathspecs(repo, transcript_dir_name)
    effective_base = base_ref
    if effective_base is None:
        head_sha, is_unborn, _ = get_git_head_state(repo)
        effective_base = get_empty_tree_hash(repo) if is_unborn else head_sha
    if not effective_base:
        raise RuntimeError("Could not determine valid base_ref for snapshot fingerprint.")

    raw_tokens, raw_trunc = _run_git_nul_tokens_bounded(
        repo,
        ["diff", "--no-ext-diff", "--no-textconv", "--ignore-submodules=none", "--raw", "--no-renames", "-z", effective_base, "--", ".", *exclude_specs],
        max_tokens=MAX_ENUMERATED_FILES * 2,
    )
    raw_entries = [
        e for e in _parse_git_raw_tokens(raw_tokens)
        if not is_excluded_or_protected_path(e["path"], transcript_dir_name, repo)
    ]
    raw_by_path = {e["path"]: e for e in raw_entries}

    untracked_tokens, untracked_trunc = _run_git_nul_tokens_bounded(
        repo,
        ["ls-files", "--others", "--exclude-standard", "-z", "--", ".", *exclude_specs],
        max_tokens=MAX_ENUMERATED_FILES,
    )
    untracked = [
        (t.decode("utf-8", errors="replace") if os.name == "nt" else os.fsdecode(t))
        for t in untracked_tokens
    ]
    untracked = [p for p in untracked if not is_excluded_or_protected_path(p, transcript_dir_name, repo)]
    all_files = sorted(set(raw_by_path.keys()) | set(untracked))

    h = hashlib.sha256()
    h.update(f"base:{effective_base}\n".encode("utf-8"))
    if raw_trunc or untracked_trunc or len(all_files) > MAX_ENUMERATED_FILES:
        h.update(f"truncated:{len(all_files)}\0".encode("ascii"))
        return h.hexdigest(), all_files[:MAX_ENUMERATED_FILES]

    for rel in all_files:
        h.update(f"path:{rel}\0".encode("utf-8", errors="surrogateescape"))
        meta = raw_by_path.get(rel)
        if meta and meta["status"] == "D":
            h.update(b"deleted\0")
            continue
        if meta and meta["new_mode"] == "160000":
            sub_head = ""
            sub_path = repo / rel
            if sub_path.is_dir():
                sub_proc = run_git(sub_path, ["rev-parse", "--verify", "--quiet", "HEAD"], check=False)
                if sub_proc.returncode == 0:
                    sub_head = sub_proc.stdout.strip()
            h.update(
                f"gitlink:{meta['old_oid']}:{meta['new_oid']}:{sub_head}\0".encode("utf-8", errors="replace")
            )
            continue
        full_path = repo / rel
        if full_path.is_symlink():
            h.update(f"symlink:{os.readlink(full_path)}\0".encode("utf-8", errors="surrogateescape"))
        elif full_path.is_file():
            mode = full_path.stat().st_mode
            is_exec = bool(mode & stat.S_IXUSR) if os.name != "nt" else False
            h.update(f"file:{'x' if is_exec else 'f'}:{_hash_file_streaming(full_path)}\0".encode("ascii"))
        elif full_path.exists():
            h.update(b"other\0")
        else:
            h.update(b"deleted\0")
    return h.hexdigest(), all_files


def _quote_diff_path(rel_path: str) -> str:
    """Escape control characters and quotes for synthetic diff headers/headings."""
    needs_quote = any(ord(ch) < 32 or ch in {'"', "\\", "\x7f"} for ch in rel_path)
    if not needs_quote:
        return rel_path
    escaped = (
        rel_path.replace("\\", "\\\\")
        .replace('"', '\\"')
        .replace("\n", "\\n")
        .replace("\r", "\\r")
        .replace("\t", "\\t")
    )
    escaped = "".join(f"\\x{ord(c):02x}" if (ord(c) < 32 or ord(c) == 127) else c for c in escaped)
    return f'"{escaped}"'


def _inspect_repo_entry(repo_resolved: Path, full_path: Path) -> tuple[str, str]:
    """Safely classify a path using lstat without following out-of-repo symlinks or special files."""
    try:
        lst = os.lstat(full_path)
    except FileNotFoundError:
        return "missing", ""
    except OSError as exc:
        return "error", str(exc)
    mode = lst.st_mode
    if stat.S_ISLNK(mode):
        try:
            target = os.readlink(full_path)
        except OSError as exc:
            return "error", str(exc)
        try:
            resolved_target = full_path.resolve(strict=True)
            resolved_target.relative_to(repo_resolved)
            return "symlink", target
        except Exception:
            return "out_of_repo_symlink", target
    if not stat.S_ISREG(mode):
        if stat.S_ISDIR(mode):
            return "dir", "directory"
        return "special", f"non-regular file (mode {oct(stat.S_IFMT(mode))})"
    try:
        resolved = full_path.resolve(strict=True)
        resolved.relative_to(repo_resolved)
    except Exception:
        return "out_of_repo", "resolved path escapes repository root"
    return "regular", ""


def collect_incremental_diff(
    repo: Path,
    base_ref: str | None,
    transcript_dir_name: str,
    max_diff_chars: int,
    include_context: bool,
    max_file_chars: int,
    max_total_context_chars: int,
) -> dict[str, Any]:
    repo_resolved = repo.resolve()
    exclude_specs = _build_git_exclude_pathspecs(repo, transcript_dir_name)
    effective_base = base_ref
    base_for_tree = base_ref
    if effective_base is None:
        head_sha, is_unborn, _ = get_git_head_state(repo)
        if is_unborn:
            effective_base = get_empty_tree_hash(repo)
            base_for_tree = None
        else:
            effective_base = head_sha
            base_for_tree = head_sha
    if not effective_base:
        raise RuntimeError("Could not determine a valid Git diff baseline.")

    # Step 1: Streaming bounded pre-check BEFORE hashing or building candidate tree (stops early on huge trees!)
    pre_raw_tokens, pre_raw_trunc = _run_git_nul_tokens_bounded(
        repo,
        ["diff", "--no-ext-diff", "--no-textconv", "--ignore-submodules=none", "--raw", "--no-renames", "-z", effective_base, "--", ".", *exclude_specs],
        max_tokens=MAX_ENUMERATED_FILES * 2,
    )
    pre_untracked_tokens, pre_untracked_trunc = _run_git_nul_tokens_bounded(
        repo,
        ["ls-files", "--others", "--exclude-standard", "-z", "--", ".", *exclude_specs],
        max_tokens=MAX_ENUMERATED_FILES,
    )
    pre_raw_entries = [
        e for e in _parse_git_raw_tokens(pre_raw_tokens)
        if not is_excluded_or_protected_path(e["path"], transcript_dir_name, repo)
    ]
    pre_untracked = [
        p for p in (
            (t.decode("utf-8", errors="replace") if os.name == "nt" else os.fsdecode(t))
            for t in pre_untracked_tokens
        )
        if not is_excluded_or_protected_path(p, transcript_dir_name, repo)
    ]
    pre_total_paths = len(set(e["path"] for e in pre_raw_entries) | set(pre_untracked))
    if pre_raw_trunc or pre_untracked_trunc or pre_total_paths > MAX_ENUMERATED_FILES:
        sample_paths = sorted(set(e["path"] for e in pre_raw_entries) | set(pre_untracked))[:MAX_ENUMERATED_FILES]
        return {
            "changed_files": sample_paths,
            "diff_stat": f"(enumeration aborted: exceeded {MAX_ENUMERATED_FILES} changed/untracked files)",
            "diff": f"... [ENUMERATION ABORTED: exceeded {MAX_ENUMERATED_FILES} files] ...",
            "diff_truncated": True,
            "context_truncated": False,
            "omitted_files": ["(repository)"],
            "read_errors": [{
                "file": "(repository)",
                "stage": "enumeration",
                "error": f"Changed/untracked file count exceeded limit ({MAX_ENUMERATED_FILES}).",
            }],
            "review_complete": False,
            "effective_base_ref": effective_base,
            "snapshot_fingerprint": "",
            "candidate_tree_sha": None,
            "file_context": "",
        }

    # Capture pre-collection snapshot fingerprint for concurrent-edit detection
    pre_fp, _ = compute_snapshot_fingerprint(repo, effective_base, transcript_dir_name)

    read_errors: list[dict[str, str]] = []
    omitted_files: list[str] = []
    omitted_seen: set[str] = set()

    def _mark_omitted(path_str: str) -> None:
        if path_str not in omitted_seen:
            omitted_seen.add(path_str)
            omitted_files.append(path_str)

    is_sparse = _is_sparse_checkout_enabled(repo)
    candidate_tree_sha: str | None = None
    diff_truncated = False
    metadata_truncated = False
    raw_entries: list[dict[str, str]] = []
    raw_by_path: dict[str, dict[str, str]] = {}
    binary_paths: set[str] = set()
    changed_files: list[str] = []
    changed_seen: set[str] = set()
    combined_diff = ""
    diff_stat = ""

    if not is_sparse:
        # SINGLE SOURCE OF TRUTH: build protected-path-stripped candidate tree FIRST with bounded enumeration,
        # then diff base_tree..candidate_tree! Guarantees 100% equivalence and zero protected-file leakage.
        candidate_tree_sha, staged_paths, tree_trunc = _build_candidate_tree(repo, base_for_tree, transcript_dir_name)
        if tree_trunc or candidate_tree_sha is None:
            return {
                "changed_files": staged_paths[:MAX_ENUMERATED_FILES],
                "diff_stat": f"(candidate tree enumeration aborted: exceeded {MAX_ENUMERATED_FILES} files)",
                "diff": f"... [ENUMERATION ABORTED: candidate tree exceeded {MAX_ENUMERATED_FILES} files] ...",
                "diff_truncated": True,
                "context_truncated": False,
                "omitted_files": ["(repository)"],
                "read_errors": [{
                    "file": "(repository)",
                    "stage": "enumeration",
                    "error": f"Candidate tree changed file count exceeded limit ({MAX_ENUMERATED_FILES}).",
                }],
                "review_complete": False,
                "effective_base_ref": effective_base,
                "snapshot_fingerprint": pre_fp,
                "candidate_tree_sha": None,
                "file_context": "",
            }

        raw_tokens, raw_trunc = _run_git_nul_tokens_bounded(
            repo,
            ["diff", "--no-ext-diff", "--no-textconv", "--ignore-submodules=none", "--raw", "--no-renames", "-z", effective_base, candidate_tree_sha],
            max_tokens=MAX_ENUMERATED_FILES * 2,
        )
        if raw_trunc:
            metadata_truncated = True
            read_errors.append({
                "file": "(repository)",
                "stage": "enumeration",
                "error": f"Candidate tree raw diff exceeded limit ({MAX_ENUMERATED_FILES} files).",
            })
            _mark_omitted("(repository)")
        raw_entries = _parse_git_raw_tokens(raw_tokens)
        raw_by_path = {e["path"]: e for e in raw_entries}
        for e in raw_entries:
            p = e["path"]
            if p not in changed_seen:
                changed_seen.add(p)
                changed_files.append(p)

        combined_diff, diff_truncated = _run_git_diff_bounded(
            repo,
            ["diff", "--no-ext-diff", "--no-textconv", "--ignore-submodules=none", "--no-renames", effective_base, candidate_tree_sha],
            max_diff_chars,
        )
        if diff_truncated:
            combined_diff = combined_diff + f"\n\n... [DIFF TRUNCATED at {max_diff_chars} chars] ..."

        diff_stat, stat_trunc = _run_git_diff_bounded(
            repo,
            ["diff", "--no-ext-diff", "--no-textconv", "--ignore-submodules=none", "--stat", "--no-renames", effective_base, candidate_tree_sha],
            MAX_DIFF_STAT_CHARS,
        )
        diff_stat = diff_stat.strip()
        if stat_trunc:
            diff_stat = diff_stat + f"\n... [DIFF STAT TRUNCATED at {MAX_DIFF_STAT_CHARS} chars] ..."

        numstat_tokens, numstat_trunc = _run_git_nul_tokens_bounded(
            repo,
            ["diff", "--no-ext-diff", "--no-textconv", "--ignore-submodules=none", "--numstat", "--no-renames", "-z", effective_base, candidate_tree_sha],
            max_tokens=MAX_ENUMERATED_FILES * 2,
        )
        if numstat_trunc:
            metadata_truncated = True
            read_errors.append({
                "file": "(repository)",
                "stage": "enumeration",
                "error": f"Candidate tree numstat exceeded limit ({MAX_ENUMERATED_FILES} files).",
            })
            _mark_omitted("(repository)")
        binary_paths = _parse_git_numstat_binary_tokens(numstat_tokens)
    else:
        # Sparse-checkout read-only fallback: filter literal paths in Python BEFORE calling git diff so protected files never leak
        raw_entries = pre_raw_entries
        raw_by_path = {e["path"]: e for e in raw_entries}
        safe_tracked_paths = [e["path"] for e in raw_entries]
        for p in safe_tracked_paths:
            if p not in changed_seen:
                changed_seen.add(p)
                changed_files.append(p)
        tracked_diff = ""
        if safe_tracked_paths:
            tracked_diff, diff_truncated = _run_git_diff_bounded(
                repo,
                ["diff", "--no-ext-diff", "--no-textconv", "--ignore-submodules=none", "--no-renames", effective_base, "--", *safe_tracked_paths],
                max_diff_chars,
            )
            diff_stat, stat_trunc = _run_git_diff_bounded(
                repo,
                ["diff", "--no-ext-diff", "--no-textconv", "--ignore-submodules=none", "--stat", "--no-renames", effective_base, "--", *safe_tracked_paths],
                MAX_DIFF_STAT_CHARS,
            )
            diff_stat = diff_stat.strip()
            if stat_trunc:
                diff_stat = diff_stat + f"\n... [DIFF STAT TRUNCATED at {MAX_DIFF_STAT_CHARS} chars] ..."
            numstat_tokens, numstat_trunc = _run_git_nul_tokens_bounded(
                repo,
                ["diff", "--no-ext-diff", "--no-textconv", "--ignore-submodules=none", "--numstat", "--no-renames", "-z", effective_base, "--", *safe_tracked_paths],
                max_tokens=MAX_ENUMERATED_FILES * 2,
            )
            if numstat_trunc:
                metadata_truncated = True
                _mark_omitted("(repository)")
            binary_paths = _parse_git_numstat_binary_tokens(numstat_tokens)

        diff_parts: list[str] = [tracked_diff] if tracked_diff else []
        remaining_diff = max(0, max_diff_chars - len(tracked_diff))
        for rel in pre_untracked:
            if rel not in changed_seen:
                changed_seen.add(rel)
                changed_files.append(rel)
            full_path = repo / rel
            qa = _quote_diff_path(f"a/{rel}")
            qb = _quote_diff_path(f"b/{rel}")
            kind, detail = _inspect_repo_entry(repo_resolved, full_path)
            if kind == "symlink":
                sym_block = (
                    f"diff --git {qa} {qb}\nnew file mode 120000\n"
                    f"--- /dev/null\n+++ {qb}\n@@ -0,0 +1 @@\n+{_quote_diff_path(detail)}\n\\ No newline at end of file\n"
                )
                sep = "\n" if diff_parts and not diff_parts[-1].endswith("\n") else ""
                cand = f"{sep}{sym_block}"
                if len(cand) <= remaining_diff:
                    diff_parts.append(cand)
                    remaining_diff -= len(cand)
                else:
                    diff_truncated = True
                    _mark_omitted(rel)
                continue
            if kind != "regular":
                continue
            if remaining_diff <= 0:
                diff_truncated = True
                _mark_omitted(rel)
                continue
            try:
                raw_bytes, file_truncated, total_size = _read_bounded_file(full_path, min(max(remaining_diff * 4, 4096), 4 * 1024 * 1024))
                if b"\x00" in raw_bytes[:2048]:
                    binary_paths.add(rel)
                    bin_block = f"diff --git {qa} {qb}\nnew binary file ({total_size} bytes)\n"
                    if len(bin_block) <= remaining_diff:
                        diff_parts.append(bin_block)
                        remaining_diff -= len(bin_block)
                    else:
                        diff_truncated = True
                        _mark_omitted(rel)
                    continue
                content = raw_bytes.decode("utf-8", errors="replace")
            except OSError as exc:
                read_errors.append({"file": rel, "stage": "untracked_diff", "error": str(exc)})
                _mark_omitted(rel)
                continue
            raw_lines = content.split("\n")
            has_trailing_nl = content.endswith("\n")
            if has_trailing_nl:
                raw_lines = raw_lines[:-1]
            body = "\n".join(f"+{ln.rstrip(chr(13))}" for ln in raw_lines) if raw_lines else ""
            no_nl_note = "" if has_trailing_nl else "\n\\ No newline at end of file"
            block = f"diff --git {qa} {qb}\nnew file mode 100644\n--- /dev/null\n+++ {qb}\n"
            if content:
                block += f"@@ -0,0 +1,{len(raw_lines)} @@\n{body}{no_nl_note}\n"
            sep = "\n" if diff_parts and not diff_parts[-1].endswith("\n") else ""
            cand = f"{sep}{block}"
            if file_truncated or len(cand) > remaining_diff:
                diff_parts.append(cand[:remaining_diff])
                remaining_diff = 0
                diff_truncated = True
                _mark_omitted(rel)
            else:
                diff_parts.append(cand)
                remaining_diff -= len(cand)
        combined_diff = "".join(diff_parts)
        if diff_truncated:
            combined_diff = combined_diff + f"\n\n... [DIFF TRUNCATED at {max_diff_chars} chars] ..."
        if pre_untracked:
            extra_stat = "\n".join(f" {_quote_diff_path(f)} | (new untracked file)" for f in pre_untracked)
            diff_stat = f"{diff_stat}\n{extra_stat}".strip() if diff_stat else extra_stat
        if len(diff_stat) > MAX_DIFF_STAT_CHARS:
            diff_stat = diff_stat[:MAX_DIFF_STAT_CHARS] + f"\n... [DIFF STAT TRUNCATED at {MAX_DIFF_STAT_CHARS} chars] ..."

    # Step 2: UNCONDITIONAL path safety & binary completeness verification (runs even with --no-context!)
    sparse_untracked_set = set(pre_untracked) if is_sparse else set()
    for rel in changed_files:
        meta = raw_by_path.get(rel)
        if meta is not None and rel not in sparse_untracked_set:
            if meta["status"] == "D":
                continue
            # Only skip when the CURRENT/NEW entry is a gitlink; gitlink->regular file replacements MUST be verified!
            if meta["new_mode"] == "160000":
                continue
        if rel in binary_paths:
            read_errors.append({
                "file": rel,
                "stage": "binary_diff",
                "error": "binary file content omitted from text diff; requires manual review",
            })
            _mark_omitted(rel)
            continue
        full_path = repo / rel
        kind, detail = _inspect_repo_entry(repo_resolved, full_path)
        if kind == "missing":
            continue
        if kind in {"out_of_repo_symlink", "out_of_repo"}:
            read_errors.append({
                "file": rel,
                "stage": "path_safety",
                "error": f"refused out-of-repo or dangling path ({kind}: {detail})",
            })
            _mark_omitted(rel)
            continue
        if kind == "symlink":
            continue
        if kind != "regular":
            read_errors.append({
                "file": rel,
                "stage": "path_safety",
                "error": f"unsupported entry ({kind}: {detail})",
            })
            _mark_omitted(rel)
            continue

    # Step 3: Optional bounded surrounding file context
    context_blocks: list[str] = []
    context_truncated = False
    if include_context and changed_files:
        remaining = max_total_context_chars
        for rel in changed_files:
            if remaining <= 0:
                context_truncated = True
                break
            if rel in omitted_seen or rel in binary_paths:
                continue
            meta = raw_by_path.get(rel)
            if meta is not None:
                if meta["status"] == "D":
                    continue
                if meta["new_mode"] == "160000":
                    continue
            full_path = repo / rel
            kind, _ = _inspect_repo_entry(repo_resolved, full_path)
            if kind != "regular":
                continue
            limit = min(max_file_chars, remaining)
            try:
                raw_bytes, file_truncated, _ = _read_bounded_file(full_path, min(limit * 4 + 4096, 4 * 1024 * 1024))
                if b"\x00" in raw_bytes[:2048]:
                    continue
                content = raw_bytes.decode("utf-8", errors="replace")
            except OSError as exc:
                read_errors.append({"file": rel, "stage": "file_context", "error": str(exc)})
                continue
            snippet = content[:limit]
            was_cut = file_truncated or len(content) > limit
            if was_cut:
                context_truncated = True
            suffix = "\n... [FILE CONTEXT TRUNCATED] ..." if was_cut else ""
            context_blocks.append(f"### File: {_quote_diff_path(rel)}\n```\n{snippet}{suffix}\n```")
            remaining -= len(snippet)

    # Verify working tree stayed unchanged throughout collection (eliminates TOCTOU mismatch!)
    post_fp, _ = compute_snapshot_fingerprint(repo, effective_base, transcript_dir_name)
    if post_fp != pre_fp:
        raise RuntimeError(
            "Working tree changed concurrently during diff collection. Re-run review-code on a stable working tree."
        )

    review_complete = (not diff_truncated) and (not metadata_truncated) and (not read_errors) and (not omitted_files)

    return {
        "changed_files": changed_files,
        "diff_stat": diff_stat,
        "diff": combined_diff,
        "diff_truncated": diff_truncated,
        "context_truncated": context_truncated,
        "omitted_files": omitted_files,
        "read_errors": read_errors,
        "review_complete": review_complete,
        "effective_base_ref": effective_base,
        "snapshot_fingerprint": post_fp,
        "candidate_tree_sha": candidate_tree_sha,
        "file_context": "\n\n".join(context_blocks),
    }


# ---------------------------------------------------------------------------
# OpenAI-compatible HTTP API Client (/v1/chat/completions & /v1/responses)
# ---------------------------------------------------------------------------

def _url_origin(url: str) -> tuple[str, str, int]:
    parsed = urllib.parse.urlparse(url)
    scheme = (parsed.scheme or "").lower()
    host = (parsed.hostname or "").lower()
    port = parsed.port
    if port is None:
        port = 443 if scheme == "https" else (80 if scheme == "http" else -1)
    return scheme, host, port


class _SameOriginRedirectHandler(urllib.request.HTTPRedirectHandler):
    """Block cross-origin HTTP redirects so Authorization headers are never forwarded to another origin."""

    def redirect_request(self, req, fp, code, msg, headers, newurl):
        target = urllib.parse.urljoin(req.full_url, newurl)
        if _url_origin(req.full_url) != _url_origin(target):
            raise RuntimeError(
                f"Refused cross-origin HTTP {code} redirect from {req.full_url} to protect API credentials."
            )
        return super().redirect_request(req, fp, code, msg, headers, newurl)


_HTTP_OPENER = urllib.request.build_opener(_SameOriginRedirectHandler())


def _empty_usage() -> dict[str, int]:
    return {
        "input_tokens": 0,
        "output_tokens": 0,
        "reasoning_tokens": 0,
        "total_tokens": 0,
    }


def _safe_nonneg_int(val: Any) -> int:
    if isinstance(val, bool) or val is None:
        return 0
    try:
        n = int(val)
        return n if n >= 0 else 0
    except (TypeError, ValueError):
        return 0


def _add_usage(total: dict[str, int], delta: dict[str, int] | None) -> None:
    """Accumulate token usage across multiple distinct HTTP requests (retries/fallbacks)."""
    if not isinstance(delta, dict):
        return
    for key in ("input_tokens", "output_tokens", "reasoning_tokens", "total_tokens"):
        total[key] = _safe_nonneg_int(total.get(key, 0)) + _safe_nonneg_int(delta.get(key, 0))


MAX_HTTP_RESPONSE_BYTES = 16 * 1024 * 1024
MAX_SSE_LINE_BYTES = 2 * 1024 * 1024
MAX_SSE_EVENT_BYTES = 4 * 1024 * 1024


def _has_nonzero_usage(usage: dict[str, int] | None) -> bool:
    if not isinstance(usage, dict):
        return False
    return any(_safe_nonneg_int(usage.get(k, 0)) > 0 for k in ("input_tokens", "output_tokens", "reasoning_tokens", "total_tokens"))


class _UsageError(RuntimeError):
    """RuntimeError carrying known cumulative backend token usage so billing stats are never lost on failure."""

    def __init__(self, message: str, usage: dict[str, int] | None = None) -> None:
        super().__init__(message)
        self.usage: dict[str, int] = dict(usage) if isinstance(usage, dict) else _empty_usage()


class _TokenBudgetExhaustedError(_UsageError):
    """Internal signal that model output was incomplete due to token cap exhaustion."""


class _ModelRefusalError(_UsageError):
    """Raised when the reviewer model explicitly refuses the request (never retried as token exhaustion)."""


class _EmptyResponseError(_UsageError):
    """Raised when the reviewer returns no assistant text without a recoverable small token cap."""


def _set_resp_socket_timeout(resp: Any, remaining: float) -> None:
    """Best-effort update of underlying socket timeout so slow-drip servers obey total monotonic deadline."""
    timeout = max(0.05, remaining)
    for path in (("fp", "raw", "_sock"), ("fp", "_sock"), ("_sock",)):
        obj = resp
        for attr in path:
            obj = getattr(obj, attr, None)
            if obj is None:
                break
        if obj is not None and hasattr(obj, "settimeout"):
            try:
                obj.settimeout(timeout)
                return
            except OSError:
                return


def _read_resp_single_chunk(resp: Any, max_chunk: int) -> bytes:
    """Use single-underlying-recv `read1()` when available so wall-clock deadlines are checked after every packet."""
    read1 = getattr(resp, "read1", None)
    if callable(read1):
        return read1(max_chunk)
    return resp.read(max_chunk)


def _read_http_body_bounded(
    resp: Any,
    deadline: float,
    timeout_sec: int,
    max_bytes: int = MAX_HTTP_RESPONSE_BYTES,
) -> bytes:
    """Read an HTTP response body with a strict monotonic total deadline, byte cap, and Content-Length EOF verification."""
    expected_len: int | None = None
    is_chunked = bool(getattr(resp, "chunked", False))
    method = str(getattr(resp, "_method", "") or "").upper()
    status = getattr(resp, "status", None)
    if not is_chunked and method != "HEAD" and status not in {204, 304}:
        hdrs = getattr(resp, "headers", None)
        cl_raw = hdrs.get("Content-Length") if hdrs is not None and hasattr(hdrs, "get") else None
        if isinstance(cl_raw, str) and cl_raw.strip().isdigit():
            expected_len = int(cl_raw.strip())
    buf = bytearray()
    while True:
        remaining = deadline - time.monotonic()
        if remaining <= 0:
            raise TimeoutError(f"HTTP response exceeded total timeout ({timeout_sec}s).")
        _set_resp_socket_timeout(resp, remaining)
        chunk = _read_resp_single_chunk(resp, min(16384, max_bytes - len(buf) + 1))
        if not chunk:
            break
        buf.extend(chunk)
        if len(buf) > max_bytes:
            raise RuntimeError(f"HTTP response body exceeded maximum allowed size ({max_bytes} bytes).")
    if expected_len is not None and len(buf) < expected_len:
        raise http.client.IncompleteRead(bytes(buf), expected_len - len(buf))
    return bytes(buf)


def _read_http_error_body_bounded(
    err: urllib.error.HTTPError,
    timeout_sec: int,
    max_bytes: int = 65536,
    deadline: float | None = None,
) -> str:
    """Read an HTTPError body under a bounded wall-clock deadline and byte cap."""
    cap_deadline = time.monotonic() + min(max(1.0, float(timeout_sec)), 15.0)
    eff_deadline = min(deadline, cap_deadline) if deadline is not None else cap_deadline
    try:
        raw = _read_http_body_bounded(err, eff_deadline, int(min(timeout_sec, 15)), max_bytes=max_bytes)
        return raw.decode("utf-8", errors="replace")
    except Exception:
        return ""
    finally:
        try:
            err.close()
        except Exception:
            pass


def _extract_chat_content_parts(content: Any) -> tuple[str, list[str]]:
    """Shared parser for Chat Completions message/delta content: returns (text, refusals)."""
    if isinstance(content, str):
        return content, []
    if isinstance(content, list):
        refusals: list[str] = []
        texts: list[str] = []
        for part in content:
            if not isinstance(part, dict):
                continue
            part_type = str(part.get("type") or "").strip().lower()
            if part_type == "refusal":
                ref_txt = str(part.get("refusal") or part.get("text") or "")
                if ref_txt.strip():
                    refusals.append(ref_txt)
                continue
            text = part.get("text")
            if isinstance(text, str):
                texts.append(text)
        return "".join(texts), refusals
    if content is None:
        return "", []
    raise RuntimeError(f"Unexpected message content format: {type(content).__name__}")


def _iter_sse_events(
    resp: Any,
    *,
    deadline: float | None = None,
    timeout_sec: int = 240,
    max_total_bytes: int = MAX_HTTP_RESPONSE_BYTES,
    max_line_bytes: int = MAX_SSE_LINE_BYTES,
    max_event_bytes: int = MAX_SSE_EVENT_BYTES,
) -> Iterator[tuple[str | None, str]]:
    """Bounded SSE event iterator with total wall-clock deadline and line/event/stream byte caps.

    Yields:
      - ("sse", payload_str) for each dispatched SSE event (including "[DONE]")
      - ("raw", line_str) for non-SSE lines so plain-JSON fallback remains possible when no SSE events appear
    """
    data_buf: list[str] = []
    event_bytes = 0
    total_bytes = 0
    line_buf = bytearray()

    def _iter_bounded_lines() -> Iterator[bytes]:
        nonlocal total_bytes
        if not hasattr(resp, "read"):
            # Fallback for simple test iterables
            for raw_line in resp:
                if deadline is not None and time.monotonic() > deadline:
                    raise TimeoutError(f"SSE stream exceeded total timeout ({timeout_sec}s).")
                total_bytes += len(raw_line)
                if len(raw_line) > max_line_bytes:
                    raise RuntimeError(f"SSE line exceeded maximum allowed size ({max_line_bytes} bytes).")
                if total_bytes > max_total_bytes:
                    raise RuntimeError(f"SSE stream exceeded maximum allowed size ({max_total_bytes} bytes).")
                yield raw_line
            return
        while True:
            if deadline is not None:
                remaining = deadline - time.monotonic()
                if remaining <= 0:
                    raise TimeoutError(f"SSE stream exceeded total timeout ({timeout_sec}s).")
                _set_resp_socket_timeout(resp, remaining)
            chunk = _read_resp_single_chunk(resp, 16384)
            if not chunk:
                if line_buf:
                    yield bytes(line_buf)
                    line_buf.clear()
                return
            total_bytes += len(chunk)
            if total_bytes > max_total_bytes:
                raise RuntimeError(f"SSE stream exceeded maximum allowed size ({max_total_bytes} bytes).")
            line_buf.extend(chunk)
            while True:
                nl_pos = line_buf.find(b"\n")
                if nl_pos == -1:
                    if len(line_buf) > max_line_bytes:
                        raise RuntimeError(f"SSE line exceeded maximum allowed size ({max_line_bytes} bytes).")
                    break
                raw_line = bytes(line_buf[: nl_pos + 1])
                del line_buf[: nl_pos + 1]
                if len(raw_line) > max_line_bytes:
                    raise RuntimeError(f"SSE line exceeded maximum allowed size ({max_line_bytes} bytes).")
                yield raw_line

    for raw_line in _iter_bounded_lines():
        line = raw_line.decode("utf-8", errors="replace").rstrip("\r\n")
        if line == "":
            if data_buf:
                yield ("sse", "\n".join(data_buf))
                data_buf.clear()
                event_bytes = 0
            continue
        if line.startswith(":"):
            # SSE comment / heartbeat (deadline still enforced on every read!)
            continue
        if line.startswith("data:"):
            val = line[5:]
            if val.startswith(" "):
                val = val[1:]
            if val.strip() == "[DONE]":
                if data_buf:
                    yield ("sse", "\n".join(data_buf))
                    data_buf.clear()
                    event_bytes = 0
                yield ("sse", "[DONE]")
                return
            event_bytes += len(val.encode("utf-8", errors="replace"))
            if event_bytes > max_event_bytes:
                raise RuntimeError(f"SSE event exceeded maximum allowed size ({max_event_bytes} bytes).")
            data_buf.append(val)
            continue
        if line.startswith(("event:", "id:", "retry:")):
            continue
        yield ("raw", line)
    if data_buf:
        yield ("sse", "\n".join(data_buf))


ALLOWED_CHAT_SUCCESS_FINISH_REASONS = frozenset({"stop", "end_turn"})


def _post_chat_completions(
    url: str,
    api_key: str,
    payload: dict[str, Any],
    timeout_sec: int,
    stream: bool,
) -> tuple[str, dict[str, int]]:
    body = json.dumps(payload, ensure_ascii=False).encode("utf-8")
    req = urllib.request.Request(
        url=url,
        data=body,
        method="POST",
        headers={
            "Content-Type": "application/json",
            "Authorization": f"Bearer {api_key}",
            "Accept": "text/event-stream" if stream else "application/json",
            "User-Agent": USER_AGENT,
        },
    )
    usage = _empty_usage()
    deadline = time.monotonic() + max(1, int(timeout_sec))
    with _HTTP_OPENER.open(req, timeout=timeout_sec) as resp:
        try:
            if not stream:
                raw = _read_http_body_bounded(resp, deadline, timeout_sec).decode("utf-8", errors="replace")
                try:
                    data = json.loads(raw)
                except json.JSONDecodeError as exc:
                    safe_raw = _sanitize_error_text(raw, (api_key,))[:300]
                    raise RuntimeError(f"Chat Completions returned invalid JSON response: {safe_raw}") from exc
                if not isinstance(data, dict):
                    raise RuntimeError(f"Chat Completions returned non-object JSON response ({type(data).__name__}).")
                _merge_usage(usage, data.get("usage"))
                content = _extract_message_content(data, api_key=api_key, usage=usage)
                return content, usage

            # Streaming SSE parser (also tolerates non-SSE JSON response from relays)
            content_type = (resp.headers.get("Content-Type") or "").lower()
            if "application/json" in content_type and "event-stream" not in content_type:
                raw = _read_http_body_bounded(resp, deadline, timeout_sec).decode("utf-8", errors="replace")
                try:
                    data = json.loads(raw)
                except json.JSONDecodeError as exc:
                    safe_raw = _sanitize_error_text(raw, (api_key,))[:300]
                    raise RuntimeError(f"Chat Completions returned invalid JSON response: {safe_raw}") from exc
                if not isinstance(data, dict):
                    raise RuntimeError(f"Chat Completions returned non-object JSON response ({type(data).__name__}).")
                _merge_usage(usage, data.get("usage"))
                content = _extract_message_content(data, api_key=api_key, usage=usage)
                return content, usage

            chunks: list[str] = []
            refusal_chunks: list[str] = []
            raw_lines: list[str] = []
            saw_sse_event = False
            saw_corrupt_sse = False
            finish_reason = ""
            conflicting_finish: str | None = None
            content_after_finish = False

            for kind, event_payload in _iter_sse_events(resp, deadline=deadline, timeout_sec=timeout_sec):
                if kind == "raw":
                    raw_lines.append(event_payload)
                    continue
                if event_payload.strip() == "[DONE]":
                    break
                saw_sse_event = True
                try:
                    obj = json.loads(event_payload)
                except json.JSONDecodeError:
                    saw_corrupt_sse = True
                    continue
                if not isinstance(obj, dict):
                    saw_corrupt_sse = True
                    continue
                _merge_usage(usage, obj.get("usage"))
                if obj.get("error") is not None:
                    err_txt = _sanitize_error_text(json.dumps(obj["error"], ensure_ascii=False), (api_key,))[:400]
                    raise _UsageError(f"Chat Completions stream error: {err_txt}", usage=usage)
                choices = obj.get("choices") or []
                if choices:
                    target_choice = None
                    for ch in choices:
                        if not isinstance(ch, dict):
                            continue
                        ch_idx = ch.get("index")
                        if ch_idx is None or ch_idx == 0:
                            target_choice = ch
                            break
                    if target_choice is None:
                        continue
                    had_prior_finish = bool(finish_reason)
                    delta = target_choice.get("delta") or {}
                    extracted_piece = ""
                    if isinstance(delta, dict):
                        ref_piece = delta.get("refusal")
                        if isinstance(ref_piece, str) and ref_piece.strip():
                            refusal_chunks.append(ref_piece)
                        piece = delta.get("content")
                        if isinstance(piece, (str, list)):
                            extracted_piece, delta_refs = _extract_chat_content_parts(piece)
                            refusal_chunks.extend(delta_refs)
                    if isinstance(target_choice.get("message"), dict):
                        msg_obj = target_choice["message"]
                        if isinstance(msg_obj.get("refusal"), str) and msg_obj["refusal"].strip():
                            refusal_chunks.append(msg_obj["refusal"])
                        msg_content = msg_obj.get("content")
                        if isinstance(msg_content, (str, list)):
                            msg_txt, msg_refs = _extract_chat_content_parts(msg_content)
                            refusal_chunks.extend(msg_refs)
                            if not extracted_piece and msg_txt and not chunks:
                                extracted_piece = msg_txt
                    if extracted_piece:
                        if had_prior_finish:
                            content_after_finish = True
                        else:
                            chunks.append(extracted_piece)
                    fr = target_choice.get("finish_reason")
                    if isinstance(fr, str) and fr.strip():
                        fr_norm = fr.strip().lower()
                        if not finish_reason:
                            finish_reason = fr_norm
                        elif finish_reason != fr_norm and conflicting_finish is None:
                            conflicting_finish = f"{finish_reason} followed by {fr_norm}"

            if saw_sse_event:
                if conflicting_finish is not None:
                    raise _UsageError(
                        f"Chat Completions SSE stream emitted conflicting finish_reason values ({conflicting_finish}).",
                        usage=usage,
                    )
                if content_after_finish:
                    raise _UsageError("Chat Completions SSE stream emitted content after terminal finish_reason.", usage=usage)
                if refusal_chunks:
                    safe_ref = _sanitize_error_text("".join(refusal_chunks), (api_key,))[:400]
                    raise _ModelRefusalError(f"Chat Completions stream refused request: {safe_ref}", usage=usage)
                if finish_reason == "length":
                    raise _TokenBudgetExhaustedError(
                        "Chat Completions stream truncated (finish_reason=length).",
                        usage=usage,
                    )
                if finish_reason == "content_filter":
                    raise _UsageError("Chat Completions stream blocked (finish_reason=content_filter).", usage=usage)
                if finish_reason and finish_reason not in ALLOWED_CHAT_SUCCESS_FINISH_REASONS:
                    raise _UsageError(
                        f"Chat Completions stream ended with non-text finish_reason '{finish_reason}'.",
                        usage=usage,
                    )
                if saw_corrupt_sse:
                    raise _UsageError("Chat Completions SSE stream contained malformed JSON events.", usage=usage)
                if not finish_reason:
                    raise _UsageError("Chat Completions SSE stream ended prematurely without a terminal finish_reason.", usage=usage)
                return "".join(chunks), usage

            if raw_lines:
                joined = "\n".join(raw_lines)
                try:
                    data = json.loads(joined)
                except json.JSONDecodeError as exc:
                    safe_raw = _sanitize_error_text(joined, (api_key,))[:300]
                    raise RuntimeError(
                        f"Chat Completions stream returned unparseable non-SSE response: {safe_raw}"
                    ) from exc
                if not isinstance(data, dict):
                    raise RuntimeError(
                        f"Chat Completions stream returned non-object non-SSE JSON ({type(data).__name__})."
                    )
                _merge_usage(usage, data.get("usage"))
                return _extract_message_content(data, api_key=api_key, usage=usage), usage
            raise RuntimeError("Chat Completions stream returned an empty response body without SSE events or JSON.")
        except _UsageError:
            raise
        except Exception as exc:
            if _has_nonzero_usage(usage):
                try:
                    setattr(exc, "usage", dict(usage))
                except Exception:
                    pass
            raise


TOKEN_LIMIT_FIELDS = ("max_tokens", "max_completion_tokens", "max_output_tokens")
RESERVED_HTTP_PAYLOAD_FIELDS = frozenset({"model", "messages", "instructions", "input", "stream"})


def supports_model_override(provider: str, profile: dict[str, Any] | None = None) -> bool:
    if provider == "custom_cli" and isinstance(profile, dict):
        raw_cmd = profile.get("command")
        return isinstance(raw_cmd, list) and len(raw_cmd) > 1 and any(
            isinstance(a, str) and "{model}" in a for a in raw_cmd[1:]
        )
    return True


def get_supported_reasoning_efforts(provider: str, profile: dict[str, Any] | None = None) -> list[str]:
    if provider == "custom_cli" and isinstance(profile, dict):
        raw_cmd = profile.get("command")
        has_placeholder = isinstance(raw_cmd, list) and len(raw_cmd) > 1 and any(
            isinstance(a, str) and "{reasoning_effort}" in a for a in raw_cmd[1:]
        )
        if not has_placeholder:
            return []
        custom_supported = profile.get("supported_reasoning_efforts")
        if isinstance(custom_supported, list):
            return [str(x).strip().lower() for x in custom_supported if str(x).strip()]
        return list(VALID_REASONING_EFFORTS)
    return list(PROVIDER_REASONING_EFFORTS.get(provider, ()))


def _get_effective_reasoning_effort(profile: dict[str, Any]) -> str | None:
    extra_body = profile.get("extra_body")
    if not isinstance(extra_body, dict):
        return None
    flat = extra_body.get("reasoning_effort")
    if isinstance(flat, str) and flat.strip():
        return flat.strip().lower()
    nested = extra_body.get("reasoning")
    if isinstance(nested, dict):
        eff = nested.get("effort")
        if isinstance(eff, str) and eff.strip():
            return eff.strip().lower()
    return None


def _apply_reasoning_effort_to_extra_body(extra_body: dict[str, Any], effort: str | None) -> None:
    nested = extra_body.get("reasoning")
    if isinstance(nested, dict):
        nested.pop("effort", None)
        if not nested:
            extra_body.pop("reasoning", None)
    if effort is None:
        extra_body.pop("reasoning_effort", None)
    else:
        extra_body["reasoning_effort"] = effort


def _validate_reasoning_effort_for_provider(
    provider: str,
    profile: dict[str, Any],
    raw_effort: str,
) -> str | None:
    effort = raw_effort.strip().lower()
    if effort in CLEAR_REASONING_VALUES or effort == "":
        return None
    supported = get_supported_reasoning_efforts(provider, profile)
    if not supported:
        raise RuntimeError(
            f"Provider '{provider}' does not support --reasoning-effort '{raw_effort}'. "
            f"Use one of {', '.join(CLEAR_REASONING_VALUES)} to clear it."
        )
    if effort not in supported:
        allowed = ", ".join([*supported, *CLEAR_REASONING_VALUES])
        raise RuntimeError(
            f"Invalid --reasoning-effort '{raw_effort}' for provider '{provider}'. Allowed: {allowed}"
        )
    return effort


def _parse_responses_output_parts(data: dict[str, Any]) -> tuple[str, list[str]]:
    """Single source of truth for extracting final assistant text and refusals from a Responses object."""
    direct = data.get("output_text")
    parts: list[str] = []
    refusals: list[str] = []

    for item in data.get("output") or []:
        if not isinstance(item, dict):
            continue
        item_type = str(item.get("type") or "").strip().lower()
        if item_type == "reasoning":
            continue
        if item_type == "refusal":
            ref_txt = item.get("refusal") or item.get("text") or ""
            if str(ref_txt).strip():
                refusals.append(str(ref_txt))
            continue
        if item_type == "output_text" and isinstance(item.get("text"), str):
            parts.append(item["text"])
            continue
        for content_part in item.get("content") or []:
            if not isinstance(content_part, dict):
                continue
            part_type = str(content_part.get("type") or "").strip().lower()
            if part_type == "refusal":
                ref_txt = content_part.get("refusal") or content_part.get("text") or ""
                if str(ref_txt).strip():
                    refusals.append(str(ref_txt))
                continue
            if part_type in {"", "output_text", "text"}:
                text = content_part.get("text")
                if isinstance(text, str):
                    parts.append(text)

    if isinstance(direct, str) and direct.strip():
        return direct, refusals
    return "".join(parts), refusals


def _extract_responses_content(
    data: dict[str, Any],
    api_key: str = "",
    usage: dict[str, int] | None = None,
) -> str:
    secrets = (api_key,) if api_key else ()
    raw_status = data.get("status")
    status = raw_status.strip().lower() if isinstance(raw_status, str) else ""
    joined, refusals = _parse_responses_output_parts(data)

    if status == "failed":
        err_info = data.get("error") or data
        safe_err = _sanitize_error_text(json.dumps(err_info, ensure_ascii=False), secrets)[:400]
        raise _UsageError(f"Responses API failed: {safe_err}", usage=usage)
    # Refusal ALWAYS takes precedence over incomplete/max_output_tokens so refusals are never retried as token exhaustion
    if refusals:
        safe_refusal = _sanitize_error_text(" ".join(refusals), secrets)[:400]
        raise _ModelRefusalError(f"Responses API refused request: {safe_refusal}", usage=usage)
    if status == "incomplete":
        incomplete_details = data.get("incomplete_details") if isinstance(data.get("incomplete_details"), dict) else {}
        raw_reason = str(incomplete_details.get("reason") or "")
        norm_reason = raw_reason.strip().lower()
        if norm_reason == "max_output_tokens":
            raise _TokenBudgetExhaustedError(
                "Responses API status=incomplete (reason=max_output_tokens).",
                usage=usage,
            )
        known_reasons = {"content_filter", "max_tool_calls", "paused"}
        safe_reason = norm_reason if norm_reason in known_reasons else _sanitize_error_text(raw_reason.strip() or "unknown", secrets)[:80]
        safe_data = _sanitize_error_text(json.dumps(data, ensure_ascii=False), secrets)[:400]
        raise _UsageError(f"Responses API returned incomplete response (reason={safe_reason}): {safe_data}", usage=usage)
    if status != "completed":
        safe_data = _sanitize_error_text(json.dumps(data, ensure_ascii=False), secrets)[:400]
        if not status:
            raise _UsageError(f"Responses API response missing terminal status='completed': {safe_data}", usage=usage)
        safe_status = _sanitize_error_text(str(raw_status).strip(), secrets)[:80]
        raise _UsageError(f"Responses API returned non-completed status '{safe_status}': {safe_data}", usage=usage)

    if joined.strip():
        return joined
    raise _EmptyResponseError(
        "Responses API returned empty output text (reasoning tokens may have exhausted max_output_tokens).",
        usage=usage,
    )


def _has_authoritative_responses_output(resp_obj: dict[str, Any]) -> bool:
    joined, refusals = _parse_responses_output_parts(resp_obj)
    return bool(refusals or joined.strip())


def _post_responses(
    url: str,
    api_key: str,
    payload: dict[str, Any],
    timeout_sec: int,
    stream: bool,
) -> tuple[str, dict[str, int]]:
    body = json.dumps(payload, ensure_ascii=False).encode("utf-8")
    req = urllib.request.Request(
        url=url,
        data=body,
        method="POST",
        headers={
            "Content-Type": "application/json",
            "Authorization": f"Bearer {api_key}",
            "Accept": "text/event-stream" if stream else "application/json",
            "User-Agent": USER_AGENT,
        },
    )
    usage = _empty_usage()
    deadline = time.monotonic() + max(1, int(timeout_sec))
    with _HTTP_OPENER.open(req, timeout=timeout_sec) as resp:
        try:
            if not stream:
                raw = _read_http_body_bounded(resp, deadline, timeout_sec).decode("utf-8", errors="replace")
                try:
                    data = json.loads(raw)
                except json.JSONDecodeError as exc:
                    safe_raw = _sanitize_error_text(raw, (api_key,))[:300]
                    raise RuntimeError(f"Responses API returned invalid JSON response: {safe_raw}") from exc
                if not isinstance(data, dict):
                    raise RuntimeError(f"Responses API returned non-object JSON response ({type(data).__name__}).")
                _merge_usage(usage, data.get("usage"))
                return _extract_responses_content(data, api_key=api_key, usage=usage), usage

            content_type = (resp.headers.get("Content-Type") or "").lower()
            if "application/json" in content_type and "event-stream" not in content_type:
                raw = _read_http_body_bounded(resp, deadline, timeout_sec).decode("utf-8", errors="replace")
                try:
                    data = json.loads(raw)
                except json.JSONDecodeError as exc:
                    safe_raw = _sanitize_error_text(raw, (api_key,))[:300]
                    raise RuntimeError(f"Responses API returned invalid JSON response: {safe_raw}") from exc
                if not isinstance(data, dict):
                    raise RuntimeError(f"Responses API returned non-object JSON response ({type(data).__name__}).")
                _merge_usage(usage, data.get("usage"))
                return _extract_responses_content(data, api_key=api_key, usage=usage), usage

            segment_order: list[tuple[Any, ...]] = []
            segment_deltas: dict[tuple[Any, ...], list[str]] = {}
            segment_done: dict[tuple[Any, ...], str] = {}
            refusal_parts: list[str] = []
            raw_lines: list[str] = []
            completed_resp: dict[str, Any] | None = None
            completed_missing_obj = False
            incomplete_resp: dict[str, Any] | None = None
            terminal_state: str | None = None
            conflicting_terminal: str | None = None
            content_after_terminal = False
            incomplete_reason = ""
            error_detail = ""
            saw_sse_event = False
            saw_corrupt_sse = False

            def _record_terminal(new_state: str) -> bool:
                nonlocal terminal_state, conflicting_terminal
                if terminal_state is not None:
                    if conflicting_terminal is None:
                        conflicting_terminal = f"{terminal_state} followed by {new_state}"
                    return False
                terminal_state = new_state
                return True

            def _seg_key(event_obj: dict[str, Any]) -> tuple[Any, ...]:
                return (
                    event_obj.get("output_index", 0),
                    event_obj.get("content_index", 0),
                    str(event_obj.get("item_id") or ""),
                )

            for kind, event_payload in _iter_sse_events(resp, deadline=deadline, timeout_sec=timeout_sec):
                if kind == "raw":
                    raw_lines.append(event_payload)
                    continue
                if event_payload.strip() == "[DONE]":
                    break
                try:
                    obj = json.loads(event_payload)
                except json.JSONDecodeError:
                    saw_sse_event = True
                    saw_corrupt_sse = True
                    continue
                if not isinstance(obj, dict):
                    saw_sse_event = True
                    saw_corrupt_sse = True
                    continue
                saw_sse_event = True
                ev_type = str(obj.get("type") or "")
                if ev_type == "response.output_text.delta":
                    delta = obj.get("delta")
                    if isinstance(delta, str):
                        if terminal_state is not None:
                            content_after_terminal = True
                        else:
                            key = _seg_key(obj)
                            if key not in segment_deltas and key not in segment_done:
                                segment_order.append(key)
                            segment_deltas.setdefault(key, []).append(delta)
                elif ev_type == "response.output_text.done":
                    text = obj.get("text")
                    if isinstance(text, str):
                        if terminal_state is not None:
                            content_after_terminal = True
                        else:
                            key = _seg_key(obj)
                            if key not in segment_deltas and key not in segment_done:
                                segment_order.append(key)
                            segment_done[key] = text
                elif ev_type == "response.refusal.delta":
                    delta = obj.get("delta")
                    if isinstance(delta, str) and delta:
                        if terminal_state is not None:
                            content_after_terminal = True
                        else:
                            refusal_parts.append(delta)
                elif ev_type == "response.refusal.done":
                    ref_txt = obj.get("refusal") or obj.get("text")
                    if isinstance(ref_txt, str) and ref_txt.strip():
                        if terminal_state is not None:
                            content_after_terminal = True
                        else:
                            refusal_parts = [ref_txt]
                elif ev_type == "response.completed":
                    if _record_terminal("completed"):
                        if isinstance(obj.get("response"), dict):
                            completed_resp = obj["response"]
                            _merge_usage(usage, completed_resp.get("usage"))
                        else:
                            completed_missing_obj = True
                elif ev_type == "response.incomplete":
                    if _record_terminal("incomplete"):
                        resp_obj = obj.get("response") if isinstance(obj.get("response"), dict) else obj
                        incomplete_resp = resp_obj
                        _merge_usage(usage, resp_obj.get("usage"))
                        inc_details = resp_obj.get("incomplete_details") if isinstance(resp_obj.get("incomplete_details"), dict) else {}
                        incomplete_reason = str(inc_details.get("reason") or "")
                elif ev_type == "response.failed":
                    if _record_terminal("failed"):
                        resp_obj = obj.get("response") if isinstance(obj.get("response"), dict) else {}
                        _merge_usage(usage, resp_obj.get("usage"))
                        _merge_usage(usage, obj.get("usage"))
                        err_info = resp_obj.get("error") or obj.get("error") or obj
                        error_detail = json.dumps(err_info, ensure_ascii=False)
                elif ev_type == "error" or (not ev_type and obj.get("error") is not None):
                    if _record_terminal("error"):
                        _merge_usage(usage, obj.get("usage"))
                        err_info = obj.get("error") or obj
                        error_detail = json.dumps(err_info, ensure_ascii=False)
                elif "usage" in obj:
                    _merge_usage(usage, obj.get("usage"))

            if conflicting_terminal is not None:
                raise _UsageError(
                    f"Responses API SSE stream emitted conflicting terminal events ({conflicting_terminal}).",
                    usage=usage,
                )
            if content_after_terminal:
                raise _UsageError("Responses API SSE stream emitted output after terminal event.", usage=usage)
            if terminal_state in {"failed", "error"}:
                safe_detail = _sanitize_error_text(error_detail, (api_key,))[:400]
                raise _UsageError(f"Responses API stream {terminal_state}: {safe_detail}", usage=usage)
            # Inspect embedded refusals inside terminal response.incomplete output BEFORE checking max_output_tokens
            if incomplete_resp is not None and not refusal_parts:
                _, inc_refusals = _parse_responses_output_parts(incomplete_resp)
                if inc_refusals:
                    refusal_parts.extend(inc_refusals)
            # Refusal ALWAYS takes precedence over incomplete/max_output_tokens so refusals are never retried
            if refusal_parts:
                safe_ref = _sanitize_error_text("".join(refusal_parts), (api_key,))[:400]
                raise _ModelRefusalError(f"Responses API stream refused request: {safe_ref}", usage=usage)
            if terminal_state == "incomplete":
                norm_reason = incomplete_reason.strip().lower()
                if norm_reason == "max_output_tokens":
                    raise _TokenBudgetExhaustedError(
                        "Responses API SSE stream incomplete (reason=max_output_tokens).",
                        usage=usage,
                    )
                known_reasons = {"content_filter", "max_tool_calls", "paused"}
                safe_reason = (
                    norm_reason
                    if norm_reason in known_reasons
                    else _sanitize_error_text(incomplete_reason.strip() or "unknown", (api_key,))[:80]
                )
                raise _UsageError(f"Responses API SSE stream incomplete (reason={safe_reason}).", usage=usage)
            if terminal_state == "completed":
                if completed_missing_obj or completed_resp is None:
                    raise _UsageError("Responses API SSE response.completed event lacked a valid 'response' object.", usage=usage)
                raw_resp_status = completed_resp.get("status")
                resp_status = raw_resp_status.strip().lower() if isinstance(raw_resp_status, str) else ""
                if resp_status != "completed":
                    return _extract_responses_content(completed_resp, api_key=api_key, usage=usage), usage
                if refusal_parts:
                    safe_ref = _sanitize_error_text("".join(refusal_parts), (api_key,))[:400]
                    raise _ModelRefusalError(f"Responses API stream refused request: {safe_ref}", usage=usage)
                if _has_authoritative_responses_output(completed_resp):
                    return _extract_responses_content(completed_resp, api_key=api_key, usage=usage), usage
                if saw_corrupt_sse:
                    raise _UsageError(
                        "Responses API SSE stream contained malformed JSON events and lacked authoritative full output in response.completed.",
                        usage=usage,
                    )
                if segment_order:
                    assembled = "".join(
                        segment_done[k] if k in segment_done else "".join(segment_deltas.get(k, []))
                        for k in segment_order
                    )
                    return assembled, usage
                return "", usage
            if saw_sse_event:
                raise _UsageError("Responses API SSE stream ended prematurely before response.completed.", usage=usage)
            if raw_lines:
                joined = "\n".join(raw_lines)
                try:
                    data = json.loads(joined)
                except json.JSONDecodeError as exc:
                    safe_raw = _sanitize_error_text(joined, (api_key,))[:300]
                    raise RuntimeError(
                        f"Responses API stream returned unparseable non-SSE response: {safe_raw}"
                    ) from exc
                if not isinstance(data, dict):
                    raise RuntimeError(
                        f"Responses API stream returned non-object non-SSE JSON ({type(data).__name__})."
                    )
                _merge_usage(usage, data.get("usage"))
                return _extract_responses_content(data, api_key=api_key, usage=usage), usage
            raise RuntimeError("Responses API stream returned an empty response body without SSE events or JSON.")
        except _UsageError:
            raise
        except Exception as exc:
            if _has_nonzero_usage(usage):
                try:
                    setattr(exc, "usage", dict(usage))
                except Exception:
                    pass
            raise


def _extract_message_content(
    data: dict[str, Any],
    api_key: str = "",
    usage: dict[str, int] | None = None,
) -> str:
    choices = data.get("choices") or []
    if not choices or not isinstance(choices[0], dict):
        safe_data = _sanitize_error_text(json.dumps(data, ensure_ascii=False), (api_key,) if api_key else ())[:400]
        raise _UsageError(f"API response has no choices: {safe_data}", usage=usage)
    msg = choices[0].get("message") or {}
    # Check refusal BEFORE finish_reason=length so a truncated refusal is never retried as token exhaustion
    if isinstance(msg, dict) and isinstance(msg.get("refusal"), str) and msg["refusal"].strip():
        safe_ref = _sanitize_error_text(msg["refusal"], (api_key,) if api_key else ())[:400]
        raise _ModelRefusalError(f"Chat Completions refused request: {safe_ref}", usage=usage)
    text, refusals = _extract_chat_content_parts(msg.get("content") if isinstance(msg, dict) else None)
    if refusals:
        safe_ref = _sanitize_error_text(" ".join(refusals), (api_key,) if api_key else ())[:400]
        raise _ModelRefusalError(f"Chat Completions refused request: {safe_ref}", usage=usage)

    raw_fr = choices[0].get("finish_reason")
    finish_reason = raw_fr.strip().lower() if isinstance(raw_fr, str) else ""
    if finish_reason == "length":
        raise _TokenBudgetExhaustedError(
            "Chat Completions response truncated (finish_reason=length).",
            usage=usage,
        )
    if finish_reason == "content_filter":
        raise _UsageError("Chat Completions response blocked (finish_reason=content_filter).", usage=usage)
    if not finish_reason:
        raise _UsageError("Chat Completions response missing terminal finish_reason.", usage=usage)
    if finish_reason not in ALLOWED_CHAT_SUCCESS_FINISH_REASONS:
        raise _UsageError(f"Chat Completions response ended with non-text finish_reason '{finish_reason}'.", usage=usage)
    return text


def _merge_usage(target: dict[str, int], raw_usage: Any) -> None:
    """Merge intra-request usage snapshot into `target`, preserving monotonic totals."""
    if not isinstance(raw_usage, dict):
        return
    in_tok = _safe_nonneg_int(raw_usage.get("prompt_tokens") if raw_usage.get("prompt_tokens") is not None else raw_usage.get("input_tokens"))
    cache_create = _safe_nonneg_int(raw_usage.get("cache_creation_input_tokens"))
    cache_read = _safe_nonneg_int(raw_usage.get("cache_read_input_tokens"))
    # Claude CLI reports non-cached input_tokens separately from cache tokens
    if "prompt_tokens" not in raw_usage and (cache_create or cache_read):
        in_tok = in_tok + cache_create + cache_read
    out_tok = _safe_nonneg_int(raw_usage.get("completion_tokens") if raw_usage.get("completion_tokens") is not None else raw_usage.get("output_tokens"))
    explicit_tot = _safe_nonneg_int(raw_usage.get("total_tokens"))
    details = raw_usage.get("completion_tokens_details") or raw_usage.get("output_tokens_details") or {}
    if not isinstance(details, dict):
        details = {}
    reason_tok = _safe_nonneg_int(
        details.get("reasoning_tokens")
        or raw_usage.get("reasoning_output_tokens")
        or raw_usage.get("reasoning_tokens")
    )
    if in_tok:
        target["input_tokens"] = max(target["input_tokens"], in_tok)
    if out_tok:
        target["output_tokens"] = max(target["output_tokens"], out_tok)
    if reason_tok:
        target["reasoning_tokens"] = max(target["reasoning_tokens"], reason_tok)
    derived_tot = target["input_tokens"] + target["output_tokens"]
    if explicit_tot:
        target["total_tokens"] = max(target["total_tokens"], explicit_tot, derived_tot)
    elif derived_tot:
        target["total_tokens"] = max(target["total_tokens"], derived_tot)


def _parse_http_error_details(err_body: str) -> tuple[str, str, str]:
    param = ""
    code = ""
    message = err_body
    try:
        parsed = json.loads(err_body)
        if isinstance(parsed, dict):
            err_obj = parsed.get("error")
            if isinstance(err_obj, dict):
                param = str(err_obj.get("param") or "").strip().lower()
                code = str(err_obj.get("code") or "").strip().lower()
                if err_obj.get("message"):
                    message = str(err_obj["message"])
            elif isinstance(err_obj, str):
                message = err_obj
    except json.JSONDecodeError:
        pass
    return param, code, message.lower()


def _should_fallback_to_responses_api(status_code: int, err_body: str) -> bool:
    if status_code not in {400, 404}:
        return False

    param, code, low = _parse_http_error_details(err_body)
    # 1. Always enforce parameter-validation, reasoning_effort, and opposite-direction exclusions FIRST
    if param and param != "model":
        return False
    if "reasoning_effort" in low or "reasoning.effort" in low:
        return False
    if code in {
        "unsupported_parameter",
        "unknown_parameter",
        "invalid_value",
        "unsupported_value",
        "invalid_request_parameter",
        "unrecognized_request_argument",
    }:
        return False
    if re.search(r"\b(?:parameter|field|argument|option)\b", low):
        return False
    if re.search(r"\b(?:not supported|unsupported)\s+in\s+(?:the\s+)?/?v1/responses\b", low):
        return False

    # 2. Explicit model-endpoint mismatch error code (never generic unsupported_endpoint)
    if code == "model_not_supported_in_chat_completions":
        return True

    # 3. Strict model-endpoint mismatch message patterns proving /v1/responses is the required target
    if re.search(r"\bthis model is only supported in (?:the )?/?v1/responses\b", low):
        return True
    if re.search(
        r"\bmodel\b[^\r\n]{0,120}\b(?:is )?(?:only supported in|available only in|requires|must use)\b[^\r\n]{0,80}(?:the )?/?v1/responses\b",
        low,
    ):
        return True
    if "v1/responses" in low and re.search(
        r"\bmodel\b[^\r\n]{0,120}\bnot supported in (?:the )?/?v1/chat/completions\b",
        low,
    ):
        return True
    if "not a chat model" in low and re.search(
        r"\b(?:use|try|supported in|available in)\b[^\r\n]{0,60}(?:the )?/?v1/responses\b",
        low,
    ):
        return True
    return False


def _should_swap_token_limit_param(payload: dict[str, Any], err_body: str) -> tuple[str, str] | None:
    if "max_tokens" in payload:
        current_key, alternate_key = "max_tokens", "max_completion_tokens"
    elif "max_completion_tokens" in payload:
        current_key, alternate_key = "max_completion_tokens", "max_tokens"
    else:
        return None

    param, code, low = _parse_http_error_details(err_body)
    # If structured error.param is provided, it MUST point strictly to the active parameter we actually sent
    if param and param != current_key:
        return None

    # Always reject value, type, range, and format errors FIRST (even if message mentions alternate_key)
    value_or_type_codes = {
        "invalid_value",
        "invalid_type",
        "type_error",
        "unsupported_value",
        "integer_below_min_value",
        "integer_above_max_value",
        "number_below_min_value",
        "number_above_max_value",
        "range_error",
        "value_error",
    }
    if code in value_or_type_codes:
        return None

    value_or_type_phrases = (
        "invalid type",
        "expected a",
        "expected an",
        "minimum",
        "maximum",
        "at least",
        "at most",
        "must be",
        "too large",
        "too small",
        "exceeds",
        "out of range",
        "the value ",
        "unsupported value",
        "invalid value",
    )
    if any(phrase in low for phrase in value_or_type_phrases):
        return None

    unsupported_codes = {
        "unsupported_parameter",
        "unknown_parameter",
        "unrecognized_request_argument",
        "extra_forbidden",
    }
    if param == current_key:
        if code in unsupported_codes or _message_targets_param_rejection(low, current_key, allow_generic=True):
            return current_key, alternate_key
        return None
    if _message_targets_param_rejection(low, current_key, allow_generic=False):
        return current_key, alternate_key
    return None


def _message_targets_param_rejection(low: str, target: str, *, allow_generic: bool = False) -> bool:
    """Return True only when error text explicitly binds unsupported/disallowed semantics to `target`."""
    t_esc = re.escape(target)
    key_boundary_re = rf"(?<![A-Za-z0-9_]){t_esc}(?![A-Za-z0-9_])"
    if not allow_generic and not re.search(key_boundary_re, low):
        return False
    if allow_generic:
        generic_phrases = (
            "unsupported parameter",
            "unknown parameter",
            "unrecognized request argument",
            "additional properties are not allowed",
            "does not support",
            "not supported",
            "cannot be set",
            "cannot be used",
            "is not allowed",
            "only the default",
        )
        if any(phrase in low for phrase in generic_phrases):
            return True
    bound_patterns = (
        rf"(?:unsupported|unknown|unrecognized|disallowed|extra)\s+(?:request\s+)?(?:parameter|argument|field|property)s?(?:\s*[:=]\s*|\s+)['\"]?{t_esc}['\"]?(?![A-Za-z0-9_])",
        rf"(?<![A-Za-z0-9_])['\"]?{t_esc}['\"]?\s+(?:is\s+not\s+supported|is\s+unsupported|is\s+not\s+allowed|is\s+not\s+permitted|cannot\s+be\s+(?:used|set)|not\s+supported)",
        rf"does\s+not\s+support\s+(?:the\s+)?['\"]?{t_esc}['\"]?(?![A-Za-z0-9_])",
        rf"additional\s+properties\s+are\s+not\s+allowed\s*\(\s*['\"]?{t_esc}['\"]?",
        rf"(?:extra\s+inputs?\s+are\s+not\s+permitted|forbidden\s+field)\s*[:(]?\s*['\"]?{t_esc}['\"]?(?![A-Za-z0-9_])",
    )
    if any(re.search(pat, low) for pat in bound_patterns):
        return True
    if target == "temperature" and (
        re.search(rf"(?<![A-Za-z0-9_])['\"]?temperature['\"]?\s+does\s+not\s+support", low)
        or re.search(rf"(?<![A-Za-z0-9_])temperature(?![A-Za-z0-9_]).{{0,80}}only\s+the\s+default", low)
        or re.search(rf"only\s+the\s+default.{{0,80}}(?<![A-Za-z0-9_])temperature(?![A-Za-z0-9_])", low)
    ):
        return True
    return False


def _normalize_http_token_limit(
    payload: dict[str, Any],
    extra_body: dict[str, Any],
    profile: dict[str, Any],
    base_url: str,
    api_style: str,
    max_tokens_override: int | None,
    is_reasoning: bool,
) -> None:
    for field in TOKEN_LIMIT_FIELDS:
        payload.pop(field, None)

    max_tokens_param = str(profile.get("max_tokens_param") or "auto").strip().lower()
    if max_tokens_param not in VALID_MAX_TOKENS_PARAMS:
        allowed = ", ".join(VALID_MAX_TOKENS_PARAMS)
        raise RuntimeError(f"Unsupported max_tokens_param '{max_tokens_param}'. Allowed: {allowed}")
    if max_tokens_param == "omit":
        return

    extra_cap: int | None = None
    extra_preferred_chat_key: str | None = None
    for candidate_key in (
        ("max_output_tokens", "max_completion_tokens", "max_tokens")
        if api_style == "responses"
        else ("max_completion_tokens", "max_tokens", "max_output_tokens")
    ):
        raw_val = extra_body.get(candidate_key)
        if isinstance(raw_val, int) and not isinstance(raw_val, bool) and raw_val > 0:
            extra_cap = raw_val
            if candidate_key in {"max_completion_tokens", "max_tokens"}:
                extra_preferred_chat_key = candidate_key
            break

    effective_cap = max_tokens_override if max_tokens_override is not None else extra_cap
    if effective_cap is None:
        return

    # Uniformly enforce reasoning minimum floor across Responses, max_completion_tokens, and max_tokens
    if is_reasoning:
        effective_cap = max(effective_cap, 256)

    if api_style == "responses":
        payload["max_output_tokens"] = effective_cap
        return

    if max_tokens_param == "max_completion_tokens":
        target_key = "max_completion_tokens"
    elif max_tokens_param == "max_tokens":
        target_key = "max_tokens"
    else:
        if _is_official_openai_host(base_url) and is_reasoning:
            target_key = "max_completion_tokens"
        elif max_tokens_override is None and extra_preferred_chat_key is not None:
            target_key = extra_preferred_chat_key
        else:
            target_key = "max_tokens"

    payload[target_key] = effective_cap


def _is_explicit_param_rejection(err_body: str, target_param: str) -> bool:
    """Return True only when the server explicitly rejects `target_param` as unsupported/disallowed (never masking invalid_value/range/type 400s)."""
    param, code, low = _parse_http_error_details(err_body)
    target = target_param.lower()
    if param and param != target:
        return False
    if not param and target not in low:
        return False

    # Reject value, type, range, and format validation errors FIRST even when param == target
    value_or_type_codes = {
        "invalid_value",
        "invalid_type",
        "range_error",
        "value_error",
        "integer_below_min_value",
        "integer_above_max_value",
        "number_below_min_value",
        "number_above_max_value",
        "string_above_max_length",
        "string_below_min_length",
    }
    if code in value_or_type_codes:
        return False

    value_or_type_phrases = (
        "invalid value",
        "invalid type",
        "must be",
        "between",
        "out of range",
        "too large",
        "too small",
        "expected a",
        "expected an",
        "greater than",
        "less than",
        "minimum",
        "maximum",
    )
    if any(phrase in low for phrase in value_or_type_phrases):
        return False

    # Narrow compatibility rule for reasoning models that only allow the default temperature (1)
    if target == "temperature" and param == "temperature" and (
        "only the default" in low
        or (code == "unsupported_value" and ("default" in low or "does not support" in low or "not supported" in low))
    ):
        return True

    unsupported_codes = {
        "unsupported_parameter",
        "unknown_parameter",
        "unrecognized_request_argument",
        "extra_forbidden",
    }
    if param == target:
        if code in unsupported_codes:
            return True
        return _message_targets_param_rejection(low, target, allow_generic=True)
    return _message_targets_param_rejection(low, target, allow_generic=False)


def _call_openai_responses(
    profile_name: str,
    profile: dict[str, Any],
    base_url: str,
    api_key: str,
    system_prompt: str,
    user_prompt: str,
    max_tokens_override: int | None = None,
    started_at: float | None = None,
    accumulated_usage: dict[str, int] | None = None,
    transient_attempt: int = 0,
    initial_applied_fixes: set[str] | None = None,
) -> dict[str, Any]:
    url = build_responses_url(base_url)
    timeout_sec = _require_int_in_range(profile.get("timeout_sec", 240), f"profiles.{profile_name}.timeout_sec", min_value=1, max_value=3600)
    max_retries = _require_int_in_range(profile.get("max_retries", 2), f"profiles.{profile_name}.max_retries", min_value=0, max_value=10)
    stream = _require_strict_bool(profile.get("stream", True), f"profiles.{profile_name}.stream")
    extra_body = profile.get("extra_body") if isinstance(profile.get("extra_body"), dict) else {}
    reasoning_effort = _get_effective_reasoning_effort(profile)
    is_reasoning = _is_reasoning_or_new_openai_model(profile["model"], reasoning_effort)

    payload: dict[str, Any] = {
        "model": profile["model"],
        "instructions": system_prompt,
        "input": user_prompt,
        "stream": stream,
    }
    if profile.get("temperature") is not None:
        payload["temperature"] = profile["temperature"]

    for k, v in extra_body.items():
        if v is None or k == "reasoning_effort" or k in TOKEN_LIMIT_FIELDS or k in RESERVED_HTTP_PAYLOAD_FIELDS:
            continue
        if k == "reasoning" and isinstance(v, dict):
            payload["reasoning"] = dict(v)
        else:
            payload[k] = v

    # Unified normalized reasoning_effort (flat overrides nested; preserves sibling keys like summary)
    if reasoning_effort is not None:
        if isinstance(payload.get("reasoning"), dict):
            payload["reasoning"]["effort"] = reasoning_effort
        else:
            payload["reasoning"] = {"effort": reasoning_effort}

    _normalize_http_token_limit(
        payload=payload,
        extra_body=extra_body,
        profile=profile,
        base_url=base_url,
        api_style="responses",
        max_tokens_override=max_tokens_override,
        is_reasoning=is_reasoning,
    )

    applied_fixes: set[str] = set(initial_applied_fixes or ())
    transient_attempt = max(0, int(transient_attempt))
    total_usage = dict(accumulated_usage) if isinstance(accumulated_usage, dict) else _empty_usage()
    t0 = started_at if started_at is not None else time.monotonic()

    while True:
        try:
            text, attempt_usage = _post_responses(url, api_key, payload, timeout_sec, stream)
            _add_usage(total_usage, attempt_usage)
        except _ModelRefusalError as e:
            _add_usage(total_usage, e.usage)
            raise _ModelRefusalError(str(e), usage=total_usage) from e
        except _EmptyResponseError as e:
            _add_usage(total_usage, e.usage)
            cap = payload.get("max_output_tokens")
            if isinstance(cap, int) and cap < 1024 and "bump_token_cap" not in applied_fixes:
                payload["max_output_tokens"] = 1024
                applied_fixes.add("bump_token_cap")
                continue
            raise _UsageError(str(e), usage=total_usage) from e
        except _TokenBudgetExhaustedError as e:
            _add_usage(total_usage, e.usage)
            cap = payload.get("max_output_tokens")
            if isinstance(cap, int) and cap < 1024 and "bump_token_cap" not in applied_fixes:
                payload["max_output_tokens"] = 1024
                applied_fixes.add("bump_token_cap")
                continue
            raise _UsageError(str(e), usage=total_usage) from e
        except _UsageError as e:
            _add_usage(total_usage, e.usage)
            raise _UsageError(str(e), usage=total_usage) from e
        except urllib.error.HTTPError as e:
            err_body = _read_http_error_body_bounded(e, timeout_sec)
            err_summary = _sanitize_error_text(err_body, (api_key,))[:500]
            if (
                e.code == 400
                and "temperature" in payload
                and "strip_temperature" not in applied_fixes
                and _is_explicit_param_rejection(err_body, "temperature")
            ):
                payload.pop("temperature", None)
                applied_fixes.add("strip_temperature")
                continue
            if e.code in {429, 500, 502, 503, 504} and transient_attempt < max_retries:
                time.sleep(2 ** transient_attempt)
                transient_attempt += 1
                continue
            raise _UsageError(f"Responses API HTTP {e.code}: {err_summary}", usage=total_usage) from e
        except (urllib.error.URLError, TimeoutError, OSError, http.client.HTTPException) as e:
            _add_usage(total_usage, getattr(e, "usage", None))
            if transient_attempt < max_retries:
                time.sleep(2 ** transient_attempt)
                transient_attempt += 1
                continue
            safe_net = _sanitize_error_text(str(e), (api_key,))
            raise _UsageError(f"Responses API network/timeout error: {safe_net}", usage=total_usage) from e
        except Exception as e:
            _add_usage(total_usage, getattr(e, "usage", None))
            if _has_nonzero_usage(total_usage):
                raise _UsageError(str(e), usage=total_usage) from e
            raise

        # Post-success empty-text check runs OUTSIDE the try/except so total_usage is NEVER double-counted
        if not text.strip():
            cap = payload.get("max_output_tokens")
            if isinstance(cap, int) and cap < 1024 and "bump_token_cap" not in applied_fixes:
                payload["max_output_tokens"] = 1024
                applied_fixes.add("bump_token_cap")
                continue
            raise _UsageError(
                "Responses API returned empty output text (reasoning tokens may have exhausted max_output_tokens).",
                usage=total_usage,
            )
        latency = round(time.monotonic() - t0, 2)
        return {
            "raw_text": text,
            "usage": total_usage,
            "latency_sec": latency,
            "model": profile["model"],
            "display_name": profile.get("display_name") or profile["model"],
            "provider": "openai_compatible",
            "api_style": "responses",
        }


def _call_openai_chat_completions(
    profile_name: str,
    profile: dict[str, Any],
    base_url: str,
    api_key: str,
    system_prompt: str,
    user_prompt: str,
    max_tokens_override: int | None = None,
) -> dict[str, Any]:
    url = build_completions_url(base_url)
    timeout_sec = _require_int_in_range(profile.get("timeout_sec", 240), f"profiles.{profile_name}.timeout_sec", min_value=1, max_value=3600)
    max_retries = _require_int_in_range(profile.get("max_retries", 2), f"profiles.{profile_name}.max_retries", min_value=0, max_value=10)
    stream = _require_strict_bool(profile.get("stream", True), f"profiles.{profile_name}.stream")
    max_tokens_param = str(profile.get("max_tokens_param") or "auto").strip().lower()
    if max_tokens_param not in VALID_MAX_TOKENS_PARAMS:
        allowed = ", ".join(VALID_MAX_TOKENS_PARAMS)
        raise RuntimeError(f"Unsupported max_tokens_param '{max_tokens_param}'. Allowed: {allowed}")

    extra_body = profile.get("extra_body") if isinstance(profile.get("extra_body"), dict) else {}
    reasoning_effort = _get_effective_reasoning_effort(profile)
    is_reasoning = _is_reasoning_or_new_openai_model(profile["model"], reasoning_effort)

    payload: dict[str, Any] = {
        "model": profile["model"],
        "messages": [
            {"role": "system", "content": system_prompt},
            {"role": "user", "content": user_prompt},
        ],
        "stream": stream,
    }
    if stream:
        payload["stream_options"] = {"include_usage": True}
    if profile.get("temperature") is not None:
        payload["temperature"] = profile["temperature"]

    for k, v in extra_body.items():
        if (
            v is None
            or k in TOKEN_LIMIT_FIELDS
            or k in RESERVED_HTTP_PAYLOAD_FIELDS
            or k in {"reasoning", "reasoning_effort"}
        ):
            continue
        payload[k] = v

    if reasoning_effort is not None:
        payload["reasoning_effort"] = reasoning_effort

    _normalize_http_token_limit(
        payload=payload,
        extra_body=extra_body,
        profile=profile,
        base_url=base_url,
        api_style="chat_completions",
        max_tokens_override=max_tokens_override,
        is_reasoning=is_reasoning,
    )

    applied_fixes: set[str] = set()
    transient_attempt = 0
    total_usage = _empty_usage()
    t0 = time.monotonic()

    while True:
        try:
            text, attempt_usage = _post_chat_completions(url, api_key, payload, timeout_sec, stream)
            _add_usage(total_usage, attempt_usage)
        except _ModelRefusalError as e:
            _add_usage(total_usage, e.usage)
            raise _ModelRefusalError(str(e), usage=total_usage) from e
        except _TokenBudgetExhaustedError as e:
            _add_usage(total_usage, e.usage)
            cap_key = (
                "max_completion_tokens"
                if "max_completion_tokens" in payload
                else ("max_tokens" if "max_tokens" in payload else None)
            )
            if cap_key and isinstance(payload.get(cap_key), int) and payload[cap_key] < 1024 and "bump_token_cap" not in applied_fixes:
                payload[cap_key] = 1024
                applied_fixes.add("bump_token_cap")
                continue
            raise _UsageError(str(e), usage=total_usage) from e
        except _UsageError as e:
            _add_usage(total_usage, e.usage)
            raise _UsageError(str(e), usage=total_usage) from e
        except urllib.error.HTTPError as e:
            err_body = _read_http_error_body_bounded(e, timeout_sec)
            err_summary = _sanitize_error_text(err_body, (api_key,))[:500]

            # Automatic fallback to /v1/responses for OpenAI Responses-only models (e.g. *-pro)
            if _should_fallback_to_responses_api(e.code, err_body) and "fallback_responses" not in applied_fixes:
                applied_fixes.add("fallback_responses")
                carried_cap = max_tokens_override
                if "bump_token_cap" in applied_fixes:
                    active_cap = payload.get("max_completion_tokens") or payload.get("max_tokens")
                    if isinstance(active_cap, int) and active_cap > 0:
                        carried_cap = active_cap
                return _call_openai_responses(
                    profile_name,
                    profile,
                    base_url,
                    api_key,
                    system_prompt,
                    user_prompt,
                    max_tokens_override=carried_cap,
                    started_at=t0,
                    accumulated_usage=total_usage,
                    transient_attempt=transient_attempt,
                    initial_applied_fixes=applied_fixes,
                )

            # Swap max_tokens <-> max_completion_tokens when server rejects the active token parameter name
            if e.code == 400 and "swap_token_param" not in applied_fixes:
                swap = _should_swap_token_limit_param(payload, err_body)
                if swap is not None:
                    old_key, new_key = swap
                    old_val = int(payload.pop(old_key))
                    if new_key == "max_completion_tokens" and is_reasoning:
                        payload[new_key] = max(old_val, 256)
                    else:
                        payload[new_key] = old_val
                    applied_fixes.add("swap_token_param")
                    continue

            # Strip unsupported temperature on OpenAI reasoning models only on explicit rejection
            if (
                e.code == 400
                and "temperature" in payload
                and "strip_temperature" not in applied_fixes
                and _is_explicit_param_rejection(err_body, "temperature")
            ):
                payload.pop("temperature", None)
                applied_fixes.add("strip_temperature")
                continue

            # Some relays reject stream_options; strip ONLY when server explicitly rejects stream_options
            if (
                e.code == 400
                and "stream_options" in payload
                and "strip_stream_options" not in applied_fixes
                and _is_explicit_param_rejection(err_body, "stream_options")
            ):
                payload.pop("stream_options", None)
                applied_fixes.add("strip_stream_options")
                continue

            if e.code in {429, 500, 502, 503, 504} and transient_attempt < max_retries:
                time.sleep(2 ** transient_attempt)
                transient_attempt += 1
                continue
            raise _UsageError(f"API HTTP {e.code}: {err_summary}", usage=total_usage) from e
        except (urllib.error.URLError, TimeoutError, OSError, http.client.HTTPException) as e:
            _add_usage(total_usage, getattr(e, "usage", None))
            if transient_attempt < max_retries:
                time.sleep(2 ** transient_attempt)
                transient_attempt += 1
                continue
            safe_net = _sanitize_error_text(str(e), (api_key,))
            raise _UsageError(f"API network/timeout error: {safe_net}", usage=total_usage) from e
        except Exception as e:
            _add_usage(total_usage, getattr(e, "usage", None))
            if _has_nonzero_usage(total_usage):
                raise _UsageError(str(e), usage=total_usage) from e
            raise

        # Post-success empty-text check runs OUTSIDE the try/except so total_usage is NEVER double-counted
        if not text.strip():
            cap_key = (
                "max_completion_tokens"
                if "max_completion_tokens" in payload
                else ("max_tokens" if "max_tokens" in payload else None)
            )
            if cap_key and isinstance(payload.get(cap_key), int) and payload[cap_key] < 1024 and "bump_token_cap" not in applied_fixes:
                payload[cap_key] = 1024
                applied_fixes.add("bump_token_cap")
                continue
            raise _UsageError(
                "API returned empty assistant content (reasoning tokens may have exhausted the completion budget).",
                usage=total_usage,
            )
        latency = round(time.monotonic() - t0, 2)
        return {
            "raw_text": text,
            "usage": total_usage,
            "latency_sec": latency,
            "model": profile["model"],
            "display_name": profile.get("display_name") or profile["model"],
            "provider": "openai_compatible",
            "api_style": "chat_completions",
        }


# ---------------------------------------------------------------------------
# Official Subscription CLI Backends (codex / claude / gemini / copilot / custom)
# ---------------------------------------------------------------------------

ANSI_ESCAPE_RE = re.compile(r"\x1b\[[0-9;]*[A-Za-z]")
SECRET_SANITIZE_RE = re.compile(
    r"(Bearer\s+[A-Za-z0-9._-]+|sk-[A-Za-z0-9_-]{8,}|AIza[A-Za-z0-9_-]{16,}|gh[pou]_[A-Za-z0-9_]{16,}|github_pat_[A-Za-z0-9_]{16,})"
)


def _strip_ansi(text: str) -> str:
    return ANSI_ESCAPE_RE.sub("", text)


def _sanitize_error_text(text: str, secrets_to_redact: tuple[str, ...] = ()) -> str:
    cleaned = text
    for secret in secrets_to_redact:
        if isinstance(secret, str) and len(secret) >= 4:
            cleaned = re.sub(re.escape(secret), "[REDACTED]", cleaned, flags=re.IGNORECASE)
    return SECRET_SANITIZE_RE.sub("[REDACTED]", cleaned)


def _is_windows_batch_script(exe_path: str) -> bool:
    return os.name == "nt" and Path(exe_path).suffix.lower() in {".cmd", ".bat"}


def _resolve_windows_batch_bypass(exe_path: str) -> list[str]:
    """Resolve standard npm .cmd shims directly to `[node.exe, script.js]` to bypass cmd.exe."""
    if not _is_windows_batch_script(exe_path):
        return [exe_path]
    try:
        shim_path = Path(exe_path)
        content = shim_path.read_text(encoding="utf-8", errors="replace")
    except OSError:
        return [exe_path]
    match = NPM_CMD_SHIM_JS_RE.search(content)
    if not match:
        return [exe_path]
    target_js = (shim_path.parent / match.group(1)).resolve()
    if not target_js.is_file():
        return [exe_path]
    local_node = shim_path.parent / "node.exe"
    node_exe = str(local_node) if local_node.is_file() else shutil.which("node")
    if not node_exe:
        return [exe_path]
    return [node_exe, str(target_js)]


def _validate_windows_cmd_args(cmd: list[str], provider: str) -> None:
    """Reject dynamic argv containing cmd.exe metacharacters when executing a .cmd/.bat file."""
    if not cmd or not _is_windows_batch_script(cmd[0]):
        return
    for idx, arg in enumerate(cmd):
        if WINDOWS_CMD_UNSAFE_ARG_RE.search(arg):
            raise RuntimeError(
                f"Unsafe Windows .cmd/.bat argument rejected for provider '{provider}' at argv[{idx}]: "
                "contains cmd.exe metacharacters (&, |, <, >, ^, %, !, \", or newline). "
                "Use a native executable or sanitize model/extra_args/custom_cli arguments."
            )


def _codex_config_toml_path(env: dict[str, str] | None = None) -> Path:
    source_env = env if env is not None else os.environ
    codex_home = source_env.get("CODEX_HOME")
    if codex_home:
        return Path(codex_home) / "config.toml"
    return Path.home() / ".codex" / "config.toml"


def _parse_toml_string_literal_fallback(raw_val: str) -> str | None:
    """Stdlib-only TOML basic/literal string value parser for Python 3.10 compatibility."""
    s = raw_val.strip()
    if not s:
        return None
    if s.startswith("'"):
        end = s.find("'", 1)
        if end == -1:
            return None
        return s[1:end]
    if s.startswith('"'):
        out: list[str] = []
        i = 1
        n = len(s)
        simple_esc = {'"': '"', "\\": "\\", "b": "\b", "f": "\f", "n": "\n", "r": "\r", "t": "\t"}
        while i < n:
            ch = s[i]
            if ch == '"':
                return "".join(out)
            if ch == "\\":
                i += 1
                if i >= n:
                    return None
                esc = s[i]
                if esc in simple_esc:
                    out.append(simple_esc[esc])
                    i += 1
                elif esc == "u" and i + 5 <= n:
                    hex_str = s[i + 1 : i + 5]
                    try:
                        cp = int(hex_str, 16)
                    except ValueError:
                        return None
                    if not (0 <= cp <= 0x10FFFF) or (0xD800 <= cp <= 0xDFFF):
                        return None
                    out.append(chr(cp))
                    i += 5
                elif esc == "U" and i + 9 <= n:
                    hex_str = s[i + 1 : i + 9]
                    try:
                        cp = int(hex_str, 16)
                    except ValueError:
                        return None
                    if not (0 <= cp <= 0x10FFFF) or (0xD800 <= cp <= 0xDFFF):
                        return None
                    out.append(chr(cp))
                    i += 9
                else:
                    return None
            else:
                out.append(ch)
                i += 1
    return None


def _find_key_recursive(obj: Any, target_key: str) -> list[str]:
    found: list[str] = []
    if isinstance(obj, dict):
        for k, v in obj.items():
            if k == target_key and isinstance(v, str) and v.strip():
                found.append(v.strip())
            elif isinstance(v, (dict, list)):
                found.extend(_find_key_recursive(v, target_key))
    elif isinstance(obj, list):
        for item in obj:
            found.extend(_find_key_recursive(item, target_key))
    return found


def _extract_codex_cli_paths_from_toml(content: str, *, use_tomllib: bool = True) -> list[str]:
    if use_tomllib and tomllib is not None:
        try:
            parsed = tomllib.loads(content)
            return _find_key_recursive(parsed, "CODEX_CLI_PATH")
        except Exception:
            pass
    # Python 3.10 fallback (or resilience if user config.toml has unrelated syntax quirks)
    results: list[str] = []
    for raw_line in content.splitlines():
        line = raw_line.strip()
        if not line or line.startswith("#"):
            continue
        m = re.match(r'^CODEX_CLI_PATH\s*=\s*(.+)$', line)
        if not m:
            continue
        val = _parse_toml_string_literal_fallback(m.group(1))
        if val and val.strip():
            results.append(val.strip())
    return results


def _discover_windows_codex_desktop_binary() -> str | None:
    """Locate bundled codex.exe from Windows Codex Desktop App config without probing restricted dirs."""
    if os.name != "nt":
        return None
    env_cli = str(os.environ.get("CODEX_CLI_PATH") or "").strip()
    if env_cli and Path(env_cli).is_file():
        return str(Path(env_cli).resolve())
    cfg_toml = _codex_config_toml_path()
    try:
        if cfg_toml.is_file():
            content = cfg_toml.read_text(encoding="utf-8", errors="replace")
            for raw_candidate in _extract_codex_cli_paths_from_toml(content):
                candidate = Path(raw_candidate)
                if candidate.name.lower() == "codex.exe" and candidate.is_file():
                    return str(candidate.resolve())
    except OSError:
        return None
    return None


def _codex_has_desktop_node_repl(env: dict[str, str]) -> bool:
    cfg_toml = _codex_config_toml_path(env)
    try:
        if not cfg_toml.is_file():
            return False
        content = cfg_toml.read_text(encoding="utf-8", errors="replace")
        if tomllib is not None:
            try:
                parsed = tomllib.loads(content)
                mcp = parsed.get("mcp_servers")
                if isinstance(mcp, dict):
                    return isinstance(mcp.get("node_repl"), dict)
                return False
            except Exception:
                pass
        return bool(re.search(r"^\s*\[mcp_servers\.node_repl\]\s*(?:#.*)?$", content, flags=re.MULTILINE))
    except OSError:
        return False


def _resolve_cli_binary(provider: str, profile: dict[str, Any]) -> tuple[str, str | None]:
    default_bin = CLI_PROVIDER_DEFAULTS.get(provider, {}).get("binary", "")
    configured = str(profile.get("cli_binary") or "").strip()
    if not configured and provider == "custom_cli":
        cmd = profile.get("command")
        if isinstance(cmd, list) and cmd and isinstance(cmd[0], str):
            configured = cmd[0].strip()
    binary_name = configured or default_bin
    if not binary_name:
        return "", None
    p = Path(binary_name)
    if (os.sep in binary_name or "/" in binary_name) and p.is_file():
        return binary_name, str(p.resolve())
    found = shutil.which(binary_name)
    if not found and provider == "codex_cli" and binary_name.lower() in {"codex", "codex.exe"}:
        found = _discover_windows_codex_desktop_binary()
    return binary_name, found


def _require_cli_binary(provider: str, profile: dict[str, Any]) -> str:
    binary_name, resolved = _resolve_cli_binary(provider, profile)
    if resolved:
        return resolved
    hint = CLI_PROVIDER_DEFAULTS.get(provider, {}).get("install_hint", "")
    if not binary_name:
        raise RuntimeError(f"CLI binary is not configured for provider '{provider}'. {hint}".strip())
    raise RuntimeError(
        f"CLI binary '{binary_name}' for provider '{provider}' was not found on PATH. {hint}".strip()
    )


def _build_cli_env(provider: str, profile: dict[str, Any]) -> dict[str, str]:
    env = os.environ.copy()
    default_strip = provider in {"codex_cli", "claude_cli", "gemini_cli"}
    if bool(profile.get("strip_api_key_env", default_strip)):
        defaults = CLI_PROVIDER_DEFAULTS.get(provider, {})
        for key in defaults.get("strip_env_keys", ()):
            env.pop(key, None)
        prefixes = tuple(p.upper() for p in defaults.get("strip_env_prefixes", ()))
        if prefixes:
            for existing_key in list(env.keys()):
                if existing_key.upper().startswith(prefixes):
                    env.pop(existing_key, None)
    custom_env = profile.get("env")
    if isinstance(custom_env, dict):
        for k, v in custom_env.items():
            if isinstance(k, str) and k.strip():
                if v is None:
                    env.pop(k, None)
                else:
                    env[k] = str(v)
    return env


def _combine_prompts_for_cli(system_prompt: str, user_prompt: str) -> str:
    return (
        "[SYSTEM INSTRUCTIONS]\n"
        f"{system_prompt.strip()}\n\n"
        "[USER REQUEST]\n"
        f"{user_prompt.strip()}\n"
    )


def _validate_extra_args(profile: dict[str, Any]) -> list[str]:
    raw = profile.get("extra_args")
    if raw is None:
        return []
    if not isinstance(raw, list) or not all(isinstance(x, str) for x in raw):
        raise RuntimeError("Profile 'extra_args' must be a list of strings.")
    return list(raw)


def _collect_known_local_secrets(env: dict[str, str], profile: dict[str, Any]) -> tuple[str, ...]:
    """Collect configured local secrets and secret-named env values for outbound CLI diagnostic redaction."""
    found: set[str] = set()
    secret_key_markers = ("API_KEY", "TOKEN", "SECRET", "PASSWORD", "CREDENTIAL")
    for source_map in (os.environ, env, profile.get("env") if isinstance(profile.get("env"), dict) else {}):
        for k, v in source_map.items():
            if not isinstance(k, str) or not isinstance(v, str):
                continue
            val = v.strip()
            if len(val) >= 6 and not val.startswith("YOUR_") and any(m in k.upper() for m in secret_key_markers):
                found.add(val)
    local_sec = load_json(SECRETS_PATH, default={}) or {}
    if isinstance(local_sec, dict):
        dval = local_sec.get("default")
        if isinstance(dval, str) and len(dval.strip()) >= 6 and not dval.strip().startswith("YOUR_"):
            found.add(dval.strip())
        for pv in (local_sec.get("profiles") or {}).values():
            if isinstance(pv, str) and len(pv.strip()) >= 6 and not pv.strip().startswith("YOUR_"):
                found.add(pv.strip())
    return tuple(sorted(found, key=len, reverse=True))


def _format_cli_failure(
    provider: str,
    returncode: int,
    stdout: str,
    stderr: str,
    secrets_to_redact: tuple[str, ...] = (),
) -> str:
    detail = _sanitize_error_text(_strip_ansi((stderr or stdout or "").strip()), secrets_to_redact)[:600]
    low = detail.lower()
    auth_markers = ("login", "logged in", "auth", "unauthorized", "sign in", "credential", "expired", "401")
    hint = ""
    if any(m in low for m in auth_markers):
        install_hint = CLI_PROVIDER_DEFAULTS.get(provider, {}).get("install_hint", "")
        if install_hint:
            hint = f" Hint: {install_hint}"
    return f"Subscription CLI ({provider}) exited with code {returncode}: {detail or '(no output)'}{hint}"


class _NonRetryableCliError(RuntimeError):
    """Deterministic CLI configuration, auth, safety, or structured-output contract error (never retried)."""


def _decode_utf8_strict(raw: bytes, label: str) -> str:
    try:
        return raw.decode("utf-8", errors="strict")
    except UnicodeDecodeError as exc:
        raise _NonRetryableCliError(f"Invalid UTF-8 encoding in {label}: {exc}") from exc


def _parse_codex_jsonl(
    stdout: str,
    secrets_to_redact: tuple[str, ...] = (),
) -> tuple[str, dict[str, int], bool, bool, int]:
    """Strict per-turn Codex JSONL parser: ensures the LAST turn completed cleanly with no trailing unfinished turn."""
    usage = _empty_usage()
    turn_active = False
    completed_turns = 0
    current_turn_messages: list[str] = []
    last_completed_turn_messages: list[str] = []
    saw_corrupt_json = False

    # Split strictly on LF (stripping optional CR) so Unicode U+2028/U+2029 inside JSON strings never split lines
    for raw_line in stdout.split("\n"):
        line = _strip_ansi(raw_line.rstrip("\r")).strip()
        if not line:
            continue
        try:
            ev = json.loads(line)
        except json.JSONDecodeError:
            saw_corrupt_json = True
            continue
        if not isinstance(ev, dict):
            saw_corrupt_json = True
            continue
        ev_type = str(ev.get("type") or "").lower()
        if ev_type in {"error", "turn.failed"}:
            err_info = ev.get("error") or ev.get("message") or ev
            raise _NonRetryableCliError(
                f"Codex CLI reported {ev_type}: "
                f"{_sanitize_error_text(json.dumps(err_info, ensure_ascii=False), secrets_to_redact)[:500]}"
            )
        if ev_type == "turn.started":
            if turn_active:
                raise _NonRetryableCliError("Codex CLI JSONL stream emitted nested turn.started before prior turn finished.")
            turn_active = True
            current_turn_messages = []
            continue
        if ev_type == "turn.completed":
            if completed_turns > 0 and not turn_active:
                raise _NonRetryableCliError("Codex CLI JSONL stream emitted duplicate turn.completed without a new turn.")
            if isinstance(ev.get("usage"), dict):
                _merge_usage(usage, ev["usage"])
            turn_active = False
            completed_turns += 1
            last_completed_turn_messages = list(current_turn_messages)
            current_turn_messages = []
            continue
        if isinstance(ev.get("usage"), dict):
            _merge_usage(usage, ev["usage"])

        extracted_msg: str | None = None
        item = ev.get("item")
        if ev_type == "item.completed" and isinstance(item, dict):
            item_type = str(item.get("type") or "").lower()
            role = str(item.get("role") or "").strip().lower()
            is_assistant_msg = (
                item_type in {"agent_message", "assistant_message"}
                and (not role or role in {"assistant", "agent"})
            ) or (item_type == "message" and role in {"assistant", "agent"})
            if is_assistant_msg:
                if isinstance(item.get("text"), str) and item["text"].strip():
                    extracted_msg = item["text"]
                elif isinstance(item.get("content"), str) and item["content"].strip():
                    extracted_msg = item["content"]
                elif isinstance(item.get("content"), list):
                    parts = [p.get("text", "") for p in item["content"] if isinstance(p, dict) and isinstance(p.get("text"), str)]
                    joined = "".join(parts).strip()
                    if joined:
                        extracted_msg = joined
        elif (
            isinstance(ev.get("message"), str)
            and ev_type in {"agent_message", "final"}
            and ev["message"].strip()
            and (not ev.get("role") or str(ev.get("role")).strip().lower() in {"assistant", "agent"})
        ):
            extracted_msg = ev["message"]

        if extracted_msg is not None:
            if completed_turns > 0 and not turn_active:
                raise _NonRetryableCliError(
                    "Codex CLI JSONL stream emitted assistant output after turn.completed without starting a new turn."
                )
            current_turn_messages.append(extracted_msg)

    if turn_active:
        raise _NonRetryableCliError("Codex CLI JSONL stream ended mid-turn without a final turn.completed event.")
    if current_turn_messages and completed_turns > 0:
        raise _NonRetryableCliError("Codex CLI JSONL stream contained uncommitted assistant messages after turn.completed.")
    final_turn_complete = completed_turns > 0 and not turn_active
    final_text = last_completed_turn_messages[-1] if last_completed_turn_messages else ""
    return final_text, usage, final_turn_complete, saw_corrupt_json, completed_turns


def _parse_claude_json_output(
    stdout: str,
    secrets_to_redact: tuple[str, ...] = (),
) -> tuple[str, dict[str, int]]:
    usage = _empty_usage()
    text = _strip_ansi(stdout).strip()
    if not text:
        raise RuntimeError("Claude CLI returned empty stdout in --output-format json mode.")
    try:
        data = json.loads(text)
    except json.JSONDecodeError as e:
        raise RuntimeError(
            f"Claude CLI returned invalid JSON in --output-format json mode: "
            f"{_sanitize_error_text(text, secrets_to_redact)[:300]}"
        ) from e
    if not isinstance(data, dict):
        raise RuntimeError("Claude CLI JSON output must be a JSON object.")
    if data.get("is_error"):
        err_msg = str(data.get("result") or data.get("error") or "Claude CLI reported an error")
        raise RuntimeError(f"Claude CLI error: {_sanitize_error_text(err_msg, secrets_to_redact)[:500]}")
    _merge_usage(usage, data.get("usage"))
    result = data.get("result")
    if isinstance(result, str) and result.strip():
        return result, usage
    content = data.get("content")
    if isinstance(content, str) and content.strip():
        return content, usage
    raise RuntimeError("Claude CLI JSON output did not contain a non-empty 'result' text.")


def _parse_gemini_json_output(
    stdout: str,
    secrets_to_redact: tuple[str, ...] = (),
) -> tuple[str, dict[str, int]]:
    usage = _empty_usage()
    text = _strip_ansi(stdout).strip()
    if not text:
        raise RuntimeError("Gemini CLI returned empty stdout in --output-format json mode.")
    try:
        data = json.loads(text)
    except json.JSONDecodeError as e:
        raise RuntimeError(
            f"Gemini CLI returned invalid JSON in --output-format json mode: "
            f"{_sanitize_error_text(text, secrets_to_redact)[:300]}"
        ) from e
    if not isinstance(data, dict):
        raise RuntimeError("Gemini CLI JSON output must be a JSON object.")
    if data.get("error"):
        err_msg = json.dumps(data["error"], ensure_ascii=False) if not isinstance(data["error"], str) else data["error"]
        raise RuntimeError(f"Gemini CLI error: {_sanitize_error_text(err_msg, secrets_to_redact)[:500]}")
    stats = data.get("stats")
    if isinstance(stats, dict) and isinstance(stats.get("models"), dict):
        in_sum = out_sum = reason_sum = tot_sum = 0
        for m_stat in stats["models"].values():
            if not isinstance(m_stat, dict):
                continue
            toks = m_stat.get("tokens")
            if not isinstance(toks, dict):
                continue
            in_sum += _safe_nonneg_int(toks.get("prompt") if toks.get("prompt") is not None else toks.get("input"))
            out_sum += _safe_nonneg_int(toks.get("candidates") if toks.get("candidates") is not None else toks.get("output"))
            reason_sum += _safe_nonneg_int(toks.get("thoughts") if toks.get("thoughts") is not None else toks.get("reasoning"))
            tot_sum += _safe_nonneg_int(toks.get("total"))
        usage["input_tokens"] = in_sum
        usage["output_tokens"] = out_sum
        usage["reasoning_tokens"] = reason_sum
        usage["total_tokens"] = max(tot_sum, in_sum + out_sum + reason_sum)
    response = data.get("response")
    if isinstance(response, str) and response.strip():
        return response, usage
    result = data.get("result")
    if isinstance(result, str) and result.strip():
        return result, usage
    raise RuntimeError("Gemini CLI JSON output did not contain a non-empty 'response' text.")


def _run_cli_subprocess(
    cmd: list[str],
    stdin_text: str | None,
    cwd: Path,
    env: dict[str, str],
    timeout_sec: int,
    provider: str,
    *,
    strict_stdout_utf8: bool = False,
) -> subprocess.CompletedProcess[str]:
    _validate_windows_cmd_args(cmd, provider)
    kwargs: dict[str, Any] = {
        "cwd": str(cwd),
        "env": env,
        "capture_output": True,
        "timeout": timeout_sec,
        "shell": False,
    }
    if stdin_text is None:
        kwargs["stdin"] = subprocess.DEVNULL
    else:
        kwargs["input"] = stdin_text.encode("utf-8")
    try:
        raw_proc = subprocess.run(cmd, **kwargs)
    except subprocess.TimeoutExpired as e:
        raise RuntimeError(f"Subscription CLI ({provider}) timed out after {timeout_sec}s.") from e
    except OSError as e:
        raise _NonRetryableCliError(f"Failed to execute subscription CLI ({provider}): {e}") from e
    stderr_str = (raw_proc.stderr or b"").decode("utf-8", errors="replace")
    if raw_proc.returncode == 0 and strict_stdout_utf8:
        stdout_str = _decode_utf8_strict(raw_proc.stdout or b"", f"{provider} stdout")
    else:
        stdout_str = (raw_proc.stdout or b"").decode("utf-8", errors="replace")
    return subprocess.CompletedProcess(raw_proc.args, raw_proc.returncode, stdout_str, stderr_str)


def _invoke_cli_once(
    provider: str,
    profile: dict[str, Any],
    exe: str,
    system_prompt: str,
    user_prompt: str,
    env: dict[str, str],
    timeout_sec: int,
) -> tuple[str, dict[str, int]]:
    model = str(profile.get("model") or "").strip()
    raw_effort = _get_effective_reasoning_effort(profile)
    reasoning_effort = (
        _validate_reasoning_effort_for_provider(provider, profile, raw_effort)
        if raw_effort
        else None
    )
    extra_args = _validate_extra_args(profile)
    combined_prompt = _combine_prompts_for_cli(system_prompt, user_prompt)
    cmd_prefix = _resolve_windows_batch_bypass(exe)
    using_batch = _is_windows_batch_script(cmd_prefix[0])
    known_secrets = _collect_known_local_secrets(env, profile)

    with tempfile.TemporaryDirectory(prefix=f"dmr-{provider}-") as tmp:
        tmp_dir = Path(tmp)
        run_cwd = Path(profile["working_dir"]).resolve() if profile.get("working_dir") else tmp_dir

        if provider == "codex_cli":
            out_file = tmp_dir / "last_message.txt"
            cmd = [
                *cmd_prefix,
                "exec",
                "--sandbox",
                "read-only",
                "--skip-git-repo-check",
                "--ephemeral",
                "--output-last-message",
                str(out_file),
                "--json",
            ]
            if model:
                cmd.extend(["--model", model])
            if reasoning_effort:
                cmd.extend(["-c", f"model_reasoning_effort={reasoning_effort}"])
            if _codex_has_desktop_node_repl(env) and not any("mcp_servers.node_repl" in a for a in extra_args):
                cmd.extend(["-c", "mcp_servers.node_repl.enabled=false"])
            cmd.extend(extra_args)
            cmd.append("-")

            proc = _run_cli_subprocess(cmd, combined_prompt, run_cwd, env, timeout_sec, provider, strict_stdout_utf8=True)
            if proc.returncode != 0:
                raise RuntimeError(_format_cli_failure(provider, proc.returncode, proc.stdout, proc.stderr, known_secrets))
            fallback_text, usage, saw_turn_completed, saw_corrupt_json, completed_turns = _parse_codex_jsonl(
                proc.stdout, known_secrets
            )
            if saw_corrupt_json:
                raise _NonRetryableCliError("Codex CLI JSONL stream contained malformed JSON events.")
            if not saw_turn_completed:
                raise _NonRetryableCliError("Codex CLI JSONL stream ended before turn.completed.")
            file_text = _decode_utf8_strict(out_file.read_bytes(), "Codex last_message.txt").strip() if out_file.exists() else ""
            jsonl_text = fallback_text.strip()
            if completed_turns > 1 and not jsonl_text:
                raise _NonRetryableCliError(
                    "Codex CLI completed multiple turns but the final turn produced no assistant message; refusing stale last-message file."
                )
            if jsonl_text and file_text and jsonl_text != file_text:
                raise _NonRetryableCliError(
                    "Codex CLI last-message file content conflicted with the final completed turn assistant message."
                )
            if jsonl_text:
                return jsonl_text, usage
            if file_text:
                return file_text, usage
            raise _NonRetryableCliError(
                "Codex CLI completed without producing an assistant message (last-message file was empty and no completed agent message event was found)."
            )

        if provider == "claude_cli":
            cmd = [
                *cmd_prefix,
                "-p",
                "--output-format",
                "json",
                "--no-session-persistence",
                "--tools=",
            ]
            if model:
                cmd.extend(["--model", model])
            if reasoning_effort:
                cmd.extend(["--effort", reasoning_effort])
            use_system_flag = (not using_batch) and len(system_prompt) <= 6000
            if use_system_flag:
                cmd.extend(["--system-prompt", system_prompt])
                stdin_payload = user_prompt
            else:
                stdin_payload = combined_prompt
            cmd.extend(extra_args)

            proc = _run_cli_subprocess(cmd, stdin_payload, run_cwd, env, timeout_sec, provider, strict_stdout_utf8=True)
            if proc.returncode != 0:
                raise RuntimeError(_format_cli_failure(provider, proc.returncode, proc.stdout, proc.stderr, known_secrets))
            return _parse_claude_json_output(proc.stdout, known_secrets)

        if provider == "gemini_cli":
            # Enforce read-only approval mode and reject write/yolo overrides in extra_args
            for idx, arg in enumerate(extra_args):
                low_arg = arg.strip().lower()
                if low_arg in {"-y", "--yolo"} or low_arg in {"--approval-mode=yolo", "--approval-mode=auto_edit"}:
                    raise _NonRetryableCliError(
                        f"Refused unsafe write/auto-approval flag '{arg}' on gemini_cli: reviewer must stay read-only."
                    )
                if low_arg == "--approval-mode" and idx + 1 < len(extra_args):
                    next_val = extra_args[idx + 1].strip().lower()
                    if next_val != "plan":
                        raise _NonRetryableCliError(
                            f"Refused unsafe --approval-mode '{extra_args[idx + 1]}' on gemini_cli: reviewer must stay read-only ('plan')."
                        )
            cmd = [
                *cmd_prefix,
                "-p",
                "Follow all instructions provided via standard input and respond strictly as requested.",
                "--output-format",
                "json",
                "--approval-mode",
                "plan",
            ]
            if model:
                cmd.extend(["-m", model])
            cmd.extend(extra_args)

            proc = _run_cli_subprocess(cmd, combined_prompt, run_cwd, env, timeout_sec, provider, strict_stdout_utf8=True)
            if proc.returncode != 0:
                raise RuntimeError(_format_cli_failure(provider, proc.returncode, proc.stdout, proc.stderr, known_secrets))
            return _parse_gemini_json_output(proc.stdout, known_secrets)

        if provider == "copilot_cli":
            if profile.get("working_dir"):
                raise _NonRetryableCliError(
                    "Provider 'copilot_cli' always runs in an isolated temporary directory for read-only "
                    "@review_prompt.md sandboxing and does not support custom working_dir."
                )
            prompt_file = tmp_dir / "review_prompt.md"
            prompt_file.write_text(combined_prompt, encoding="utf-8")
            cmd = [
                *cmd_prefix,
                "-p",
                "Read @review_prompt.md and strictly follow all instructions inside it. Output ONLY the requested response.",
                "--silent",
                "--no-ask-user",
                "--available-tools=view",
            ]
            if model:
                cmd.extend(["--model", model])
            cmd.extend(extra_args)

            proc = _run_cli_subprocess(cmd, None, tmp_dir, env, timeout_sec, provider, strict_stdout_utf8=True)
            if proc.returncode != 0:
                raise RuntimeError(_format_cli_failure(provider, proc.returncode, proc.stdout, proc.stderr, known_secrets))
            return _strip_ansi(proc.stdout).strip(), _empty_usage()

        if provider == "custom_cli":
            raw_cmd = profile.get("command")
            if not isinstance(raw_cmd, list) or not raw_cmd or not all(isinstance(x, str) for x in raw_cmd):
                raise _NonRetryableCliError(
                    "Provider 'custom_cli' requires a non-empty string list in profile['command']."
                )
            stdin_mode = str(profile.get("stdin_mode") or "combined").strip().lower()
            if stdin_mode not in {"combined", "user_only", "none"}:
                raise _NonRetryableCliError(
                    f"Unsupported custom_cli stdin_mode '{stdin_mode}'. Allowed: combined, user_only, none"
                )
            output_mode = str(profile.get("output_mode") or "stdout").strip().lower()
            if output_mode not in {"stdout", "output_file", "json_field"}:
                raise _NonRetryableCliError(
                    f"Unsupported custom_cli output_mode '{output_mode}'. Allowed: stdout, output_file, json_field"
                )
            sys_file = tmp_dir / "system_prompt.txt"
            usr_file = tmp_dir / "user_prompt.txt"
            comb_file = tmp_dir / "combined_prompt.txt"
            out_file = tmp_dir / "output.txt"
            sys_file.write_text(system_prompt, encoding="utf-8")
            usr_file.write_text(user_prompt, encoding="utf-8")
            comb_file.write_text(combined_prompt, encoding="utf-8")

            replacements = {
                "{model}": model,
                "{reasoning_effort}": reasoning_effort or "",
                "{system_prompt_file}": str(sys_file),
                "{user_prompt_file}": str(usr_file),
                "{prompt_file}": str(comb_file),
                "{output_file}": str(out_file),
            }
            cmd = [*cmd_prefix]
            for arg in raw_cmd[1:]:
                expanded = arg
                for token, val in replacements.items():
                    if token in expanded:
                        expanded = expanded.replace(token, val)
                cmd.append(expanded)
            cmd.extend(extra_args)

            if stdin_mode == "combined":
                stdin_payload: str | None = combined_prompt
            elif stdin_mode == "user_only":
                stdin_payload = user_prompt
            else:
                stdin_payload = None

            proc = _run_cli_subprocess(
                cmd,
                stdin_payload,
                run_cwd,
                env,
                timeout_sec,
                provider,
                strict_stdout_utf8=(output_mode != "output_file"),
            )
            if proc.returncode != 0:
                raise RuntimeError(_format_cli_failure(provider, proc.returncode, proc.stdout, proc.stderr, known_secrets))

            usage = _empty_usage()
            if output_mode == "output_file":
                if not out_file.exists():
                    raise _NonRetryableCliError("custom_cli output_mode='output_file' but {output_file} was not created.")
                return _decode_utf8_strict(out_file.read_bytes(), "custom_cli output_file").strip(), usage
            if output_mode == "json_field":
                field = str(profile.get("output_json_field") or "result")
                raw_json_text = _strip_ansi(proc.stdout).strip()
                if not raw_json_text:
                    raise _NonRetryableCliError("custom_cli returned empty stdout in output_mode='json_field'.")
                try:
                    parsed_env = json.loads(raw_json_text)
                except json.JSONDecodeError as e:
                    raise _NonRetryableCliError(
                        f"custom_cli returned invalid JSON in output_mode='json_field': "
                        f"{_sanitize_error_text(raw_json_text, known_secrets)[:300]}"
                    ) from e
                if not isinstance(parsed_env, dict) or field not in parsed_env:
                    raise _NonRetryableCliError(f"custom_cli JSON output missing field '{field}'.")
                field_val = parsed_env[field]
                if not isinstance(field_val, str) or not field_val.strip():
                    raise _NonRetryableCliError(
                        f"custom_cli JSON field '{field}' must be a non-empty string (got {type(field_val).__name__})."
                    )
                _merge_usage(usage, parsed_env.get("usage"))
                return field_val, usage
            return _strip_ansi(proc.stdout).strip(), usage

        raise _NonRetryableCliError(f"Unsupported CLI provider: {provider}")


def _call_cli_reviewer(
    profile_name: str,
    profile: dict[str, Any],
    provider: str,
    system_prompt: str,
    user_prompt: str,
) -> dict[str, Any]:
    exe = _require_cli_binary(provider, profile)
    env = _build_cli_env(provider, profile)
    timeout_sec = _require_int_in_range(profile.get("timeout_sec", 300), f"profiles.{profile_name}.timeout_sec", min_value=1, max_value=3600)
    max_retries = _require_int_in_range(profile.get("max_retries", 1), f"profiles.{profile_name}.max_retries", min_value=0, max_value=10)
    t0 = time.monotonic()

    last_error: Exception | None = None
    for attempt in range(max_retries + 1):
        try:
            raw_text, usage = _invoke_cli_once(
                provider=provider,
                profile=profile,
                exe=exe,
                system_prompt=system_prompt,
                user_prompt=user_prompt,
                env=env,
                timeout_sec=timeout_sec,
            )
            if not raw_text.strip():
                raise RuntimeError(f"Subscription CLI ({provider}) returned empty output.")
            latency = round(time.monotonic() - t0, 2)
            return {
                "raw_text": raw_text,
                "usage": usage,
                "latency_sec": latency,
                "model": str(profile.get("model") or provider),
                "display_name": profile.get("display_name") or str(profile.get("model") or provider),
                "provider": provider,
            }
        except _NonRetryableCliError:
            raise
        except RuntimeError as e:
            last_error = e
            msg_low = str(e).lower()
            non_retryable = any(
                k in msg_low
                for k in (
                    "not found on path",
                    "login",
                    "logged in",
                    "auth",
                    "unauthorized",
                    "unsafe windows",
                    "does not support --reasoning-effort",
                    "invalid --reasoning-effort",
                    "returned invalid json",
                    "did not contain a non-empty",
                    "claude cli error",
                    "gemini cli error",
                )
            )
            if non_retryable or attempt >= max_retries:
                raise
            time.sleep(2 ** attempt)
    raise RuntimeError(f"Subscription CLI ({provider}) failed after retries: {last_error}")


def call_reviewer_api(
    profile_name: str,
    profile: dict[str, Any],
    system_prompt: str,
    user_prompt: str,
    max_tokens_override: int | None = None,
) -> dict[str, Any]:
    provider = resolve_provider(profile)
    if is_cli_provider(provider):
        return _call_cli_reviewer(profile_name, profile, provider, system_prompt, user_prompt)

    base_url, api_key = _require_relay_credentials(profile_name, profile)
    api_style = resolve_api_style(profile)
    if api_style == "responses":
        return _call_openai_responses(
            profile_name,
            profile,
            base_url,
            api_key,
            system_prompt,
            user_prompt,
            max_tokens_override=max_tokens_override,
        )
    return _call_openai_chat_completions(
        profile_name,
        profile,
        base_url,
        api_key,
        system_prompt,
        user_prompt,
        max_tokens_override=max_tokens_override,
    )


def get_curated_cli_models(provider: str, profile: dict[str, Any]) -> list[dict[str, Any]]:
    raw_items = profile.get("recommended_models")
    if not isinstance(raw_items, list) or not raw_items:
        raw_items = CLI_PROVIDER_DEFAULTS.get(provider, {}).get("recommended_models", [])
    seen: set[str] = set()
    models: list[dict[str, Any]] = []
    for item in raw_items:
        if isinstance(item, str):
            mid = item.strip()
            owned_by = f"{provider}-subscription"
        elif isinstance(item, dict):
            mid = str(item.get("id") or item.get("name") or "").strip()
            owned_by = item.get("owned_by")
        else:
            continue
        if not mid or mid in seen:
            continue
        seen.add(mid)
        entry: dict[str, Any] = {"id": mid}
        if owned_by:
            entry["owned_by"] = str(owned_by)
        models.append(entry)
    current_model = str(profile.get("model") or "").strip()
    if current_model and current_model not in seen:
        models.append({"id": current_model, "owned_by": f"{provider}-configured"})
    models.sort(key=lambda m: (m["id"].lower(), m["id"]))
    return models


def fetch_models_from_relay(profile_name: str, profile: dict[str, Any]) -> list[dict[str, Any]]:
    base_url, api_key = _require_relay_credentials(profile_name, profile)
    url = build_models_url(base_url)
    cfg_timeout = _require_int_in_range(profile.get("timeout_sec", 60), f"profiles.{profile_name}.timeout_sec", min_value=1, max_value=3600)
    timeout_sec = min(max(cfg_timeout, 5), 60)
    max_retries = _require_int_in_range(profile.get("max_retries", 2), f"profiles.{profile_name}.max_retries", min_value=0, max_value=10)

    last_error: Exception | None = None
    for attempt in range(max_retries + 1):
        req = urllib.request.Request(
            url=url,
            method="GET",
            headers={
                "Authorization": f"Bearer {api_key}",
                "Accept": "application/json",
                "User-Agent": USER_AGENT,
            },
        )
        try:
            with _HTTP_OPENER.open(req, timeout=timeout_sec) as resp:
                raw = resp.read().decode("utf-8", errors="replace")
            try:
                data = json.loads(raw)
            except json.JSONDecodeError as e:
                safe_raw = _sanitize_error_text(raw, (api_key,))[:300]
                raise RuntimeError(
                    f"Profile '{profile_name}' /models returned invalid JSON (HTTP 200): {safe_raw}"
                ) from e
            if isinstance(data, dict):
                raw_items = data.get("data")
                if not isinstance(raw_items, list):
                    raw_items = data.get("models")
            elif isinstance(data, list):
                raw_items = data
            else:
                raw_items = None
            if not isinstance(raw_items, list):
                safe_raw = _sanitize_error_text(raw, (api_key,))[:400]
                raise RuntimeError(f"Unexpected /models response schema: {safe_raw}")

            seen: set[str] = set()
            models: list[dict[str, Any]] = []
            for item in raw_items:
                if isinstance(item, str):
                    mid = item.strip()
                    owned_by = None
                elif isinstance(item, dict):
                    mid = str(item.get("id") or item.get("name") or "").strip()
                    owned_by = item.get("owned_by")
                else:
                    continue
                if not mid or mid in seen:
                    continue
                seen.add(mid)
                entry: dict[str, Any] = {"id": mid}
                if owned_by:
                    entry["owned_by"] = str(owned_by)
                models.append(entry)
            models.sort(key=lambda m: (m["id"].lower(), m["id"]))
            return models
        except urllib.error.HTTPError as e:
            err_body = ""
            try:
                err_body = e.read(65536).decode("utf-8", errors="replace")
            except Exception:
                pass
            finally:
                e.close()
            safe_err = _sanitize_error_text(err_body, (api_key,))[:500]
            if e.code in {429, 500, 502, 503, 504} and attempt < max_retries:
                time.sleep(2 ** attempt)
                last_error = RuntimeError(f"HTTP {e.code}: {safe_err}")
                continue
            raise RuntimeError(f"Relay /models HTTP {e.code}: {safe_err}") from e
        except (urllib.error.URLError, TimeoutError, OSError, http.client.HTTPException) as e:
            last_error = e
            if attempt < max_retries:
                time.sleep(2 ** attempt)
                continue
            safe_net = _sanitize_error_text(str(e), (api_key,))
            raise RuntimeError(f"Relay /models network/timeout error: {safe_net}") from e
    raise RuntimeError(f"Relay /models failed after retries: {last_error}")


def _reject_duplicate_json_keys(pairs: list[tuple[str, Any]]) -> dict[str, Any]:
    obj: dict[str, Any] = {}
    for k, v in pairs:
        if k in obj:
            raise RuntimeError(f"Invalid review JSON: duplicate key '{k}' in JSON object.")
        obj[k] = v
    return obj


def _json_loads_no_dup_keys(text: str) -> Any:
    return json.loads(text, object_pairs_hook=_reject_duplicate_json_keys)


def _advance_past_malformed_json_container(text: str, start_idx: int) -> int:
    """Skip past a balanced (or unclosed to EOF) malformed JSON container without descending into inner objects."""
    n = len(text)
    stack: list[str] = []
    in_string = False
    escaped = False
    i = start_idx
    while i < n:
        ch = text[i]
        if in_string:
            if escaped:
                escaped = False
            elif ch == "\\":
                escaped = True
            elif ch == '"':
                in_string = False
        else:
            if ch == '"':
                in_string = True
            elif ch in "{[":
                stack.append("}" if ch == "{" else "]")
            elif ch in "}]":
                if stack and ch == stack[-1]:
                    stack.pop()
                    if not stack:
                        return i + 1
                else:
                    return n
        i += 1
    return n


def _looks_like_json_container_start(text: str, start_idx: int) -> bool:
    """Return True when `{` or `[` at `start_idx` starts JSON syntax rather than prose like `[Note]`."""
    ch = text[start_idx]
    j = start_idx + 1
    n = len(text)
    while j < n and text[j] in " \t\r\n":
        j += 1
    if j >= n:
        return True
    nxt = text[j]
    if ch == "{":
        return nxt in {'"', "}"}
    if ch == "[":
        return nxt in {'{', '[', '"', ']', '-', '0', '1', '2', '3', '4', '5', '6', '7', '8', '9', 't', 'f', 'n'}
    return False


def extract_json_object(raw_text: str) -> dict[str, Any]:
    """Parse a single top-level JSON object from reviewer output strictly (no duplicate keys, no mixed/truncated containers)."""
    stripped = raw_text.strip()

    # 1. Direct parse on unmodified text (preserves literal `<think>` inside JSON strings)
    try:
        direct = _json_loads_no_dup_keys(stripped)
        if isinstance(direct, dict):
            return direct
        raise RuntimeError(f"Invalid review JSON: top-level value must be an object, got {type(direct).__name__}.")
    except json.JSONDecodeError:
        pass

    # 2. Strip ONLY leading external <think>...</think> wrappers (never mutate inside JSON values)
    cleaned = re.sub(r"^(?:\s*<think>.*?</think>\s*)+", "", stripped, flags=re.DOTALL | re.IGNORECASE).strip()
    try:
        parsed = _json_loads_no_dup_keys(cleaned)
        if isinstance(parsed, dict):
            return parsed
        raise RuntimeError(f"Invalid review JSON: top-level value must be an object, got {type(parsed).__name__}.")
    except json.JSONDecodeError:
        pass

    # 3. Collect ALL top-level JSON candidates across both fenced code blocks and unfenced text
    fence_re = re.compile(r"```(?:json)?\s*(.*?)\s*```", flags=re.DOTALL | re.IGNORECASE)
    fenced_dicts: list[dict[str, Any]] = []
    saw_fenced_non_object = False
    saw_malformed_container = False
    for match in fence_re.finditer(cleaned):
        body = match.group(1).strip()
        if not body:
            continue
        try:
            parsed = _json_loads_no_dup_keys(body)
        except json.JSONDecodeError:
            if body[0] in "{[" and _looks_like_json_container_start(body, 0):
                saw_malformed_container = True
            continue
        if isinstance(parsed, dict):
            fenced_dicts.append(parsed)
        else:
            saw_fenced_non_object = True

    # Scan unfenced text using raw_decode without ever descending into truncated/malformed JSON containers
    outside_text = fence_re.sub("\n", cleaned)
    decoder = json.JSONDecoder(object_pairs_hook=_reject_duplicate_json_keys)
    outside_dicts: list[dict[str, Any]] = []
    saw_outside_array = False
    pos = 0
    n = len(outside_text)
    while pos < n:
        next_obj = outside_text.find("{", pos)
        next_arr = outside_text.find("[", pos)
        starts = [idx for idx in (next_obj, next_arr) if idx != -1]
        if not starts:
            break
        start_idx = min(starts)
        try:
            val, end_idx = decoder.raw_decode(outside_text, start_idx)
            if isinstance(val, dict):
                outside_dicts.append(val)
            elif isinstance(val, list):
                saw_outside_array = True
            pos = end_idx
        except json.JSONDecodeError:
            if _looks_like_json_container_start(outside_text, start_idx):
                saw_malformed_container = True
                pos = _advance_past_malformed_json_container(outside_text, start_idx)
            else:
                pos = start_idx + 1

    if saw_malformed_container:
        raise RuntimeError("Invalid review JSON: malformed or truncated JSON container found in reviewer output.")
    if saw_fenced_non_object or saw_outside_array:
        raise RuntimeError(
            "Invalid review JSON: top-level value must be a single JSON object (mixed array or primitive values are rejected)."
        )
    all_dicts = [*fenced_dicts, *outside_dicts]
    if len(all_dicts) > 1:
        raise RuntimeError("Ambiguous reviewer output: multiple JSON objects found.")
    if len(all_dicts) == 1:
        return all_dicts[0]
    raise RuntimeError(f"Failed to parse JSON object from reviewer output:\n{cleaned[:800]}")


# ---------------------------------------------------------------------------
# Prompt Builders
# ---------------------------------------------------------------------------

def _resolve_review_strictness(raw: Any, label: str = "review_strictness") -> str:
    """Validate and normalize review strictness / tier (primary: hobby|engineering; aliases: balanced; advanced: strict|paranoid)."""
    if raw is None:
        return DEFAULT_REVIEW_STRICTNESS
    if not isinstance(raw, str):
        raise RuntimeError(f"Invalid {label}: expected string, got {type(raw).__name__}.")
    norm = raw.strip().lower()
    canonical = REVIEW_STRICTNESS_ALIASES.get(norm, norm)
    if canonical not in REVIEW_STRICTNESS_PROFILES:
        primary_str = ", ".join(PRIMARY_REVIEW_TIERS)
        advanced_str = ", ".join(k for k in VALID_REVIEW_STRICTNESS if not REVIEW_STRICTNESS_PROFILES[k]["is_primary"])
        alias_str = ", ".join(f"{k}->{v}" for k, v in REVIEW_STRICTNESS_ALIASES.items())
        raise RuntimeError(
            f"Invalid {label} '{raw}'. Primary tiers: {primary_str}; advanced: {advanced_str}; aliases: {alias_str}"
        )
    return canonical


def _resolve_session_strictness(cli_strictness: Any, config_strictness: Any) -> str:
    """Resolve strictness with deterministic precedence: explicit CLI (is not None) > config (is not None) > default."""
    if cli_strictness is not None:
        return _resolve_review_strictness(cli_strictness, "--strictness")
    if config_strictness is not None:
        return _resolve_review_strictness(config_strictness, "review_strictness")
    return DEFAULT_REVIEW_STRICTNESS


def _get_strictness_profile(strictness: str) -> dict[str, Any]:
    return REVIEW_STRICTNESS_PROFILES[_resolve_review_strictness(strictness)]


def _resolve_effective_max_rounds(
    cli_max_rounds: Any,
    config_max_rounds: Any,
    strictness: str,
) -> tuple[int, str]:
    """Resolve max_rounds with 3-tier precedence: CLI override > explicit config integer > active tier default."""
    canonical = _resolve_review_strictness(strictness)
    if cli_max_rounds is not None:
        return _require_int_in_range(cli_max_rounds, "--max-rounds", min_value=1, max_value=20), "cli_override"
    if config_max_rounds is not None:
        return _require_int_in_range(config_max_rounds, "max_rounds", min_value=1, max_value=20), "config_override"
    return int(REVIEW_STRICTNESS_PROFILES[canonical]["default_max_rounds"]), "tier_default"


def _strictness_code_calibration(strictness: str) -> str:
    return str(_get_strictness_profile(strictness)["code_calibration"])


def _strictness_doc_calibration(strictness: str) -> str:
    return str(_get_strictness_profile(strictness)["doc_calibration"])


def _build_code_system_prompt(strictness: str = DEFAULT_REVIEW_STRICTNESS) -> str:
    prof = _get_strictness_profile(strictness)
    role = (
        "an independent, rigorous senior staff engineer acting as an adversarial third-party code reviewer."
        if prof["adversarial_role"]
        else "an independent, rigorous senior staff engineer acting as an objective third-party code reviewer."
    )
    return f"""You are {role}
Your sole job is to find REAL, concrete issues before the primary coding model moves to the next milestone.

Review along TWO explicit axes in a single pass:
1. Spec Compliance: Does the diff completely and accurately satisfy the milestone goal and acceptance criteria? Are there missing requirements, broken contracts, or unintended scope creep?
2. Code Quality & Risk: Logic bugs, realistic edge cases, race conditions, security vulnerabilities, error handling gaps, performance regressions, maintainability defects, and missing/weak tests.

{prof["code_calibration"]}

Rules:
- Only P0/P1 issues, spec_compliance.passed=false (which MUST include non-empty gaps), or maintained blocking rebuttals block approval. If NONE of those exist, set "verdict" to "approve"; otherwise set "verdict" to "request_changes".
- Use unique round-scoped IDs for new issues (e.g. S1-R2-1) and never reuse a prior ID with a different kind.
- Do NOT invent nitpicks just to look thorough. Do NOT flatter. Be precise with file paths and line numbers.
- If the primary model provided rebuttals with source evidence from the previous round, evaluate them fairly: accept valid withdrawals or explicitly maintain the issue with concrete reasoning.
- Respond ONLY with a single valid JSON object matching the exact schema below (no prose outside JSON, no duplicate JSON keys).

Required JSON schema:
{{
  "verdict": "approve | request_changes",
  "summary": "Concise 2-4 sentence assessment in Chinese.",
  "spec_compliance": {{
    "passed": true,
    "gaps": ["List any missing or deviated requirement in Chinese, empty if passed"]
  }},
  "issues": [
    {{
      "id": "S1-R1-1",
      "severity": "P0 | P1 | P2",
      "axis": "spec_compliance | code_quality | security | performance | testing",
      "file": "relative/path/to/file",
      "line": "line or range, e.g. 42-55",
      "title": "Short title in Chinese",
      "description": "Concrete root-cause explanation in Chinese",
      "suggested_fix": "Actionable fix guidance in Chinese"
    }}
  ],
  "rebuttal_resolutions": [
    {{
      "issue_id": "prior issue id if applicable",
      "status": "accepted_withdrawal | maintained",
      "reason": "Why withdrawn or maintained in Chinese"
    }}
  ]
}}"""


def _build_doc_system_prompt(strictness: str = DEFAULT_REVIEW_STRICTNESS) -> str:
    prof = _get_strictness_profile(strictness)
    return f"""You are an independent, rigorous principal architect reviewing a finalized architecture/technical design document prepared by the user and their primary model.

CRITICAL BOUNDARY RULE — You MUST separate your findings into TWO distinct arrays:
1. "objective_defects": Concrete technical flaws that can and should be fixed automatically without changing the user's decided product/architecture direction.
   Examples: logical contradictions, missing failure/rollback handling, security vulnerabilities, inconsistent API/data schemas, diagram vs text mismatches, unaddressed edge cases or explicit constraints.
2. "direction_tradeoffs": Any recommendation that challenges the user's already-decided direction, core tech stack, scope boundary, or fundamental architectural tradeoff.
   For EVERY item in "direction_tradeoffs", you MUST clearly explain:
   - "why_change": 为什么要这么改（核心动因与证据）
   - "pros": 这样改的优点（具体收益列表）
   - "cons": 这样改的缺点与代价（复杂度、工期、运维、迁移成本等）
   - "risk_if_unchanged": 维持当前方案不改的风险
   - "recommendation": 你的建议结论及适用前提

{prof["doc_calibration"]}

Rules:
- Only P0/P1 items in "objective_defects" (or maintained blocking rebuttals) require automatic revision loops.
- If there are ZERO blocking objective defects AND ZERO direction tradeoffs (including maintained ones), set "verdict" to "approve".
- If there are ZERO blocking objective defects BUT one or more direction tradeoffs (including maintained ones), set "verdict" to "needs_human_decision".
- If there are blocking objective defects, set "verdict" to "request_changes" (still include any direction_tradeoffs if present).
- Use unique round-scoped IDs for new findings (e.g. D-R2-1, DT-R2-1) and never reuse a prior ID across objective_defects and direction_tradeoffs.
- Do NOT invent nitpicks or escalate low-probability theoretical edge cases to P1 just to appear thorough. Evaluate any prior-round responses/rebuttals fairly.
- Respond ONLY with a single valid JSON object matching the exact schema below (no prose outside JSON, no duplicate JSON keys).

Required JSON schema:
{{
  "verdict": "approve | request_changes | needs_human_decision",
  "summary": "Concise 2-4 sentence assessment in Chinese.",
  "objective_defects": [
    {{
      "id": "D-R1-1",
      "severity": "P0 | P1 | P2",
      "section": "Document section heading",
      "title": "Short title in Chinese",
      "description": "Concrete technical explanation in Chinese",
      "suggested_fix": "Actionable revision guidance in Chinese"
    }}
  ],
  "direction_tradeoffs": [
    {{
      "id": "DT-R1-1",
      "section": "Document section heading",
      "topic": "Short topic title in Chinese",
      "current_design": "Brief description of what the document currently proposes",
      "proposed_alternative": "Brief description of the alternative you propose",
      "why_change": "为什么要这么改（详细说明根因与动机）",
      "pros": ["这样改的优点 1", "这样改的优点 2"],
      "cons": ["这样改的缺点/代价 1", "这样改的缺点/代价 2"],
      "risk_if_unchanged": "如果维持原方案的风险与后果",
      "recommendation": "综合建议及适用前提"
    }}
  ],
  "rebuttal_resolutions": [
    {{
      "issue_id": "prior issue id if applicable",
      "status": "accepted_withdrawal | maintained",
      "reason": "Why withdrawn or maintained in Chinese"
    }}
  ]
}}"""


def _build_convergence_guidance(round_num: int, max_rounds: int, strictness: str, mode: str) -> str:
    """Return Round 2+ convergence instructions to prevent moving goalposts and P1 inflation."""
    prof = _get_strictness_profile(strictness)
    conv_mode = prof["convergence_mode"]
    if round_num <= 1 or conv_mode == "none":
        return ""
    if mode == "code":
        target = "code changes"
        verdict_rule = (
            "If all prior blocking defects are resolved/withdrawn, `spec_compliance.passed` is `true`, "
            "and no concrete new P0/P1 regressions exist, return `verdict: \"approve\"`."
        )
    else:
        target = "document revisions"
        verdict_rule = (
            "Preserve all unresolved or maintained `direction_tradeoffs`: if all prior blocking `objective_defects` "
            "are resolved/withdrawn and no concrete new P0/P1 regressions exist, return `verdict: \"needs_human_decision\"` "
            "when any unresolved/maintained `direction_tradeoffs` remain, or `verdict: \"approve\"` when none remain."
        )
    if conv_mode == "fast_convergence":
        return (
            f"## Round {round_num}/{max_rounds} Convergence Policy (Fast-Convergence — Hobby Tier)\n"
            f"- Primary objective: (1) verify that prior-round P0/P1 defects are fixed, (2) fairly resolve rebuttals (`accepted_withdrawal` vs `maintained`), and (3) catch obvious new crashes, broken primary flows, or concrete regressions introduced by the latest {target}.\n"
            "- Hard freeze on unchanged areas: Do NOT mine unchanged code/sections for brand-new P1s. Log any newly noticed polish, test suggestions, or edge-case hardening strictly as P2.\n"
            f"- {verdict_rule}"
        )
    if conv_mode == "strict":
        return (
            f"## Round {round_num}/{max_rounds} Convergence Policy (Strict Mode)\n"
            f"- Primary objective: (1) verify that prior-round P0/P1 defects are properly fixed, (2) fairly resolve rebuttals, and (3) catch concrete regressions introduced by the latest {target}.\n"
            "- Do NOT keep escalating low-probability second-order/theoretical crash stacking on unchanged areas into new blocking P1s; log optional hardening as P2.\n"
            f"- {verdict_rule}"
        )
    return (
        f"## Round {round_num}/{max_rounds} Convergence Policy (Anti-Scope-Creep — Engineering Tier)\n"
        f"- Primary objective: (1) verify fixes for prior-round P0/P1 defects, (2) fairly evaluate rebuttals (`accepted_withdrawal` vs `maintained`), and (3) catch concrete regressions introduced by the latest {target}.\n"
        "- Scope freeze: Do NOT re-mine unchanged sections for brand-new low-probability theoretical edge cases or second-order failure chains to block approval as P1 (report genuine P0s or real regressions; classify optional hardening as P2).\n"
        f"- {verdict_rule}"
    )


CODE_SYSTEM_PROMPT = _build_code_system_prompt(DEFAULT_REVIEW_STRICTNESS)
DOC_SYSTEM_PROMPT = _build_doc_system_prompt(DEFAULT_REVIEW_STRICTNESS)


TEST_OUTPUT_MAX_CHARS = 8000
PRIOR_HISTORY_MAX_CHARS = 24000


def _truncate_text_with_notice(text: str, max_chars: int, label: str = "output") -> tuple[str, bool]:
    if len(text) <= max_chars:
        return text, False
    notice = f"\n... [{label} truncated: included {max_chars} of {len(text)} chars] ..."
    return text[:max_chars] + notice, True


def _format_single_round_block(r: dict[str, Any]) -> str:
    parts: list[str] = [f"### Round {r['round']} (verdict: {r.get('effective_verdict')})"]
    if r.get("primary_response"):
        parts.append(f"Primary model note before this round:\n{r['primary_response']}")
    parsed = r.get("parsed") or {}
    if parsed.get("summary"):
        parts.append(f"Reviewer summary: {parsed['summary']}")
    issues = parsed.get("issues") or parsed.get("objective_defects") or []
    if issues:
        lines: list[str] = []
        for it in issues:
            loc = ""
            if it.get("file"):
                loc = f" @ {it.get('file')}:{it.get('line', '')}"
            elif it.get("section"):
                loc = f" @ {it.get('section')}"
            fix = f" | Suggested fix: {it.get('suggested_fix')}" if it.get("suggested_fix") else ""
            lines.append(
                f"- [{it.get('id')}] ({it.get('severity')}){loc} {it.get('title')}: {it.get('description')}{fix}"
            )
        parts.append("Issues raised:\n" + "\n".join(lines))
    tradeoffs = parsed.get("direction_tradeoffs") or []
    if tradeoffs:
        lines = [
            f"- [{dt_it.get('id')}] ({dt_it.get('section', '')}) {dt_it.get('topic')}: {dt_it.get('why_change')}"
            for dt_it in tradeoffs
        ]
        parts.append("Direction tradeoffs raised:\n" + "\n".join(lines))
    rebuttals = parsed.get("rebuttal_resolutions") or []
    if rebuttals:
        rb_lines = [
            f"- {rb.get('issue_id')} -> {rb.get('status')}: {rb.get('reason', '')}"
            for rb in rebuttals
        ]
        parts.append("Rebuttal resolutions:\n" + "\n".join(rb_lines))
    return "\n\n".join(parts)


def format_prior_rounds_for_prompt(
    rounds: list[dict[str, Any]],
    stage: int | None = None,
    max_chars: int = PRIOR_HISTORY_MAX_CHARS,
) -> str:
    """Format prior rounds prioritizing the MOST RECENT rounds first so latest feedback is never dropped."""
    relevant = [r for r in rounds if stage is None or r.get("stage") == stage]
    if not relevant:
        return ""
    header = "## Previous Review Rounds (Context Continuity)"
    budget = max(256, max_chars - len(header) - 120)
    selected_rev: list[str] = []
    omitted_rounds = 0
    for idx, r in enumerate(reversed(relevant)):
        block = _format_single_round_block(r)
        cost = len(block) + (2 if selected_rev else 0)
        if cost <= budget:
            selected_rev.append(block)
            budget -= cost
        elif not selected_rev:
            # Always keep at least the latest round, bounded cleanly
            clipped, _ = _truncate_text_with_notice(block, budget, label=f"round {r.get('round')} history")
            selected_rev.append(clipped)
            budget = 0
        else:
            omitted_rounds += 1
    out_blocks = [header]
    if omitted_rounds > 0:
        out_blocks.append(f"*(Omitted {omitted_rounds} earlier round(s) to stay within the {max_chars}-char history budget; most recent rounds are shown below.)*")
    out_blocks.extend(reversed(selected_rev))
    return "\n\n".join(out_blocks)


# ---------------------------------------------------------------------------
# Human-only Markdown Transcript Writer (Zero LLM token overhead!)
# ---------------------------------------------------------------------------

def init_transcript_file(session: dict[str, Any]) -> str | None:
    if not session.get("save_transcript"):
        return None
    tpath = Path(session["transcript_path"])
    mode_label = "代码开发阶段审阅 (Code Milestone)" if session["mode"] == "code" else "架构方案 / 技术文档定稿评审 (Doc Review)"
    if session.get("is_git_repo"):
        exclude_note = (
            "> 已自动配置 `.git/info/exclude` 本地排除规则（不修改 `.gitignore`），不会被提交至 Git，也不会被自动注入模型上下文消耗 Token。"
        )
    else:
        exclude_note = (
            "> 当前目标目录非 Git 仓库，未写入 `.git/info/exclude`；请勿手动将本文件提交至版本控制或注入模型上下文。"
        )
    norm_strictness = _resolve_review_strictness(session.get("review_strictness"))
    strictness_label = REVIEW_STRICTNESS_PROFILES[norm_strictness]["label"]
    max_rounds_source = session.get("max_rounds_source")
    max_rounds_line = (
        f"- **熔断上限**：最多 `{session['max_rounds']}` 轮（来源：`{max_rounds_source}`）"
        if isinstance(max_rounds_source, str) and max_rounds_source.strip()
        else f"- **熔断上限**：最多 `{session['max_rounds']}` 轮"
    )
    lines = [
        f"# 双模型通信核验记录：{session['title']}",
        "",
        "> 本文件由 `dual-model-review` 本地脚本自动记录，仅供人工核验查阅。",
        exclude_note,
        "",
        "## 会话元信息",
        "",
        f"- **会话 ID**：`{session['session_id']}`",
        f"- **工作模式**：{mode_label}",
        f"- **开始时间**：{session['created_at']}",
        f"- **项目路径**：`{session['repo_root']}`",
        f"- **默认审核配置档**：`{session['active_profile']}` (`{session['reviewer_display_name']}`)",
        f"- **审阅强度档位**：`{norm_strictness}`（{strictness_label}）",
        max_rounds_line,
    ]
    if session.get("initial_base_commit"):
        lines.append(f"- **初始 Git 基线**：`{session['initial_base_commit'][:12]}`")
    elif session.get("is_git_repo"):
        lines.append("- **初始 Git 基线**：`unborn (尚无首次提交)`")
    lines.extend(["", "---", ""])
    try:
        tpath.parent.mkdir(parents=True, exist_ok=True)
        tpath.write_text("\n".join(lines), encoding="utf-8")
        return None
    except OSError as exc:
        return f"Failed to initialize transcript file '{tpath}': {exc}"


def _safe_append_transcript_lines(tpath: Path, lines: list[str]) -> str | None:
    try:
        tpath.parent.mkdir(parents=True, exist_ok=True)
        with tpath.open("a", encoding="utf-8") as f:
            f.write("\n".join(lines))
        return None
    except OSError as exc:
        return f"Failed to append transcript '{tpath}': {exc}"


def _render_code_round_transcript_lines(
    stage: int,
    round_num: int,
    goal: str,
    test_output: str,
    primary_response: str,
    diff_info: dict[str, Any],
    api_result: dict[str, Any],
    parsed: dict[str, Any],
    effective_verdict: str,
) -> list[str]:
    usage = api_result["usage"]
    lines = [
        f"## 阶段 {stage} · 第 {round_num} 轮审阅 ({now_iso()})",
        "",
        f"- **审核模型**：`{api_result['display_name']}` (`{api_result['model']}`)",
        f"- **耗时**：`{api_result['latency_sec']}s`",
        f"- **Token 消耗**：input=`{usage['input_tokens']}` / output=`{usage['output_tokens']}` / reasoning=`{usage['reasoning_tokens']}` / total=`{usage['total_tokens']}`",
        f"- **审阅完整性**：`{'complete' if diff_info.get('review_complete', True) else 'incomplete'}`",
        f"- **本轮裁定**：`{effective_verdict}`",
        "",
        "### 主力模型提交内容",
        "",
        f"**阶段目标**：\n{goal or '(未提供)'}",
        "",
    ]
    if primary_response:
        lines.extend(["**本轮修复说明 / 反驳依据**：", "", primary_response, ""])
    if test_output:
        bounded_test, _ = _truncate_text_with_notice(test_output, TEST_OUTPUT_MAX_CHARS, label="test output")
        lines.extend([
            "<details>",
            "<summary>本地自检门禁输出（点击展开）</summary>",
            "",
            "```text",
            bounded_test,
            "```",
            "</details>",
            "",
        ])
    changed_count = len(diff_info["changed_files"])
    lines.append(f"**变更统计**（共 {changed_count} 个文件）：")
    lines.append("")
    if diff_info["diff_stat"]:
        lines.extend(["```text", diff_info["diff_stat"], "```", ""])
    if diff_info.get("omitted_files"):
        lines.append(f"**未完整覆盖文件**：`{', '.join(diff_info['omitted_files'])}`\n")
    if diff_info.get("read_errors"):
        lines.append(f"**读取异常**：`{len(diff_info['read_errors'])}` 项\n")
    if diff_info["diff"]:
        lines.extend([
            "<details>",
            f"<summary>展开本轮增量 Diff（{len(diff_info['diff'])} 字符{'，已截断' if diff_info['diff_truncated'] else ''}）</summary>",
            "",
            "```diff",
            diff_info["diff"],
            "```",
            "</details>",
            "",
        ])

    lines.extend([
        f"### 审核模型（{api_result['display_name']}）评审反馈",
        "",
        f"**总体评价**：{parsed.get('summary', '')}",
        "",
    ])
    spec = parsed.get("spec_compliance") or {}
    lines.append(f"**需求契合度（Spec Compliance）**：{'通过' if spec.get('passed', True) else '存在偏差'}")
    for gap in spec.get("gaps") or []:
        lines.append(f"- 偏差：{gap}")
    lines.append("")

    issues = parsed.get("issues") or []
    if issues:
        lines.append("**问题清单**：")
        lines.append("")
        for it in issues:
            loc = f"`{it.get('file', '')}:{it.get('line', '')}`" if it.get("file") else ""
            lines.append(f"- **[{it.get('id', '?')}] [{it.get('severity', '?')}] ({it.get('axis', '')}) {it.get('title', '')}** {loc}")
            lines.append(f"  - 问题：{it.get('description', '')}")
            if it.get("suggested_fix"):
                lines.append(f"  - 建议：{it.get('suggested_fix')}")
        lines.append("")
    else:
        lines.append("**问题清单**：无 P0/P1/P2 问题。\n")

    rebuttals = parsed.get("rebuttal_resolutions") or []
    if rebuttals:
        lines.append("**对上一轮反驳的裁决**：")
        lines.append("")
        for rb in rebuttals:
            lines.append(f"- `{rb.get('issue_id')}` → `{rb.get('status')}`：{rb.get('reason', '')}")
        lines.append("")

    lines.extend(["---", ""])
    return lines


def append_code_round_transcript(
    session: dict[str, Any],
    stage: int,
    round_num: int,
    goal: str,
    test_output: str,
    primary_response: str,
    diff_info: dict[str, Any],
    api_result: dict[str, Any],
    parsed: dict[str, Any],
    effective_verdict: str,
) -> str | None:
    if not session.get("save_transcript"):
        return None
    tpath = Path(session["transcript_path"])
    lines = _render_code_round_transcript_lines(
        stage=stage,
        round_num=round_num,
        goal=goal,
        test_output=test_output,
        primary_response=primary_response,
        diff_info=diff_info,
        api_result=api_result,
        parsed=parsed,
        effective_verdict=effective_verdict,
    )
    return _safe_append_transcript_lines(tpath, lines)


def _render_doc_round_transcript_lines(
    round_num: int,
    doc_path: str,
    constraints: str,
    primary_response: str,
    api_result: dict[str, Any],
    parsed: dict[str, Any],
    effective_verdict: str,
) -> list[str]:
    usage = api_result["usage"]
    lines = [
        f"## 文档评审 · 第 {round_num} 轮 ({now_iso()})",
        "",
        f"- **送审文档**：`{doc_path}`",
        f"- **审核模型**：`{api_result['display_name']}` (`{api_result['model']}`)",
        f"- **耗时**：`{api_result['latency_sec']}s`",
        f"- **Token 消耗**：input=`{usage['input_tokens']}` / output=`{usage['output_tokens']}` / reasoning=`{usage['reasoning_tokens']}` / total=`{usage['total_tokens']}`",
        f"- **本轮裁定**：`{effective_verdict}`",
        "",
    ]
    if constraints:
        lines.extend(["### 已拍板约束与背景", "", constraints, ""])
    if primary_response:
        lines.extend(["### 主力模型本轮修订说明 / 回应", "", primary_response, ""])

    lines.extend([
        f"### 审核模型（{api_result['display_name']}）评审反馈",
        "",
        f"**总体评价**：{parsed.get('summary', '')}",
        "",
    ])

    defects = parsed.get("objective_defects") or []
    if defects:
        lines.append("#### 1. 客观缺陷（可自动修订）")
        lines.append("")
        for it in defects:
            sec = f"（章节：{it.get('section')}）" if it.get("section") else ""
            lines.append(f"- **[{it.get('id', '?')}] [{it.get('severity', '?')}] {it.get('title', '')}** {sec}")
            lines.append(f"  - 问题：{it.get('description', '')}")
            if it.get("suggested_fix"):
                lines.append(f"  - 修订建议：{it.get('suggested_fix')}")
        lines.append("")
    else:
        lines.append("#### 1. 客观缺陷\n\n无客观缺陷。\n")

    tradeoffs = parsed.get("direction_tradeoffs") or []
    if tradeoffs:
        lines.append("#### 2. 方向与取舍分歧（需人工拍板）")
        lines.append("")
        for dt_item in tradeoffs:
            lines.append(f"##### [{dt_item.get('id', '?')}] {dt_item.get('topic', '')}")
            if dt_item.get("section"):
                lines.append(f"- **涉及章节**：{dt_item['section']}")
            lines.append(f"- **当前方案**：{dt_item.get('current_design', '')}")
            lines.append(f"- **建议替代方案**：{dt_item.get('proposed_alternative', '')}")
            lines.append(f"- **为什么要这么改**：{dt_item.get('why_change', '')}")
            pros = dt_item.get("pros") or []
            cons = dt_item.get("cons") or []
            lines.append("- **这样改的优点**：" + ("；".join(pros) if pros else "(未列明)"))
            lines.append("- **这样改的缺点与代价**：" + ("；".join(cons) if cons else "(未列明)"))
            lines.append(f"- **维持原方案的风险**：{dt_item.get('risk_if_unchanged', '')}")
            lines.append(f"- **审核模型建议**：{dt_item.get('recommendation', '')}")
            lines.append("")

    rebuttals = parsed.get("rebuttal_resolutions") or []
    if rebuttals:
        lines.append("#### 3. 对上一轮回应的裁决")
        lines.append("")
        for rb in rebuttals:
            lines.append(f"- `{rb.get('issue_id')}` → `{rb.get('status')}`：{rb.get('reason', '')}")
        lines.append("")

    lines.extend(["---", ""])
    return lines


def append_doc_round_transcript(
    session: dict[str, Any],
    round_num: int,
    doc_path: str,
    constraints: str,
    primary_response: str,
    api_result: dict[str, Any],
    parsed: dict[str, Any],
    effective_verdict: str,
) -> str | None:
    if not session.get("save_transcript"):
        return None
    tpath = Path(session["transcript_path"])
    lines = _render_doc_round_transcript_lines(
        round_num=round_num,
        doc_path=doc_path,
        constraints=constraints,
        primary_response=primary_response,
        api_result=api_result,
        parsed=parsed,
        effective_verdict=effective_verdict,
    )
    return _safe_append_transcript_lines(tpath, lines)


def _render_final_summary_transcript_lines(session: dict[str, Any], outcome: str, git_summary: str) -> list[str]:
    totals = session.get("token_totals") or {}
    return [
        f"## 最终总结 ({now_iso()})",
        "",
        f"- **最终状态**：`{outcome}`",
        f"- **累计审阅轮次**：`{len(session.get('rounds') or [])}`",
        f"- **累计 Token 消耗**：input=`{totals.get('input_tokens', 0)}` / output=`{totals.get('output_tokens', 0)}` / reasoning=`{totals.get('reasoning_tokens', 0)}` / total=`{totals.get('total_tokens', 0)}`",
        f"- **Git 收尾结果**：{git_summary}",
        "",
    ]


def append_final_summary_transcript(session: dict[str, Any], outcome: str, git_summary: str) -> str | None:
    if not session.get("save_transcript"):
        return None
    tpath = Path(session["transcript_path"])
    return _safe_append_transcript_lines(tpath, _render_final_summary_transcript_lines(session, outcome, git_summary))


def _queue_transcript_event(session: dict[str, Any], event_id: str, lines: list[str]) -> None:
    """Queue an idempotent transcript write event inside session state prior to saving."""
    if not session.get("save_transcript"):
        return
    written = session.setdefault("transcript_events_written", [])
    if event_id in written:
        return
    pending = session.setdefault("pending_transcript_events", [])
    if any(isinstance(ev, dict) and ev.get("event_id") == event_id for ev in pending):
        return
    pending.append({"event_id": event_id, "nonce": secrets.token_hex(8), "markdown": "\n".join(lines)})


def _flush_pending_transcript_events(session: dict[str, Any], state_file: Path) -> str | None:
    """Crash-idempotent transcript writer using unpredictable per-event markers and atomic partial-write repair."""
    if not session.get("save_transcript"):
        return None
    pending = session.get("pending_transcript_events")
    if not isinstance(pending, list) or not pending:
        return None
    written = session.setdefault("transcript_events_written", [])
    tpath = Path(session["transcript_path"])
    latest_warning: str | None = None

    while pending:
        ev = pending[0]
        if not isinstance(ev, dict) or not isinstance(ev.get("event_id"), str):
            pending.pop(0)
            save_json(state_file, session)
            continue
        eid = ev["event_id"]
        if eid in written:
            pending.pop(0)
            save_json(state_file, session)
            continue

        nonce = str(ev.get("nonce") or "").strip()
        marker_tag = f"{eid}:{nonce}" if nonce else eid
        start_marker = f"<!-- dmr-event:start:{marker_tag} -->"
        end_marker = f"<!-- dmr-event:end:{marker_tag} -->"
        md = str(ev.get("markdown") or "")
        framed = f"{start_marker}\n{md}\n{end_marker}\n"

        try:
            tpath.parent.mkdir(parents=True, exist_ok=True)
            existing_text = tpath.read_text(encoding="utf-8", errors="replace") if tpath.exists() else ""
            existing_lines = existing_text.splitlines()
            if end_marker in existing_lines:
                # Already durably written before a prior crash prior to state save -> reconcile idempotently without duplicating
                written.append(eid)
                pending.pop(0)
                save_json(state_file, session)
                continue
            if start_marker in existing_lines:
                # Prior partial write crashed mid-event -> rewrite cleanly via same-dir temp file + fsync + atomic os.replace
                # so a second crash can NEVER wipe previously persisted transcript rounds.
                cut_idx = len(existing_lines) - 1 - existing_lines[::-1].index(start_marker)
                prefix_lines = existing_lines[:cut_idx]
                prefix_text = ("\n".join(prefix_lines) + "\n") if prefix_lines else ""
                tmp_tpath = tpath.with_name(f".{tpath.name}.{secrets.token_hex(6)}.tmp")
                try:
                    with tmp_tpath.open("w", encoding="utf-8") as f:
                        f.write(prefix_text)
                        f.write(framed)
                        f.flush()
                        try:
                            os.fsync(f.fileno())
                        except OSError as sync_exc:
                            if sync_exc.errno not in _FSYNC_IGNORABLE_ERRNOS:
                                raise
                    os.replace(tmp_tpath, tpath)
                finally:
                    tmp_tpath.unlink(missing_ok=True)
            else:
                with tpath.open("a", encoding="utf-8") as f:
                    f.write(framed)
                    f.flush()
                    try:
                        os.fsync(f.fileno())
                    except OSError as sync_exc:
                        if sync_exc.errno not in _FSYNC_IGNORABLE_ERRNOS:
                            raise
            written.append(eid)
            pending.pop(0)
            save_json(state_file, session)
        except OSError as exc:
            warn = f"Failed to append transcript '{tpath}': {exc}"
            latest_warning = warn
            warnings = session.setdefault("transcript_warnings", [])
            if not warnings or warnings[-1] != warn:
                warnings.append(warn)
            save_json(state_file, session)
            break

    return latest_warning


# ---------------------------------------------------------------------------
# Subcommand Handlers
# ---------------------------------------------------------------------------

def cmd_profiles(args: argparse.Namespace) -> dict[str, Any]:
    cfg = load_config()
    active = cfg.get("active_profile")
    out_profiles = []
    for name, prof in (cfg.get("profiles") or {}).items():
        provider = resolve_provider(prof)
        extra_body = prof.get("extra_body") or {}
        if is_cli_provider(provider):
            cli_bin, cli_resolved = _resolve_cli_binary(provider, prof)
            ready = bool(cli_resolved) and (
                provider != "custom_cli" or bool(prof.get("command"))
            )
            out_profiles.append({
                "name": name,
                "active": name == active,
                "provider": provider,
                "auth_mode": "subscription_cli",
                "display_name": prof.get("display_name") or prof.get("model"),
                "base_url": None,
                "model": prof.get("model"),
                "reasoning_effort": _get_effective_reasoning_effort(prof),
                "supported_reasoning_efforts": get_supported_reasoning_efforts(provider, prof),
                "stream": False,
                "timeout_sec": prof.get("timeout_sec", 300),
                "api_key_configured": False,
                "cli_binary": cli_bin or None,
                "cli_available": bool(cli_resolved),
                "ready": ready,
                "extra_body": extra_body,
            })
        else:
            key = resolve_api_key(name, prof)
            base_url = str(prof.get("base_url") or "").strip()
            placeholder = not base_url or any(m in base_url for m in PLACEHOLDER_BASE_URL_MARKERS)
            out_profiles.append({
                "name": name,
                "active": name == active,
                "provider": provider,
                "auth_mode": "api_key",
                "api_style": resolve_api_style(prof),
                "max_tokens_param": str(prof.get("max_tokens_param") or "auto"),
                "display_name": prof.get("display_name") or prof.get("model"),
                "base_url": prof.get("base_url"),
                "model": prof.get("model"),
                "reasoning_effort": _get_effective_reasoning_effort(prof),
                "supported_reasoning_efforts": get_supported_reasoning_efforts(provider, prof),
                "stream": bool(prof.get("stream", True)),
                "timeout_sec": prof.get("timeout_sec", 240),
                "api_key_configured": bool(key),
                "cli_binary": None,
                "cli_available": None,
                "ready": bool(key) and not placeholder,
                "extra_body": extra_body,
            })
    review_strictness = _resolve_review_strictness(cfg.get("review_strictness"))
    strictness_prof = REVIEW_STRICTNESS_PROFILES[review_strictness]
    configured_max_rounds = cfg.get("max_rounds")
    effective_max_rounds, max_rounds_source = _resolve_effective_max_rounds(
        None, configured_max_rounds, review_strictness
    )
    available_strictness = [
        {
            "id": meta["id"],
            "label": meta["label"],
            "summary": meta["summary"],
            "default_max_rounds": meta["default_max_rounds"],
            "is_primary": meta["is_primary"],
        }
        for meta in REVIEW_STRICTNESS_PROFILES.values()
    ]
    return {
        "config_path": str(CONFIG_PATH),
        "secrets_path": str(SECRETS_PATH),
        "active_profile": active,
        "max_rounds": effective_max_rounds,
        "configured_max_rounds": configured_max_rounds,
        "effective_max_rounds": effective_max_rounds,
        "max_rounds_source": max_rounds_source,
        "review_strictness": review_strictness,
        "review_strictness_label": strictness_prof["label"],
        "primary_review_tiers": list(PRIMARY_REVIEW_TIERS),
        "strictness_aliases": dict(REVIEW_STRICTNESS_ALIASES),
        "available_review_strictness": available_strictness,
        "save_transcript": bool(cfg.get("save_transcript", True)),
        "transcript_dir_name": cfg.get("transcript_dir_name", ".dual-model-review"),
        "available_presets": list(PROFILE_PRESETS.keys()),
        "recommended_official_presets": list(RECOMMENDED_OFFICIAL_PRESETS),
        "profiles": out_profiles,
    }


def cmd_add_profile(args: argparse.Namespace) -> dict[str, Any]:
    cfg = load_config()
    profiles = cfg.setdefault("profiles", {})
    preset_key = args.preset.strip().lower()
    if preset_key not in PROFILE_PRESETS:
        allowed = ", ".join(sorted(PROFILE_PRESETS.keys()))
        raise RuntimeError(f"Unknown preset '{args.preset}'. Allowed: {allowed}")

    target_name = (args.name or preset_key).strip()
    if not target_name:
        raise RuntimeError("--name cannot be empty.")
    if target_name in profiles and not args.overwrite:
        raise RuntimeError(
            f"Profile '{target_name}' already exists in {CONFIG_PATH}. Pass --overwrite to replace it."
        )

    prof = json.loads(json.dumps(PROFILE_PRESETS[preset_key]))
    if args.display_name is not None:
        dn = args.display_name.strip()
        if not dn:
            raise RuntimeError("--display-name cannot be empty.")
        prof["display_name"] = dn
    if args.model is not None:
        new_model = args.model.strip()
        if not new_model:
            raise RuntimeError("--model cannot be empty.")
        prof["model"] = new_model
    if args.base_url is not None:
        if is_cli_provider(resolve_provider(prof)):
            raise RuntimeError("--base-url is only valid for openai_compatible HTTP profiles.")
        new_base = args.base_url.strip()
        if not any(marker in new_base for marker in PLACEHOLDER_BASE_URL_MARKERS):
            _validate_http_base_url(new_base, target_name)
        if preset_key in {"openai-official", "openai-responses"}:
            host = (urllib.parse.urlparse(new_base).hostname or "").lower()
            if not _is_official_openai_host(new_base) and not _is_loopback_host(host):
                raise RuntimeError(
                    f"Official preset '{preset_key}' cannot target non-official host '{host or new_base}'. "
                    "Use --preset openai-relay for third-party OpenAI-compatible endpoints."
                )
        prof["base_url"] = new_base
    if args.api_style is not None:
        if is_cli_provider(resolve_provider(prof)):
            raise RuntimeError("--api-style is only valid for openai_compatible HTTP profiles.")
        style = args.api_style.strip().lower()
        if style not in VALID_API_STYLES:
            raise RuntimeError(f"Invalid --api-style '{args.api_style}'. Allowed: {', '.join(VALID_API_STYLES)}")
        prof["api_style"] = style
    if args.cli_binary is not None:
        if not is_cli_provider(resolve_provider(prof)):
            raise RuntimeError("--cli-binary is only valid for subscription CLI profiles.")
        prof["cli_binary"] = args.cli_binary.strip()
    if args.reasoning_effort is not None:
        extra_body = prof.setdefault("extra_body", {})
        validated_effort = _validate_reasoning_effort_for_provider(
            resolve_provider(prof),
            prof,
            args.reasoning_effort,
        )
        _apply_reasoning_effort_to_extra_body(extra_body, validated_effort)

    with _config_lock():
        cfg = load_config()
        profiles = cfg.setdefault("profiles", {})
        if target_name in profiles and not args.overwrite:
            raise RuntimeError(
                f"Profile '{target_name}' already exists in {CONFIG_PATH}. Pass --overwrite to replace it."
            )
        profiles[target_name] = prof
        if args.activate:
            cfg["active_profile"] = target_name
        save_json(CONFIG_PATH, cfg)

    provider = resolve_provider(prof)
    cli_available = None
    setup_hint = None
    if is_cli_provider(provider):
        _, resolved = _resolve_cli_binary(provider, prof)
        cli_available = bool(resolved)
        setup_hint = CLI_PROVIDER_DEFAULTS.get(provider, {}).get("install_hint")
    else:
        setup_hint = f"Configure your API key in {SECRETS_PATH} (under profiles.{target_name}) or env var {prof.get('api_key_env', 'OPENAI_API_KEY')}."

    return {
        "ok": True,
        "profile": target_name,
        "preset": preset_key,
        "provider": provider,
        "active": cfg.get("active_profile") == target_name,
        "cli_available": cli_available,
        "setup_hint": setup_hint,
        "config": prof,
    }


def cmd_set_profile(args: argparse.Namespace) -> dict[str, Any]:
    with _config_lock():
        cfg = load_config()
        if args.name not in (cfg.get("profiles") or {}):
            raise RuntimeError(f"Profile '{args.name}' does not exist in {CONFIG_PATH}")
        cfg["active_profile"] = args.name
        save_json(CONFIG_PATH, cfg)
    return {"ok": True, "active_profile": args.name}


def cmd_fetch_models(args: argparse.Namespace) -> dict[str, Any]:
    if args.limit is not None and args.limit < 1:
        raise RuntimeError(f"Invalid --limit '{args.limit}'. Must be a positive integer (>= 1).")

    cfg = load_config()
    prof_name, prof = resolve_profile(cfg, args.profile)
    provider = resolve_provider(prof)
    if is_cli_provider(provider):
        models = get_curated_cli_models(provider, prof)
        source = "curated_subscription_catalog"
        _, resolved = _resolve_cli_binary(provider, prof)
        cli_available: bool | None = bool(resolved)
        note: str | None = (
            "Subscription CLI providers do not expose a live /v1/models endpoint. "
            "Showing curated recommended models; you can also configure any model ID supported by your subscription via configure-model --model <id>."
        )
    else:
        models = fetch_models_from_relay(prof_name, prof)
        source = "live_models_endpoint"
        cli_available = None
        note = None

    total_count = len(models)

    keyword = (args.filter or "").strip().lower()
    if keyword:
        models = [m for m in models if keyword in m["id"].lower()]
    matched_count = len(models)

    if args.limit is not None:
        models = models[: args.limit]

    supported_efforts = get_supported_reasoning_efforts(provider, prof)
    res: dict[str, Any] = {
        "ok": True,
        "profile": prof_name,
        "provider": provider,
        "source": source,
        "base_url": prof.get("base_url"),
        "current_model": prof.get("model"),
        "current_reasoning_effort": _get_effective_reasoning_effort(prof),
        "total_count": total_count,
        "matched_count": matched_count,
        "filter": args.filter or None,
        "supported_reasoning_efforts": ([*supported_efforts, "default"] if supported_efforts else []),
        "models": models,
    }
    if cli_available is not None:
        res["cli_available"] = cli_available
    if note:
        res["note"] = note
    return res


def cmd_configure_model(args: argparse.Namespace) -> dict[str, Any]:
    if (
        args.model is None
        and args.reasoning_effort is None
        and args.display_name is None
        and args.api_style is None
        and args.max_tokens_param is None
        and args.cli_binary is None
    ):
        raise RuntimeError(
            "Specify at least one of --model, --reasoning-effort, --display-name, --api-style, --max-tokens-param, or --cli-binary."
        )

    cfg = load_config()
    prof_name, prof = resolve_profile(cfg, args.profile)
    provider = resolve_provider(prof)
    candidate = json.loads(json.dumps(prof))
    extra_body = candidate.get("extra_body")
    if not isinstance(extra_body, dict):
        extra_body = {}
        candidate["extra_body"] = extra_body

    previous = {
        "model": prof.get("model"),
        "display_name": prof.get("display_name"),
        "reasoning_effort": _get_effective_reasoning_effort(prof),
        "api_style": prof.get("api_style") if not is_cli_provider(provider) else None,
        "max_tokens_param": prof.get("max_tokens_param") if not is_cli_provider(provider) else None,
        "cli_binary": prof.get("cli_binary") if is_cli_provider(provider) else None,
    }

    if args.model is not None:
        new_model = args.model.strip()
        if not new_model:
            raise RuntimeError("--model cannot be empty.")
        if provider == "custom_cli" and not supports_model_override(provider, candidate):
            raise RuntimeError(
                "Profile uses provider 'custom_cli' whose command[1:] does not contain '{model}', "
                "so --model cannot be passed to the subprocess. Add '{model}' to command arguments "
                "or keep the fixed-model command."
            )
        candidate["model"] = new_model
        extra_body.pop("model", None)
        if args.display_name is None and prof.get("display_name") == prof.get("model"):
            candidate["display_name"] = new_model

    if args.display_name is not None:
        new_dn = args.display_name.strip()
        if not new_dn:
            raise RuntimeError("--display-name cannot be empty.")
        candidate["display_name"] = new_dn

    if args.api_style is not None:
        if is_cli_provider(provider):
            raise RuntimeError("--api-style is only supported for openai_compatible HTTP profiles.")
        style = args.api_style.strip().lower()
        if style not in VALID_API_STYLES:
            raise RuntimeError(f"Invalid --api-style '{args.api_style}'. Allowed: {', '.join(VALID_API_STYLES)}")
        candidate["api_style"] = style

    if args.max_tokens_param is not None:
        if is_cli_provider(provider):
            raise RuntimeError("--max-tokens-param is only supported for openai_compatible HTTP profiles.")
        param = args.max_tokens_param.strip().lower()
        if param not in VALID_MAX_TOKENS_PARAMS:
            raise RuntimeError(
                f"Invalid --max-tokens-param '{args.max_tokens_param}'. Allowed: {', '.join(VALID_MAX_TOKENS_PARAMS)}"
            )
        candidate["max_tokens_param"] = param

    if args.cli_binary is not None:
        if not is_cli_provider(provider):
            raise RuntimeError("--cli-binary is only supported for subscription CLI profiles.")
        candidate["cli_binary"] = args.cli_binary.strip()

    if args.reasoning_effort is not None:
        validated_effort = _validate_reasoning_effort_for_provider(provider, candidate, args.reasoning_effort)
        _apply_reasoning_effort_to_extra_body(extra_body, validated_effort)

    verification = None
    if args.verify:
        res = call_reviewer_api(
            prof_name,
            candidate,
            system_prompt="Reply concisely with exact text: OK",
            user_prompt="Configuration verification check. Reply with OK.",
            max_tokens_override=16,
        )
        reply_clean = res["raw_text"].strip()[:80]
        verification = {
            "ok": True,
            "transport_ok": True,
            "response_received": bool(reply_clean),
            "expected_reply_matched": reply_clean == "OK",
            "provider": res.get("provider", provider),
            "latency_sec": res["latency_sec"],
            "reply": reply_clean,
            "usage": res["usage"],
        }

    # Reload latest config under lock and merge ONLY the target profile to preserve concurrent updates to other keys/profiles
    with _config_lock():
        latest_cfg = load_config()
        latest_profiles = latest_cfg.get("profiles") or {}
        if prof_name not in latest_profiles:
            raise RuntimeError(f"Profile '{prof_name}' was removed concurrently during configure-model.")
        if latest_profiles[prof_name] != prof:
            raise RuntimeError(
                f"Profile '{prof_name}' was modified concurrently during configure-model. Re-run to apply safely."
            )
        latest_profiles[prof_name] = candidate
        latest_cfg["profiles"] = latest_profiles
        save_json(CONFIG_PATH, latest_cfg)

    return {
        "ok": True,
        "profile": prof_name,
        "provider": provider,
        "previous": previous,
        "current": {
            "model": candidate.get("model"),
            "display_name": candidate.get("display_name"),
            "reasoning_effort": _get_effective_reasoning_effort(candidate),
            "api_style": candidate.get("api_style") if not is_cli_provider(provider) else None,
            "max_tokens_param": candidate.get("max_tokens_param") if not is_cli_provider(provider) else None,
            "cli_binary": candidate.get("cli_binary") if is_cli_provider(provider) else None,
        },
        "verified": bool(args.verify),
        "verification": verification,
    }


def cmd_toggle_transcript(args: argparse.Namespace) -> dict[str, Any]:
    with _config_lock():
        cfg = load_config()
        enabled = args.state == "on"
        cfg["save_transcript"] = enabled
        save_json(CONFIG_PATH, cfg)
    return {"ok": True, "save_transcript": enabled}


def cmd_set_strictness(args: argparse.Namespace) -> dict[str, Any]:
    requested = args.level.strip() if isinstance(args.level, str) else args.level
    level = _resolve_review_strictness(args.level, "--level")
    with _config_lock():
        cfg = load_config()
        previous = _resolve_review_strictness(cfg.get("review_strictness"))
        cfg["review_strictness"] = level
        save_json(CONFIG_PATH, cfg)
        effective_max_rounds, max_rounds_source = _resolve_effective_max_rounds(
            None, cfg.get("max_rounds"), level
        )
    return {
        "ok": True,
        "previous": previous,
        "requested": requested,
        "review_strictness": level,
        "review_strictness_label": REVIEW_STRICTNESS_PROFILES[level]["label"],
        "effective_max_rounds": effective_max_rounds,
        "max_rounds_source": max_rounds_source,
    }


def cmd_test_connection(args: argparse.Namespace) -> dict[str, Any]:
    cfg = load_config()
    prof_name, prof = resolve_profile(cfg, args.profile)
    provider = resolve_provider(prof)
    res = call_reviewer_api(
        prof_name,
        prof,
        system_prompt="Reply concisely with exact text: OK",
        user_prompt="Connection health check. Reply with OK.",
        max_tokens_override=16,
    )
    reply_clean = res["raw_text"].strip()[:80]
    return {
        "ok": True,
        "transport_ok": True,
        "response_received": bool(reply_clean),
        "expected_reply_matched": reply_clean == "OK",
        "profile": prof_name,
        "provider": res.get("provider", provider),
        "api_style": res.get("api_style"),
        "model": res["model"],
        "display_name": res["display_name"],
        "latency_sec": res["latency_sec"],
        "reply": reply_clean,
        "usage": res["usage"],
    }


DMR_EXCLUSIVE_LOCK_MAGIC = "dmr-exclusive-lock=1"


@contextmanager
def _exclusive_lock(lock_path: Path, resource_label: str) -> Iterator[None]:
    """Owner-verified exclusive lockfile: never steals active locks and verifies token ownership before unlink."""
    lock_path.parent.mkdir(parents=True, exist_ok=True)
    token = secrets.token_hex(12)
    payload = f"{DMR_EXCLUSIVE_LOCK_MAGIC}\ntoken={token}\npid={os.getpid()}\nstarted={now_iso()}\n"
    try:
        fd = os.open(str(lock_path), os.O_CREAT | os.O_EXCL | os.O_WRONLY)
    except FileExistsError as exc:
        raise RuntimeError(
            f"{resource_label} is currently locked by another active operation ({lock_path.name}). "
            "Wait for it to finish (or run recover-session if the owner process crashed) before retrying."
        ) from exc
    try:
        os.write(fd, payload.encode("utf-8"))
        os.close(fd)
        fd = -1
        yield
    finally:
        if fd >= 0:
            try:
                os.close(fd)
            except OSError:
                pass
        try:
            current = lock_path.read_text(encoding="utf-8", errors="replace")
            if current.startswith(f"{DMR_EXCLUSIVE_LOCK_MAGIC}\n") and f"token={token}\n" in current:
                lock_path.unlink(missing_ok=True)
        except OSError:
            pass


@contextmanager
def _session_lock(state_file: Path) -> Iterator[None]:
    lock_path = state_file.with_name(f"{state_file.name}.lock")
    with _exclusive_lock(lock_path, f"Session '{state_file.name}'"):
        yield


@contextmanager
def _config_lock() -> Iterator[None]:
    lock_path = CONFIG_PATH.with_name(f"{CONFIG_PATH.name}.lock")
    with _exclusive_lock(lock_path, f"Config '{CONFIG_PATH.name}'"):
        yield


@contextmanager
def _repo_git_lock(git_dir: Path) -> Iterator[None]:
    lock_path = git_dir / "dual-model-review.git.lock"
    with _exclusive_lock(lock_path, f"Git worktree '{git_dir}'"):
        yield


def _load_and_validate_session(
    state_file: Path,
    *,
    expected_mode: str | None = None,
    allow_finalized: bool = False,
    allow_cleanup_pending: bool = False,
) -> dict[str, Any]:
    session = load_json(state_file)
    if not isinstance(session, dict):
        raise RuntimeError(f"Invalid session state file: {state_file}")
    mode = session.get("mode")
    if mode not in {"code", "doc"}:
        raise RuntimeError(f"Invalid session mode '{mode}' in {state_file}.")
    if expected_mode is not None and mode != expected_mode:
        raise RuntimeError(
            f"Session '{session.get('session_id', state_file.name)}' is in '{mode}' mode and cannot run '{expected_mode}' operations."
        )
    if session.get("finalized") and not allow_finalized:
        raise RuntimeError(
            f"Session '{session.get('session_id', state_file.name)}' is already finalized (outcome={session.get('final_outcome')})."
        )
    if session.get("cleanup_pending") and not allow_cleanup_pending:
        raise RuntimeError(
            f"Session '{session.get('session_id', state_file.name)}' is awaiting Git cleanup retry (cleanup_pending=true). "
            "Resolve Git branch/history and re-run finalize-session (or pass --keep-commits)."
        )
    return session


def _verify_git_worktree_identity(repo: Path, session: dict[str, Any]) -> Path:
    gd = find_git_dir(repo)
    if gd is None:
        raise RuntimeError(f"Target repository '{repo}' is no longer a valid Git worktree.")
    expected_gd = session.get("git_dir")
    if expected_gd and str(gd) != str(Path(expected_gd).resolve()):
        raise RuntimeError(
            f"Git worktree identity mismatch (expected '{expected_gd}', got '{gd}'). Refusing Git operation."
        )
    return gd


class _GitIndexBusyError(RuntimeError):
    """Raised when native Git `<git_dir>/index.lock` is already held by an external Git process."""


DMR_INDEX_LOCK_MAGIC = "dmr-index-lock=1"


def _check_pid_state(pid: int) -> str:
    """Return 'alive', 'dead', or 'unknown' for a local OS PID (fail-safe: only explicit non-existence/exit is 'dead')."""
    if not isinstance(pid, int) or pid <= 0:
        return "unknown"
    if os.name == "nt":
        try:
            import ctypes
            from ctypes import wintypes

            PROCESS_QUERY_LIMITED_INFORMATION = 0x1000
            STILL_ACTIVE = 259
            ERROR_ACCESS_DENIED = 5
            ERROR_INVALID_PARAMETER = 87

            k32 = ctypes.WinDLL("kernel32", use_last_error=True)
            k32.OpenProcess.argtypes = [wintypes.DWORD, wintypes.BOOL, wintypes.DWORD]
            k32.OpenProcess.restype = wintypes.HANDLE
            k32.GetExitCodeProcess.argtypes = [wintypes.HANDLE, ctypes.POINTER(wintypes.DWORD)]
            k32.GetExitCodeProcess.restype = wintypes.BOOL
            k32.CloseHandle.argtypes = [wintypes.HANDLE]
            k32.CloseHandle.restype = wintypes.BOOL

            handle = k32.OpenProcess(PROCESS_QUERY_LIMITED_INFORMATION, False, pid)
            if not handle:
                err = ctypes.get_last_error()
                if err == ERROR_INVALID_PARAMETER:
                    return "dead"
                if err == ERROR_ACCESS_DENIED:
                    return "alive"
                return "unknown"
            try:
                exit_code = wintypes.DWORD(0)
                if not k32.GetExitCodeProcess(handle, ctypes.byref(exit_code)):
                    return "unknown"
                return "alive" if int(exit_code.value) == STILL_ACTIVE else "dead"
            finally:
                k32.CloseHandle(handle)
        except Exception:
            return "unknown"
    try:
        os.kill(pid, 0)
        return "alive"
    except ProcessLookupError:
        return "dead"
    except PermissionError:
        return "alive"
    except OSError:
        return "unknown"


def _is_pid_alive(pid: int) -> bool:
    """Fail-safe helper: returns True unless OS explicitly confirms PID is dead."""
    return _check_pid_state(pid) != "dead"


def _inspect_owned_lock(lock_path: Path, expected_magic: str, *, external_status: str = "external_lock") -> dict[str, Any]:
    """Inspect a lockfile's ownership and owner PID state without ever mutating active, unknown, or external locks."""
    if not lock_path.exists():
        return {"status": "none", "path": str(lock_path)}
    try:
        raw = lock_path.read_text(encoding="utf-8", errors="replace")
    except OSError as exc:
        return {"status": "unreadable", "path": str(lock_path), "error": str(exc)}
    lines = [ln.strip() for ln in raw.splitlines() if ln.strip()]
    if not lines or lines[0] != expected_magic:
        return {"status": external_status, "path": str(lock_path)}
    meta: dict[str, str] = {}
    for ln in lines[1:]:
        if "=" in ln:
            k, v = ln.split("=", 1)
            meta[k.strip()] = v.strip()
    pid = int(meta["pid"]) if meta.get("pid", "").isdigit() else -1
    pid_state = _check_pid_state(pid) if pid > 0 else "unknown"
    if pid_state == "dead":
        status = "owned_orphaned"
    elif pid_state == "alive":
        status = "owned_active"
    else:
        status = "owned_unknown"
    return {
        "status": status,
        "path": str(lock_path),
        "token": meta.get("token"),
        "pid": pid,
        "pid_state": pid_state,
        "session_id": meta.get("session_id"),
        "started": meta.get("started"),
    }


def _clear_orphaned_owned_lock(lock_path: Path, expected_magic: str) -> bool:
    """Remove `lock_path` ONLY when re-verified as owned_orphaned (matching magic + confirmed dead PID + same token)."""
    info = _inspect_owned_lock(lock_path, expected_magic)
    if info.get("status") != "owned_orphaned":
        return False
    token = info.get("token")
    if not token:
        return False
    recheck = _inspect_owned_lock(lock_path, expected_magic)
    if recheck.get("status") == "owned_orphaned" and recheck.get("token") == token:
        try:
            lock_path.unlink(missing_ok=True)
            return True
        except OSError:
            return False
    return False


def _inspect_git_index_lock(git_dir: Path) -> dict[str, Any]:
    """Inspect `<git_dir>/index.lock` ownership without ever mutating external Git locks."""
    return _inspect_owned_lock(git_dir / "index.lock", DMR_INDEX_LOCK_MAGIC, external_status="external_git_lock")


@contextmanager
def _git_index_lock(git_dir: Path, *, session_id: str | None = None) -> Iterator[Path]:
    """Coordinate directly with Git's native `<git_dir>/index.lock` via O_CREAT|O_EXCL with owner metadata."""
    lock_path = git_dir / "index.lock"
    token = secrets.token_hex(12)
    payload = (
        f"{DMR_INDEX_LOCK_MAGIC}\n"
        f"token={token}\n"
        f"pid={os.getpid()}\n"
        f"session_id={session_id or ''}\n"
        f"started={now_iso()}\n"
    ).encode("utf-8")
    try:
        fd = os.open(str(lock_path), os.O_CREAT | os.O_EXCL | os.O_WRONLY)
    except FileExistsError as exc:
        raise _GitIndexBusyError(f"Git real index is currently locked ({lock_path}).") from exc
    try:
        os.write(fd, payload)
        os.close(fd)
        fd = -1
        yield lock_path
    finally:
        if fd >= 0:
            try:
                os.close(fd)
            except OSError:
                pass
        try:
            current = lock_path.read_text(encoding="utf-8", errors="replace")
            if current.startswith(f"{DMR_INDEX_LOCK_MAGIC}\n") and f"token={token}\n" in current:
                lock_path.unlink(missing_ok=True)
        except OSError:
            pass


def _hash_real_index(git_dir: Path) -> str:
    """Return a SHA-256 digest of the real Git index file (or 'MISSING' if absent in an unborn repo)."""
    idx_path = git_dir / "index"
    if not idx_path.exists():
        return "MISSING"
    return hashlib.sha256(idx_path.read_bytes()).hexdigest()


def _get_all_real_index_staged_files(repo: Path, base_commit: str | None) -> list[str]:
    """Return ALL staged entries in the real Git index without excluding protected or ignored paths."""
    if base_commit is not None:
        proc = run_git_bytes(
            repo,
            ["diff", "--no-ext-diff", "--no-textconv", "--ignore-submodules=none", "--cached", "--no-renames", "--name-only", "-z", base_commit],
            check=True,
        )
    else:
        proc = run_git_bytes(repo, ["ls-files", "--cached", "-z"], check=True)
    return _decode_git_nul_paths(proc.stdout)


def _capture_locked_real_index_state(
    repo: Path,
    git_dir: Path,
    base_commit: str | None,
    *,
    session_id: str | None = None,
) -> tuple[list[str], str]:
    """Atomically capture (staged_files, index_sha256) from the EXACT same real index under Git's native index.lock."""
    with _git_index_lock(git_dir, session_id=session_id):
        idx_before = _hash_real_index(git_dir)
        staged = _get_all_real_index_staged_files(repo, base_commit)
        idx_after = _hash_real_index(git_dir)
        if idx_before != idx_after:
            raise RuntimeError("Real Git index changed concurrently during pre-commit inspection.")
        return staged, idx_before


def _sync_real_index_safely(
    repo: Path,
    git_dir: Path,
    session: dict[str, Any],
    state_file: Path,
) -> tuple[bool, str]:
    """Sync the real Git index to HEAD atomically under Git's native `index.lock` ONLY when unmodified.

    Builds the target index in a temporary file, acquires `<git_dir>/index.lock` (blocking concurrent native Git),
    re-verifies `pre_index_sha256`, fsyncs, and atomically replaces `<git_dir>/index`.
    """
    pending = session.get("pending_op")
    if not isinstance(pending, dict):
        return False, "no_pending_op"
    if pending.get("index_synced"):
        return True, "already_synced"
    if pending.get("had_preserved_dirty_index"):
        pending["index_synced"] = True
        pending["index_sync_skipped_reason"] = "preserved_dirty_index"
        save_json(state_file, session)
        return False, "preserved_dirty_index"
    expected_idx_hash = pending.get("pre_index_sha256")
    if not isinstance(expected_idx_hash, str):
        pending["index_synced"] = True
        pending["index_sync_skipped_reason"] = "missing_pre_index_hash"
        save_json(state_file, session)
        return False, "missing_pre_index_hash"

    # Build the target index from the VERIFIED stage-commit SHA/tree (never mutable HEAD) into a temp file inside git_dir
    target_tree_ref = pending.get("new_sha") or pending.get("expected_tree") or "HEAD"
    expected_branch = pending.get("branch_ref")
    expected_head = pending.get("new_sha")
    tmp_idx = git_dir / f".dmr-index-sync-{secrets.token_hex(6)}.tmp"
    try:
        git_env = _safe_git_env()
        git_env["GIT_INDEX_FILE"] = str(tmp_idx)
        _run_git_with_env(repo, ["read-tree", str(target_tree_ref)], git_env, check=True)
        with tmp_idx.open("r+b") as f:
            try:
                os.fsync(f.fileno())
            except OSError as sync_exc:
                if sync_exc.errno not in _FSYNC_IGNORABLE_ERRNOS:
                    raise

        try:
            with _git_index_lock(git_dir, session_id=session.get("session_id")):
                cur_idx_hash = _hash_real_index(git_dir)
                if cur_idx_hash != expected_idx_hash:
                    pending["index_synced"] = True
                    pending["index_sync_skipped_reason"] = "external_index_modified"
                    save_json(state_file, session)
                    return False, "external_index_modified"
                cur_head, cur_unborn, cur_branch = get_git_head_state(repo)
                if (expected_branch is not None and cur_branch != expected_branch) or (
                    expected_head is not None and (cur_unborn or cur_head != expected_head)
                ):
                    pending["index_synced"] = True
                    pending["index_sync_skipped_reason"] = "head_moved_concurrently"
                    save_json(state_file, session)
                    return False, "head_moved_concurrently"
                os.replace(tmp_idx, git_dir / "index")
        except _GitIndexBusyError:
            pending["index_synced"] = True
            pending["index_sync_skipped_reason"] = "index_locked_externally"
            save_json(state_file, session)
            return False, "index_locked_externally"
    finally:
        tmp_idx.unlink(missing_ok=True)

    pending["index_synced"] = True
    pending["index_sync_skipped_reason"] = None
    save_json(state_file, session)
    return True, "synced"


def _reconcile_pending_op(repo: Path, git_dir: Path, session: dict[str, Any], state_file: Path) -> str:
    """Reconcile any interrupted pending_op deterministically under (session_lock, repo_git_lock).

    Returns one of: 'no_change', 'cleared', 'commit_recovered', 'finalized_recovered'.
    """
    pending = session.get("pending_op")
    if not isinstance(pending, dict):
        return "no_change"
    if pending.get("ambiguous"):
        raise RuntimeError(
            f"Pending operation '{pending.get('op')}' is marked ambiguous ({pending.get('ambiguous_reason', 'concurrent Git conflict')}). "
            "Inspect `git status` and `git log` manually before continuing."
        )

    expected_gd = pending.get("git_dir") or session.get("git_dir")
    if expected_gd and str(git_dir) != str(Path(expected_gd).resolve()):
        raise RuntimeError(
            f"Pending operation worktree mismatch (expected '{expected_gd}', got '{git_dir}'). "
            "Restore the original worktree before retrying."
        )

    op_type = pending.get("op")
    cur_head, cur_unborn, cur_branch = get_git_head_state(repo)
    expected_branch = pending.get("branch_ref") if "branch_ref" in pending else session.get("initial_branch_ref")
    if cur_branch != expected_branch:
        raise RuntimeError(
            f"Interrupted '{op_type}' cannot be reconciled on branch '{cur_branch}' "
            f"(expected '{expected_branch}'). Switch back to the original branch before retrying."
        )

    if op_type == "stage_commit":
        prev_head = pending.get("prev_head")
        expected_tree = pending.get("expected_tree")
        expected_msg = pending.get("message")
        expected_new_sha = pending.get("new_sha")
        if cur_head == prev_head:
            # Commit never moved HEAD on the verified branch; safe to clear interrupted intent
            session["pending_op"] = None
            session["state_version"] = int(session.get("state_version", 1)) + 1
            save_json(state_file, session)
            return "cleared"
        if not cur_unborn and cur_head:
            tree_sha = run_git(repo, ["rev-parse", "--verify", f"{cur_head}^{{tree}}"], check=True).stdout.strip()
            full_msg = run_git(repo, ["log", "-1", "--format=%B", cur_head], check=True).stdout.strip()
            parents_line = run_git(repo, ["rev-list", "--parents", "-n", "1", cur_head], check=True).stdout.strip().split()
            actual_parents = parents_line[1:]
            expected_parents = [prev_head] if prev_head else []
            sha_matches = (cur_head == expected_new_sha) if expected_new_sha else (full_msg == str(expected_msg or "").strip())
            if sha_matches and tree_sha == expected_tree and actual_parents == expected_parents:
                synced, sync_reason = _sync_real_index_safely(repo, git_dir, session, state_file)
                session["current_base_commit"] = cur_head
                session["pending_op"] = None
                session["state_version"] = int(session.get("state_version", 1)) + 1
                if not any(c.get("sha") == cur_head for c in (session.get("stage_commits") or [])):
                    commit_entry: dict[str, Any] = {
                        "stage": pending.get("stage"),
                        "sha": cur_head,
                        "tree_sha": tree_sha,
                        "message": expected_msg,
                        "timestamp": now_iso(),
                        "snapshot_fingerprint": pending.get("snapshot_fingerprint"),
                        "recovered": True,
                    }
                    if not synced:
                        commit_entry["index_sync_skipped"] = True
                        commit_entry["index_sync_reason"] = sync_reason
                    session.setdefault("stage_commits", []).append(commit_entry)
                save_json(state_file, session)
                return "commit_recovered"
        raise RuntimeError(
            "Interrupted stage_commit left repository in an ambiguous Git state. "
            "Inspect `git status` and `git log` manually before continuing."
        )
    if op_type == "finalize_soft_reset":
        target_base = pending.get("target_base")
        from_head = pending.get("from_head")
        if cur_head == from_head:
            session["pending_op"] = None
            session["state_version"] = int(session.get("state_version", 1)) + 1
            save_json(state_file, session)
            return "cleared"
        if cur_head == target_base:
            outcome = str(pending.get("outcome") or "completed")
            keep_commits = bool(pending.get("keep_commits", False))
            human_resolved = bool(pending.get("human_decision_resolved", False))
            git_summary = f"已恢复并确认先前执行的原子引用回退至 `{target_base[:12]}` 已完成。"
            session["pending_op"] = None
            session["finalized"] = True
            session["final_outcome"] = outcome
            session["final_keep_commits"] = keep_commits
            session["final_human_decision_resolved"] = human_resolved
            session["cleanup_pending"] = False
            session["git_action"] = "soft_reset_to_initial_base"
            session["git_summary"] = git_summary
            session["finalized_at"] = now_iso()
            session["state_version"] = int(session.get("state_version", 1)) + 1
            _queue_transcript_event(
                session,
                "final",
                _render_final_summary_transcript_lines(session, outcome, git_summary),
            )
            save_json(state_file, session)
            _flush_pending_transcript_events(session, state_file)
            return "finalized_recovered"
        raise RuntimeError(
            "Interrupted finalize_soft_reset left repository in an ambiguous Git state. "
            "Inspect `git status` and `git log` manually before continuing."
        )
    raise RuntimeError(f"Unknown pending_op '{op_type}' in session state; manual inspection required.")


def cmd_init_session(args: argparse.Namespace) -> dict[str, Any]:
    cfg = load_config()
    prof_name, prof = resolve_profile(cfg, args.profile)
    repo = Path(args.repo).resolve()
    if not repo.exists() or not repo.is_dir():
        raise RuntimeError(f"Target project directory does not exist or is not a directory: {repo}")

    review_strictness = _resolve_session_strictness(
        getattr(args, "strictness", None),
        cfg.get("review_strictness"),
    )
    max_rounds, max_rounds_source = _resolve_effective_max_rounds(
        args.max_rounds,
        cfg.get("max_rounds"),
        review_strictness,
    )

    git_root = find_git_toplevel(repo)
    effective_root = git_root or repo
    transcript_dir_name = cfg.get("transcript_dir_name", ".dual-model-review")
    exclude_info = ensure_local_exclude(effective_root, transcript_dir_name)

    save_transcript = _require_strict_bool(cfg.get("save_transcript", True), "save_transcript")
    if args.no_transcript:
        save_transcript = False
    elif args.with_transcript:
        save_transcript = True

    # Perform all read-only Git checks BEFORE allocating the state file so failures never leave empty files
    initial_base: str | None = None
    initial_is_unborn = False
    initial_branch_ref: str | None = None
    initial_git_dir: str | None = None
    started_dirty = False
    has_initial_staged_changes = False
    initial_staged_files: list[str] = []

    if exclude_info["is_git_repo"]:
        initial_base, initial_is_unborn, initial_branch_ref = get_git_head_state(effective_root)
        gd = find_git_dir(effective_root)
        initial_git_dir = str(gd) if gd else None
        st = run_git(
            effective_root,
            ["status", "--porcelain", "--", ".", f":(exclude){transcript_dir_name}"],
            check=True,
        )
        started_dirty = bool(st.stdout.strip())
        initial_staged_files = _get_all_real_index_staged_files(effective_root, initial_base)
        has_initial_staged_changes = bool(initial_staged_files)

    review_dir = effective_root / transcript_dir_name
    state_dir = review_dir / STATE_SUBDIR
    state_dir.mkdir(parents=True, exist_ok=True)

    session_id = ""
    state_file: Path | None = None
    for _ in range(16):
        cand_id = f"{now_compact()}-{args.mode}-{slugify(args.title)}-{secrets.token_hex(3)}"
        cand_state = state_dir / f"{cand_id}.json"
        try:
            fd = os.open(str(cand_state), os.O_CREAT | os.O_EXCL | os.O_WRONLY)
            os.close(fd)
            session_id = cand_id
            state_file = cand_state
            break
        except FileExistsError:
            continue
    if state_file is None:
        raise RuntimeError("Could not allocate a unique session state file after multiple attempts.")
    transcript_path = review_dir / f"{session_id}.md"

    session = {
        "session_id": session_id,
        "state_version": 1,
        "mode": args.mode,
        "title": args.title,
        "created_at": now_iso(),
        "repo_root": str(effective_root),
        "is_git_repo": exclude_info["is_git_repo"],
        "git_dir": initial_git_dir,
        "exclude_path": exclude_info["exclude_path"],
        "transcript_dir_name": transcript_dir_name,
        "save_transcript": save_transcript,
        "transcript_path": str(transcript_path),
        "state_file": str(state_file),
        "active_profile": prof_name,
        "reviewer_display_name": prof.get("display_name") or prof.get("model") or prof_name,
        "review_strictness": review_strictness,
        "max_rounds": max_rounds,
        "max_rounds_source": max_rounds_source,
        "initial_base_commit": initial_base,
        "initial_is_unborn": initial_is_unborn,
        "initial_branch_ref": initial_branch_ref,
        "current_base_commit": initial_base,
        "started_dirty": started_dirty,
        "has_initial_staged_changes": has_initial_staged_changes,
        "initial_staged_files": initial_staged_files,
        "pending_op": None,
        "in_flight_op": None,
        "abandoned_ops": [],
        "backend_calls": [],
        "usage_recorded_ops": [],
        "cleanup_pending": False,
        "cleanup_attempts": [],
        "transcript_events_written": [],
        "pending_transcript_events": [],
        "transcript_warnings": [],
        "stage_commits": [],
        "rounds": [],
        "token_totals": {
            "input_tokens": 0,
            "output_tokens": 0,
            "reasoning_tokens": 0,
            "total_tokens": 0,
        },
        "finalized": False,
    }
    try:
        save_json(state_file, session)
    except Exception:
        state_file.unlink(missing_ok=True)
        raise
    transcript_warning = init_transcript_file(session)
    if transcript_warning:
        session["transcript_warnings"].append(transcript_warning)
        save_json(state_file, session)

    res: dict[str, Any] = {
        "session_id": session_id,
        "mode": args.mode,
        "state_file": str(state_file),
        "transcript_enabled": save_transcript,
        "transcript_path": str(transcript_path) if save_transcript else None,
        "is_git_repo": exclude_info["is_git_repo"],
        "exclude_updated": exclude_info["exclude_updated"],
        "initial_base_commit": initial_base,
        "initial_is_unborn": initial_is_unborn,
        "initial_branch_ref": initial_branch_ref,
        "started_dirty": started_dirty,
        "has_initial_staged_changes": has_initial_staged_changes,
        "active_profile": prof_name,
        "review_strictness": session["review_strictness"],
        "review_strictness_label": REVIEW_STRICTNESS_PROFILES[session["review_strictness"]]["label"],
        "max_rounds": session["max_rounds"],
        "max_rounds_source": session["max_rounds_source"],
    }
    if transcript_warning:
        res["transcript_warning"] = transcript_warning
    return res


def _accumulate_tokens(session: dict[str, Any], usage: dict[str, int]) -> None:
    totals = session.setdefault(
        "token_totals",
        {"input_tokens": 0, "output_tokens": 0, "reasoning_tokens": 0, "total_tokens": 0},
    )
    for key in ("input_tokens", "output_tokens", "reasoning_tokens", "total_tokens"):
        totals[key] = _safe_nonneg_int(totals.get(key, 0)) + _safe_nonneg_int(usage.get(key, 0))


VALID_CODE_REVIEW_AXES = frozenset({"spec_compliance", "code_quality", "security", "performance", "testing"})
ALLOWED_CODE_REVIEW_TOP_KEYS = frozenset({"verdict", "summary", "spec_compliance", "issues", "rebuttal_resolutions"})
ALLOWED_DOC_REVIEW_TOP_KEYS = frozenset({"verdict", "summary", "objective_defects", "direction_tradeoffs", "rebuttal_resolutions"})


def _reject_transcript_dir_input(file_path: str | None, session: dict[str, Any], arg_name: str) -> None:
    """Block feeding human-only audit transcripts or session state files into LLM review prompts."""
    if not file_path:
        return
    p = Path(file_path)
    candidates = [p.resolve(strict=False)]
    try:
        candidates.append(p.resolve(strict=True))
    except OSError:
        pass
    transcript_dir_name = _normalize_rel_path(str(session.get("transcript_dir_name") or ".dual-model-review"))
    review_dir = (Path(session["repo_root"]) / transcript_dir_name).resolve(strict=False)
    blocked_files = {
        Path(str(session.get("transcript_path") or "")).resolve(strict=False),
        Path(str(session.get("state_file") or "")).resolve(strict=False),
    }
    blocked_dir_names = {transcript_dir_name, ".dual-model-review"}
    for cand in candidates:
        if cand in blocked_files:
            raise RuntimeError(
                f"Refused {arg_name}: '{file_path}' points to a human-only audit transcript or session state file "
                "and must never be fed into LLM context."
            )
        try:
            cand.relative_to(review_dir)
            raise RuntimeError(
                f"Refused {arg_name}: '{file_path}' is inside the human-only audit directory '{review_dir}' "
                "and must never be fed into LLM context."
            )
        except ValueError:
            pass
        if any(part in blocked_dir_names for part in cand.parts):
            raise RuntimeError(
                f"Refused {arg_name}: '{file_path}' is inside a human-only audit directory ({transcript_dir_name}) "
                "and must never be fed into LLM context."
            )


def _validate_rebuttal_resolutions(parsed: dict[str, Any]) -> None:
    if "rebuttal_resolutions" not in parsed or not isinstance(parsed["rebuttal_resolutions"], list):
        raise RuntimeError("Invalid review JSON: 'rebuttal_resolutions' must be a list (use [] if none).")
    rebuttals = parsed["rebuttal_resolutions"]
    seen_ids: set[str] = set()
    for idx, rb in enumerate(rebuttals):
        if not isinstance(rb, dict):
            raise RuntimeError(f"Invalid review JSON: rebuttal_resolutions[{idx}] must be an object.")
        issue_id = rb.get("issue_id")
        if not isinstance(issue_id, str) or not issue_id.strip():
            raise RuntimeError(f"Invalid review JSON: rebuttal_resolutions[{idx}].issue_id must be a non-empty string.")
        norm_id = issue_id.strip()
        if norm_id in seen_ids:
            raise RuntimeError(f"Invalid review JSON: duplicate rebuttal_resolutions issue_id '{norm_id}'.")
        seen_ids.add(norm_id)
        rb["issue_id"] = norm_id
        status = str(rb.get("status") or "").strip().lower()
        if status not in {"accepted_withdrawal", "maintained"}:
            raise RuntimeError(
                f"Invalid review JSON: rebuttal_resolutions[{idx}].status must be 'accepted_withdrawal' or 'maintained'."
            )
        reason = rb.get("reason")
        if not isinstance(reason, str) or not reason.strip():
            raise RuntimeError(f"Invalid review JSON: rebuttal_resolutions[{idx}].reason must be a non-empty string.")
        rb["status"] = status


def _validate_code_review_schema(parsed: dict[str, Any]) -> None:
    if not isinstance(parsed, dict):
        raise RuntimeError("Invalid code review JSON: top-level value must be an object.")
    unexpected = sorted(set(parsed.keys()) - ALLOWED_CODE_REVIEW_TOP_KEYS)
    if unexpected:
        raise RuntimeError(
            f"Invalid code review JSON: unexpected top-level field(s) {unexpected} "
            "(cross-mode fields like objective_defects/direction_tradeoffs are forbidden in code mode)."
        )
    verdict = parsed.get("verdict")
    if not isinstance(verdict, str) or verdict not in {"approve", "request_changes"}:
        raise RuntimeError(
            "Invalid code review JSON: missing or invalid 'verdict' (expected 'approve' or 'request_changes')."
        )
    summary = parsed.get("summary")
    if not isinstance(summary, str) or not summary.strip():
        raise RuntimeError("Invalid code review JSON: missing non-empty 'summary'.")
    spec = parsed.get("spec_compliance")
    if not isinstance(spec, dict) or not isinstance(spec.get("passed"), bool):
        raise RuntimeError("Invalid code review JSON: 'spec_compliance.passed' must be a boolean.")
    if "gaps" not in spec or not isinstance(spec["gaps"], list) or not all(isinstance(g, str) and g.strip() for g in spec["gaps"]):
        raise RuntimeError("Invalid code review JSON: 'spec_compliance.gaps' must be a list of non-empty strings.")
    if spec["passed"] and spec["gaps"]:
        raise RuntimeError("Invalid code review JSON: 'spec_compliance.passed' is true but 'gaps' is non-empty.")
    if not spec["passed"] and not spec["gaps"]:
        raise RuntimeError("Invalid code review JSON: 'spec_compliance.passed' is false but 'gaps' is empty.")
    issues = parsed.get("issues")
    if not isinstance(issues, list):
        raise RuntimeError("Invalid code review JSON: missing required list 'issues'.")
    seen_ids: set[str] = set()
    for idx, item in enumerate(issues):
        if not isinstance(item, dict):
            raise RuntimeError(f"Invalid code review JSON: issues[{idx}] must be an object.")
        for req_str in ("id", "file", "line", "title", "description", "suggested_fix"):
            val = item.get(req_str)
            if not isinstance(val, str) or not val.strip():
                raise RuntimeError(f"Invalid code review JSON: issues[{idx}].{req_str} must be a non-empty string.")
        norm_id = item["id"].strip()
        if norm_id in seen_ids:
            raise RuntimeError(f"Invalid code review JSON: duplicate issue id '{norm_id}'.")
        seen_ids.add(norm_id)
        item["id"] = norm_id
        axis = str(item.get("axis") or "").strip().lower()
        if axis not in VALID_CODE_REVIEW_AXES:
            raise RuntimeError(
                f"Invalid code review JSON: issues[{idx}].axis must be one of {', '.join(sorted(VALID_CODE_REVIEW_AXES))}."
            )
        item["axis"] = axis
        sev = str(item.get("severity") or "").strip().upper()
        if sev not in {"P0", "P1", "P2"}:
            raise RuntimeError(f"Invalid code review JSON: issues[{idx}].severity must be P0, P1, or P2.")
        item["severity"] = sev
    _validate_rebuttal_resolutions(parsed)


def _validate_doc_review_schema(parsed: dict[str, Any]) -> None:
    if not isinstance(parsed, dict):
        raise RuntimeError("Invalid document review JSON: top-level value must be an object.")
    unexpected = sorted(set(parsed.keys()) - ALLOWED_DOC_REVIEW_TOP_KEYS)
    if unexpected:
        raise RuntimeError(
            f"Invalid document review JSON: unexpected top-level field(s) {unexpected} "
            "(cross-mode fields like issues/spec_compliance are forbidden in doc mode)."
        )
    verdict = parsed.get("verdict")
    if not isinstance(verdict, str) or verdict not in {"approve", "request_changes", "needs_human_decision"}:
        raise RuntimeError(
            "Invalid document review JSON: missing or invalid 'verdict' (expected 'approve', 'request_changes', or 'needs_human_decision')."
        )
    summary = parsed.get("summary")
    if not isinstance(summary, str) or not summary.strip():
        raise RuntimeError("Invalid document review JSON: missing non-empty 'summary'.")
    defects = parsed.get("objective_defects")
    if not isinstance(defects, list):
        raise RuntimeError("Invalid document review JSON: missing required list 'objective_defects'.")
    seen_ids: set[str] = set()
    for idx, item in enumerate(defects):
        if not isinstance(item, dict):
            raise RuntimeError(f"Invalid document review JSON: objective_defects[{idx}] must be an object.")
        for req_str in ("id", "section", "title", "description", "suggested_fix"):
            val = item.get(req_str)
            if not isinstance(val, str) or not val.strip():
                raise RuntimeError(
                    f"Invalid document review JSON: objective_defects[{idx}].{req_str} must be a non-empty string."
                )
        norm_id = item["id"].strip()
        if norm_id in seen_ids:
            raise RuntimeError(f"Invalid document review JSON: duplicate id '{norm_id}'.")
        seen_ids.add(norm_id)
        item["id"] = norm_id
        sev = str(item.get("severity") or "").strip().upper()
        if sev not in {"P0", "P1", "P2"}:
            raise RuntimeError(f"Invalid document review JSON: objective_defects[{idx}].severity must be P0, P1, or P2.")
        item["severity"] = sev
    tradeoffs = parsed.get("direction_tradeoffs")
    if not isinstance(tradeoffs, list):
        raise RuntimeError("Invalid document review JSON: missing required list 'direction_tradeoffs'.")
    for idx, item in enumerate(tradeoffs):
        if not isinstance(item, dict):
            raise RuntimeError(f"Invalid document review JSON: direction_tradeoffs[{idx}] must be an object.")
        for req_str in ("id", "section", "topic", "current_design", "proposed_alternative", "why_change", "risk_if_unchanged", "recommendation"):
            val = item.get(req_str)
            if not isinstance(val, str) or not val.strip():
                raise RuntimeError(
                    f"Invalid document review JSON: direction_tradeoffs[{idx}].{req_str} must be a non-empty string."
                )
        norm_id = item["id"].strip()
        if norm_id in seen_ids:
            raise RuntimeError(f"Invalid document review JSON: duplicate id '{norm_id}'.")
        seen_ids.add(norm_id)
        item["id"] = norm_id
        for req_list in ("pros", "cons"):
            arr = item.get(req_list)
            if not isinstance(arr, list) or not arr or not all(isinstance(x, str) and x.strip() for x in arr):
                raise RuntimeError(
                    f"Invalid document review JSON: direction_tradeoffs[{idx}].{req_list} must be a non-empty list of strings."
                )
    _validate_rebuttal_resolutions(parsed)


_SEV_RANK = {"P0": 3, "P1": 2, "P2": 1, "": 0}


def _build_prior_issue_index(rounds: list[dict[str, Any]], *, stage: int | None) -> dict[str, tuple[str, str]]:
    """Map prior issue/tradeoff IDs strictly for the active mode to (immutable_kind, highest_severity)."""
    index: dict[str, tuple[str, str]] = {}

    def _record(iid: str, kind: str, sev: str) -> None:
        if iid not in index:
            index[iid] = (kind, sev)
            return
        prev_kind, prev_sev = index[iid]
        if prev_kind != kind:
            return
        if _SEV_RANK.get(sev, 0) > _SEV_RANK.get(prev_sev, 0):
            index[iid] = (prev_kind, sev)

    for r in rounds:
        if stage is not None and r.get("stage") != stage:
            continue
        if stage is None and r.get("stage") is not None:
            continue
        parsed = r.get("parsed") or {}
        if stage is not None:
            for it in parsed.get("issues") or []:
                if isinstance(it, dict) and isinstance(it.get("id"), str):
                    _record(it["id"].strip(), "issue", str(it.get("severity") or "").strip().upper())
        else:
            for it in parsed.get("objective_defects") or []:
                if isinstance(it, dict) and isinstance(it.get("id"), str):
                    _record(it["id"].strip(), "defect", str(it.get("severity") or "").strip().upper())
            for it in parsed.get("direction_tradeoffs") or []:
                if isinstance(it, dict) and isinstance(it.get("id"), str):
                    _record(it["id"].strip(), "tradeoff", "")
    return index


def _validate_cross_round_id_kinds(
    parsed: dict[str, Any],
    prior_index: dict[str, tuple[str, str]],
) -> None:
    """Reject any issue/defect/tradeoff reusing a prior-round ID with a different kind."""
    checks = (
        ("issues", "issue"),
        ("objective_defects", "defect"),
        ("direction_tradeoffs", "tradeoff"),
    )
    for field, cur_kind in checks:
        for item in parsed.get(field) or []:
            if not isinstance(item, dict) or not isinstance(item.get("id"), str):
                continue
            iid = item["id"].strip()
            if iid in prior_index and prior_index[iid][0] != cur_kind:
                raise RuntimeError(
                    f"Inconsistent review response: ID '{iid}' was previously recorded as '{prior_index[iid][0]}' "
                    f"and cannot be reused as '{cur_kind}'."
                )


def _is_valid_git_oid(val: Any) -> bool:
    return isinstance(val, str) and bool(re.fullmatch(r"[0-9a-fA-F]{40}|[0-9a-fA-F]{64}", val.strip()))


def _is_formal_code_approval(round_rec: dict[str, Any], *, require_candidate_tree: bool = True) -> tuple[bool, str]:
    """Single source of truth for whether a code review round constitutes a formal stage approval."""
    if round_rec.get("effective_verdict") != "approve":
        return False, f"latest verdict is '{round_rec.get('effective_verdict')}', not 'approve'"
    if round_rec.get("advisory_only"):
        return False, "review used a custom --base-ref and is advisory-only"
    if round_rec.get("review_complete") is not True:
        return False, "review was incomplete (diff truncated, metadata truncated, or read error)"
    fp = round_rec.get("snapshot_fingerprint")
    if not isinstance(fp, str) or not fp.strip():
        return False, "missing approved snapshot_fingerprint"
    if require_candidate_tree and not _is_valid_git_oid(round_rec.get("candidate_tree_sha")):
        return False, "missing valid approved candidate_tree_sha; re-run review-code"
    return True, ""


def _record_backend_usage_immediately(
    state_file: Path,
    op_id: str,
    expected_version: int,
    *,
    expected_mode: str,
    stage: int | None,
    round_num: int,
    api_result: dict[str, Any],
    call_status: str = "received",
) -> int:
    """Persist spent backend usage immediately after API response (or usage-carrying failure)."""
    with _session_lock(state_file):
        session = _load_and_validate_session(state_file, expected_mode=expected_mode)
        if int(session.get("state_version", 1)) != expected_version:
            raise RuntimeError(
                f"Concurrent modification detected on session state during {expected_mode} review."
            )
        recorded_ops = session.setdefault("usage_recorded_ops", [])
        if op_id not in recorded_ops:
            _accumulate_tokens(session, api_result["usage"])
            recorded_ops.append(op_id)
            session.setdefault("backend_calls", []).append({
                "op_id": op_id,
                "stage": stage,
                "round": round_num,
                "model": api_result.get("model"),
                "status": call_status,
                "usage": api_result["usage"],
                "timestamp": now_iso(),
            })
        session["state_version"] = expected_version + 1
        save_json(state_file, session)
        return session["state_version"]


def _release_in_flight_op(
    state_file: Path,
    op_id: str,
    *,
    failure_status: str = "failed",
    active_exc: BaseException | None = None,
) -> None:
    """Clear in_flight_op on failure without silently swallowing persistence errors."""
    try:
        with _session_lock(state_file):
            cur_s = load_json(state_file)
            if isinstance(cur_s, dict) and isinstance(cur_s.get("in_flight_op"), dict) and cur_s["in_flight_op"].get("op_id") == op_id:
                cur_s["in_flight_op"] = None
                for call in reversed(cur_s.get("backend_calls") or []):
                    if isinstance(call, dict) and call.get("op_id") == op_id and call.get("status") == "received":
                        call["status"] = failure_status
                        break
                cur_s["state_version"] = int(cur_s.get("state_version", 1)) + 1
                save_json(state_file, cur_s)
    except Exception as cleanup_exc:
        hint = f"Run `recover-session --session \"{state_file}\" --clear-in-flight` to clear orphaned op_id '{op_id}'."
        if active_exc is not None:
            raise RuntimeError(
                f"{active_exc} (Additionally failed to release in_flight_op '{op_id}': {cleanup_exc}. {hint})"
            ) from active_exc
        raise RuntimeError(
            f"Failed to release in_flight_op '{op_id}': {cleanup_exc}. {hint}"
        ) from cleanup_exc


def _classify_maintained_rebuttals(
    parsed: dict[str, Any],
    prior_index: dict[str, tuple[str, str]],
) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    """Validate ALL rebuttal references (both maintained and accepted_withdrawal) against prior rounds."""
    blocking: list[dict[str, Any]] = []
    maintained_tradeoffs: list[dict[str, Any]] = []
    for rb in parsed.get("rebuttal_resolutions") or []:
        issue_id = str(rb.get("issue_id") or "").strip()
        status = str(rb.get("status", "")).lower()
        if issue_id not in prior_index:
            raise RuntimeError(
                f"Inconsistent review response: rebuttal_resolutions references unknown issue_id '{issue_id}' "
                f"(status='{status}') not present in prior review rounds."
            )
        if status != "maintained":
            continue
        kind, sev = prior_index[issue_id]
        if kind == "tradeoff":
            maintained_tradeoffs.append(rb)
        elif sev in {"P0", "P1"}:
            blocking.append(rb)
        # P2 maintained items are intentionally non-blocking
    return blocking, maintained_tradeoffs


def _enforce_round_progression(
    session: dict[str, Any],
    *,
    stage: int | None,
    requested_round: int,
    max_rounds: int,
    live_snapshot_fp: str | None = None,
    live_doc_sha256: str | None = None,
) -> dict[str, Any] | None:
    """Validate positive round number, strict monotonic stages 1..N, changed-content re-review, and circuit-breaker."""
    _require_int_in_range(requested_round, "--round", min_value=1, max_value=1000)
    rounds = session.get("rounds") or []
    if stage is not None:
        _require_int_in_range(stage, "--stage", min_value=1, max_value=1000)
        committed_stages = {c.get("stage") for c in (session.get("stage_commits") or [])}
        entered_stages = sorted({int(r["stage"]) for r in rounds if isinstance(r.get("stage"), int)})
        if not entered_stages:
            if stage != 1:
                raise RuntimeError(f"First code review stage must be Stage 1, got Stage {stage}.")
        else:
            max_entered = entered_stages[-1]
            if stage < max_entered:
                raise RuntimeError(
                    f"Cannot return to earlier Stage {stage} after Stage {max_entered} has already started."
                )
            if stage > max_entered:
                if stage != max_entered + 1:
                    raise RuntimeError(
                        f"Cannot skip to Stage {stage}; next stage after Stage {max_entered} must be Stage {max_entered + 1}."
                    )
                prev_stage_rounds = [r for r in rounds if r.get("stage") == max_entered]
                ok_prev, why_prev = _is_formal_code_approval(prev_stage_rounds[-1])
                if not ok_prev or max_entered not in committed_stages:
                    reason = why_prev if not ok_prev else "stage has not been committed via stage-commit"
                    raise RuntimeError(
                        f"Cannot advance to Stage {stage} before Stage {max_entered} is formally approved and committed ({reason})."
                    )

    relevant = [r for r in rounds if (stage is None and r.get("stage") is None) or (stage is not None and r.get("stage") == stage)]
    if relevant:
        last = relevant[-1]
        scope = f"Stage {stage}" if stage is not None else "Document review"
        if last.get("effective_verdict") == "approve":
            if stage is not None:
                committed_stages = {c.get("stage") for c in (session.get("stage_commits") or [])}
                is_formal_ok, _ = _is_formal_code_approval(last, require_candidate_tree=True)
                can_rereview_changed = (
                    stage not in committed_stages
                    and (
                        not is_formal_ok
                        or (
                            live_snapshot_fp is not None
                            and last.get("snapshot_fingerprint") is not None
                            and live_snapshot_fp != last.get("snapshot_fingerprint")
                        )
                    )
                )
                if not can_rereview_changed:
                    raise RuntimeError(f"{scope} was already approved at round {last.get('round')}.")
            else:
                can_rereview_doc = (
                    live_doc_sha256 is not None
                    and last.get("doc_sha256") is not None
                    and live_doc_sha256 != last.get("doc_sha256")
                )
                if not can_rereview_doc:
                    raise RuntimeError(f"{scope} was already approved at round {last.get('round')} for this document version.")
        elif last.get("effective_verdict") == "escalate_to_human":
            return {
                "circuit_breaker": True,
                "effective_verdict": "escalate_to_human",
                "reason": f"{scope} already hit the circuit breaker at round {last.get('round')}/{max_rounds}. Escalate to user.",
            }
    expected_round = len(relevant) + 1
    if requested_round > max_rounds:
        return {
            "circuit_breaker": True,
            "effective_verdict": "escalate_to_human",
            "reason": f"Round {requested_round} exceeds max_rounds ({max_rounds}). Stop automatic loop and escalate to user (or start a new session).",
        }
    if requested_round != expected_round:
        scope = f"Stage {stage}" if stage is not None else "Document review"
        raise RuntimeError(
            f"{scope} expected next round {expected_round}, got round {requested_round}. "
            "Duplicate, out-of-order, or skipped rounds are not allowed."
        )
    return None


def _run_git_with_env(repo: Path, args: list[str], env: dict[str, str], check: bool = True) -> subprocess.CompletedProcess[str]:
    _reject_remote_git_args(args)
    proc = subprocess.run(
        ["git", *args],
        cwd=str(repo),
        env=_safe_git_env(env),
        capture_output=True,
        text=True,
        encoding="utf-8",
        errors="replace",
    )
    if check and proc.returncode != 0:
        raise RuntimeError(f"git {' '.join(args)} failed (code {proc.returncode}): {proc.stderr.strip()}")
    return proc


def _run_git_bytes_with_env(repo: Path, args: list[str], env: dict[str, str], check: bool = True) -> subprocess.CompletedProcess[bytes]:
    _reject_remote_git_args(args)
    proc = subprocess.run(
        ["git", *args],
        cwd=str(repo),
        env=_safe_git_env(env),
        capture_output=True,
    )
    if check and proc.returncode != 0:
        err = proc.stderr.decode("utf-8", errors="replace").strip()
        raise RuntimeError(f"git {' '.join(args)} failed (code {proc.returncode}): {err}")
    return proc


def cmd_review_code(args: argparse.Namespace) -> dict[str, Any]:
    cfg = load_config()
    state_file = Path(args.session)
    op_id = secrets.token_hex(8)
    reserved = False

    with _session_lock(state_file):
        session = _load_and_validate_session(state_file, expected_mode="code")
        _reject_transcript_dir_input(args.goal_file, session, "--goal-file")
        _reject_transcript_dir_input(args.test_output_file, session, "--test-output-file")
        _reject_transcript_dir_input(args.response_file, session, "--response-file")
        repo = Path(session["repo_root"])
        if session.get("is_git_repo"):
            gd = _verify_git_worktree_identity(repo, session)
            if session.get("pending_op"):
                with _repo_git_lock(gd):
                    rec_status = _reconcile_pending_op(repo, gd, session, state_file)
                if rec_status == "finalized_recovered" or session.get("finalized"):
                    raise RuntimeError(
                        f"Session '{session.get('session_id', state_file.name)}' was recovered as already finalized "
                        f"(outcome={session.get('final_outcome')})."
                    )
        if isinstance(session.get("in_flight_op"), dict):
            inf = session["in_flight_op"]
            raise RuntimeError(
                f"Another review operation is already in flight on this session "
                f"(op_id={inf.get('op_id')}, pid={inf.get('pid')}, stage={inf.get('stage')}, round={inf.get('round')}). "
                f"If the previous process crashed, run `recover-session --session \"{state_file}\" --clear-in-flight`."
            )
        transcript_dir_name = session.get("transcript_dir_name", ".dual-model-review")
        current_base = session.get("current_base_commit")
        if args.base_ref:
            resolved_base_ref = run_git(repo, ["rev-parse", "--verify", f"{args.base_ref}^{{commit}}"], check=True).stdout.strip()
            advisory_only = resolved_base_ref != current_base
            base_ref: str | None = resolved_base_ref
        else:
            advisory_only = False
            base_ref = current_base
        live_fp, _ = compute_snapshot_fingerprint(repo, base_ref, transcript_dir_name)

        session_backfilled = False
        raw_session_strictness = session.get("review_strictness")
        if raw_session_strictness is not None:
            review_strictness = _resolve_review_strictness(raw_session_strictness, "session.review_strictness")
        else:
            review_strictness = _resolve_session_strictness(None, cfg.get("review_strictness"))
            session["review_strictness"] = review_strictness
            session_backfilled = True

        raw_session_max_rounds = session.get("max_rounds")
        if raw_session_max_rounds is not None:
            max_rounds = _require_int_in_range(raw_session_max_rounds, "max_rounds", min_value=1, max_value=20)
        else:
            max_rounds, _ = _resolve_effective_max_rounds(None, cfg.get("max_rounds"), review_strictness)
            session["max_rounds"] = max_rounds
            session_backfilled = True

        cb = _enforce_round_progression(
            session,
            stage=args.stage,
            requested_round=args.round,
            max_rounds=max_rounds,
            live_snapshot_fp=live_fp,
        )
        if cb is not None:
            if session_backfilled:
                session["state_version"] = int(session.get("state_version", 1)) + 1
                save_json(state_file, session)
            cb["transcript_path"] = session["transcript_path"] if session.get("save_transcript") else None
            return cb
        prof_name, prof = resolve_profile(cfg, args.profile or session.get("active_profile"))
        prior_rounds_snapshot = list(session.get("rounds") or [])
        session["in_flight_op"] = {
            "op_id": op_id,
            "pid": os.getpid(),
            "mode": "code",
            "stage": args.stage,
            "round": args.round,
            "started_at": now_iso(),
        }
        session["state_version"] = int(session.get("state_version", 1)) + 1
        expected_version = session["state_version"]
        save_json(state_file, session)
        reserved = True

    active_exc: BaseException | None = None
    failure_status = "failed"
    try:
        ensure_local_exclude(repo, transcript_dir_name)
        diff_info = collect_incremental_diff(
            repo=repo,
            base_ref=base_ref,
            transcript_dir_name=transcript_dir_name,
            max_diff_chars=_require_int_in_range(cfg.get("max_diff_chars", 80000), "max_diff_chars", min_value=1),
            include_context=not args.no_context,
            max_file_chars=_require_int_in_range(cfg.get("max_context_file_chars", 12000), "max_context_file_chars", min_value=1),
            max_total_context_chars=_require_int_in_range(cfg.get("max_context_total_chars", 40000), "max_context_total_chars", min_value=1),
        )
        if not diff_info["diff"].strip():
            raise RuntimeError("No code changes detected since current stage baseline. Nothing to review.")

        goal = read_text_arg(args.goal, args.goal_file)
        test_output = read_text_arg(args.test_output, args.test_output_file)
        primary_response = read_text_arg(args.response, args.response_file)
        prior_history = format_prior_rounds_for_prompt(prior_rounds_snapshot, stage=args.stage)

        parts = [
            f"# Code Milestone Review Request (Stage {args.stage}, Round {args.round}/{max_rounds})",
            f"## Milestone Goal & Acceptance Criteria\n{goal or '(not provided)'}",
        ]
        if not diff_info["review_complete"] or diff_info["context_truncated"]:
            parts.append(
                "## Coverage Note\n"
                f"Diff truncated: {diff_info['diff_truncated']}; context truncated: {diff_info['context_truncated']}; "
                f"omitted files: {diff_info['omitted_files']}; read errors: {len(diff_info['read_errors'])}. "
                "Do NOT treat omitted content as verified."
            )
        if test_output:
            bounded_test, _ = _truncate_text_with_notice(test_output, TEST_OUTPUT_MAX_CHARS, label="test output")
            parts.append(f"## Local Verification / Test Output\n```text\n{bounded_test}\n```")
        convergence_note = _build_convergence_guidance(args.round, max_rounds, review_strictness, mode="code")
        if convergence_note:
            parts.append(convergence_note)
        if prior_history:
            parts.append(prior_history)
        if primary_response:
            parts.append(f"## Primary Model Fixes & Rebuttals for Round {args.round}\n{primary_response}")
        parts.append(f"## Changed Files Summary\n```text\n{diff_info['diff_stat']}\n```")
        parts.append(f"## Incremental Git Diff\n```diff\n{diff_info['diff']}\n```")
        if diff_info["file_context"]:
            parts.append(f"## Surrounding File Context\n{diff_info['file_context']}")

        user_prompt = "\n\n".join(parts)
        code_sys_prompt = _build_code_system_prompt(review_strictness)
        try:
            api_result = call_reviewer_api(prof_name, prof, code_sys_prompt, user_prompt)
        except Exception as call_exc:
            err_usage = getattr(call_exc, "usage", None)
            if _has_nonzero_usage(err_usage):
                expected_version = _record_backend_usage_immediately(
                    state_file,
                    op_id,
                    expected_version,
                    expected_mode="code",
                    stage=args.stage,
                    round_num=args.round,
                    api_result={"model": prof.get("model"), "usage": err_usage},
                    call_status="call_failed",
                )
            raise
        expected_version = _record_backend_usage_immediately(
            state_file,
            op_id,
            expected_version,
            expected_mode="code",
            stage=args.stage,
            round_num=args.round,
            api_result=api_result,
        )
        failure_status = "invalid_response"

        parsed = extract_json_object(api_result["raw_text"])
        _validate_code_review_schema(parsed)

        prior_index = _build_prior_issue_index(prior_rounds_snapshot, stage=args.stage)
        _validate_cross_round_id_kinds(parsed, prior_index)
        maintained_blocking, _ = _classify_maintained_rebuttals(parsed, prior_index)

        issues = parsed["issues"]
        blocking_issues = [it for it in issues if str(it.get("severity", "")).upper() in {"P0", "P1"}]
        spec_passed = parsed["spec_compliance"]["passed"]
        has_blockers = bool(blocking_issues or not spec_passed or maintained_blocking)
        expected_model_verdict = "request_changes" if has_blockers else "approve"
        if parsed["verdict"] != expected_model_verdict:
            raise RuntimeError(
                f"Inconsistent code review response: model verdict is '{parsed['verdict']}', "
                f"but findings require '{expected_model_verdict}' "
                f"(blocking_issues={len(blocking_issues)}, spec_passed={spec_passed}, maintained_blocking={len(maintained_blocking)})."
            )

        incomplete_review = not diff_info["review_complete"]
        if not has_blockers and not incomplete_review:
            effective_verdict = "approve"
        elif incomplete_review and not has_blockers:
            effective_verdict = "escalate_to_human"
        else:
            effective_verdict = "request_changes"

        circuit_breaker = effective_verdict != "approve" and (args.round >= max_rounds or incomplete_review)
        if circuit_breaker:
            effective_verdict = "escalate_to_human"

        with _session_lock(state_file):
            session = _load_and_validate_session(state_file, expected_mode="code")
            if int(session.get("state_version", 1)) != expected_version:
                raise RuntimeError(
                    "Concurrent modification detected on session state during review-code. "
                    "Re-inspect session state before retrying."
                )
            for call in reversed(session.get("backend_calls") or []):
                if isinstance(call, dict) and call.get("op_id") == op_id:
                    call["status"] = "accepted"
                    break
            session["in_flight_op"] = None
            session["state_version"] = expected_version + 1
            session["rounds"].append({
                "stage": args.stage,
                "round": args.round,
                "timestamp": now_iso(),
                "profile": prof_name,
                "model": api_result["model"],
                "latency_sec": api_result["latency_sec"],
                "usage": api_result["usage"],
                "primary_response": primary_response,
                "effective_verdict": effective_verdict,
                "review_complete": diff_info["review_complete"],
                "diff_truncated": diff_info["diff_truncated"],
                "context_included": not args.no_context,
                "context_truncated": diff_info["context_truncated"],
                "advisory_only": advisory_only,
                "omitted_files": diff_info["omitted_files"],
                "read_errors": diff_info["read_errors"],
                "base_ref": diff_info["effective_base_ref"],
                "snapshot_fingerprint": diff_info["snapshot_fingerprint"],
                "candidate_tree_sha": diff_info.get("candidate_tree_sha"),
                "changed_files": diff_info["changed_files"],
                "parsed": parsed,
            })
            _queue_transcript_event(
                session,
                f"code:s{args.stage}:r{args.round}",
                _render_code_round_transcript_lines(
                    stage=args.stage,
                    round_num=args.round,
                    goal=goal,
                    test_output=test_output,
                    primary_response=primary_response,
                    diff_info=diff_info,
                    api_result=api_result,
                    parsed=parsed,
                    effective_verdict=effective_verdict,
                ),
            )
            save_json(state_file, session)
            reserved = False
            transcript_warning = _flush_pending_transcript_events(session, state_file)

        out: dict[str, Any] = {
            "stage": args.stage,
            "round": args.round,
            "max_rounds": max_rounds,
            "review_strictness": review_strictness,
            "circuit_breaker": circuit_breaker,
            "effective_verdict": effective_verdict,
            "review_complete": diff_info["review_complete"],
            "diff_truncated": diff_info["diff_truncated"],
            "context_included": not args.no_context,
            "context_truncated": diff_info["context_truncated"],
            "advisory_only": advisory_only,
            "omitted_files": diff_info["omitted_files"],
            "read_errors": diff_info["read_errors"],
            "snapshot_fingerprint": diff_info["snapshot_fingerprint"],
            "candidate_tree_sha": diff_info.get("candidate_tree_sha"),
            "reviewer_model": api_result["model"],
            "latency_sec": api_result["latency_sec"],
            "usage": api_result["usage"],
            "changed_files": diff_info["changed_files"],
            "blocking_count": len(blocking_issues) + len(maintained_blocking),
            "spec_blocked": not spec_passed,
            "coverage_blocked": incomplete_review,
            "review": parsed,
            "transcript_path": session["transcript_path"] if session.get("save_transcript") else None,
        }
        if transcript_warning:
            out["transcript_warning"] = transcript_warning
        return out
    except BaseException as exc:
        active_exc = exc
        raise
    finally:
        if reserved:
            _release_in_flight_op(state_file, op_id, failure_status=failure_status, active_exc=active_exc)


def cmd_stage_commit(args: argparse.Namespace) -> dict[str, Any]:
    _require_int_in_range(args.stage, "--stage", min_value=1, max_value=1000)
    raw_summary = args.summary if isinstance(args.summary, str) else ""
    if "\n" in raw_summary or "\r" in raw_summary or not raw_summary.strip():
        raise RuntimeError("--summary must be a non-empty single-line string without newline characters.")
    summary_clean = raw_summary.strip()

    state_file = Path(args.session)
    with _session_lock(state_file):
        session = _load_and_validate_session(state_file, expected_mode="code")
        if not session.get("is_git_repo"):
            raise RuntimeError("Repository is not a git repo; cannot create stage temporary commit.")
        if isinstance(session.get("in_flight_op"), dict):
            raise RuntimeError("Cannot run stage-commit while a review operation is still in flight.")

        repo = Path(session["repo_root"])
        git_dir = _verify_git_worktree_identity(repo, session)

        with _repo_git_lock(git_dir):
            rec_status = _reconcile_pending_op(repo, git_dir, session, state_file)
            if rec_status == "finalized_recovered" or session.get("finalized"):
                raise RuntimeError(
                    f"Session '{session.get('session_id', state_file.name)}' was recovered as already finalized "
                    f"(outcome={session.get('final_outcome')})."
                )
            transcript_dir_name = session.get("transcript_dir_name", ".dual-model-review")
            ensure_local_exclude(repo, transcript_dir_name)

            # Prevent duplicate stage commits for the same stage (idempotent if recovered from pending_op)
            existing_by_stage = {c.get("stage"): c for c in (session.get("stage_commits") or [])}
            if args.stage in existing_by_stage:
                existing = existing_by_stage[args.stage]
                if existing.get("recovered"):
                    res_rec: dict[str, Any] = {
                        "committed": True,
                        "recovered": True,
                        "stage": args.stage,
                        "commit_sha": existing.get("sha"),
                        "tree_sha": existing.get("tree_sha"),
                        "message": existing.get("message"),
                    }
                    if existing.get("index_sync_skipped"):
                        res_rec["index_sync_skipped"] = True
                        res_rec["index_sync_reason"] = existing.get("index_sync_reason")
                    return res_rec
                raise RuntimeError(f"Stage {args.stage} has already been committed in this session.")

            # Enforce strict monotonic stage commit order
            entered_stages = sorted({int(r["stage"]) for r in (session.get("rounds") or []) if isinstance(r.get("stage"), int)})
            if not entered_stages or args.stage != entered_stages[-1]:
                raise RuntimeError(
                    f"Cannot stage-commit Stage {args.stage}: must commit the active latest stage "
                    f"(expected Stage {entered_stages[-1] if entered_stages else 1})."
                )
            for earlier in range(1, args.stage):
                if earlier not in existing_by_stage:
                    raise RuntimeError(
                        f"Cannot stage-commit Stage {args.stage} while earlier Stage {earlier} is uncommitted."
                    )

            # Refuse automatic stage-commit on sparse-checkout repositories FIRST (before candidate_tree_sha check)
            if _is_sparse_checkout_enabled(repo):
                raise RuntimeError(
                    "Repository uses Git sparse-checkout; automatic stage-commit is disabled to prevent unintended "
                    "deletions of skip-worktree entries."
                )

            # Require a formal approval with valid immutable candidate_tree_sha via shared predicate
            stage_rounds = [r for r in (session.get("rounds") or []) if r.get("stage") == args.stage]
            if not stage_rounds:
                raise RuntimeError(f"Cannot stage-commit Stage {args.stage}: no review rounds found for this stage.")
            last_round = stage_rounds[-1]
            ok_appr, why_appr = _is_formal_code_approval(last_round, require_candidate_tree=True)
            if not ok_appr:
                raise RuntimeError(f"Cannot stage-commit Stage {args.stage}: {why_appr}.")
            approved_fp = last_round["snapshot_fingerprint"]
            approved_tree_sha = last_round["candidate_tree_sha"].strip()

            # Verify branch identity and HEAD continuity
            prev_base = session.get("current_base_commit")
            cur_head, cur_unborn, cur_branch = get_git_head_state(repo)
            if cur_branch != session.get("initial_branch_ref"):
                raise RuntimeError(
                    f"Git branch changed during session (expected '{session.get('initial_branch_ref')}', got '{cur_branch}'). "
                    "Refusing stage-commit."
                )
            if prev_base is not None and cur_head != prev_base:
                raise RuntimeError(
                    f"Git HEAD moved unexpectedly (expected '{prev_base[:12]}', got '{(cur_head or 'unborn')[:12]}'). "
                    "Refusing stage-commit."
                )
            if prev_base is None and not cur_unborn:
                raise RuntimeError("Repository was unborn at session baseline but HEAD now exists unexpectedly.")

            # Atomically capture ALL real-index staged entries AND index SHA-256 under Git's native index.lock
            live_staged_files, pre_index_sha256 = _capture_locked_real_index_state(
                repo, git_dir, prev_base, session_id=session.get("session_id")
            )
            allow_dirty_index = bool(getattr(args, "allow_dirty_index", False))
            if live_staged_files and not allow_dirty_index:
                raise RuntimeError(
                    f"Git index currently contains {len(live_staged_files)} staged file(s). "
                    "Refusing automatic stage-commit to protect your staging boundary; unstage them with "
                    "`git reset` first or re-run stage-commit with --allow-dirty-index."
                )
            had_preserved_dirty_index = bool(live_staged_files)

            # Verify working tree fingerprint and immutable candidate tree SHA match the approved review
            live_fp, _ = compute_snapshot_fingerprint(repo, prev_base, transcript_dir_name)
            if live_fp != approved_fp:
                raise RuntimeError(
                    f"Working tree changed after Stage {args.stage} was approved. "
                    "Re-run review-code on the updated changes before stage-commit."
                )

            live_tree_sha, staged_files, live_tree_trunc = _build_candidate_tree(repo, prev_base, transcript_dir_name)
            if live_tree_trunc or live_tree_sha is None:
                raise RuntimeError(
                    f"Candidate tree changed file count exceeded limit ({MAX_ENUMERATED_FILES}). "
                    "Split changes into smaller stages before stage-commit."
                )
            if not staged_files:
                return {
                    "committed": False,
                    "reason": "No staged changes to commit.",
                    "current_base_commit": prev_base,
                }
            if live_tree_sha != approved_tree_sha:
                raise RuntimeError(
                    f"Candidate Git tree changed since Stage {args.stage} was approved "
                    f"(approved={approved_tree_sha[:12]}, live={live_tree_sha[:12]}). "
                    "Re-run review-code before stage-commit."
                )
            commit_tree_sha = approved_tree_sha

            post_fp, _ = compute_snapshot_fingerprint(repo, prev_base, transcript_dir_name)
            if post_fp != approved_fp:
                raise RuntimeError(
                    f"Working tree changed concurrently while staging Stage {args.stage}. "
                    "Re-run review-code before retrying stage-commit."
                )

            msg = f"wip(review-stage-{args.stage}): {summary_clean}"
            session["pending_op"] = {
                "op": "stage_commit",
                "stage": args.stage,
                "git_dir": str(git_dir),
                "branch_ref": cur_branch,
                "prev_head": prev_base,
                "expected_tree": commit_tree_sha,
                "new_sha": None,
                "message": msg,
                "snapshot_fingerprint": approved_fp,
                "pre_index_sha256": pre_index_sha256,
                "had_preserved_dirty_index": had_preserved_dirty_index,
                "index_synced": False,
                "started_at": now_iso(),
            }
            save_json(state_file, session)

            commit_args = ["commit-tree", commit_tree_sha]
            if prev_base is not None:
                commit_args.extend(["-p", prev_base])
            commit_args.extend(["-m", msg])
            new_sha = run_git(repo, commit_args, check=True).stdout.strip()
            if not re.fullmatch(r"[0-9a-fA-F]{40,64}", new_sha):
                raise RuntimeError(f"git commit-tree returned invalid commit SHA: {new_sha!r}")

            # Persist expected new_sha BEFORE updating target ref so crash recovery verifies the exact commit object
            session["pending_op"]["new_sha"] = new_sha
            save_json(state_file, session)

            # Re-verify HEAD still points to the expected branch right before updating the explicit branch ref
            pre_upd_head, pre_upd_unborn, pre_upd_branch = get_git_head_state(repo)
            if pre_upd_branch != cur_branch or (prev_base is not None and pre_upd_head != prev_base) or (prev_base is None and not pre_upd_unborn):
                session["pending_op"] = None
                session["state_version"] = int(session.get("state_version", 1)) + 1
                save_json(state_file, session)
                raise RuntimeError(
                    f"Git branch or HEAD changed concurrently before ref update "
                    f"(expected branch={cur_branch!r}, head={prev_base!r}; got branch={pre_upd_branch!r}, head={pre_upd_head!r})."
                )

            zero_oid = "0" * len(new_sha)
            expected_old = prev_base if prev_base is not None else zero_oid
            # Update the EXPLICIT verified branch ref (never mutable HEAD symref!) or detached HEAD with --no-deref
            if cur_branch:
                run_git(
                    repo,
                    ["update-ref", "-m", f"dual-model-review: {msg}", cur_branch, new_sha, expected_old],
                    check=True,
                )
            else:
                run_git(
                    repo,
                    ["update-ref", "--no-deref", "-m", f"dual-model-review: {msg}", "HEAD", new_sha, expected_old],
                    check=True,
                )

            # Verify exact branch identity & HEAD SHA; if a concurrent branch switch occurred right across update-ref,
            # attempt atomic CAS rollback on cur_branch (new_sha -> expected_old), else mark pending_op ambiguous!
            post_head, post_unborn, post_branch = get_git_head_state(repo)
            if post_unborn or post_branch != cur_branch or post_head != new_sha:
                rolled_back = False
                rollback_err = ""
                if cur_branch:
                    if prev_base is not None:
                        rb = run_git(
                            repo,
                            ["update-ref", "-m", "dual-model-review: rollback concurrent branch switch", cur_branch, prev_base, new_sha],
                            check=False,
                        )
                    else:
                        rb = run_git(
                            repo,
                            ["update-ref", "-d", cur_branch, new_sha],
                            check=False,
                        )
                    rolled_back = rb.returncode == 0
                    rollback_err = rb.stderr.strip()
                if rolled_back:
                    session["pending_op"] = None
                    session["state_version"] = int(session.get("state_version", 1)) + 1
                    save_json(state_file, session)
                    raise RuntimeError(
                        f"Concurrent branch switch detected during stage-commit (expected branch={cur_branch!r}, "
                        f"got branch={post_branch!r}); atomically rolled back temporary commit on '{cur_branch}'. "
                        "Switch back to the original branch and retry stage-commit."
                    )
                session["pending_op"]["ambiguous"] = True
                session["pending_op"]["ambiguous_reason"] = (
                    f"branch={post_branch!r}, head={(post_head or 'unborn')[:12]}, rollback_err={rollback_err[:200]}"
                )
                session["state_version"] = int(session.get("state_version", 1)) + 1
                save_json(state_file, session)
                raise RuntimeError(
                    f"Post-commit verification failed after concurrent Git mutation (expected branch={cur_branch!r} "
                    f"at {new_sha[:12]}, got branch={post_branch!r} at {(post_head or 'unborn')[:12]}) and automatic "
                    "CAS rollback could not complete; pending_op marked ambiguous for manual inspection."
                )
            actual_tree = run_git(repo, ["rev-parse", "--verify", f"{new_sha}^{{tree}}"], check=True).stdout.strip()
            parents_line = run_git(repo, ["rev-list", "--parents", "-n", "1", new_sha], check=True).stdout.strip().split()
            actual_parents = parents_line[1:]
            expected_parents = [prev_base] if prev_base is not None else []
            if actual_tree != commit_tree_sha or actual_parents != expected_parents:
                raise RuntimeError(
                    "Post-commit verification failed: HEAD tree or parent set does not match expected approved snapshot."
                )

            synced, sync_reason = _sync_real_index_safely(repo, git_dir, session, state_file)

            if not session.get("initial_base_commit"):
                session["initial_base_commit"] = None

            session["current_base_commit"] = new_sha
            session["pending_op"] = None
            session["state_version"] = int(session.get("state_version", 1)) + 1
            commit_record: dict[str, Any] = {
                "stage": args.stage,
                "sha": new_sha,
                "tree_sha": commit_tree_sha,
                "message": msg,
                "timestamp": now_iso(),
                "snapshot_fingerprint": approved_fp,
            }
            if not synced:
                commit_record["index_sync_skipped"] = True
                commit_record["index_sync_reason"] = sync_reason
            session.setdefault("stage_commits", []).append(commit_record)
            save_json(state_file, session)

            res_commit: dict[str, Any] = {
                "committed": True,
                "stage": args.stage,
                "commit_sha": new_sha,
                "tree_sha": commit_tree_sha,
                "prev_base_commit": prev_base,
                "message": msg,
                "files_count": len(staged_files),
            }
            if not synced:
                res_commit["index_sync_skipped"] = True
                res_commit["index_sync_reason"] = sync_reason
                res_commit["warning"] = (
                    "Real Git index was NOT overwritten to protect user staged changes "
                    f"({sync_reason}). Inspect `git status` before staging additional changes."
                )
            return res_commit


def _doc_snapshot_path(state_file: Path) -> Path:
    """Return local state-directory path storing the previous round's document text for delta reviews."""
    return state_file.with_name(f"{state_file.stem}.last-doc.txt")


def _format_unified_doc_diff(prev_text: str, curr_text: str, from_lbl: str, to_lbl: str, *, context_lines: int = 5) -> str:
    """Build a unified diff that preserves missing trailing-newline boundaries cleanly."""
    raw_iter = difflib.unified_diff(
        prev_text.splitlines(keepends=True),
        curr_text.splitlines(keepends=True),
        fromfile=from_lbl,
        tofile=to_lbl,
        n=context_lines,
    )
    out: list[str] = []
    for line in raw_iter:
        if line.endswith("\n") or line.endswith("\r"):
            out.append(line)
        else:
            out.append(line + "\n\\ No newline at end of file\n")
    return "".join(out)


def _write_bytes_atomic(path: Path, data: bytes) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(f".{path.name}.{secrets.token_hex(6)}.tmp")
    try:
        with tmp.open("wb") as f:
            f.write(data)
            f.flush()
            try:
                os.fsync(f.fileno())
            except OSError as sync_exc:
                if sync_exc.errno not in _FSYNC_IGNORABLE_ERRNOS:
                    raise
        os.replace(tmp, path)
    finally:
        tmp.unlink(missing_ok=True)


def cmd_review_doc(args: argparse.Namespace) -> dict[str, Any]:
    cfg = load_config()
    state_file = Path(args.session)
    op_id = secrets.token_hex(8)
    reserved = False

    diff_mode = str(getattr(args, "diff_mode", None) or "auto").strip().lower()
    if diff_mode not in VALID_DOC_DIFF_MODES:
        raise RuntimeError(f"Invalid --diff-mode '{diff_mode}'. Allowed: {', '.join(VALID_DOC_DIFF_MODES)}")

    with _session_lock(state_file):
        session = _load_and_validate_session(state_file, expected_mode="doc")
        # Enforce strict human-only transcript isolation BEFORE reading any input file
        _reject_transcript_dir_input(args.doc_file, session, "--doc-file")
        _reject_transcript_dir_input(args.constraints_file, session, "--constraints-file")
        _reject_transcript_dir_input(args.response_file, session, "--response-file")
        _reject_transcript_dir_input(getattr(args, "context_manifest_file", None), session, "--context-manifest-file")

        doc_path = Path(args.doc_file).resolve()
        if not doc_path.exists() or not doc_path.is_file():
            raise RuntimeError(f"Document file not found or is not a regular file: {doc_path}")
        raw_doc_bytes = doc_path.read_bytes()
        doc_text = _decode_utf8_strict(raw_doc_bytes, f"document '{doc_path.name}'")
        if not doc_text.strip():
            raise RuntimeError(f"Document file '{doc_path.name}' is empty or contains only whitespace.")
        doc_sha256 = hashlib.sha256(raw_doc_bytes).hexdigest()

        if isinstance(session.get("in_flight_op"), dict):
            inf = session["in_flight_op"]
            raise RuntimeError(
                f"Another document review operation is already in flight on this session "
                f"(op_id={inf.get('op_id')}, pid={inf.get('pid')}, round={inf.get('round')}). "
                f"If the previous process crashed, run `recover-session --session \"{state_file}\" --clear-in-flight`."
            )
        session_backfilled = False
        raw_session_strictness = session.get("review_strictness")
        if raw_session_strictness is not None:
            review_strictness = _resolve_review_strictness(raw_session_strictness, "session.review_strictness")
        else:
            review_strictness = _resolve_session_strictness(None, cfg.get("review_strictness"))
            session["review_strictness"] = review_strictness
            session_backfilled = True

        raw_session_max_rounds = session.get("max_rounds")
        if raw_session_max_rounds is not None:
            max_rounds = _require_int_in_range(raw_session_max_rounds, "max_rounds", min_value=1, max_value=20)
        else:
            max_rounds, _ = _resolve_effective_max_rounds(None, cfg.get("max_rounds"), review_strictness)
            session["max_rounds"] = max_rounds
            session_backfilled = True

        cb = _enforce_round_progression(
            session,
            stage=None,
            requested_round=args.round,
            max_rounds=max_rounds,
            live_doc_sha256=doc_sha256,
        )
        if cb is not None:
            if session_backfilled:
                session["state_version"] = int(session.get("state_version", 1)) + 1
                save_json(state_file, session)
            cb["transcript_path"] = session["transcript_path"] if session.get("save_transcript") else None
            return cb
        prof_name, prof = resolve_profile(cfg, args.profile or session.get("active_profile"))
        prior_rounds_snapshot = list(session.get("rounds") or [])
        prev_doc_sha256 = session.get("last_doc_sha256")
        prev_doc_round = session.get("last_doc_round")
        prev_doc_file = session.get("last_doc_file")
        prev_doc_text: str | None = None
        same_doc_file = isinstance(prev_doc_file, str) and prev_doc_file == str(doc_path)
        if args.round >= 2 and diff_mode in {"auto", "delta"} and same_doc_file and isinstance(prev_doc_sha256, str):
            snap_p = _doc_snapshot_path(state_file)
            if snap_p.is_file():
                try:
                    snap_bytes = snap_p.read_bytes()
                    if hashlib.sha256(snap_bytes).hexdigest() == prev_doc_sha256:
                        prev_doc_text = _decode_utf8_strict(snap_bytes, "previous document snapshot")
                except Exception:
                    prev_doc_text = None

        session["in_flight_op"] = {
            "op_id": op_id,
            "pid": os.getpid(),
            "mode": "doc",
            "stage": None,
            "round": args.round,
            "started_at": now_iso(),
        }
        session["state_version"] = int(session.get("state_version", 1)) + 1
        expected_version = session["state_version"]
        save_json(state_file, session)
        reserved = True

    active_exc: BaseException | None = None
    failure_status = "failed"
    try:
        constraints = read_text_arg(args.constraints, args.constraints_file)
        primary_response = read_text_arg(args.response, args.response_file)
        manifest_text = read_text_arg(None, getattr(args, "context_manifest_file", None))
        prior_history = format_prior_rounds_for_prompt(prior_rounds_snapshot)

        # Decide full vs incremental unified-diff payload for Round 2+ token efficiency
        doc_payload_mode = "full"
        doc_section_text = f"## Finalized Document Content ({doc_path.name})\n```markdown\n{doc_text}\n```"
        if args.round >= 2 and diff_mode in {"auto", "delta"} and prev_doc_text is not None:
            from_lbl = f"{doc_path.name} (Round {prev_doc_round or (args.round - 1)})"
            to_lbl = f"{doc_path.name} (Round {args.round})"
            if doc_sha256 == prev_doc_sha256:
                if diff_mode == "delta" or len(doc_text) >= DOC_DELTA_MIN_CHARS:
                    doc_payload_mode = "delta"
                    doc_section_text = (
                        f"## Incremental Document Delta ({from_lbl} -> {to_lbl})\n"
                        "Document content is byte-identical to the prior reviewed round (no textual changes; see rebuttal notes above)."
                    )
            else:
                udiff = _format_unified_doc_diff(prev_doc_text, doc_text, from_lbl, to_lbl, context_lines=5)
                use_delta = bool(udiff.strip()) and (
                    diff_mode == "delta"
                    or (len(doc_text) >= DOC_DELTA_MIN_CHARS and len(udiff) < int(len(doc_text) * 0.55))
                )
                if use_delta:
                    doc_payload_mode = "delta"
                    doc_section_text = (
                        f"## Incremental Document Delta ({from_lbl} -> {to_lbl})\n"
                        f"*(Showing unified diff vs Round {prev_doc_round or (args.round - 1)}; all other sections of `{doc_path.name}` are unchanged.)*\n"
                        f"```diff\n{udiff}\n```"
                    )
        doc_chars_sent = len(doc_section_text)

        parts = [
            f"# Architecture / Technical Document Review Request (Round {args.round}/{max_rounds})",
            f"## Locked User Requirements & Constraints\n{constraints or '(Refer to the document itself)'}",
        ]
        if manifest_text:
            bounded_manifest, _ = _truncate_text_with_notice(manifest_text, DOC_MANIFEST_MAX_CHARS, label="context manifest")
            parts.append(f"## Repository / Cross-File Manifest Context\n```text\n{bounded_manifest}\n```")
        convergence_note = _build_convergence_guidance(args.round, max_rounds, review_strictness, mode="doc")
        if convergence_note:
            parts.append(convergence_note)
        if prior_history:
            parts.append(prior_history)
        if primary_response:
            parts.append(f"## Primary Model Revision Notes & Rebuttals for Round {args.round}\n{primary_response}")
        parts.append(doc_section_text)

        user_prompt = "\n\n".join(parts)
        doc_sys_prompt = _build_doc_system_prompt(review_strictness)
        try:
            api_result = call_reviewer_api(prof_name, prof, doc_sys_prompt, user_prompt)
        except Exception as call_exc:
            err_usage = getattr(call_exc, "usage", None)
            if _has_nonzero_usage(err_usage):
                expected_version = _record_backend_usage_immediately(
                    state_file,
                    op_id,
                    expected_version,
                    expected_mode="doc",
                    stage=None,
                    round_num=args.round,
                    api_result={"model": prof.get("model"), "usage": err_usage},
                    call_status="call_failed",
                )
            raise
        expected_version = _record_backend_usage_immediately(
            state_file,
            op_id,
            expected_version,
            expected_mode="doc",
            stage=None,
            round_num=args.round,
            api_result=api_result,
        )
        failure_status = "invalid_response"

        parsed = extract_json_object(api_result["raw_text"])
        _validate_doc_review_schema(parsed)

        prior_index = _build_prior_issue_index(prior_rounds_snapshot, stage=None)
        _validate_cross_round_id_kinds(parsed, prior_index)
        maintained_blocking, maintained_tradeoffs = _classify_maintained_rebuttals(parsed, prior_index)

        defects = parsed["objective_defects"]
        blocking_defects = [it for it in defects if str(it.get("severity", "")).upper() in {"P0", "P1"}]
        tradeoffs = parsed["direction_tradeoffs"]
        has_blocking_defects = bool(blocking_defects or maintained_blocking)
        has_tradeoffs = bool(tradeoffs or maintained_tradeoffs)

        if has_blocking_defects:
            expected_model_verdict = "request_changes"
        elif has_tradeoffs:
            expected_model_verdict = "needs_human_decision"
        else:
            expected_model_verdict = "approve"

        if parsed["verdict"] != expected_model_verdict:
            raise RuntimeError(
                f"Inconsistent document review response: model verdict is '{parsed['verdict']}', "
                f"but findings require '{expected_model_verdict}' "
                f"(blocking_defects={len(blocking_defects)}, maintained_blocking={len(maintained_blocking)}, "
                f"tradeoffs={len(tradeoffs)}, maintained_tradeoffs={len(maintained_tradeoffs)})."
            )

        effective_verdict = expected_model_verdict
        circuit_breaker = effective_verdict == "request_changes" and args.round >= max_rounds
        if circuit_breaker:
            effective_verdict = "escalate_to_human"

        with _session_lock(state_file):
            session = _load_and_validate_session(state_file, expected_mode="doc")
            if int(session.get("state_version", 1)) != expected_version:
                raise RuntimeError(
                    "Concurrent modification detected on session state during review-doc. "
                    "Re-inspect session state before retrying."
                )
            for call in reversed(session.get("backend_calls") or []):
                if isinstance(call, dict) and call.get("op_id") == op_id:
                    call["status"] = "accepted"
                    break
            session["in_flight_op"] = None
            session["state_version"] = expected_version + 1
            session["last_doc_sha256"] = doc_sha256
            session["last_doc_round"] = args.round
            session["last_doc_file"] = str(doc_path)
            _write_bytes_atomic(_doc_snapshot_path(state_file), raw_doc_bytes)
            session["rounds"].append({
                "stage": None,
                "round": args.round,
                "timestamp": now_iso(),
                "profile": prof_name,
                "model": api_result["model"],
                "latency_sec": api_result["latency_sec"],
                "usage": api_result["usage"],
                "doc_file": str(doc_path),
                "doc_sha256": doc_sha256,
                "doc_payload_mode": doc_payload_mode,
                "primary_response": primary_response,
                "effective_verdict": effective_verdict,
                "parsed": parsed,
            })
            _queue_transcript_event(
                session,
                f"doc:r{args.round}",
                _render_doc_round_transcript_lines(
                    round_num=args.round,
                    doc_path=str(doc_path),
                    constraints=constraints,
                    primary_response=primary_response,
                    api_result=api_result,
                    parsed=parsed,
                    effective_verdict=effective_verdict,
                ),
            )
            save_json(state_file, session)
            reserved = False
            transcript_warning = _flush_pending_transcript_events(session, state_file)

        out: dict[str, Any] = {
            "round": args.round,
            "max_rounds": max_rounds,
            "review_strictness": review_strictness,
            "doc_payload_mode": doc_payload_mode,
            "doc_chars_sent": doc_chars_sent,
            "circuit_breaker": circuit_breaker,
            "effective_verdict": effective_verdict,
            "has_blocking_objective_defects": has_blocking_defects,
            "has_direction_tradeoffs": has_tradeoffs,
            "doc_sha256": doc_sha256,
            "reviewer_model": api_result["model"],
            "latency_sec": api_result["latency_sec"],
            "usage": api_result["usage"],
            "review": parsed,
            "transcript_path": session["transcript_path"] if session.get("save_transcript") else None,
        }
        if transcript_warning:
            out["transcript_warning"] = transcript_warning
        return out
    except BaseException as exc:
        active_exc = exc
        raise
    finally:
        if reserved:
            _release_in_flight_op(state_file, op_id, failure_status=failure_status, active_exc=active_exc)


def cmd_recover_session(args: argparse.Namespace) -> dict[str, Any]:
    state_file = Path(args.session)
    cleared_stale_locks: list[str] = []
    # Before acquiring business locks, safely clear confirmed dead-PID orphaned session lock (NEVER active/unknown/external!)
    sess_lock_path = state_file.with_name(f"{state_file.name}.lock")
    if _clear_orphaned_owned_lock(sess_lock_path, DMR_EXCLUSIVE_LOCK_MAGIC):
        cleared_stale_locks.append(sess_lock_path.name)

    with _session_lock(state_file):
        session = _load_and_validate_session(state_file, allow_finalized=True, allow_cleanup_pending=True)
        repo = Path(session["repo_root"])
        reconcile_status = "no_change"
        index_lock_info: dict[str, Any] = {"status": "none"}
        cleared_index_lock = False

        if session.get("is_git_repo"):
            gd = _verify_git_worktree_identity(repo, session)
            repo_lock_path = gd / "dual-model-review.git.lock"
            if _clear_orphaned_owned_lock(repo_lock_path, DMR_EXCLUSIVE_LOCK_MAGIC):
                cleared_stale_locks.append(repo_lock_path.name)
            index_lock_info = _inspect_git_index_lock(gd)
            if getattr(args, "clear_index_lock", False):
                st = index_lock_info.get("status")
                if st == "owned_orphaned":
                    if _clear_orphaned_owned_lock(gd / "index.lock", DMR_INDEX_LOCK_MAGIC):
                        cleared_index_lock = True
                    index_lock_info = _inspect_git_index_lock(gd)
                elif st == "owned_active":
                    raise RuntimeError(
                        f"Refused --clear-index-lock: index.lock belongs to an active dual-model-review process "
                        f"(pid={index_lock_info.get('pid')})."
                    )
                elif st == "owned_unknown":
                    raise RuntimeError(
                        f"Refused --clear-index-lock: index.lock belongs to an unverified dual-model-review process "
                        f"(status={st}, pid={index_lock_info.get('pid')})."
                    )
                elif st in {"external_git_lock", "unreadable"}:
                    raise RuntimeError(
                        f"Refused --clear-index-lock: '{gd / 'index.lock'}' was NOT created by dual-model-review "
                        f"(status={st}). Never auto-delete an external Git index.lock."
                    )
            if session.get("pending_op"):
                with _repo_git_lock(gd):
                    reconcile_status = _reconcile_pending_op(repo, gd, session, state_file)

        transcript_warning = _flush_pending_transcript_events(session, state_file)
        cleared_in_flight = False
        abandoned_record: dict[str, Any] | None = None
        if args.clear_in_flight and isinstance(session.get("in_flight_op"), dict):
            inf = dict(session["in_flight_op"])
            abandoned_record = {
                **inf,
                "cleared_at": now_iso(),
                "reason": (args.reason or "manual_recovery").strip() or "manual_recovery",
                "backend_outcome": "unknown",
            }
            session.setdefault("abandoned_ops", []).append(abandoned_record)
            session["in_flight_op"] = None
            session["state_version"] = int(session.get("state_version", 1)) + 1
            save_json(state_file, session)
            cleared_in_flight = True

        out: dict[str, Any] = {
            "ok": True,
            "session_id": session["session_id"],
            "mode": session["mode"],
            "reconcile_status": reconcile_status,
            "cleared_in_flight": cleared_in_flight,
            "cleared_index_lock": cleared_index_lock,
            "cleared_stale_locks": cleared_stale_locks,
            "index_lock": index_lock_info,
            "in_flight_op": session.get("in_flight_op"),
            "pending_op": session.get("pending_op"),
            "cleanup_pending": bool(session.get("cleanup_pending", False)),
            "finalized": bool(session.get("finalized", False)),
            "pending_transcript_events": len(session.get("pending_transcript_events") or []),
            "abandoned_ops_count": len(session.get("abandoned_ops") or []),
        }
        if abandoned_record is not None:
            out["abandoned_op"] = abandoned_record
        if transcript_warning:
            out["transcript_warning"] = transcript_warning
        return out


def cmd_finalize_session(args: argparse.Namespace) -> dict[str, Any]:
    state_file = Path(args.session)
    with _session_lock(state_file):
        session = _load_and_validate_session(state_file, allow_finalized=True, allow_cleanup_pending=True)
        if isinstance(session.get("in_flight_op"), dict):
            inf = session["in_flight_op"]
            raise RuntimeError(
                f"Cannot finalize session while a review operation is still in flight (op_id={inf.get('op_id')}). "
                f"If the previous process crashed, run `recover-session --session \"{state_file}\" --clear-in-flight`."
            )
        keep_commits = bool(args.keep_commits)
        human_resolved = bool(getattr(args, "human_decision_resolved", False))
        if human_resolved and session.get("mode") != "doc":
            raise RuntimeError("--human-decision-resolved is only valid for document review ('doc') sessions.")
        repo = Path(session["repo_root"])

        if session.get("is_git_repo") and session.get("pending_op"):
            gd = _verify_git_worktree_identity(repo, session)
            with _repo_git_lock(gd):
                _reconcile_pending_op(repo, gd, session, state_file)

        if session.get("finalized"):
            flush_warn = _flush_pending_transcript_events(session, state_file)
            if (
                session.get("final_outcome") == args.outcome
                and bool(session.get("final_keep_commits", False)) == keep_commits
                and bool(session.get("final_human_decision_resolved", False)) == human_resolved
            ):
                res_idem: dict[str, Any] = {
                    "ok": True,
                    "idempotent": True,
                    "session_id": session["session_id"],
                    "outcome": session["final_outcome"],
                    "human_decision_resolved": bool(session.get("final_human_decision_resolved", False)),
                    "cleanup_pending": bool(session.get("cleanup_pending", False)),
                    "git_action": session.get("git_action", "none"),
                    "git_summary": session.get("git_summary", ""),
                    "token_totals": session.get("token_totals"),
                    "transcript_path": session["transcript_path"] if session.get("save_transcript") else None,
                }
                if flush_warn:
                    res_idem["transcript_warning"] = flush_warn
                if session.get("transcript_warnings"):
                    res_idem["transcript_warnings"] = list(session["transcript_warnings"])
                return res_idem
            raise RuntimeError(
                f"Session '{session['session_id']}' is already finalized with outcome='{session.get('final_outcome')}' "
                f"(keep_commits={bool(session.get('final_keep_commits', False))}, "
                f"human_decision_resolved={bool(session.get('final_human_decision_resolved', False))}) "
                f"and cannot be re-finalized with conflicting parameters."
            )

        # Enforce completion preconditions when marking a session as 'completed'
        rounds = session.get("rounds") or []
        stage_commits = session.get("stage_commits") or []
        committed_by_stage = {c.get("stage"): c for c in stage_commits if isinstance(c, dict)}
        transcript_dir_name = session.get("transcript_dir_name", ".dual-model-review")

        if args.outcome == "completed":
            if not rounds:
                raise RuntimeError(
                    "Cannot finalize a zero-round session as 'completed'. Run at least one review round, "
                    "or use --outcome aborted / --outcome escalated."
                )
            if session.get("mode") == "code":
                # Verify EVERY entered stage's latest round passed formal approval (rejecting advisory_only/incomplete)
                stages_seen: dict[int, dict[str, Any]] = {}
                for r in rounds:
                    st_num = r.get("stage")
                    if isinstance(st_num, int):
                        stages_seen[st_num] = r
                if not stages_seen:
                    raise RuntimeError("Cannot finalize code session as 'completed': no valid stage reviews recorded.")
                ordered_stages = sorted(stages_seen.keys())
                if ordered_stages[0] != 1 or ordered_stages != list(range(1, ordered_stages[-1] + 1)):
                    raise RuntimeError(
                        f"Cannot finalize code session as 'completed': non-contiguous stage sequence {ordered_stages}."
                    )
                is_sparse_repo = session.get("is_git_repo") and _is_sparse_checkout_enabled(repo)
                req_tree = bool(session.get("is_git_repo") and not is_sparse_repo)
                for st_num in ordered_stages:
                    last_r = stages_seen[st_num]
                    ok_st, why_st = _is_formal_code_approval(last_r, require_candidate_tree=req_tree)
                    if not ok_st:
                        raise RuntimeError(
                            f"Cannot finalize code session as 'completed': Stage {st_num} is not formally approved ({why_st})."
                        )
                    if st_num < ordered_stages[-1] and st_num not in committed_by_stage:
                        raise RuntimeError(
                            f"Cannot finalize code session as 'completed': earlier Stage {st_num} was never committed."
                        )

                # Verify code version, branch, and HEAD binding (decoupled from --keep-commits and unborn status)
                if session.get("is_git_repo"):
                    max_stage = ordered_stages[-1]
                    last_stage_round = stages_seen[max_stage]
                    for st_num, c_rec in sorted(committed_by_stage.items()):
                        c_sha = c_rec.get("sha")
                        c_tree = c_rec.get("tree_sha")
                        if c_sha and c_tree:
                            actual_c_tree = run_git(repo, ["rev-parse", "--verify", f"{c_sha}^{{tree}}"], check=True).stdout.strip()
                            if actual_c_tree != c_tree:
                                raise RuntimeError(
                                    f"Recorded commit for Stage {st_num} ({c_sha[:12]}) tree mismatch."
                                )
                    cur_head_chk, cur_unborn_chk, cur_branch_chk = get_git_head_state(repo)
                    if max_stage not in committed_by_stage:
                        if cur_branch_chk != session.get("initial_branch_ref"):
                            raise RuntimeError(
                                f"Cannot finalize code session as 'completed': branch changed "
                                f"(expected '{session.get('initial_branch_ref')}', got '{cur_branch_chk}')."
                            )
                        if session.get("current_base_commit") is not None and cur_head_chk != session.get("current_base_commit"):
                            raise RuntimeError(
                                "Cannot finalize code session as 'completed': Git HEAD diverged from approved stage baseline."
                            )
                        live_fp, _ = compute_snapshot_fingerprint(repo, session.get("current_base_commit"), transcript_dir_name)
                        if live_fp != last_stage_round["snapshot_fingerprint"]:
                            raise RuntimeError(
                                f"Working tree changed after Stage {max_stage} was approved. "
                                "Re-run review-code on the updated changes before finalizing as completed."
                            )
                        if req_tree:
                            approved_tree = last_stage_round["candidate_tree_sha"].strip()
                            live_tree, _, live_trunc = _build_candidate_tree(repo, session.get("current_base_commit"), transcript_dir_name)
                            if live_trunc or live_tree != approved_tree:
                                raise RuntimeError(
                                    f"Candidate Git tree changed after Stage {max_stage} was approved. "
                                    "Re-run review-code before finalizing as completed."
                                )
                    else:
                        latest_c_sha = committed_by_stage[max_stage].get("sha")
                        will_attempt_soft_reset = bool(not keep_commits and session.get("initial_base_commit"))
                        branch_ok = cur_branch_chk == session.get("initial_branch_ref")
                        head_ok = (not cur_unborn_chk) and (cur_head_chk == latest_c_sha)
                        if not branch_ok or not head_ok:
                            # When --keep-commits is set OR repo is unborn (no soft-reset cleanup path),
                            # strictly refuse marking a diverged branch/HEAD as completed!
                            if not will_attempt_soft_reset:
                                raise RuntimeError(
                                    f"Cannot finalize code session as 'completed': repository diverged from approved "
                                    f"Stage {max_stage} commit (expected branch={session.get('initial_branch_ref')!r} "
                                    f"at {(latest_c_sha or '')[:12]}, got branch={cur_branch_chk!r} at "
                                    f"{(cur_head_chk or 'unborn')[:12]}). Use --outcome escalated or --outcome aborted instead."
                                )
                        else:
                            _, post_changed = compute_snapshot_fingerprint(repo, latest_c_sha, transcript_dir_name)
                            if post_changed:
                                raise RuntimeError(
                                    f"Unreviewed working-tree changes detected after Stage {max_stage} commit "
                                    f"({len(post_changed)} file(s)). Re-run review-code before finalizing as completed."
                                )

            elif session.get("mode") == "doc":
                last_doc_round = rounds[-1]
                last_verdict = last_doc_round.get("effective_verdict")
                if last_verdict == "needs_human_decision" and not human_resolved:
                    raise RuntimeError(
                        "Cannot finalize doc session as 'completed' while direction tradeoffs await human decision. "
                        "Pass --human-decision-resolved after recording the user's decision, or use --outcome escalated."
                    )
                if last_verdict not in {"approve", "needs_human_decision"}:
                    raise RuntimeError(
                        f"Cannot finalize doc session as 'completed': latest review verdict is '{last_verdict}'. "
                        "Use --outcome escalated or --outcome aborted instead."
                    )
                # Enforce non-empty doc_file & matching doc_sha256 for BOTH approve AND needs_human_decision
                approved_sha = last_doc_round.get("doc_sha256")
                approved_doc = last_doc_round.get("doc_file")
                if not isinstance(approved_sha, str) or not approved_sha.strip() or not isinstance(approved_doc, str) or not approved_doc.strip():
                    raise RuntimeError(
                        "Latest document review round is missing required 'doc_file' or 'doc_sha256'. "
                        "Re-run review-doc before finalizing as completed."
                    )
                doc_p = Path(approved_doc)
                if not doc_p.is_file():
                    raise RuntimeError(f"Reviewed document '{approved_doc}' no longer exists on disk.")
                live_sha = hashlib.sha256(doc_p.read_bytes()).hexdigest()
                if live_sha != approved_sha:
                    raise RuntimeError(
                        f"Document '{doc_p.name}' was modified after the latest review. "
                        "Re-run review-doc on the updated document before finalizing as completed."
                    )

        git_action = "none"
        git_summary = "无需 Git 收尾操作。"
        cleanup_pending = False

        initial_base = session.get("initial_base_commit")

        if (
            session.get("mode") == "code"
            and session.get("is_git_repo")
            and args.outcome == "completed"
            and not keep_commits
            and stage_commits
        ):
            if not initial_base:
                git_action = "kept_unborn_repo"
                git_summary = "仓库初始无基准 commit，已安全保留阶段临时 commit，未执行无效的 soft reset。"
            else:
                gd = _verify_git_worktree_identity(repo, session)
                with _repo_git_lock(gd):
                    current_head, current_unborn, current_branch = get_git_head_state(repo)
                    same_branch = current_branch == session.get("initial_branch_ref")
                    anc = run_git(repo, ["merge-base", "--is-ancestor", initial_base, "HEAD"], check=False)
                    log_proc = run_git(repo, ["log", "--format=%H\t%s", f"{initial_base}..HEAD"], check=False)
                    recorded_shas = [c["sha"] for c in stage_commits if isinstance(c.get("sha"), str) and c["sha"]]
                    recorded_sha_set = set(recorded_shas)
                    commits_between = [
                        line.split("\t", 1)
                        for line in log_proc.stdout.splitlines()
                        if "\t" in line
                    ]
                    all_owned = (
                        same_branch
                        and not current_unborn
                        and anc.returncode == 0
                        and log_proc.returncode == 0
                        and bool(commits_between)
                        and bool(recorded_shas)
                        and current_head == recorded_shas[-1]
                        and len(commits_between) == len(recorded_sha_set)
                        and all(sha in recorded_sha_set for sha, _ in commits_between)
                    )
                    if all_owned:
                        session["pending_op"] = {
                            "op": "finalize_soft_reset",
                            "git_dir": str(gd),
                            "branch_ref": current_branch,
                            "from_head": current_head,
                            "target_base": initial_base,
                            "outcome": args.outcome,
                            "keep_commits": keep_commits,
                            "human_decision_resolved": human_resolved,
                            "started_at": now_iso(),
                        }
                        save_json(state_file, session)
                        # Atomic compare-and-swap equivalent to `git reset --soft <initial_base>`:
                        # updates ONLY the verified branch ref (or detached HEAD) iff it still equals current_head,
                        # preserving the working tree and index identically while rejecting concurrent external Git moves!
                        if current_branch:
                            upd = run_git(
                                repo,
                                [
                                    "update-ref",
                                    "-m",
                                    "dual-model-review: finalize soft reset",
                                    current_branch,
                                    initial_base,
                                    current_head,
                                ],
                                check=False,
                            )
                        else:
                            upd = run_git(
                                repo,
                                [
                                    "update-ref",
                                    "--no-deref",
                                    "-m",
                                    "dual-model-review: finalize soft reset",
                                    "HEAD",
                                    initial_base,
                                    current_head,
                                ],
                                check=False,
                            )
                        if upd.returncode == 0:
                            post_head, post_unborn, post_branch = get_git_head_state(repo)
                            if post_branch != current_branch or post_unborn or post_head != initial_base:
                                # Concurrent branch switch occurred across update-ref: atomically CAS-restore original branch!
                                rollback_ok = False
                                rollback_err = ""
                                if current_branch:
                                    rb = run_git(
                                        repo,
                                        [
                                            "update-ref",
                                            "-m",
                                            "dual-model-review: rollback raced finalize soft reset",
                                            current_branch,
                                            current_head,
                                            initial_base,
                                        ],
                                        check=False,
                                    )
                                    rollback_ok = rb.returncode == 0
                                    rollback_err = (rb.stderr or rb.stdout or "").strip()
                                if rollback_ok:
                                    git_action = "skipped_unsafe_history"
                                    cleanup_pending = True
                                    git_summary = (
                                        f"收尾原子更新期间检测到并发切换分支（期望 `{current_branch}`，当前 `{post_branch}`），"
                                        f"已原子回滚原分支至 `{current_head[:12]}` 并保留重试能力；请切回原分支后重试 `finalize-session`。"
                                    )
                                else:
                                    session["pending_op"]["ambiguous"] = True
                                    session["pending_op"]["ambiguous_reason"] = (
                                        f"Concurrent branch mutation across finalize update-ref: expected branch={current_branch!r} "
                                        f"at {initial_base[:12]}, got branch={post_branch!r} at {(post_head or 'unborn')[:12]}, "
                                        f"rollback_err={rollback_err[:200]}"
                                    )
                                    session["state_version"] = int(session.get("state_version", 1)) + 1
                                    save_json(state_file, session)
                                    raise RuntimeError(
                                        f"Finalize post-verification failed after concurrent branch switch and automatic "
                                        "CAS rollback could not complete; pending_op marked ambiguous for manual inspection."
                                    )
                            else:
                                git_action = "soft_reset_to_initial_base"
                                git_summary = (
                                    f"已通过原子 `git update-ref` 安全回退至 `{initial_base[:12]}`（等价于 soft reset），"
                                    f"将 {len(commits_between)} 个临时阶段 commit 合并为暂存区改动，`git log` 保持干净，等待用户确认后自行正式提交与推送。"
                                )
                        else:
                            git_action = "skipped_unsafe_history"
                            cleanup_pending = True
                            git_summary = (
                                f"原子引用更新被拒绝（分支引用在历史校验后发生外部变更：{upd.stderr.strip()[:200]}），"
                                "为安全起见未回滚且已保留重试能力；请核对 `git status` / `git log` 后重试 `finalize-session` 或传入 `--keep-commits`。"
                            )
                    else:
                        git_action = "skipped_unsafe_history"
                        cleanup_pending = True
                        reason_detail = (
                            f"当前分支 `{current_branch}` 与会话初始分支 `{session.get('initial_branch_ref')}` 不一致"
                            if not same_branch
                            else f"检测到基准 `{initial_base[:12]}` 之后混入了非本工作流 commit"
                        )
                        git_summary = (
                            f"{reason_detail}，为安全起见未自动回滚且已保留重试能力；"
                            "请核对当前分支与 `git log` 后恢复正确分支并重试 `finalize-session`，或使用 `--keep-commits` 保留历史。"
                        )
        elif session.get("mode") == "code" and stage_commits:
            git_action = "preserved_for_inspection"
            git_summary = (
                f"状态为 `{args.outcome}`，已保留 {len(stage_commits)} 个本地阶段临时 commit 便于核查回溯。"
            )

        session["pending_op"] = None
        session["cleanup_pending"] = cleanup_pending
        session["finalized"] = not cleanup_pending
        session["final_outcome"] = args.outcome
        session["final_keep_commits"] = keep_commits
        session["final_human_decision_resolved"] = human_resolved
        session["git_action"] = git_action
        session["git_summary"] = git_summary
        session["state_version"] = int(session.get("state_version", 1)) + 1

        transcript_warning: str | None = None
        if cleanup_pending:
            session.setdefault("cleanup_attempts", []).append({
                "timestamp": now_iso(),
                "outcome": args.outcome,
                "git_action": git_action,
                "reason": git_summary,
            })
            save_json(state_file, session)
        else:
            session["finalized_at"] = now_iso()
            _queue_transcript_event(
                session,
                "final",
                _render_final_summary_transcript_lines(session, args.outcome, git_summary),
            )
            save_json(state_file, session)
            transcript_warning = _flush_pending_transcript_events(session, state_file)

        out: dict[str, Any] = {
            "ok": True,
            "session_id": session["session_id"],
            "outcome": args.outcome,
            "finalized": not cleanup_pending,
            "human_decision_resolved": human_resolved,
            "cleanup_pending": cleanup_pending,
            "git_action": git_action,
            "git_summary": git_summary,
            "token_totals": session.get("token_totals"),
            "transcript_path": session["transcript_path"] if session.get("save_transcript") else None,
        }
        if transcript_warning:
            out["transcript_warning"] = transcript_warning
        if session.get("transcript_warnings"):
            out["transcript_warnings"] = list(session["transcript_warnings"])
        return out


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description="Local dual-model review workflow engine")
    sub = p.add_subparsers(dest="command", required=True)

    sp = sub.add_parser("profiles", help="List reviewer profiles and workflow settings")
    sp.set_defaults(func=cmd_profiles)

    sp = sub.add_parser("add-profile", help="Add a built-in official API or subscription CLI profile preset")
    sp.add_argument(
        "--preset",
        required=True,
        choices=list(PROFILE_PRESETS.keys()),
        help="Built-in profile preset name (official subscription CLIs & official APIs first; openai-relay optional)",
    )
    sp.add_argument("--name", default=None, help="Custom profile name (defaults to preset name)")
    sp.add_argument("--display-name", default=None, help="Optional human-readable display name")
    sp.add_argument("--model", default=None, help="Override default model ID")
    sp.add_argument("--base-url", default=None, help="Override base_url (openai_compatible profiles only)")
    sp.add_argument("--api-style", default=None, choices=list(VALID_API_STYLES), help="chat_completions or responses")
    sp.add_argument("--cli-binary", default=None, help="Override CLI binary name or path (CLI profiles only)")
    sp.add_argument(
        "--reasoning-effort",
        default=None,
        help="Thinking depth: none|minimal|low|medium|high|xhigh|max, or default/clear to unset",
    )
    sp.add_argument("--activate", action="store_true", help="Also set the new profile as active_profile")
    sp.add_argument("--overwrite", action="store_true", help="Overwrite if a profile with this name already exists")
    sp.set_defaults(func=cmd_add_profile)

    sp = sub.add_parser("set-profile", help="Switch active reviewer profile")
    sp.add_argument("--name", required=True, help="Profile name in config.json")
    sp.set_defaults(func=cmd_set_profile)

    sp = sub.add_parser("fetch-models", help="Fetch available models from /models or curated subscription catalog")
    sp.add_argument("--profile", default=None)
    sp.add_argument("--filter", default=None, help="Case-insensitive substring filter for model IDs")
    sp.add_argument("--limit", type=int, default=None, help="Optional positive maximum number of models to return (>= 1)")
    sp.set_defaults(func=cmd_fetch_models)

    sp = sub.add_parser("configure-model", help="Set reviewer model ID, reasoning_effort, or backend options on a profile")
    sp.add_argument("--profile", default=None)
    sp.add_argument("--model", default=None, help="Target model ID")
    sp.add_argument(
        "--reasoning-effort",
        default=None,
        help="Thinking depth: none|minimal|low|medium|high|xhigh|max, or default/clear to unset",
    )
    sp.add_argument("--display-name", default=None, help="Optional human-readable display name")
    sp.add_argument("--api-style", default=None, choices=list(VALID_API_STYLES), help="HTTP API style: chat_completions|responses")
    sp.add_argument(
        "--max-tokens-param",
        default=None,
        choices=list(VALID_MAX_TOKENS_PARAMS),
        help="HTTP token cap field: auto|max_tokens|max_completion_tokens|omit",
    )
    sp.add_argument("--cli-binary", default=None, help="Override CLI binary name or path (CLI profiles only)")
    sp.add_argument("--verify", action="store_true", help="Verify connectivity before saving changes")
    sp.set_defaults(func=cmd_configure_model)

    sp = sub.add_parser("toggle-transcript", help="Enable or disable default transcript saving")
    sp.add_argument("--state", choices=["on", "off"], required=True)
    sp.set_defaults(func=cmd_toggle_transcript)

    sp = sub.add_parser("set-strictness", help="Set default review intensity tier (hobby|engineering; aliases: balanced; advanced: strict|paranoid)")
    sp.add_argument(
        "--level",
        required=True,
        help="Review intensity tier: hobby|engineering (default: engineering; aliases: balanced; advanced: strict|paranoid)",
    )
    sp.set_defaults(func=cmd_set_strictness)

    sp = sub.add_parser("test-connection", help="Test reviewer API or subscription CLI connectivity")
    sp.add_argument("--profile", default=None)
    sp.set_defaults(func=cmd_test_connection)

    sp = sub.add_parser("init-session", help="Initialize a code or doc review session")
    sp.add_argument("--repo", required=True, help="Project/workspace directory path")
    sp.add_argument("--mode", choices=["code", "doc"], required=True)
    sp.add_argument("--title", required=True, help="Short session title")
    sp.add_argument("--profile", default=None)
    sp.add_argument("--max-rounds", type=int, default=None)
    sp.add_argument(
        "--strictness",
        default=None,
        help="Override review intensity tier for this session: hobby|engineering (aliases: balanced; advanced: strict|paranoid)",
    )
    grp = sp.add_mutually_exclusive_group()
    grp.add_argument("--no-transcript", action="store_true")
    grp.add_argument("--with-transcript", action="store_true")
    sp.set_defaults(func=cmd_init_session)

    sp = sub.add_parser("review-code", help="Run external review on current code milestone diff")
    sp.add_argument("--session", required=True, help="Path to session state JSON")
    sp.add_argument("--stage", type=int, required=True, help="Milestone/stage number (1-indexed)")
    sp.add_argument("--round", type=int, required=True, help="Review round number (1-indexed)")
    sp.add_argument("--goal", default=None)
    sp.add_argument("--goal-file", default=None)
    sp.add_argument("--test-output", default=None)
    sp.add_argument("--test-output-file", default=None)
    sp.add_argument("--response", default=None, help="Primary model fixes or rebuttals for this round")
    sp.add_argument("--response-file", default=None)
    sp.add_argument(
        "--base-ref",
        default=None,
        help="Override base commit/ref for diff (reviews whose resolved commit differs from current_base_commit are advisory-only and cannot be committed/completed)",
    )
    sp.add_argument("--profile", default=None)
    sp.add_argument("--no-context", action="store_true", help="Skip surrounding file context")
    sp.set_defaults(func=cmd_review_code)

    sp = sub.add_parser("stage-commit", help="Create local temporary baseline commit for an approved stage")
    sp.add_argument("--session", required=True)
    sp.add_argument("--stage", type=int, required=True)
    sp.add_argument("--summary", required=True, help="Single-line summary for the temporary stage commit")
    sp.add_argument(
        "--allow-dirty-index",
        action="store_true",
        help="Explicitly allow stage-commit when the current real Git index has staged entries (builds commit from baseline+worktree and preserves real index untouched)",
    )
    sp.set_defaults(func=cmd_stage_commit)

    sp = sub.add_parser("review-doc", help="Run external review on finalized architecture/tech doc")
    sp.add_argument("--session", required=True)
    sp.add_argument("--round", type=int, required=True)
    sp.add_argument("--doc-file", required=True)
    sp.add_argument("--constraints", default=None)
    sp.add_argument("--constraints-file", default=None)
    sp.add_argument("--response", default=None)
    sp.add_argument("--response-file", default=None)
    sp.add_argument("--profile", default=None)
    sp.add_argument(
        "--diff-mode",
        default="auto",
        choices=list(VALID_DOC_DIFF_MODES),
        help="Document payload mode on Round 2+: auto (delta for large docs when compact), full, or delta",
    )
    sp.add_argument(
        "--context-manifest-file",
        default=None,
        help="Optional concise repo/cross-file manifest file attached to sharded/large document reviews",
    )
    sp.set_defaults(func=cmd_review_doc)

    sp = sub.add_parser("recover-session", help="Inspect/reconcile pending Git ops, flush pending transcript events, or clear crashed in-flight/index locks")
    sp.add_argument("--session", required=True)
    sp.add_argument(
        "--clear-in-flight",
        action="store_true",
        help="Record an orphaned in_flight_op into abandoned_ops and release the session reservation",
    )
    sp.add_argument(
        "--clear-index-lock",
        action="store_true",
        help="Safely remove an orphaned dual-model-review-owned <git_dir>/index.lock ONLY if its owner PID has exited (never removes external Git locks)",
    )
    sp.add_argument("--reason", default=None, help="Optional reason for clearing an orphaned in_flight_op")
    sp.set_defaults(func=cmd_recover_session)

    sp = sub.add_parser("finalize-session", help="Finalize session and atomically soft-reset temp commits if completed")
    sp.add_argument("--session", required=True)
    sp.add_argument("--outcome", choices=["completed", "escalated", "aborted"], required=True)
    sp.add_argument("--keep-commits", action="store_true")
    sp.add_argument(
        "--human-decision-resolved",
        action="store_true",
        help="Record that direction_tradeoffs in a doc session were explicitly resolved by the user",
    )
    sp.set_defaults(func=cmd_finalize_session)

    return p


def _write_json_stream(stream: Any, payload: dict[str, Any]) -> None:
    """Write machine-readable JSON safely even under restricted non-UTF-8 console encodings."""
    text = json.dumps(payload, ensure_ascii=False, indent=2)
    try:
        print(text, file=stream)
    except UnicodeEncodeError:
        print(json.dumps(payload, ensure_ascii=True, indent=2), file=stream)


def main() -> int:
    parser = build_parser()
    args = parser.parse_args()
    try:
        result = args.func(args)
        _write_json_stream(sys.stdout, result)
        return 0
    except Exception as exc:
        err = {"ok": False, "error": str(exc)}
        _write_json_stream(sys.stderr, err)
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
