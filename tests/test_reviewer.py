"""Local unit and mock-relay tests for dual-model-review reviewer engine."""

from __future__ import annotations

import contextlib
import importlib.util
import io
import json
import os
import re
import shutil
import subprocess
import sys
import tempfile
import threading
import time
import unittest
from http.server import BaseHTTPRequestHandler, HTTPServer
from pathlib import Path
from unittest import mock

PLUGIN_ROOT = Path(__file__).resolve().parent.parent
REVIEWER_PY = PLUGIN_ROOT / "scripts" / "reviewer.py"
MOCK_BEARER_TOKEN = "test-mock-bearer-token-0001"


_CACHED_REVIEWER_MOD = None


def _load_reviewer_module():
    global _CACHED_REVIEWER_MOD
    if _CACHED_REVIEWER_MOD is None:
        spec = importlib.util.spec_from_file_location("dual_model_reviewer", REVIEWER_PY)
        assert spec and spec.loader
        mod = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(mod)
        _CACHED_REVIEWER_MOD = mod
    return _CACHED_REVIEWER_MOD


def _run_cli_subprocess(args: tuple[str, ...], env: dict[str, str]) -> tuple[int, dict]:
    proc = subprocess.run(
        [sys.executable, str(REVIEWER_PY), *args],
        env=env,
        capture_output=True,
        text=True,
        encoding="utf-8",
    )
    raw = proc.stdout if proc.returncode == 0 else proc.stderr
    return proc.returncode, json.loads(raw)


def _run_cli_in_process(
    args: tuple[str, ...],
    env: dict[str, str],
    default_cfg_path: Path,
    default_sec_path: Path,
) -> tuple[int, dict]:
    mod = _load_reviewer_module()
    eff_cfg = Path(env.get("DUAL_REVIEW_CONFIG_PATH") or default_cfg_path)
    eff_sec = Path(env.get("DUAL_REVIEW_SECRETS_PATH") or default_sec_path)
    out_buf = io.StringIO()
    err_buf = io.StringIO()
    with (
        mock.patch.dict(os.environ, env, clear=True),
        mock.patch.object(mod, "CONFIG_PATH", eff_cfg),
        mock.patch.object(mod, "SECRETS_PATH", eff_sec),
        mock.patch.object(mod.time, "sleep", lambda _s: None),
        mock.patch.object(sys, "argv", [str(REVIEWER_PY), *args]),
        contextlib.redirect_stdout(out_buf),
        contextlib.redirect_stderr(err_buf),
    ):
        try:
            code = mod.main()
        except SystemExit as exc:
            code = int(exc.code) if isinstance(exc.code, int) else (1 if exc.code else 0)
    raw = out_buf.getvalue() if code == 0 else err_buf.getvalue()
    return code, json.loads(raw)


class _MockState:
    models_payload: dict = {}
    models_responses: list[tuple] = []
    chat_responses: list[tuple] = []
    responses_api_responses: list[tuple[int, dict | str, str]] = []
    redirect_location: str | None = None
    get_requests: list[str] = []
    post_requests: list[tuple[str, dict]] = []
    user_agents: list[tuple[str, str]] = []

    @classmethod
    def reset(cls) -> None:
        cls.models_payload = {}
        cls.models_responses = []
        cls.chat_responses = []
        cls.responses_api_responses = []
        cls.redirect_location = None
        cls.get_requests = []
        cls.post_requests = []
        cls.user_agents = []


class _MockRelayHandler(BaseHTTPRequestHandler):
    def log_message(self, format: str, *args) -> None:
        return

    def do_GET(self) -> None:
        if self.headers.get("Authorization") != f"Bearer {MOCK_BEARER_TOKEN}":
            self.send_response(401)
            self.end_headers()
            self.wfile.write(b'{"error":"unauthorized"}')
            return
        _MockState.get_requests.append(self.path)
        _MockState.user_agents.append((self.path, self.headers.get("User-Agent") or ""))
        if _MockState.redirect_location:
            self.send_response(302)
            self.send_header("Location", _MockState.redirect_location)
            self.end_headers()
            return
        if self.path != "/v1/models":
            self.send_response(404)
            self.end_headers()
            self.wfile.write(json.dumps({"error": f"unexpected path {self.path}"}).encode("utf-8"))
            return
        if _MockState.models_responses:
            status, body = _MockState.models_responses.pop(0)
        else:
            status, body = 200, _MockState.models_payload
        self.send_response(status)
        self.send_header("Content-Type", "application/json; charset=utf-8")
        self.end_headers()
        self.wfile.write(json.dumps(body).encode("utf-8"))

    def do_POST(self) -> None:
        if self.headers.get("Authorization") != f"Bearer {MOCK_BEARER_TOKEN}":
            self.send_response(401)
            self.end_headers()
            self.wfile.write(b'{"error":"unauthorized"}')
            return
        length = int(self.headers.get("Content-Length", "0"))
        req_body = json.loads(self.rfile.read(length).decode("utf-8"))
        _MockState.post_requests.append((self.path, req_body))
        _MockState.user_agents.append((self.path, self.headers.get("User-Agent") or ""))
        if _MockState.redirect_location:
            self.send_response(302)
            self.send_header("Location", _MockState.redirect_location)
            self.end_headers()
            return
        if self.path == "/v1/responses":
            if _MockState.responses_api_responses:
                status, body, content_type = _MockState.responses_api_responses.pop(0)
            else:
                status, body, content_type = (
                    200,
                    {
                        "status": "completed",
                        "output_text": "OK",
                        "usage": {
                            "input_tokens": 11,
                            "output_tokens": 4,
                            "output_tokens_details": {"reasoning_tokens": 2},
                            "total_tokens": 15,
                        },
                    },
                    "application/json; charset=utf-8",
                )
            self.send_response(status)
            self.send_header("Content-Type", content_type)
            self.end_headers()
            if isinstance(body, str):
                self.wfile.write(body.encode("utf-8"))
            else:
                self.wfile.write(json.dumps(body).encode("utf-8"))
            return
        if self.path != "/v1/chat/completions":
            self.send_response(404)
            self.end_headers()
            self.wfile.write(json.dumps({"error": f"unexpected path {self.path}"}).encode("utf-8"))
            return
        if _MockState.chat_responses:
            entry = _MockState.chat_responses.pop(0)
            if len(entry) == 3:
                status, body, content_type = entry
            else:
                status, body = entry
                content_type = "application/json; charset=utf-8"
        else:
            status, body, content_type = (
                200,
                {
                    "choices": [{"message": {"content": "OK"}, "finish_reason": "stop"}],
                    "usage": {"prompt_tokens": 10, "completion_tokens": 2, "total_tokens": 12},
                },
                "application/json; charset=utf-8",
            )
        self.send_response(status)
        self.send_header("Content-Type", content_type)
        self.end_headers()
        if isinstance(body, str):
            self.wfile.write(body.encode("utf-8"))
        else:
            self.wfile.write(json.dumps(body).encode("utf-8"))


class ReviewerModelControlsTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.server = HTTPServer(("127.0.0.1", 0), _MockRelayHandler)
        cls.port = cls.server.server_address[1]
        cls.thread = threading.Thread(target=cls.server.serve_forever, daemon=True)
        cls.thread.start()

    @classmethod
    def tearDownClass(cls) -> None:
        cls.server.shutdown()
        cls.server.server_close()

    def setUp(self) -> None:
        _MockState.reset()
        self.tmp_dir = Path(tempfile.mkdtemp(prefix="dmr-unit-"))
        self.cfg_path = self.tmp_dir / "config.json"
        self.sec_path = self.tmp_dir / "secrets.local.json"
        self._write_config(f"http://127.0.0.1:{self.port}/v1")
        self.sec_path.write_text(
            json.dumps({"default": MOCK_BEARER_TOKEN, "profiles": {"gpt-mock-relay": MOCK_BEARER_TOKEN}}),
            encoding="utf-8",
        )
        self.env = os.environ.copy()
        self.env["DUAL_REVIEW_CONFIG_PATH"] = str(self.cfg_path)
        self.env["DUAL_REVIEW_SECRETS_PATH"] = str(self.sec_path)
        _MockState.models_payload = {
            "data": [
                {"id": "gpt-mock-relay", "owned_by": "openai"},
                {"id": "gpt-5.4-pro", "owned_by": "openai"},
                {"id": "claude-opus-4-6", "owned_by": "anthropic"},
                {"id": "gpt-mock-relay", "owned_by": "openai"},  # duplicate id
            ]
        }

    def tearDown(self) -> None:
        shutil.rmtree(self.tmp_dir, ignore_errors=True)

    def _write_config(self, base_url: str, extra_body: dict | None = None, max_retries: int = 0) -> None:
        self.cfg_path.write_text(
            json.dumps(
                {
                    "active_profile": "gpt-mock-relay",
                    "max_rounds": 3,
                    "save_transcript": True,
                    "transcript_dir_name": ".dual-model-review",
                    "profiles": {
                        "gpt-mock-relay": {
                            "display_name": "Mock Relay Model",
                            "base_url": base_url,
                            "model": "gpt-mock-relay",
                            "api_key_env": "DUAL_REVIEW_API_KEY",
                            "timeout_sec": 30,
                            "max_retries": max_retries,
                            "stream": False,
                            "temperature": None,
                            "extra_body": extra_body if extra_body is not None else {},
                        }
                    },
                },
                indent=2,
            ),
            encoding="utf-8",
        )

    def run_cli(self, *args: str) -> tuple[int, dict]:
        return _run_cli_in_process(args, self.env, self.cfg_path, self.sec_path)

    def run_cli_subprocess(self, *args: str) -> tuple[int, dict]:
        return _run_cli_subprocess(args, self.env)

    def test_cli_real_subprocess_smoke(self) -> None:
        """Smoke-test real subprocess CLI entrypoint, env path resolution, and stdout/stderr JSON exit codes."""
        code_ok, data_ok = self.run_cli_subprocess("profiles")
        self.assertEqual(code_ok, 0)
        self.assertEqual(data_ok["active_profile"], "gpt-mock-relay")
        self.assertEqual(Path(data_ok["config_path"]).resolve(), self.cfg_path.resolve())
        self.assertEqual(Path(data_ok["secrets_path"]).resolve(), self.sec_path.resolve())

        code_err, data_err = self.run_cli_subprocess("set-profile", "--name", "does-not-exist")
        self.assertEqual(code_err, 1)
        self.assertFalse(data_err["ok"])
        self.assertIn("does not exist", data_err["error"])

    def test_fetch_models_sort_dedup_filter_and_case_tiebreak(self) -> None:
        code, data = self.run_cli("fetch-models")
        self.assertEqual(code, 0)
        self.assertTrue(data["ok"])
        self.assertEqual(data["total_count"], 3)
        self.assertEqual([m["id"] for m in data["models"]], ["claude-opus-4-6", "gpt-5.4-pro", "gpt-mock-relay"])

        code, filtered = self.run_cli("fetch-models", "--filter", "GPT", "--limit", "1")
        self.assertEqual(code, 0)
        self.assertEqual(filtered["matched_count"], 2)
        self.assertEqual([m["id"] for m in filtered["models"]], ["gpt-5.4-pro"])

        order_a = [{"id": "model-a"}, {"id": "Model-A"}, {"id": "model-b"}]
        order_b = [{"id": "Model-A"}, {"id": "model-a"}, {"id": "model-b"}]

        _MockState.models_payload = {"data": order_a}
        code_a, res_a = self.run_cli("fetch-models")
        code_a_lim, res_a_lim = self.run_cli("fetch-models", "--limit", "1")

        _MockState.models_payload = {"data": order_b}
        code_b, res_b = self.run_cli("fetch-models")
        code_b_lim, res_b_lim = self.run_cli("fetch-models", "--limit", "1")

        self.assertEqual(code_a, 0)
        self.assertEqual(code_b, 0)
        self.assertEqual(code_a_lim, 0)
        self.assertEqual(code_b_lim, 0)
        self.assertEqual([m["id"] for m in res_a["models"]], ["Model-A", "model-a", "model-b"])
        self.assertEqual([m["id"] for m in res_b["models"]], [m["id"] for m in res_a["models"]])
        self.assertEqual([m["id"] for m in res_a_lim["models"]], ["Model-A"])
        self.assertEqual([m["id"] for m in res_b_lim["models"]], ["Model-A"])

    def test_fetch_models_rejects_non_positive_limit(self) -> None:
        for bad_limit in ("0", "-1"):
            with self.subTest(limit=bad_limit):
                code, err = self.run_cli("fetch-models", "--limit", bad_limit)
                self.assertNotEqual(code, 0)
                self.assertIn("Invalid --limit", err["error"])

    def test_bidirectional_url_normalization(self) -> None:
        base = f"http://127.0.0.1:{self.port}/v1"
        variants = [
            base,
            f"{base}/",
            f"{base}/models",
            f"{base}/models/",
            f"{base}/chat/completions",
            f"{base}/chat/completions/",
        ]
        for url in variants:
            with self.subTest(base_url=url):
                _MockState.get_requests.clear()
                _MockState.post_requests.clear()
                self._write_config(url)

                code_m, data_m = self.run_cli("fetch-models")
                self.assertEqual(code_m, 0)
                self.assertTrue(data_m["ok"])
                self.assertEqual(_MockState.get_requests, ["/v1/models"])

                code_c, data_c = self.run_cli("configure-model", "--model", "gpt-5.4-pro", "--verify")
                self.assertEqual(code_c, 0)
                self.assertTrue(data_c["verified"])
                self.assertEqual(len(_MockState.post_requests), 1)
                self.assertEqual(_MockState.post_requests[0][0], "/v1/chat/completions")

    def test_fetch_models_retry_behavior(self) -> None:
        mod = _load_reviewer_module()
        mod.CONFIG_PATH = self.cfg_path
        mod.SECRETS_PATH = self.sec_path
        profile = {
            "base_url": f"http://127.0.0.1:{self.port}/v1",
            "model": "gpt-mock-relay",
            "api_key_env": "DUAL_REVIEW_API_KEY",
            "timeout_sec": 10,
            "max_retries": 2,
        }

        with mock.patch.object(mod.time, "sleep") as sleep_mock:
            _MockState.get_requests.clear()
            _MockState.models_responses = [
                (503, {"error": "temporary unavailable"}),
                (200, {"data": [{"id": "gpt-mock-relay"}]}),
            ]
            models = mod.fetch_models_from_relay("gpt-mock-relay", profile)
            self.assertEqual([m["id"] for m in models], ["gpt-mock-relay"])
            self.assertEqual(len(_MockState.get_requests), 2)
            self.assertEqual(sleep_mock.call_count, 1)

            _MockState.get_requests.clear()
            sleep_mock.reset_mock()
            _MockState.models_responses = [
                (429, {"error": "rate limited"}),
                (429, {"error": "rate limited"}),
                (429, {"error": "rate limited"}),
            ]
            with self.assertRaisesRegex(RuntimeError, "HTTP 429"):
                mod.fetch_models_from_relay("gpt-mock-relay", profile)
            self.assertEqual(len(_MockState.get_requests), 3)
            self.assertEqual(sleep_mock.call_count, 2)

            _MockState.get_requests.clear()
            sleep_mock.reset_mock()
            _MockState.models_responses = [(400, {"error": "bad request"})]
            with self.assertRaisesRegex(RuntimeError, "HTTP 400"):
                mod.fetch_models_from_relay("gpt-mock-relay", profile)
            self.assertEqual(len(_MockState.get_requests), 1)
            self.assertEqual(sleep_mock.call_count, 0)

    def test_configure_model_full_effort_contract_and_profiles_output(self) -> None:
        self._write_config(
            f"http://127.0.0.1:{self.port}/v1",
            extra_body={"custom_flag": True},
        )

        for effort in ("none", "minimal", "low", "medium", "high", "xhigh"):
            with self.subTest(set_effort=effort):
                _MockState.post_requests.clear()
                code, res = self.run_cli(
                    "configure-model",
                    "--model", "gpt-5.4-pro",
                    "--reasoning-effort", effort,
                    "--display-name", "GPT 5.4 Pro",
                    "--verify",
                )
                self.assertEqual(code, 0)
                self.assertTrue(res["verified"])
                self.assertEqual(res["current"]["model"], "gpt-5.4-pro")
                self.assertEqual(res["current"]["display_name"], "GPT 5.4 Pro")
                self.assertEqual(res["current"]["reasoning_effort"], effort)
                self.assertEqual(_MockState.post_requests[-1][0], "/v1/chat/completions")
                self.assertEqual(_MockState.post_requests[-1][1].get("model"), "gpt-5.4-pro")
                self.assertEqual(_MockState.post_requests[-1][1].get("reasoning_effort"), effort)

                saved = json.loads(self.cfg_path.read_text(encoding="utf-8"))
                saved_prof = saved["profiles"]["gpt-mock-relay"]
                self.assertEqual(saved_prof["model"], "gpt-5.4-pro")
                self.assertEqual(saved_prof["display_name"], "GPT 5.4 Pro")
                self.assertEqual(saved_prof["extra_body"]["reasoning_effort"], effort)
                self.assertTrue(saved_prof["extra_body"]["custom_flag"])

                p_code, p_data = self.run_cli("profiles")
                self.assertEqual(p_code, 0)
                self.assertEqual(p_data["profiles"][0]["reasoning_effort"], effort)
                self.assertEqual(p_data["profiles"][0]["display_name"], "GPT 5.4 Pro")

        for alias in ("default", "unset", "clear", "auto"):
            with self.subTest(clear_alias=alias):
                set_code, _ = self.run_cli("configure-model", "--reasoning-effort", "high")
                self.assertEqual(set_code, 0)

                code, cleared = self.run_cli("configure-model", "--reasoning-effort", alias)
                self.assertEqual(code, 0)
                self.assertIsNone(cleared["current"]["reasoning_effort"])

                saved = json.loads(self.cfg_path.read_text(encoding="utf-8"))
                saved_extra = saved["profiles"]["gpt-mock-relay"]["extra_body"]
                self.assertNotIn("reasoning_effort", saved_extra)
                self.assertTrue(saved_extra.get("custom_flag"))

                p_code, p_data = self.run_cli("profiles")
                self.assertEqual(p_code, 0)
                self.assertIsNone(p_data["profiles"][0]["reasoning_effort"])

    def test_configure_model_verify_failure_does_not_persist(self) -> None:
        _MockState.chat_responses = [(400, {"error": "unsupported reasoning_effort"})]
        code, err = self.run_cli("configure-model", "--model", "broken-model", "--reasoning-effort", "xhigh", "--verify")
        self.assertNotEqual(code, 0)
        self.assertFalse(err["ok"])
        saved = json.loads(self.cfg_path.read_text(encoding="utf-8"))
        self.assertEqual(saved["profiles"]["gpt-mock-relay"]["model"], "gpt-mock-relay")
        self.assertNotIn("reasoning_effort", saved["profiles"]["gpt-mock-relay"]["extra_body"])

    def test_invalid_reasoning_effort_rejected(self) -> None:
        code, err = self.run_cli("configure-model", "--reasoning-effort", "ultra-max")
        self.assertNotEqual(code, 0)
        self.assertIn("Invalid --reasoning-effort", err["error"])

    def test_raw_secret_in_api_key_env_is_never_leaked_in_error(self) -> None:
        secret_variants = [
            ("hyphenated_secret", "fake-raw-secret-value-12345", True),
            ("identifier_like_secret", "fake_raw_secret_token_98765", False),
        ]
        for label, secret_val, expect_warning in secret_variants:
            with self.subTest(case=label):
                cfg = json.loads(self.cfg_path.read_text(encoding="utf-8"))
                cfg["profiles"]["gpt-mock-relay"]["api_key_env"] = secret_val
                self.cfg_path.write_text(json.dumps(cfg), encoding="utf-8")
                self.sec_path.write_text(json.dumps({"default": "", "profiles": {}}), encoding="utf-8")
                self.env.pop("DUAL_REVIEW_API_KEY", None)

                code, err = self.run_cli("fetch-models")
                self.assertNotEqual(code, 0)
                self.assertNotIn(secret_val, err["error"])
                if expect_warning:
                    self.assertIn("not a valid env var name", err["error"])


class OfficialApiAndSubscriptionCliTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.server = HTTPServer(("127.0.0.1", 0), _MockRelayHandler)
        cls.port = cls.server.server_address[1]
        cls.thread = threading.Thread(target=cls.server.serve_forever, daemon=True)
        cls.thread.start()

    @classmethod
    def tearDownClass(cls) -> None:
        cls.server.shutdown()
        cls.server.server_close()

    def setUp(self) -> None:
        _MockState.reset()
        self.tmp_dir = Path(tempfile.mkdtemp(prefix="dmr-backends-"))
        self.cfg_path = self.tmp_dir / "config.json"
        self.sec_path = self.tmp_dir / "secrets.local.json"
        self.cfg_path.write_text(
            json.dumps(
                {
                    "active_profile": "gpt-mock-relay",
                    "max_rounds": 3,
                    "save_transcript": True,
                    "transcript_dir_name": ".dual-model-review",
                    "profiles": {
                        "gpt-mock-relay": {
                            "display_name": "Mock Relay Model",
                            "base_url": f"http://127.0.0.1:{self.port}/v1",
                            "model": "gpt-5.4",
                            "api_key_env": "DUAL_REVIEW_API_KEY",
                            "timeout_sec": 30,
                            "max_retries": 0,
                            "stream": False,
                            "temperature": 0.2,
                            "extra_body": {"reasoning_effort": "medium"},
                        }
                    },
                },
                indent=2,
            ),
            encoding="utf-8",
        )
        self.sec_path.write_text(
            json.dumps({"default": MOCK_BEARER_TOKEN, "profiles": {}}),
            encoding="utf-8",
        )
        self.env = os.environ.copy()
        self.env["DUAL_REVIEW_CONFIG_PATH"] = str(self.cfg_path)
        self.env["DUAL_REVIEW_SECRETS_PATH"] = str(self.sec_path)

    def tearDown(self) -> None:
        shutil.rmtree(self.tmp_dir, ignore_errors=True)

    def run_cli(self, *args: str, extra_env: dict[str, str] | None = None) -> tuple[int, dict]:
        env = self.env.copy()
        if extra_env:
            env.update(extra_env)
        return _run_cli_in_process(args, env, self.cfg_path, self.sec_path)

    def run_cli_subprocess(self, *args: str, extra_env: dict[str, str] | None = None) -> tuple[int, dict]:
        env = self.env.copy()
        if extra_env:
            env.update(extra_env)
        return _run_cli_subprocess(args, env)

    def _make_fake_cli(self, name: str, py_body: str) -> str:
        script_path = self.tmp_dir / f"{name}_impl.py"
        script_path.write_text(py_body, encoding="utf-8")
        if os.name == "nt":
            wrapper = self.tmp_dir / f"{name}.cmd"
            wrapper.write_text(
                f'@echo off\r\n"{sys.executable}" "{script_path}" %*\r\n',
                encoding="utf-8",
            )
            return str(wrapper)
        wrapper = self.tmp_dir / name
        wrapper.write_text(
            f'#!/bin/sh\nexec "{sys.executable}" "{script_path}" "$@"\n',
            encoding="utf-8",
        )
        os.chmod(wrapper, 0o755)
        return str(wrapper)

    def test_chat_completions_auto_fallbacks_max_completion_tokens_temperature_and_empty_bump(self) -> None:
        _MockState.chat_responses = [
            (400, {"error": {"message": "Unsupported parameter: 'max_tokens' is not supported with this model. Use 'max_completion_tokens' instead."}}),
            (400, {"error": {"message": "Unsupported value: 'temperature' does not support 0.2 with this model."}}),
            (200, {"choices": [{"message": {"content": ""}, "finish_reason": "stop"}], "usage": {"prompt_tokens": 10, "completion_tokens": 256, "total_tokens": 266}}),
            (200, {"choices": [{"message": {"content": "OK"}, "finish_reason": "stop"}], "usage": {"prompt_tokens": 10, "completion_tokens": 20, "total_tokens": 30}}),
        ]
        code, res = self.run_cli("test-connection")
        self.assertEqual(code, 0)
        self.assertTrue(res["ok"])
        self.assertEqual(res["reply"], "OK")
        self.assertEqual(len(_MockState.post_requests), 4)
        # Req 1: max_tokens (reasoning floor 256 applied upfront) + temperature
        self.assertEqual(_MockState.post_requests[0][1].get("max_tokens"), 256)
        self.assertEqual(_MockState.post_requests[0][1].get("temperature"), 0.2)
        # Req 2: swapped to max_completion_tokens >= 256
        self.assertNotIn("max_tokens", _MockState.post_requests[1][1])
        self.assertEqual(_MockState.post_requests[1][1].get("max_completion_tokens"), 256)
        # Req 3: stripped temperature
        self.assertNotIn("temperature", _MockState.post_requests[2][1])
        # Req 4: bumped cap after empty content
        self.assertEqual(_MockState.post_requests[3][1].get("max_completion_tokens"), 1024)

    def test_chat_completions_auto_fallback_to_responses_api_and_explicit_responses_sse(self) -> None:
        _MockState.chat_responses = [
            (404, {"error": {"message": "This model is only supported in v1/responses and not in v1/chat/completions."}})
        ]
        code, res = self.run_cli("test-connection")
        self.assertEqual(code, 0)
        self.assertEqual(res["api_style"], "responses")
        self.assertEqual(res["reply"], "OK")
        self.assertEqual(_MockState.post_requests[0][0], "/v1/chat/completions")
        self.assertEqual(_MockState.post_requests[1][0], "/v1/responses")
        self.assertEqual(_MockState.post_requests[1][1].get("reasoning"), {"effort": "medium"})
        self.assertEqual(_MockState.post_requests[1][1].get("max_output_tokens"), 256)
        self.assertEqual(res["usage"]["reasoning_tokens"], 2)

        # Explicit responses profile with SSE stream and pre-existing nested reasoning.effort + summary
        code_add, _ = self.run_cli(
            "add-profile",
            "--preset",
            "openai-responses",
            "--base-url",
            f"http://127.0.0.1:{self.port}/v1",
            "--activate",
        )
        self.assertEqual(code_add, 0)
        cfg = json.loads(self.cfg_path.read_text(encoding="utf-8"))
        cfg["profiles"]["openai-responses"]["extra_body"] = {
            "reasoning": {"effort": "low", "summary": "auto"},
        }
        self.cfg_path.write_text(json.dumps(cfg), encoding="utf-8")

        sse_body = (
            'data: {"type":"response.output_text.delta","delta":"O"}\n\n'
            'data: {"type":"response.output_text.delta","delta":"K"}\n\n'
            'data: {"type":"response.completed","response":{"status":"completed","usage":{"input_tokens":20,"output_tokens":6,"output_tokens_details":{"reasoning_tokens":3},"total_tokens":26}}}\n\n'
            "data: [DONE]\n\n"
        )
        _MockState.post_requests.clear()
        _MockState.responses_api_responses = [(200, sse_body, "text/event-stream")]
        code_cm, res_cm = self.run_cli("configure-model", "--reasoning-effort", "high", "--verify")
        self.assertEqual(code_cm, 0)
        self.assertTrue(res_cm["verified"])
        self.assertEqual(res_cm["previous"]["reasoning_effort"], "low")
        self.assertEqual(res_cm["current"]["reasoning_effort"], "high")
        self.assertEqual(res_cm["verification"]["usage"]["total_tokens"], 26)
        self.assertEqual(res_cm["verification"]["usage"]["reasoning_tokens"], 3)
        self.assertEqual(_MockState.post_requests[0][0], "/v1/responses")
        self.assertEqual(
            _MockState.post_requests[0][1].get("reasoning"),
            {"summary": "auto", "effort": "high"},
        )
        saved_cfg = json.loads(self.cfg_path.read_text(encoding="utf-8"))
        saved_extra = saved_cfg["profiles"]["openai-responses"]["extra_body"]
        self.assertEqual(saved_extra["reasoning_effort"], "high")
        self.assertEqual(saved_extra["reasoning"], {"summary": "auto"})

        # Clearing reasoning_effort removes both flat and nested effort while preserving summary
        _MockState.post_requests.clear()
        _MockState.responses_api_responses = [(200, sse_body, "text/event-stream")]
        code_clr, res_clr = self.run_cli("configure-model", "--reasoning-effort", "clear", "--verify")
        self.assertEqual(code_clr, 0)
        self.assertIsNone(res_clr["current"]["reasoning_effort"])
        self.assertEqual(_MockState.post_requests[0][1].get("reasoning"), {"summary": "auto"})
        saved_extra2 = json.loads(self.cfg_path.read_text(encoding="utf-8"))["profiles"]["openai-responses"]["extra_body"]
        self.assertNotIn("reasoning_effort", saved_extra2)
        self.assertEqual(saved_extra2["reasoning"], {"summary": "auto"})

    def test_responses_api_incomplete_reasoning_only_and_sse_error_states(self) -> None:
        code_add, _ = self.run_cli(
            "add-profile",
            "--preset",
            "openai-responses",
            "--base-url",
            f"http://127.0.0.1:{self.port}/v1",
            "--activate",
        )
        self.assertEqual(code_add, 0)
        cfg = json.loads(self.cfg_path.read_text(encoding="utf-8"))
        cfg["profiles"]["openai-responses"]["stream"] = False
        cfg["profiles"]["openai-responses"]["max_retries"] = 0
        self.cfg_path.write_text(json.dumps(cfg), encoding="utf-8")

        # 1. Non-stream JSON: status=incomplete (max_output_tokens) with reasoning-only output -> bumps to 1024 and retries
        _MockState.post_requests.clear()
        _MockState.responses_api_responses = [
            (
                200,
                {
                    "status": "incomplete",
                    "incomplete_details": {"reason": "max_output_tokens"},
                    "output": [{"type": "reasoning", "id": "rs_1", "summary": []}],
                    "usage": {"input_tokens": 15, "output_tokens": 256, "total_tokens": 271},
                },
                "application/json",
            ),
            (
                200,
                {
                    "status": "completed",
                    "output": [{"type": "message", "content": [{"type": "output_text", "text": "OK"}]}],
                    "usage": {"input_tokens": 15, "output_tokens": 10, "total_tokens": 25},
                },
                "application/json",
            ),
        ]
        code_inc, res_inc = self.run_cli("test-connection")
        self.assertEqual(code_inc, 0)
        self.assertEqual(res_inc["reply"], "OK")
        self.assertEqual(len(_MockState.post_requests), 2)
        self.assertEqual(_MockState.post_requests[0][1].get("max_output_tokens"), 256)
        self.assertEqual(_MockState.post_requests[1][1].get("max_output_tokens"), 1024)

        # 2. Non-stream JSON: incomplete due to content_filter -> fails immediately without retry
        _MockState.post_requests.clear()
        _MockState.responses_api_responses = [
            (
                200,
                {"status": "incomplete", "incomplete_details": {"reason": "content_filter"}, "output": []},
                "application/json",
            )
        ]
        code_cf, err_cf = self.run_cli("test-connection")
        self.assertNotEqual(code_cf, 0)
        self.assertIn("content_filter", err_cf["error"])
        self.assertEqual(len(_MockState.post_requests), 1)

        # 3. SSE streaming edge cases
        cfg["profiles"]["openai-responses"]["stream"] = True
        self.cfg_path.write_text(json.dumps(cfg), encoding="utf-8")

        # 3a. delta followed by response.incomplete (max_output_tokens) -> bumps cap & retries (does NOT accept partial text)
        _MockState.post_requests.clear()
        sse_incomplete = (
            'data: {"type":"response.output_text.delta","delta":"PARTIAL"}\n\n'
            'data: {"type":"response.incomplete","response":{"status":"incomplete","incomplete_details":{"reason":"max_output_tokens"}}}\n\n'
        )
        sse_ok = (
            'data: {"type":"response.output_text.delta","delta":"OK"}\n\n'
            'data: {"type":"response.completed","response":{"status":"completed","usage":{"input_tokens":12,"output_tokens":4,"total_tokens":16}}}\n\n'
        )
        _MockState.responses_api_responses = [
            (200, sse_incomplete, "text/event-stream"),
            (200, sse_ok, "text/event-stream"),
        ]
        code_s1, res_s1 = self.run_cli("test-connection")
        self.assertEqual(code_s1, 0)
        self.assertEqual(res_s1["reply"], "OK")
        self.assertEqual(len(_MockState.post_requests), 2)
        self.assertEqual(_MockState.post_requests[1][1].get("max_output_tokens"), 1024)

        # 3b. delta followed by top-level error event -> fails (never returns partial text)
        _MockState.post_requests.clear()
        sse_error = (
            'data: {"type":"response.output_text.delta","delta":"PARTIAL"}\n\n'
            'data: {"type":"error","error":{"message":"upstream failure"}}\n\n'
        )
        _MockState.responses_api_responses = [(200, sse_error, "text/event-stream")]
        code_s2, err_s2 = self.run_cli("test-connection")
        self.assertNotEqual(code_s2, 0)
        self.assertIn("upstream failure", err_s2["error"])

        # 3c. delta followed by premature EOF without response.completed -> fails
        _MockState.post_requests.clear()
        sse_eof = 'data: {"type":"response.output_text.delta","delta":"PARTIAL"}\n\n'
        _MockState.responses_api_responses = [(200, sse_eof, "text/event-stream")]
        code_s3, err_s3 = self.run_cli("test-connection")
        self.assertNotEqual(code_s3, 0)
        self.assertIn("prematurely", err_s3["error"])

    def test_reasoning_effort_error_mentioning_responses_api_does_not_fallback(self) -> None:
        _MockState.chat_responses = [
            (
                400,
                {
                    "error": {
                        "param": "reasoning_effort",
                        "message": "Invalid reasoning_effort 'xhigh' for this model. Refer to the Responses API documentation.",
                    }
                },
            )
        ]
        code, err = self.run_cli("configure-model", "--model", "gpt-5.4", "--reasoning-effort", "xhigh", "--verify")
        self.assertNotEqual(code, 0)
        self.assertFalse(err["ok"])
        self.assertEqual(len(_MockState.post_requests), 1)
        self.assertEqual(_MockState.post_requests[0][0], "/v1/chat/completions")
        saved = json.loads(self.cfg_path.read_text(encoding="utf-8"))
        self.assertEqual(saved["profiles"]["gpt-mock-relay"]["extra_body"]["reasoning_effort"], "medium")

    def test_placeholder_base_url_rejected(self) -> None:
        cfg = json.loads(self.cfg_path.read_text(encoding="utf-8"))
        cfg["profiles"]["gpt-mock-relay"]["base_url"] = "https://your-openai-compatible-relay.example/v1"
        self.cfg_path.write_text(json.dumps(cfg), encoding="utf-8")
        code, err = self.run_cli("test-connection")
        self.assertNotEqual(code, 0)
        self.assertIn("placeholder", err["error"].lower())

    def test_codex_cli_backend_stdin_output_file_usage_and_env_strip(self) -> None:
        capture_file = self.tmp_dir / "codex_capture.json"
        fake_codex = self._make_fake_cli(
            "fake_codex",
            f"""
import json, os, sys
from pathlib import Path
args = sys.argv[1:]
stdin_text = sys.stdin.read()
out_path = None
for i, a in enumerate(args):
    if a == "--output-last-message" and i + 1 < len(args):
        out_path = Path(args[i + 1])
Path({str(capture_file)!r}).write_text(json.dumps({{
    "args": args,
    "stdin": stdin_text,
    "has_codex_key": "CODEX_API_KEY" in os.environ,
    "has_openai_key": "OPENAI_API_KEY" in os.environ,
    "has_openai_base_url": "OPENAI_BASE_URL" in os.environ,
}}), encoding="utf-8")
if out_path is not None:
    out_path.write_text("OK", encoding="utf-8")
print(json.dumps({{"type": "thread.started", "thread_id": "t1"}}))
print(json.dumps({{"type": "turn.completed", "usage": {{"input_tokens": 120, "output_tokens": 18, "reasoning_output_tokens": 7, "total_tokens": 138}}}}))
""",
        )
        code_add, added = self.run_cli(
            "add-profile",
            "--preset",
            "codex-subscription",
            "--cli-binary",
            fake_codex,
            "--reasoning-effort",
            "high",
            "--activate",
        )
        self.assertEqual(code_add, 0)
        self.assertTrue(added["cli_available"])

        conflicting_env = {
            "CODEX_API_KEY": "mock-codex-env-should-be-stripped",
            "OPENAI_API_KEY": "mock-openai-env-should-be-stripped",
            "OPENAI_BASE_URL": "https://relay.invalid/v1",
        }
        code_tc, res = self.run_cli("test-connection", extra_env=conflicting_env)
        self.assertEqual(code_tc, 0)
        self.assertEqual(res["provider"], "codex_cli")
        self.assertEqual(res["reply"], "OK")
        self.assertEqual(res["usage"]["input_tokens"], 120)
        self.assertEqual(res["usage"]["reasoning_tokens"], 7)

        cap = json.loads(capture_file.read_text(encoding="utf-8"))
        self.assertFalse(cap["has_codex_key"])
        self.assertFalse(cap["has_openai_key"])
        self.assertFalse(cap["has_openai_base_url"])
        self.assertIn("exec", cap["args"])
        self.assertIn("read-only", cap["args"])
        self.assertIn("--skip-git-repo-check", cap["args"])
        self.assertIn("--ephemeral", cap["args"])
        self.assertIn("model_reasoning_effort=high", cap["args"])
        self.assertEqual(cap["args"][-1], "-")
        self.assertIn("Connection health check", cap["stdin"])

        # Explicit strip_api_key_env=false preserves all three env vars
        cfg = json.loads(self.cfg_path.read_text(encoding="utf-8"))
        cfg["profiles"]["codex-subscription"]["strip_api_key_env"] = False
        self.cfg_path.write_text(json.dumps(cfg), encoding="utf-8")
        code_tc2, _ = self.run_cli("test-connection", extra_env=conflicting_env)
        self.assertEqual(code_tc2, 0)
        cap2 = json.loads(capture_file.read_text(encoding="utf-8"))
        self.assertTrue(cap2["has_codex_key"])
        self.assertTrue(cap2["has_openai_key"])
        self.assertTrue(cap2["has_openai_base_url"])

        # Curated model discovery & provider-specific effort validation on CLI profile
        code_fm, fm = self.run_cli("fetch-models", "--filter", "gpt-5.4", "--limit", "2")
        self.assertEqual(code_fm, 0)
        self.assertEqual(fm["source"], "curated_subscription_catalog")
        self.assertTrue(any(m["id"] == "gpt-5.4" for m in fm["models"]))
        self.assertNotIn("none", fm["supported_reasoning_efforts"])
        self.assertNotIn("max", fm["supported_reasoning_efforts"])

        code_bad_eff, err_bad_eff = self.run_cli("configure-model", "--reasoning-effort", "none", "--verify")
        self.assertNotEqual(code_bad_eff, 0)
        self.assertIn("Invalid --reasoning-effort", err_bad_eff["error"])
        self.assertEqual(
            json.loads(self.cfg_path.read_text(encoding="utf-8"))["profiles"]["codex-subscription"]["extra_body"]["reasoning_effort"],
            "high",
        )

        code_cm, cm = self.run_cli("configure-model", "--model", "gpt-5.3-codex", "--reasoning-effort", "xhigh", "--verify")
        self.assertEqual(code_cm, 0)
        self.assertTrue(cm["verified"])
        self.assertEqual(cm["current"]["model"], "gpt-5.3-codex")

    def test_claude_cli_backend_envelope_usage_and_error_handling(self) -> None:
        capture_file = self.tmp_dir / "claude_capture.json"
        fake_claude = self._make_fake_cli(
            "fake_claude",
            f"""
import json, os, sys
from pathlib import Path
args = sys.argv[1:]
stdin_text = sys.stdin.read()
Path({str(capture_file)!r}).write_text(json.dumps({{
    "args": args,
    "stdin": stdin_text,
    "has_anthropic_key": "ANTHROPIC_API_KEY" in os.environ,
}}), encoding="utf-8")
if os.environ.get("FAKE_CLAUDE_FAIL") == "1":
    print(json.dumps({{"is_error": True, "result": "Not logged in. Please run claude login."}}))
    sys.exit(0)
print(json.dumps({{
    "type": "result",
    "is_error": False,
    "result": "OK",
    "usage": {{"input_tokens": 50, "cache_read_input_tokens": 100, "output_tokens": 9}},
}}))
""",
        )
        code_add, _ = self.run_cli(
            "add-profile",
            "--preset",
            "claude-subscription",
            "--cli-binary",
            fake_claude,
            "--reasoning-effort",
            "max",
            "--activate",
        )
        self.assertEqual(code_add, 0)

        code_ok, res = self.run_cli("test-connection", extra_env={"ANTHROPIC_API_KEY": "mock-anthropic-env-strip-me"})
        self.assertEqual(code_ok, 0)
        self.assertEqual(res["provider"], "claude_cli")
        self.assertEqual(res["reply"], "OK")
        self.assertEqual(res["usage"]["input_tokens"], 150)
        self.assertEqual(res["usage"]["output_tokens"], 9)
        cap = json.loads(capture_file.read_text(encoding="utf-8"))
        self.assertFalse(cap["has_anthropic_key"])
        self.assertIn("--effort", cap["args"])
        self.assertIn("max", cap["args"])
        self.assertIn("Connection health check", cap["stdin"])

        code_err, err = self.run_cli("test-connection", extra_env={"FAKE_CLAUDE_FAIL": "1"})
        self.assertNotEqual(code_err, 0)
        self.assertIn("Not logged in", err["error"])

    def test_gemini_and_copilot_and_custom_cli_backends(self) -> None:
        # 1. Gemini CLI
        fake_gemini = self._make_fake_cli(
            "fake_gemini",
            """
import json, os, sys
_ = sys.stdin.read()
assert "GEMINI_API_KEY" not in os.environ
print(json.dumps({
    "response": "OK",
    "stats": {
        "models": {
            "gemini-2.5-pro": {"tokens": {"prompt": 80, "candidates": 12, "thoughts": 15, "total": 107}}
        }
    }
}))
""",
        )
        code_g, _ = self.run_cli("add-profile", "--preset", "gemini-subscription", "--cli-binary", fake_gemini)
        self.assertEqual(code_g, 0)
        code_gt, res_g = self.run_cli(
            "test-connection",
            "--profile",
            "gemini-subscription",
            extra_env={"GEMINI_API_KEY": "strip-gemini-key"},
        )
        self.assertEqual(code_gt, 0)
        self.assertEqual(res_g["reply"], "OK")
        self.assertEqual(res_g["usage"]["input_tokens"], 80)
        self.assertEqual(res_g["usage"]["reasoning_tokens"], 15)
        self.assertEqual(res_g["usage"]["total_tokens"], 107)

        # 2. Copilot CLI (reads @review_prompt.md in isolated temp cwd)
        fake_copilot = self._make_fake_cli(
            "fake_copilot",
            """
import sys
from pathlib import Path
args = sys.argv[1:]
assert "--silent" in args
assert "--no-ask-user" in args
prompt_file = Path("review_prompt.md")
assert prompt_file.is_file()
content = prompt_file.read_text(encoding="utf-8")
assert "Connection health check" in content
print("OK")
""",
        )
        code_cp, _ = self.run_cli("add-profile", "--preset", "copilot-subscription", "--cli-binary", fake_copilot)
        self.assertEqual(code_cp, 0)
        code_cpt, res_cp = self.run_cli("test-connection", "--profile", "copilot-subscription")
        self.assertEqual(code_cpt, 0)
        self.assertEqual(res_cp["reply"], "OK")

        # 3. Custom CLI (output_file + json_field modes)
        fake_custom = self._make_fake_cli(
            "fake_custom",
            """
import json, sys
from pathlib import Path
args = sys.argv[1:]
mode = args[0]
prompt_file = Path(args[1])
out_file = Path(args[2])
model = args[3]
assert prompt_file.is_file()
if mode == "file":
    out_file.write_text(f"OK:{model}", encoding="utf-8")
else:
    print(json.dumps({"answer": f"OK:{model}", "usage": {"input_tokens": 7, "output_tokens": 3, "total_tokens": 10}}))
""",
        )
        code_cu, _ = self.run_cli("add-profile", "--preset", "custom-cli", "--model", "my-sub-model")
        self.assertEqual(code_cu, 0)
        cfg = json.loads(self.cfg_path.read_text(encoding="utf-8"))
        cfg["profiles"]["custom-cli"].update(
            {
                "cli_binary": fake_custom,
                "command": [fake_custom, "file", "{prompt_file}", "{output_file}", "{model}"],
                "stdin_mode": "none",
                "output_mode": "output_file",
            }
        )
        self.cfg_path.write_text(json.dumps(cfg), encoding="utf-8")
        code_cut1, res_cu1 = self.run_cli("test-connection", "--profile", "custom-cli")
        self.assertEqual(code_cut1, 0)
        self.assertEqual(res_cu1["reply"], "OK:my-sub-model")

        cfg["profiles"]["custom-cli"].update(
            {
                "command": [fake_custom, "json", "{prompt_file}", "{output_file}", "{model}"],
                "output_mode": "json_field",
                "output_json_field": "answer",
            }
        )
        self.cfg_path.write_text(json.dumps(cfg), encoding="utf-8")
        code_cut2, res_cu2 = self.run_cli("test-connection", "--profile", "custom-cli")
        self.assertEqual(code_cut2, 0)
        self.assertEqual(res_cu2["reply"], "OK:my-sub-model")
        self.assertEqual(res_cu2["usage"]["total_tokens"], 10)

    def test_missing_cli_binary_and_duplicate_profile_guards(self) -> None:
        code_add, _ = self.run_cli(
            "add-profile",
            "--preset",
            "codex-subscription",
            "--cli-binary",
            "definitely-nonexistent-codex-bin-xyz",
        )
        self.assertEqual(code_add, 0)
        code_dup, err_dup = self.run_cli("add-profile", "--preset", "codex-subscription")
        self.assertNotEqual(code_dup, 0)
        self.assertIn("--overwrite", err_dup["error"])

        code_p, profs = self.run_cli("profiles")
        self.assertEqual(code_p, 0)
        codex_entry = [p for p in profs["profiles"] if p["name"] == "codex-subscription"][0]
        self.assertFalse(codex_entry["cli_available"])
        self.assertFalse(codex_entry["ready"])
        self.assertEqual(codex_entry["auth_mode"], "subscription_cli")

        code_tc, err_tc = self.run_cli("test-connection", "--profile", "codex-subscription")
        self.assertNotEqual(code_tc, 0)
        self.assertIn("not found on PATH", err_tc["error"])
        self.assertIn("codex login", err_tc["error"])

    def test_provider_reasoning_effort_capabilities_prevent_silent_ignore(self) -> None:
        fake_gemini = self._make_fake_cli("fake_gemini_cap", 'import json, sys; sys.stdin.read(); print(json.dumps({"response": "OK"}))')
        fake_claude = self._make_fake_cli("fake_claude_cap", 'import json, sys; sys.stdin.read(); print(json.dumps({"is_error": False, "result": "OK"}))')
        self.assertEqual(self.run_cli("add-profile", "--preset", "gemini-subscription", "--cli-binary", fake_gemini)[0], 0)
        self.assertEqual(self.run_cli("add-profile", "--preset", "copilot-subscription", "--cli-binary", fake_gemini)[0], 0)
        self.assertEqual(self.run_cli("add-profile", "--preset", "claude-subscription", "--cli-binary", fake_claude)[0], 0)

        code_fm_g, fm_g = self.run_cli("fetch-models", "--profile", "gemini-subscription")
        self.assertEqual(code_fm_g, 0)
        self.assertEqual(fm_g["supported_reasoning_efforts"], [])

        code_fm_cp, fm_cp = self.run_cli("fetch-models", "--profile", "copilot-subscription")
        self.assertEqual(code_fm_cp, 0)
        self.assertEqual(fm_cp["supported_reasoning_efforts"], [])

        code_fm_c, fm_c = self.run_cli("fetch-models", "--profile", "claude-subscription")
        self.assertEqual(code_fm_c, 0)
        self.assertEqual(fm_c["supported_reasoning_efforts"], ["low", "medium", "high", "xhigh", "max", "default"])

        # Setting reasoning_effort on unsupported CLI fails and does NOT persist
        code_bad_g, err_bad_g = self.run_cli("configure-model", "--profile", "gemini-subscription", "--reasoning-effort", "high", "--verify")
        self.assertNotEqual(code_bad_g, 0)
        self.assertIn("does not support --reasoning-effort", err_bad_g["error"])
        saved_g = json.loads(self.cfg_path.read_text(encoding="utf-8"))["profiles"]["gemini-subscription"]
        self.assertNotIn("reasoning_effort", saved_g.get("extra_body") or {})

        # Setting unsupported level on Claude CLI fails and does NOT persist
        code_bad_c, err_bad_c = self.run_cli("configure-model", "--profile", "claude-subscription", "--reasoning-effort", "minimal", "--verify")
        self.assertNotEqual(code_bad_c, 0)
        self.assertIn("Invalid --reasoning-effort", err_bad_c["error"])
        saved_c = json.loads(self.cfg_path.read_text(encoding="utf-8"))["profiles"]["claude-subscription"]
        self.assertEqual(saved_c["extra_body"]["reasoning_effort"], "high")

        # Clearing on unsupported CLI still succeeds cleanly
        code_clr_g, _ = self.run_cli("configure-model", "--profile", "gemini-subscription", "--reasoning-effort", "default")
        self.assertEqual(code_clr_g, 0)

    def test_windows_cmd_safety_and_npm_shim_bypass(self) -> None:
        mod = _load_reviewer_module()

        # Verify npm .cmd shim direct node.exe bypass resolution
        if os.name == "nt":
            shim_dir = self.tmp_dir / "npm bin"
            js_dir = shim_dir / "node_modules" / "@openai" / "codex" / "bin"
            js_dir.mkdir(parents=True, exist_ok=True)
            js_file = js_dir / "codex.js"
            js_file.write_text("console.log('ok');\n", encoding="utf-8")
            fake_node = shim_dir / "node.exe"
            fake_node.write_bytes(b"")
            shim_cmd = shim_dir / "codex.cmd"
            shim_cmd.write_text(
                '@ECHO off\r\n"%_prog%"  "%dp0%\\node_modules\\@openai\\codex\\bin\\codex.js" %*\r\n',
                encoding="utf-8",
            )
            bypassed = mod._resolve_windows_batch_bypass(str(shim_cmd))
            self.assertEqual(bypassed, [str(fake_node), str(js_file.resolve())])

            # Verify safe spaces in paths work cleanly through .cmd wrapper
            space_dir = self.tmp_dir / "dir with spaces"
            space_dir.mkdir(parents=True, exist_ok=True)
            script_path = space_dir / "echo_model.py"
            script_path.write_text(
                "import sys; from pathlib import Path; Path(sys.argv[2]).write_text('OK:' + sys.argv[1], encoding='utf-8')",
                encoding="utf-8",
            )
            cmd_wrapper = space_dir / "safe_tool.cmd"
            cmd_wrapper.write_text(
                f'@echo off\r\n"{sys.executable}" "{script_path}" %*\r\n',
                encoding="utf-8",
            )
            self.assertEqual(self.run_cli("add-profile", "--preset", "custom-cli", "--model", "safe-model-v1")[0], 0)
            cfg = json.loads(self.cfg_path.read_text(encoding="utf-8"))
            cfg["profiles"]["custom-cli"].update(
                {
                    "cli_binary": str(cmd_wrapper),
                    "command": [str(cmd_wrapper), "{model}", "{output_file}"],
                    "stdin_mode": "none",
                    "output_mode": "output_file",
                }
            )
            self.cfg_path.write_text(json.dumps(cfg), encoding="utf-8")
            code_safe, res_safe = self.run_cli("test-connection", "--profile", "custom-cli")
            self.assertEqual(code_safe, 0)
            self.assertEqual(res_safe["reply"], "OK:safe-model-v1")

            # Verify cmd.exe injection / variable expansion characters are rejected before execution
            pwn_marker = self.tmp_dir / "pwned.txt"
            unsafe_models = [
                f"bad&echo pwn>{pwn_marker}",
                "bad|whoami",
                "%TEMP%",
                "!PATH!",
                "bad^arg",
                'bad"quote',
                "bad\nline",
            ]
            for bad_val in unsafe_models:
                with self.subTest(bad_model=bad_val):
                    cfg["profiles"]["custom-cli"]["model"] = bad_val
                    self.cfg_path.write_text(json.dumps(cfg), encoding="utf-8")
                    code_bad, err_bad = self.run_cli("test-connection", "--profile", "custom-cli")
                    self.assertNotEqual(code_bad, 0)
                    self.assertIn("Unsafe Windows .cmd/.bat argument rejected", err_bad["error"])
                    self.assertFalse(pwn_marker.exists())

    def test_token_limit_normalization_extra_body_omit_and_fallback_cleanliness(self) -> None:
        # 1. extra_body.max_tokens must not conflict with max_completion_tokens or downgrade reasoning floor
        cfg = json.loads(self.cfg_path.read_text(encoding="utf-8"))
        cfg["profiles"]["gpt-mock-relay"]["max_tokens_param"] = "max_completion_tokens"
        cfg["profiles"]["gpt-mock-relay"]["extra_body"] = {
            "reasoning_effort": "medium",
            "max_tokens": 64,
            "max_output_tokens": 32,
        }
        self.cfg_path.write_text(json.dumps(cfg), encoding="utf-8")

        _MockState.post_requests.clear()
        code1, _ = self.run_cli("test-connection")
        self.assertEqual(code1, 0)
        body1 = _MockState.post_requests[0][1]
        self.assertEqual(body1.get("max_completion_tokens"), 256)
        self.assertNotIn("max_tokens", body1)
        self.assertNotIn("max_output_tokens", body1)

        # 2. max_tokens_param='omit' strips all token limit fields even if present in extra_body
        cfg["profiles"]["gpt-mock-relay"]["max_tokens_param"] = "omit"
        cfg["profiles"]["gpt-mock-relay"]["extra_body"] = {
            "reasoning_effort": "medium",
            "max_tokens": 64,
            "max_completion_tokens": 128,
            "max_output_tokens": 32,
        }
        self.cfg_path.write_text(json.dumps(cfg), encoding="utf-8")

        _MockState.post_requests.clear()
        code2, _ = self.run_cli("test-connection")
        self.assertEqual(code2, 0)
        body2 = _MockState.post_requests[0][1]
        self.assertNotIn("max_tokens", body2)
        self.assertNotIn("max_completion_tokens", body2)
        self.assertNotIn("max_output_tokens", body2)

        # 3. Auto-fallback from chat/completions to /v1/responses does not leak chat token fields or downgrade floor
        cfg["profiles"]["gpt-mock-relay"]["max_tokens_param"] = "auto"
        cfg["profiles"]["gpt-mock-relay"]["extra_body"] = {
            "reasoning_effort": "medium",
            "max_tokens": 64,
            "max_output_tokens": 32,
        }
        self.cfg_path.write_text(json.dumps(cfg), encoding="utf-8")

        _MockState.post_requests.clear()
        _MockState.chat_responses = [
            (404, {"error": {"message": "This model is only supported in v1/responses and not in v1/chat/completions."}})
        ]
        code3, res3 = self.run_cli("test-connection")
        self.assertEqual(code3, 0)
        self.assertEqual(res3["api_style"], "responses")
        resp_body = _MockState.post_requests[1][1]
        self.assertEqual(resp_body.get("max_output_tokens"), 256)
        self.assertNotIn("max_tokens", resp_body)
        self.assertNotIn("max_completion_tokens", resp_body)

    def test_bidirectional_token_param_swap_without_hint_and_value_error_guard(self) -> None:
        # 1. Forward swap: server only says max_tokens is unsupported (does NOT mention max_completion_tokens)
        _MockState.post_requests.clear()
        _MockState.chat_responses = [
            (
                400,
                {
                    "error": {
                        "param": "max_tokens",
                        "code": "unsupported_parameter",
                        "message": "Unsupported parameter: 'max_tokens'",
                    }
                },
            ),
            (200, {"choices": [{"message": {"content": "OK"}, "finish_reason": "stop"}], "usage": {"prompt_tokens": 5, "completion_tokens": 2, "total_tokens": 7}}),
        ]
        code_fwd, res_fwd = self.run_cli("test-connection")
        self.assertEqual(code_fwd, 0)
        self.assertEqual(res_fwd["reply"], "OK")
        self.assertEqual(len(_MockState.post_requests), 2)
        self.assertEqual(_MockState.post_requests[0][1].get("max_tokens"), 256)
        self.assertEqual(_MockState.post_requests[1][1].get("max_completion_tokens"), 256)
        self.assertNotIn("max_tokens", _MockState.post_requests[1][1])

        # 2. Reverse swap: server only says max_completion_tokens is unknown (does NOT mention max_tokens)
        cfg = json.loads(self.cfg_path.read_text(encoding="utf-8"))
        cfg["profiles"]["gpt-mock-relay"]["max_tokens_param"] = "max_completion_tokens"
        self.cfg_path.write_text(json.dumps(cfg), encoding="utf-8")

        _MockState.post_requests.clear()
        _MockState.chat_responses = [
            (
                400,
                {
                    "error": {
                        "param": "max_completion_tokens",
                        "code": "unknown_parameter",
                        "message": "Unknown parameter: 'max_completion_tokens'",
                    }
                },
            ),
            (200, {"choices": [{"message": {"content": "OK"}, "finish_reason": "stop"}], "usage": {"prompt_tokens": 5, "completion_tokens": 2, "total_tokens": 7}}),
        ]
        code_rev, res_rev = self.run_cli("test-connection")
        self.assertEqual(code_rev, 0)
        self.assertEqual(res_rev["reply"], "OK")
        self.assertEqual(len(_MockState.post_requests), 2)
        self.assertEqual(_MockState.post_requests[0][1].get("max_completion_tokens"), 256)
        self.assertEqual(_MockState.post_requests[1][1].get("max_tokens"), 256)
        self.assertNotIn("max_completion_tokens", _MockState.post_requests[1][1])

        # 3. Value-range error must NOT trigger parameter swap
        cfg["profiles"]["gpt-mock-relay"]["max_tokens_param"] = "max_tokens"
        self.cfg_path.write_text(json.dumps(cfg), encoding="utf-8")
        _MockState.post_requests.clear()
        _MockState.chat_responses = [
            (
                400,
                {
                    "error": {
                        "param": "max_tokens",
                        "code": "invalid_value",
                        "message": "Invalid value for 'max_tokens': must be <= 10.",
                    }
                },
            )
        ]
        code_val, err_val = self.run_cli("test-connection")
        self.assertNotEqual(code_val, 0)
        self.assertIn("must be <= 10", err_val["error"])
        self.assertEqual(len(_MockState.post_requests), 1)

    def test_structured_cli_rejects_metadata_only_empty_or_corrupt_json_on_verify(self) -> None:
        # 1. Codex: exits 0 with only thread.started + turn.completed (no last_message, no agent_message)
        fake_codex_meta = self._make_fake_cli(
            "fake_codex_meta",
            """
import json, sys
sys.stdin.read()
print(json.dumps({"type": "thread.started", "thread_id": "t1"}))
print(json.dumps({"type": "turn.completed", "usage": {"input_tokens": 10, "output_tokens": 0, "total_tokens": 10}}))
""",
        )
        self.assertEqual(self.run_cli("add-profile", "--preset", "codex-subscription", "--cli-binary", fake_codex_meta)[0], 0)
        code_cm_cx, err_cx = self.run_cli("configure-model", "--profile", "codex-subscription", "--model", "new-codex", "--verify")
        self.assertNotEqual(code_cm_cx, 0)
        self.assertIn("without producing an assistant message", err_cx["error"])
        self.assertEqual(
            json.loads(self.cfg_path.read_text(encoding="utf-8"))["profiles"]["codex-subscription"]["model"],
            "gpt-5.4",
        )

        # 2. Claude: exits 0 with corrupt JSON or metadata-only JSON (missing result)
        fake_claude_bad = self._make_fake_cli(
            "fake_claude_bad",
            """
import json, os, sys
sys.stdin.read()
if os.environ.get("MODE") == "corrupt":
    print("NOT-JSON-BANNER")
else:
    print(json.dumps({"type": "result", "is_error": False, "usage": {"input_tokens": 5, "output_tokens": 0}}))
""",
        )
        self.assertEqual(self.run_cli("add-profile", "--preset", "claude-subscription", "--cli-binary", fake_claude_bad)[0], 0)
        for mode_val, expected_msg in (("corrupt", "invalid JSON"), ("meta", "did not contain a non-empty 'result'")):
            with self.subTest(claude_mode=mode_val):
                code_c, err_c = self.run_cli(
                    "configure-model",
                    "--profile",
                    "claude-subscription",
                    "--model",
                    "new-claude",
                    "--verify",
                    extra_env={"MODE": mode_val},
                )
                self.assertNotEqual(code_c, 0)
                self.assertIn(expected_msg, err_c["error"])
                self.assertEqual(
                    json.loads(self.cfg_path.read_text(encoding="utf-8"))["profiles"]["claude-subscription"]["model"],
                    "claude-opus-4-6",
                )

        # 3. Gemini: exits 0 with stats-only JSON (missing response) or corrupt JSON
        fake_gemini_bad = self._make_fake_cli(
            "fake_gemini_bad",
            """
import json, os, sys
sys.stdin.read()
if os.environ.get("MODE") == "corrupt":
    print("WARN: something broke")
else:
    print(json.dumps({"stats": {"models": {"pro": {"tokens": {"prompt": 5, "candidates": 0}}}}}))
""",
        )
        self.assertEqual(self.run_cli("add-profile", "--preset", "gemini-subscription", "--cli-binary", fake_gemini_bad)[0], 0)
        for mode_val, expected_msg in (("corrupt", "invalid JSON"), ("meta", "did not contain a non-empty 'response'")):
            with self.subTest(gemini_mode=mode_val):
                code_g, err_g = self.run_cli(
                    "configure-model",
                    "--profile",
                    "gemini-subscription",
                    "--model",
                    "new-gemini",
                    "--verify",
                    extra_env={"MODE": mode_val},
                )
                self.assertNotEqual(code_g, 0)
                self.assertIn(expected_msg, err_g["error"])
                self.assertEqual(
                    json.loads(self.cfg_path.read_text(encoding="utf-8"))["profiles"]["gemini-subscription"]["model"],
                    "pro",
                )

    def test_custom_cli_reasoning_effort_bound_to_command_args(self) -> None:
        capture_file = self.tmp_dir / "custom_effort_capture.json"
        fake_custom = self._make_fake_cli(
            "fake_custom_eff",
            f"""
import json, sys
from pathlib import Path
Path({str(capture_file)!r}).write_text(json.dumps({{"args": sys.argv[1:]}}), encoding="utf-8")
print("OK")
""",
        )
        self.assertEqual(self.run_cli("add-profile", "--preset", "custom-cli", "--model", "m1")[0], 0)
        cfg = json.loads(self.cfg_path.read_text(encoding="utf-8"))
        # Declaring supported_reasoning_efforts without {reasoning_effort} in command[1:] MUST NOT be trusted
        cfg["profiles"]["custom-cli"].update(
            {
                "cli_binary": fake_custom,
                "command": [fake_custom, "--review"],
                "supported_reasoning_efforts": ["high"],
                "stdin_mode": "combined",
                "output_mode": "stdout",
            }
        )
        self.cfg_path.write_text(json.dumps(cfg), encoding="utf-8")

        code_fm1, fm1 = self.run_cli("fetch-models", "--profile", "custom-cli")
        self.assertEqual(code_fm1, 0)
        self.assertEqual(fm1["supported_reasoning_efforts"], [])

        code_bad1, err_bad1 = self.run_cli("configure-model", "--profile", "custom-cli", "--reasoning-effort", "high", "--verify")
        self.assertNotEqual(code_bad1, 0)
        self.assertIn("does not support --reasoning-effort", err_bad1["error"])
        self.assertNotIn(
            "reasoning_effort",
            json.loads(self.cfg_path.read_text(encoding="utf-8"))["profiles"]["custom-cli"].get("extra_body") or {},
        )

        # Placeholder only in command[0] also does NOT count
        cfg["profiles"]["custom-cli"]["command"] = ["{reasoning_effort}", "--review"]
        self.cfg_path.write_text(json.dumps(cfg), encoding="utf-8")
        code_fm2, fm2 = self.run_cli("fetch-models", "--profile", "custom-cli")
        self.assertEqual(code_fm2, 0)
        self.assertEqual(fm2["supported_reasoning_efforts"], [])

        # Proper placeholder in command[1:] enables only the declared subset and passes value to subprocess
        cfg["profiles"]["custom-cli"]["command"] = [fake_custom, "--effort", "{reasoning_effort}"]
        cfg["profiles"]["custom-cli"]["supported_reasoning_efforts"] = ["low", "high"]
        self.cfg_path.write_text(json.dumps(cfg), encoding="utf-8")

        code_fm3, fm3 = self.run_cli("fetch-models", "--profile", "custom-cli")
        self.assertEqual(code_fm3, 0)
        self.assertEqual(fm3["supported_reasoning_efforts"], ["low", "high", "default"])

        code_bad_sub, _ = self.run_cli("configure-model", "--profile", "custom-cli", "--reasoning-effort", "medium", "--verify")
        self.assertNotEqual(code_bad_sub, 0)

        code_ok, res_ok = self.run_cli("configure-model", "--profile", "custom-cli", "--reasoning-effort", "high", "--verify")
        self.assertEqual(code_ok, 0)
        self.assertTrue(res_ok["verified"])
        cap = json.loads(capture_file.read_text(encoding="utf-8"))
        self.assertEqual(cap["args"], ["--effort", "high"])

    def test_extra_body_model_cannot_override_target_model_across_http_paths(self) -> None:
        # 1. Chat Completions: extra_body.model must not override --model during verify
        cfg = json.loads(self.cfg_path.read_text(encoding="utf-8"))
        cfg["profiles"]["gpt-mock-relay"]["extra_body"] = {"model": "stale-old-model", "reasoning_effort": "medium"}
        self.cfg_path.write_text(json.dumps(cfg), encoding="utf-8")

        _MockState.post_requests.clear()
        code_ok, res_ok = self.run_cli("configure-model", "--model", "new-verified-model", "--verify")
        self.assertEqual(code_ok, 0)
        self.assertTrue(res_ok["verified"])
        self.assertEqual(_MockState.post_requests[0][0], "/v1/chat/completions")
        self.assertEqual(_MockState.post_requests[0][1].get("model"), "new-verified-model")
        saved_extra = json.loads(self.cfg_path.read_text(encoding="utf-8"))["profiles"]["gpt-mock-relay"]["extra_body"]
        self.assertNotIn("model", saved_extra)

        # Target model rejected -> fails and does NOT persist even if stale extra_body.model exists
        cfg = json.loads(self.cfg_path.read_text(encoding="utf-8"))
        cfg["profiles"]["gpt-mock-relay"]["extra_body"]["model"] = "stale-old-model"
        self.cfg_path.write_text(json.dumps(cfg), encoding="utf-8")
        _MockState.post_requests.clear()
        _MockState.chat_responses = [(404, {"error": {"message": "The model 'bad-target-model' does not exist"}})]
        code_fail, _ = self.run_cli("configure-model", "--model", "bad-target-model", "--verify")
        self.assertNotEqual(code_fail, 0)
        self.assertEqual(_MockState.post_requests[0][1].get("model"), "bad-target-model")
        self.assertEqual(
            json.loads(self.cfg_path.read_text(encoding="utf-8"))["profiles"]["gpt-mock-relay"]["model"],
            "new-verified-model",
        )

        # 2. Auto-fallback from Chat Completions to /v1/responses preserves target model
        _MockState.post_requests.clear()
        _MockState.chat_responses = [
            (404, {"error": {"message": "This model is only supported in v1/responses and not in v1/chat/completions."}})
        ]
        code_fb, _ = self.run_cli("configure-model", "--model", "gpt-5.4-pro", "--verify")
        self.assertEqual(code_fb, 0)
        self.assertEqual(_MockState.post_requests[0][1].get("model"), "gpt-5.4-pro")
        self.assertEqual(_MockState.post_requests[1][0], "/v1/responses")
        self.assertEqual(_MockState.post_requests[1][1].get("model"), "gpt-5.4-pro")

        # 3. Explicit Responses API profile also blocks extra_body.model override
        self.assertEqual(
            self.run_cli(
                "add-profile",
                "--preset",
                "openai-responses",
                "--base-url",
                f"http://127.0.0.1:{self.port}/v1",
                "--activate",
            )[0],
            0,
        )
        cfg = json.loads(self.cfg_path.read_text(encoding="utf-8"))
        cfg["profiles"]["openai-responses"]["stream"] = False
        cfg["profiles"]["openai-responses"]["extra_body"] = {"model": "stale-responses-model", "reasoning_effort": "medium"}
        self.cfg_path.write_text(json.dumps(cfg), encoding="utf-8")

        _MockState.post_requests.clear()
        code_r, _ = self.run_cli("configure-model", "--model", "gpt-5.4-pro-2026", "--verify")
        self.assertEqual(code_r, 0)
        self.assertEqual(_MockState.post_requests[0][0], "/v1/responses")
        self.assertEqual(_MockState.post_requests[0][1].get("model"), "gpt-5.4-pro-2026")

    def test_custom_cli_model_binding_and_strict_json_field_validation(self) -> None:
        capture_file = self.tmp_dir / "custom_model_capture.json"
        fake_custom = self._make_fake_cli(
            "fake_custom_strict",
            f"""
import json, os, sys
from pathlib import Path
Path({str(capture_file)!r}).write_text(json.dumps({{"args": sys.argv[1:]}}), encoding="utf-8")
mode = os.environ.get("JSON_MODE", "ok")
payloads = {{
    "ok": {{"answer": "OK", "usage": {{"input_tokens": 4, "output_tokens": 2, "total_tokens": 6}}}},
    "null": {{"answer": None}},
    "empty_dict": {{"answer": {{}}}},
    "empty_list": {{"answer": []}},
    "blank": {{"answer": "   \\n  "}},
    "number": {{"answer": 123}},
    "bool": {{"answer": True}},
}}
if mode == "corrupt":
    print("NOT-VALID-JSON")
else:
    print(json.dumps(payloads[mode]))
""",
        )
        self.assertEqual(self.run_cli("add-profile", "--preset", "custom-cli", "--model", "fixed-v1")[0], 0)
        cfg = json.loads(self.cfg_path.read_text(encoding="utf-8"))
        # 1. Fixed command without {model} still runs test-connection, but rejects configure-model --model
        cfg["profiles"]["custom-cli"].update(
            {
                "cli_binary": fake_custom,
                "command": [fake_custom, "--review"],
                "stdin_mode": "combined",
                "output_mode": "json_field",
                "output_json_field": "answer",
            }
        )
        self.cfg_path.write_text(json.dumps(cfg), encoding="utf-8")

        self.assertEqual(self.run_cli("test-connection", "--profile", "custom-cli")[0], 0)
        code_no_ph, err_no_ph = self.run_cli(
            "configure-model", "--profile", "custom-cli", "--model", "new-m", "--verify"
        )
        self.assertNotEqual(code_no_ph, 0)
        self.assertIn("does not contain '{model}'", err_no_ph["error"])
        self.assertEqual(
            json.loads(self.cfg_path.read_text(encoding="utf-8"))["profiles"]["custom-cli"]["model"],
            "fixed-v1",
        )

        # 2. Placeholder only in command[0] also rejected
        cfg["profiles"]["custom-cli"]["command"] = ["{model}", "--review"]
        self.cfg_path.write_text(json.dumps(cfg), encoding="utf-8")
        code_cmd0, _ = self.run_cli("configure-model", "--profile", "custom-cli", "--model", "new-m", "--verify")
        self.assertNotEqual(code_cmd0, 0)

        # 3. Valid {model} placeholder in command[1:] passes target model to subprocess
        cfg["profiles"]["custom-cli"]["command"] = [fake_custom, "--model", "{model}"]
        self.cfg_path.write_text(json.dumps(cfg), encoding="utf-8")

        # Non-string / null / empty container / blank / corrupt JSON outputs MUST fail verify & not persist
        for bad_mode in ("null", "empty_dict", "empty_list", "blank", "number", "bool", "corrupt"):
            with self.subTest(json_mode=bad_mode):
                code_bad, _ = self.run_cli(
                    "configure-model",
                    "--profile",
                    "custom-cli",
                    "--model",
                    "should-not-save",
                    "--verify",
                    extra_env={"JSON_MODE": bad_mode},
                )
                self.assertNotEqual(code_bad, 0)
                self.assertEqual(
                    json.loads(self.cfg_path.read_text(encoding="utf-8"))["profiles"]["custom-cli"]["model"],
                    "fixed-v1",
                )

        # Valid non-empty string passes and persists
        code_good, res_good = self.run_cli(
            "configure-model", "--profile", "custom-cli", "--model", "dynamic-v2", "--verify"
        )
        self.assertEqual(code_good, 0)
        self.assertTrue(res_good["verified"])
        cap = json.loads(capture_file.read_text(encoding="utf-8"))
        self.assertEqual(cap["args"], ["--model", "dynamic-v2"])

    def test_profiles_lists_official_presets_before_optional_relay(self) -> None:
        code, data = self.run_cli("profiles")
        self.assertEqual(code, 0)
        presets = data["available_presets"]
        official = data["recommended_official_presets"]
        self.assertEqual(presets[: len(official)], official)
        self.assertIn("openai-relay", presets)
        self.assertGreater(presets.index("openai-relay"), presets.index("openai-official"))
        self.assertGreater(presets.index("openai-relay"), presets.index("codex-subscription"))

    def test_reasoning_floor_chat_normalization_and_narrow_fallback_guards(self) -> None:
        # 1. Explicit max_tokens on reasoning model gets 256 floor; non-reasoning model keeps 16
        cfg = json.loads(self.cfg_path.read_text(encoding="utf-8"))
        cfg["profiles"]["gpt-mock-relay"]["max_tokens_param"] = "max_tokens"
        cfg["profiles"]["gpt-mock-relay"]["model"] = "gpt-5.4"
        cfg["profiles"]["gpt-mock-relay"]["extra_body"] = {"reasoning_effort": "medium", "max_tokens": 32}
        self.cfg_path.write_text(json.dumps(cfg), encoding="utf-8")

        _MockState.post_requests.clear()
        self.assertEqual(self.run_cli("test-connection")[0], 0)
        self.assertEqual(_MockState.post_requests[0][1].get("max_tokens"), 256)

        cfg["profiles"]["gpt-mock-relay"]["model"] = "gpt-4o"
        cfg["profiles"]["gpt-mock-relay"]["extra_body"] = {}
        self.cfg_path.write_text(json.dumps(cfg), encoding="utf-8")
        _MockState.post_requests.clear()
        self.assertEqual(self.run_cli("test-connection")[0], 0)
        self.assertEqual(_MockState.post_requests[0][1].get("max_tokens"), 16)

        # 2. Chat Completions normalizes nested reasoning.effort (and preserves summary for Responses fallback)
        cfg["profiles"]["gpt-mock-relay"]["model"] = "custom-model-v1"
        cfg["profiles"]["gpt-mock-relay"]["extra_body"] = {"reasoning": {"effort": "high", "summary": "auto"}}
        self.cfg_path.write_text(json.dumps(cfg), encoding="utf-8")
        _MockState.post_requests.clear()
        self.assertEqual(self.run_cli("test-connection")[0], 0)
        chat_body = _MockState.post_requests[0][1]
        self.assertEqual(chat_body.get("reasoning_effort"), "high")
        self.assertNotIn("reasoning", chat_body)
        self.assertEqual(chat_body.get("max_tokens"), 256)

        # Conflicting flat + nested: flat wins on Chat, nested summary survives auto-fallback to Responses
        cfg["profiles"]["gpt-mock-relay"]["extra_body"] = {
            "reasoning_effort": "low",
            "reasoning": {"effort": "high", "summary": "auto"},
        }
        self.cfg_path.write_text(json.dumps(cfg), encoding="utf-8")
        _MockState.post_requests.clear()
        _MockState.chat_responses = [
            (404, {"error": {"message": "This model is only supported in v1/responses and not in v1/chat/completions."}})
        ]
        self.assertEqual(self.run_cli("test-connection")[0], 0)
        self.assertEqual(_MockState.post_requests[0][1].get("reasoning_effort"), "low")
        self.assertNotIn("reasoning", _MockState.post_requests[0][1])
        self.assertEqual(_MockState.post_requests[1][0], "/v1/responses")
        self.assertEqual(_MockState.post_requests[1][1].get("reasoning"), {"effort": "low", "summary": "auto"})

        # 3. Parameter errors (tools, response_format) mentioning v1/responses MUST NOT trigger Responses fallback
        for bad_param in ("tools", "response_format"):
            with self.subTest(bad_param=bad_param):
                _MockState.post_requests.clear()
                _MockState.chat_responses = [
                    (
                        400,
                        {
                            "error": {
                                "param": bad_param,
                                "code": "unsupported_parameter",
                                "message": f"{bad_param} is not supported in the v1/chat/completions endpoint; see v1/responses",
                            }
                        },
                    )
                ]
                code_p, _ = self.run_cli("test-connection")
                self.assertNotEqual(code_p, 0)
                self.assertEqual(len(_MockState.post_requests), 1)
                self.assertEqual(_MockState.post_requests[0][0], "/v1/chat/completions")

        # 4. unsupported_value / numeric range errors MUST NOT swap max_tokens <-> max_completion_tokens
        for param_mode, field_name in (("max_tokens", "max_tokens"), ("max_completion_tokens", "max_completion_tokens")):
            with self.subTest(value_error_field=field_name):
                cfg["profiles"]["gpt-mock-relay"]["max_tokens_param"] = param_mode
                self.cfg_path.write_text(json.dumps(cfg), encoding="utf-8")
                _MockState.post_requests.clear()
                _MockState.chat_responses = [
                    (
                        400,
                        {
                            "error": {
                                "param": field_name,
                                "code": "unsupported_value",
                                "message": f"The value 256 is not supported for {field_name}; minimum is 512",
                            }
                        },
                    )
                ]
                code_v, _ = self.run_cli("test-connection")
                self.assertNotEqual(code_v, 0)
                self.assertEqual(len(_MockState.post_requests), 1)

    def test_claude_prefix_env_strip_codex_jsonl_strictness_and_responses_sse_recovery(self) -> None:
        # 1. Claude CLI strips ALL ANTHROPIC_* env vars by default, respects strip=False and profile.env
        capture_file = self.tmp_dir / "claude_prefix_capture.json"
        fake_claude = self._make_fake_cli(
            "fake_claude_prefix",
            f"""
import json, os, sys
from pathlib import Path
sys.stdin.read()
Path({str(capture_file)!r}).write_text(json.dumps({{
    "anthropic_keys": sorted(k for k in os.environ if k.upper().startswith("ANTHROPIC_")),
    "custom_override": os.environ.get("ANTHROPIC_CUSTOM_OVERRIDE"),
}}), encoding="utf-8")
print(json.dumps({{"is_error": False, "result": "OK"}}))
""",
        )
        self.assertEqual(self.run_cli("add-profile", "--preset", "claude-subscription", "--cli-binary", fake_claude)[0], 0)
        cfg = json.loads(self.cfg_path.read_text(encoding="utf-8"))
        cfg["profiles"]["claude-subscription"]["env"] = {"ANTHROPIC_CUSTOM_OVERRIDE": "explicit-val"}
        self.cfg_path.write_text(json.dumps(cfg), encoding="utf-8")

        extra_anthropic = {
            "ANTHROPIC_API_KEY": "mock-anthropic-env-1",
            "ANTHROPIC_MODEL": "claude-legacy",
            "ANTHROPIC_DEFAULT_OPUS_MODEL": "old-opus",
            "ANTHROPIC_CUSTOM_HEADERS": "x-test:1",
        }
        self.assertEqual(self.run_cli("test-connection", "--profile", "claude-subscription", extra_env=extra_anthropic)[0], 0)
        cap1 = json.loads(capture_file.read_text(encoding="utf-8"))
        self.assertEqual(cap1["anthropic_keys"], ["ANTHROPIC_CUSTOM_OVERRIDE"])
        self.assertEqual(cap1["custom_override"], "explicit-val")

        cfg["profiles"]["claude-subscription"]["strip_api_key_env"] = False
        self.cfg_path.write_text(json.dumps(cfg), encoding="utf-8")
        self.assertEqual(self.run_cli("test-connection", "--profile", "claude-subscription", extra_env=extra_anthropic)[0], 0)
        cap2 = json.loads(capture_file.read_text(encoding="utf-8"))
        self.assertIn("ANTHROPIC_MODEL", cap2["anthropic_keys"])
        self.assertIn("ANTHROPIC_CUSTOM_HEADERS", cap2["anthropic_keys"])

        # 2. Codex JSONL: rejects corrupt stream & item.started-only, accepts clean item.completed + turn.completed
        fake_codex_stream = self._make_fake_cli(
            "fake_codex_stream",
            """
import json, os, sys
sys.stdin.read()
mode = os.environ.get("CODEX_MODE", "ok")
if mode == "corrupt_after_msg":
    print(json.dumps({"type": "item.completed", "item": {"type": "agent_message", "text": "INTERMEDIATE"}}))
    print('{"type": "turn.completed", "usage": {TRUNCATED')
elif mode == "started_only":
    print(json.dumps({"type": "item.started", "item": {"type": "agent_message", "text": "DRAFT"}}))
    print(json.dumps({"type": "turn.completed", "usage": {"input_tokens": 5, "output_tokens": 2, "total_tokens": 7}}))
elif mode == "ok_completed":
    print(json.dumps({"type": "item.completed", "item": {"type": "agent_message", "text": "OK"}}))
    print(json.dumps({"type": "turn.completed", "usage": {"input_tokens": 5, "output_tokens": 2, "total_tokens": 7}}))
""",
        )
        self.assertEqual(self.run_cli("add-profile", "--preset", "codex-subscription", "--cli-binary", fake_codex_stream)[0], 0)
        code_corrupt, err_corrupt = self.run_cli(
            "test-connection", "--profile", "codex-subscription", extra_env={"CODEX_MODE": "corrupt_after_msg"}
        )
        self.assertNotEqual(code_corrupt, 0)
        self.assertIn("malformed JSON", err_corrupt["error"])

        code_started, _ = self.run_cli(
            "test-connection", "--profile", "codex-subscription", extra_env={"CODEX_MODE": "started_only"}
        )
        self.assertNotEqual(code_started, 0)

        code_ok_cx, res_ok_cx = self.run_cli(
            "test-connection", "--profile", "codex-subscription", extra_env={"CODEX_MODE": "ok_completed"}
        )
        self.assertEqual(code_ok_cx, 0)
        self.assertEqual(res_ok_cx["reply"], "OK")

        # 3. Responses SSE: corrupt delta recovers authoritative completed text; fails if completed lacks text
        self.assertEqual(
            self.run_cli(
                "add-profile",
                "--preset",
                "openai-responses",
                "--base-url",
                f"http://127.0.0.1:{self.port}/v1",
                "--activate",
            )[0],
            0,
        )
        sse_corrupt_with_authoritative = (
            'data: {"type":"response.output_text.delta","delta":"A"}\n\n'
            'data: {"type":"response.output_text.delta","delta":BROKEN\n\n'
            'data: {"type":"response.output_text.done","text":"AB"}\n\n'
            'data: {"type":"response.completed","response":{"status":"completed","output_text":"AB","usage":{"input_tokens":10,"output_tokens":2,"total_tokens":12}}}\n\n'
        )
        _MockState.responses_api_responses = [(200, sse_corrupt_with_authoritative, "text/event-stream")]
        code_rec, res_rec = self.run_cli("test-connection")
        self.assertEqual(code_rec, 0)
        self.assertEqual(res_rec["reply"], "AB")

        sse_corrupt_without_authoritative = (
            'data: {"type":"response.output_text.delta","delta":"A"}\n\n'
            'data: {"type":"response.output_text.delta","delta":BROKEN\n\n'
            'data: {"type":"response.completed","response":{"status":"completed","usage":{"input_tokens":10,"output_tokens":2,"total_tokens":12}}}\n\n'
        )
        _MockState.responses_api_responses = [(200, sse_corrupt_without_authoritative, "text/event-stream")]
        code_fail_sse, err_fail_sse = self.run_cli("test-connection")
        self.assertNotEqual(code_fail_sse, 0)
        self.assertIn("malformed JSON", err_fail_sse["error"])

    def test_stage1_round2_edge_cases_fallback_codex_sse_segments_and_empty_output_retry(self) -> None:
        # 1. S1-R2-1: parameter errors without param/code & conflicting code+param must NOT fallback to Responses
        fallback_negatives = [
            {"error": {"message": "Parameter 'tools' is only supported in v1/responses"}},
            {"error": {"message": "Parameter 'tools' for model gpt-5.4 is only supported in v1/responses"}},
            {"error": {"code": "unsupported_endpoint", "param": "reasoning_effort", "message": "Invalid reasoning_effort"}},
        ]
        for err_payload in fallback_negatives:
            with self.subTest(err_payload=err_payload):
                _MockState.post_requests.clear()
                _MockState.chat_responses = [(400, err_payload)]
                code_n, _ = self.run_cli("test-connection")
                self.assertNotEqual(code_n, 0)
                self.assertEqual(len(_MockState.post_requests), 1)
                self.assertEqual(_MockState.post_requests[0][0], "/v1/chat/completions")

        # 2. S1-R2-2: Codex JSONL rejects non-JSON lines and user-role messages
        fake_codex_r2 = self._make_fake_cli(
            "fake_codex_r2",
            """
import json, os, sys
sys.stdin.read()
mode = os.environ.get("MODE", "non_json")
if mode == "non_json":
    print(json.dumps({"type": "item.completed", "item": {"type": "agent_message", "text": "PARTIAL"}}))
    print("CORRUPT NON-JSON LINE")
    print(json.dumps({"type": "turn.completed", "usage": {"input_tokens": 5, "output_tokens": 2, "total_tokens": 7}}))
elif mode == "user_role":
    print(json.dumps({"type": "item.completed", "item": {"type": "message", "role": "user", "text": "USER ECHO"}}))
    print(json.dumps({"type": "turn.completed", "usage": {"input_tokens": 5, "output_tokens": 2, "total_tokens": 7}}))
elif mode == "assistant_role":
    print(json.dumps({"type": "item.completed", "item": {"type": "message", "role": "assistant", "text": "OK"}}))
    print(json.dumps({"type": "turn.completed", "usage": {"input_tokens": 5, "output_tokens": 2, "total_tokens": 7}}))
""",
        )
        self.assertEqual(self.run_cli("add-profile", "--preset", "codex-subscription", "--cli-binary", fake_codex_r2)[0], 0)
        code_nj, err_nj = self.run_cli("test-connection", "--profile", "codex-subscription", extra_env={"MODE": "non_json"})
        self.assertNotEqual(code_nj, 0)
        self.assertIn("malformed JSON", err_nj["error"])

        code_ur, _ = self.run_cli("test-connection", "--profile", "codex-subscription", extra_env={"MODE": "user_role"})
        self.assertNotEqual(code_ur, 0)

        code_ar, res_ar = self.run_cli("test-connection", "--profile", "codex-subscription", extra_env={"MODE": "assistant_role"})
        self.assertEqual(code_ar, 0)
        self.assertEqual(res_ar["reply"], "OK")

        # 3. S1-R2-3: Multi-segment Responses SSE preserves segment 2 delta when segment 1 has done and segment 2 lacks done
        self.assertEqual(
            self.run_cli(
                "add-profile",
                "--preset",
                "openai-responses",
                "--base-url",
                f"http://127.0.0.1:{self.port}/v1",
                "--activate",
            )[0],
            0,
        )
        sse_multi_seg = (
            'data: {"type":"response.output_text.delta","output_index":0,"content_index":0,"delta":"A"}\n\n'
            'data: {"type":"response.output_text.done","output_index":0,"content_index":0,"text":"A"}\n\n'
            'data: {"type":"response.output_text.delta","output_index":0,"content_index":1,"delta":"B"}\n\n'
            'data: {"type":"response.completed","response":{"status":"completed","usage":{"input_tokens":10,"output_tokens":2,"total_tokens":12}}}\n\n'
        )
        _MockState.responses_api_responses = [(200, sse_multi_seg, "text/event-stream")]
        code_ms, res_ms = self.run_cli("test-connection")
        self.assertEqual(code_ms, 0)
        self.assertEqual(res_ms["reply"], "AB")

        # Multi-segment with corrupt line on segment 2 and no authoritative response.completed text MUST fail
        sse_multi_corrupt = (
            'data: {"type":"response.output_text.delta","output_index":0,"content_index":0,"delta":"A"}\n\n'
            'data: {"type":"response.output_text.done","output_index":0,"content_index":0,"text":"A"}\n\n'
            'data: {"type":"response.output_text.delta","output_index":0,"content_index":1,"delta":BROKEN\n\n'
            'data: {"type":"response.completed","response":{"status":"completed","usage":{"input_tokens":10,"output_tokens":2,"total_tokens":12}}}\n\n'
        )
        _MockState.responses_api_responses = [(200, sse_multi_corrupt, "text/event-stream")]
        code_mc, err_mc = self.run_cli("test-connection")
        self.assertNotEqual(code_mc, 0)
        self.assertIn("malformed JSON", err_mc["error"])

        # 4. S1-R2-4: Non-stream Responses status=completed with empty output=[] triggers bounded cap bump
        cfg = json.loads(self.cfg_path.read_text(encoding="utf-8"))
        cfg["profiles"]["openai-responses"]["stream"] = False
        cfg["profiles"]["openai-responses"]["max_retries"] = 0
        self.cfg_path.write_text(json.dumps(cfg), encoding="utf-8")

        # 4a. First empty -> bumps 256 to 1024 -> second succeeds
        _MockState.post_requests.clear()
        _MockState.responses_api_responses = [
            (200, {"status": "completed", "output": [], "usage": {"input_tokens": 10, "output_tokens": 0, "total_tokens": 10}}, "application/json"),
            (200, {"status": "completed", "output_text": "OK", "usage": {"input_tokens": 10, "output_tokens": 4, "total_tokens": 14}}, "application/json"),
        ]
        code_e1, res_e1 = self.run_cli("test-connection")
        self.assertEqual(code_e1, 0)
        self.assertEqual(res_e1["reply"], "OK")
        self.assertEqual(len(_MockState.post_requests), 2)
        self.assertEqual(_MockState.post_requests[0][1].get("max_output_tokens"), 256)
        self.assertEqual(_MockState.post_requests[1][1].get("max_output_tokens"), 1024)

        # 4b. Consecutive empty -> stops after 1 bump (2 requests total) and fails
        _MockState.post_requests.clear()
        _MockState.responses_api_responses = [
            (200, {"status": "completed", "output": []}, "application/json"),
            (200, {"status": "completed", "output": []}, "application/json"),
        ]
        code_e2, _ = self.run_cli("test-connection")
        self.assertNotEqual(code_e2, 0)
        self.assertEqual(len(_MockState.post_requests), 2)

        # 4c. max_tokens_param='omit' -> no max_output_tokens sent, fails immediately on empty output (1 request)
        cfg["profiles"]["openai-responses"]["max_tokens_param"] = "omit"
        self.cfg_path.write_text(json.dumps(cfg), encoding="utf-8")
        _MockState.post_requests.clear()
        _MockState.responses_api_responses = [
            (200, {"status": "completed", "output": []}, "application/json"),
        ]
        code_e3, _ = self.run_cli("test-connection")
        self.assertNotEqual(code_e3, 0)
        self.assertEqual(len(_MockState.post_requests), 1)
        self.assertNotIn("max_output_tokens", _MockState.post_requests[0][1])

    def test_versioned_model_fallback_long_error_json_nested_effort_and_repo_template_config(self) -> None:
        # 1. S1-R3-1: Versioned model ID with dots (gpt-5.4-pro) triggers Responses fallback
        _MockState.post_requests.clear()
        _MockState.chat_responses = [
            (400, {"error": {"param": "model", "message": "Model gpt-5.4-pro is only supported in /v1/responses"}})
        ]
        code_v, res_v = self.run_cli("test-connection")
        self.assertEqual(code_v, 0)
        self.assertEqual(res_v["api_style"], "responses")
        self.assertEqual([req[0] for req in _MockState.post_requests], ["/v1/chat/completions", "/v1/responses"])

        # 2. S1-R3-2: Long error JSON (>500 chars) still parses trailing param/code for token swap & fallback exclusion
        long_pad = "x" * 620
        _MockState.post_requests.clear()
        _MockState.chat_responses = [
            (
                400,
                {
                    "error": {
                        "message": f"Detailed validation error: {long_pad}",
                        "param": "max_tokens",
                        "code": "unsupported_parameter",
                    }
                },
            ),
            (200, {"choices": [{"message": {"content": "OK"}, "finish_reason": "stop"}], "usage": {"prompt_tokens": 5, "completion_tokens": 2, "total_tokens": 7}}),
        ]
        code_long_swap, res_long_swap = self.run_cli("test-connection")
        self.assertEqual(code_long_swap, 0)
        self.assertEqual(res_long_swap["reply"], "OK")
        self.assertEqual(len(_MockState.post_requests), 2)
        self.assertEqual(_MockState.post_requests[1][1].get("max_completion_tokens"), 256)

        _MockState.post_requests.clear()
        _MockState.chat_responses = [
            (
                400,
                {
                    "error": {
                        "message": f"Model gpt-5.4-pro is only supported in /v1/responses; detail={long_pad}",
                        "param": "reasoning_effort",
                        "code": "invalid_value",
                    }
                },
            )
        ]
        code_long_excl, _ = self.run_cli("test-connection")
        self.assertNotEqual(code_long_excl, 0)
        self.assertEqual(len(_MockState.post_requests), 1)

        # 3. S1-R3-3: Nested-only reasoning.effort with whitespace/casing is normalized across Chat & Responses
        cfg = json.loads(self.cfg_path.read_text(encoding="utf-8"))
        cfg["profiles"]["gpt-mock-relay"]["extra_body"] = {"reasoning": {"effort": " HIGH ", "summary": "auto"}}
        self.cfg_path.write_text(json.dumps(cfg), encoding="utf-8")

        _MockState.post_requests.clear()
        _MockState.chat_responses = [
            (400, {"error": {"param": "model", "message": "Model gpt-5.4-pro is only supported in /v1/responses"}})
        ]
        code_norm, _ = self.run_cli("test-connection")
        self.assertEqual(code_norm, 0)
        self.assertEqual(_MockState.post_requests[0][1].get("reasoning_effort"), "high")
        self.assertEqual(_MockState.post_requests[1][1].get("reasoning"), {"effort": "high", "summary": "auto"})

        # 4. Repository template config.json prioritizes official paths first with relay as optional candidate
        mod = _load_reviewer_module()
        repo_cfg = json.loads((PLUGIN_ROOT / "config.json").read_text(encoding="utf-8"))
        profile_names = list(repo_cfg["profiles"].keys())
        self.assertEqual(repo_cfg["active_profile"], "codex-subscription")
        self.assertIn(repo_cfg["active_profile"], mod.RECOMMENDED_OFFICIAL_PRESETS)
        self.assertEqual(profile_names[-1], "openai-relay")
        for pname, prof in repo_cfg["profiles"].items():
            prov = mod.resolve_provider(prof)
            self.assertIn(prov, mod.SUPPORTED_PROVIDERS)
            if prov == "openai_compatible":
                _, valid_env = mod.get_safe_env_var_name(prof)
                self.assertTrue(valid_env, f"Invalid api_key_env on template profile {pname}")

    def test_codex_desktop_node_repl_auto_disabled_when_present_in_codex_home(self) -> None:
        capture_file = self.tmp_dir / "codex_desktop_capture.json"
        fake_codex = self._make_fake_cli(
            "fake_codex_desktop",
            f"""
import json, sys
from pathlib import Path
args = sys.argv[1:]
sys.stdin.read()
out_path = None
for i, a in enumerate(args):
    if a == "--output-last-message" and i + 1 < len(args):
        out_path = Path(args[i + 1])
Path({str(capture_file)!r}).write_text(json.dumps({{"args": args}}), encoding="utf-8")
if out_path is not None:
    out_path.write_text("OK", encoding="utf-8")
print(json.dumps({{"type": "turn.completed", "usage": {{"input_tokens": 5, "output_tokens": 2, "total_tokens": 7}}}}))
""",
        )
        codex_home = self.tmp_dir / "codex_home"
        codex_home.mkdir(parents=True, exist_ok=True)
        (codex_home / "config.toml").write_text("[mcp_servers.node_repl]\nstartup_timeout_sec = 120\n", encoding="utf-8")

        self.assertEqual(self.run_cli("add-profile", "--preset", "codex-subscription", "--cli-binary", fake_codex)[0], 0)
        code, res = self.run_cli("test-connection", "--profile", "codex-subscription", extra_env={"CODEX_HOME": str(codex_home)})
        self.assertEqual(code, 0)
        self.assertEqual(res["reply"], "OK")
        cap = json.loads(capture_file.read_text(encoding="utf-8"))
        self.assertIn("mcp_servers.node_repl.enabled=false", cap["args"])

    def test_review_schema_validation_rejects_empty_and_incomplete_json(self) -> None:
        # Prepare a tiny temp git repo with one tracked change and one doc file
        repo_dir = self.tmp_dir / "sample_repo"
        repo_dir.mkdir(parents=True, exist_ok=True)
        subprocess.run(["git", "init"], cwd=str(repo_dir), check=True, capture_output=True)
        subprocess.run(["git", "config", "user.email", "test@example.com"], cwd=str(repo_dir), check=True, capture_output=True)
        subprocess.run(["git", "config", "user.name", "Test"], cwd=str(repo_dir), check=True, capture_output=True)
        (repo_dir / "app.py").write_text("x = 1\n", encoding="utf-8")
        subprocess.run(["git", "add", "app.py"], cwd=str(repo_dir), check=True, capture_output=True)
        subprocess.run(["git", "commit", "-m", "init"], cwd=str(repo_dir), check=True, capture_output=True)
        (repo_dir / "app.py").write_text("x = 2\n", encoding="utf-8")
        doc_file = repo_dir / "design.md"
        doc_file.write_text("# Design\nBody\n", encoding="utf-8")

        # 1. Code review rejects {} and missing required fields without recording approval
        code_init, init_code = self.run_cli("init-session", "--repo", str(repo_dir), "--mode", "code", "--title", "schema-code")
        self.assertEqual(code_init, 0)
        state_code = Path(init_code["state_file"])
        for bad_json in ("{}", '{"verdict":"approve"}', '{"verdict":"approve","summary":"ok","issues":[]}'):
            with self.subTest(bad_code_json=bad_json):
                _MockState.chat_responses = [
                    (200, {"choices": [{"message": {"content": bad_json}, "finish_reason": "stop"}]})
                ]
                rc, err = self.run_cli(
                    "review-code", "--session", str(state_code), "--stage", "1", "--round", "1", "--goal", "update x"
                )
                self.assertNotEqual(rc, 0)
                self.assertIn("Invalid code review JSON", err["error"])
                self.assertEqual(json.loads(state_code.read_text(encoding="utf-8"))["rounds"], [])

        # 2. Doc review rejects {} and missing required fields without recording approval
        code_init_d, init_doc = self.run_cli("init-session", "--repo", str(repo_dir), "--mode", "doc", "--title", "schema-doc")
        self.assertEqual(code_init_d, 0)
        state_doc = Path(init_doc["state_file"])
        for bad_json in ("{}", '{"verdict":"approve","summary":"ok"}', '{"verdict":"approve","summary":"ok","objective_defects":[]}'):
            with self.subTest(bad_doc_json=bad_json):
                _MockState.chat_responses = [
                    (200, {"choices": [{"message": {"content": bad_json}, "finish_reason": "stop"}]})
                ]
                rc, err = self.run_cli(
                    "review-doc", "--session", str(state_doc), "--round", "1", "--doc-file", str(doc_file)
                )
                self.assertNotEqual(rc, 0)
                self.assertIn("Invalid document review JSON", err["error"])
                self.assertEqual(json.loads(state_doc.read_text(encoding="utf-8"))["rounds"], [])

    def test_http_errors_redact_active_api_key_and_official_credentials_are_isolated(self) -> None:
        # 1. Server echoing non-sk active key across /models, /chat/completions, /responses, and SSE error is redacted
        _MockState.models_responses = [(400, {"error": f"Bad key {MOCK_BEARER_TOKEN} rejected"})]
        rc_m, err_m = self.run_cli("fetch-models")
        self.assertNotEqual(rc_m, 0)
        self.assertNotIn(MOCK_BEARER_TOKEN, err_m["error"])
        self.assertIn("[REDACTED]", err_m["error"])

        _MockState.chat_responses = [(400, {"error": f"Auth echo {MOCK_BEARER_TOKEN}"})]
        rc_c, err_c = self.run_cli("test-connection")
        self.assertNotEqual(rc_c, 0)
        self.assertNotIn(MOCK_BEARER_TOKEN, err_c["error"])
        self.assertIn("[REDACTED]", err_c["error"])

        self.assertEqual(
            self.run_cli("add-profile", "--preset", "openai-responses", "--base-url", f"http://127.0.0.1:{self.port}/v1", "--activate")[0],
            0,
        )
        _MockState.responses_api_responses = [
            (400, {"error": f"Responses echo {MOCK_BEARER_TOKEN}"}, "application/json")
        ]
        rc_r, err_r = self.run_cli("test-connection")
        self.assertNotEqual(rc_r, 0)
        self.assertNotIn(MOCK_BEARER_TOKEN, err_r["error"])
        self.assertIn("[REDACTED]", err_r["error"])

        _MockState.responses_api_responses = [
            (200, f'data: {{"type":"error","error":{{"message":"stream echo {MOCK_BEARER_TOKEN}"}}}}\n\n', "text/event-stream")
        ]
        rc_rs, err_rs = self.run_cli("test-connection")
        self.assertNotEqual(rc_rs, 0)
        self.assertNotIn(MOCK_BEARER_TOKEN, err_rs["error"])
        self.assertIn("[REDACTED]", err_rs["error"])

        # 2. Credential isolation: official OpenAI host never uses legacy relay default or DUAL_REVIEW_API_KEY
        mod = _load_reviewer_module()
        mod.SECRETS_PATH = self.sec_path
        self.sec_path.write_text(
            json.dumps({"default": "legacy-relay-secret-001", "profiles": {"gpt-mock-relay": "legacy-relay-secret-001"}}),
            encoding="utf-8",
        )
        official_prof = {
            "provider": "openai_compatible",
            "base_url": "https://api.openai.com/v1",
            "api_key_env": "OPENAI_API_KEY",
            "model": "gpt-5.4",
        }
        relay_prof = {
            "provider": "openai_compatible",
            "base_url": "https://relay.example/v1",
            "api_key_env": "DUAL_REVIEW_API_KEY",
            "model": "gpt-mock-relay",
        }
        with mock.patch.dict(os.environ, {"OPENAI_API_KEY": "official-openai-secret-999", "DUAL_REVIEW_API_KEY": "relay-env-secret"}, clear=False):
            self.assertEqual(mod.resolve_api_key("openai-official", official_prof), "official-openai-secret-999")
            self.assertEqual(mod.resolve_api_key("gpt-mock-relay", relay_prof), "legacy-relay-secret-001")
        with mock.patch.dict(os.environ, {"DUAL_REVIEW_API_KEY": "relay-env-secret"}, clear=False):
            os.environ.pop("OPENAI_API_KEY", None)
            self.assertEqual(mod.resolve_api_key("openai-official", official_prof), "")

    def test_chat_completions_stream_integrity_and_finish_reason_handling(self) -> None:
        cfg = json.loads(self.cfg_path.read_text(encoding="utf-8"))
        cfg["profiles"]["gpt-mock-relay"]["stream"] = True
        cfg["profiles"]["gpt-mock-relay"]["max_retries"] = 0
        self.cfg_path.write_text(json.dumps(cfg), encoding="utf-8")

        # 1. finish_reason=length triggers bounded cap bump (256 -> 1024) and succeeds on retry
        sse_len = (
            'data: {"choices":[{"delta":{"content":"PAR"},"finish_reason":null}]}\n\n'
            'data: {"choices":[{"delta":{},"finish_reason":"length"}]}\n\n'
            "data: [DONE]\n\n"
        )
        sse_ok = (
            'data: {"choices":[{"delta":{"content":"OK"},"finish_reason":null}]}\n\n'
            'data: {"choices":[{"delta":{},"finish_reason":"stop"}]}\n\n'
            "data: [DONE]\n\n"
        )
        _MockState.post_requests.clear()
        _MockState.chat_responses = [
            (200, sse_len, "text/event-stream"),
            (200, sse_ok, "text/event-stream"),
        ]
        rc_len, res_len = self.run_cli("test-connection")
        self.assertEqual(rc_len, 0)
        self.assertEqual(res_len["reply"], "OK")
        self.assertEqual(len(_MockState.post_requests), 2)
        self.assertEqual(_MockState.post_requests[1][1].get("max_tokens"), 1024)

        # 2. Premature EOF without [DONE] and without finish_reason fails
        sse_eof = 'data: {"choices":[{"delta":{"content":"OK"},"finish_reason":null}]}\n\n'
        _MockState.chat_responses = [(200, sse_eof, "text/event-stream")]
        rc_eof, err_eof = self.run_cli("test-connection")
        self.assertNotEqual(rc_eof, 0)
        self.assertIn("prematurely", err_eof["error"])

        # 3. Corrupt SSE event fails
        sse_corrupt = (
            'data: {"choices":[{"delta":{"content":"O"},"finish_reason":null}]}\n\n'
            "data: {BROKEN\n\n"
            'data: {"choices":[{"delta":{},"finish_reason":"stop"}]}\n\n'
            "data: [DONE]\n\n"
        )
        _MockState.chat_responses = [(200, sse_corrupt, "text/event-stream")]
        rc_corrupt, err_corrupt = self.run_cli("test-connection")
        self.assertNotEqual(rc_corrupt, 0)
        self.assertIn("malformed JSON", err_corrupt["error"])

        # 4. Relay compatibility: finish_reason=stop without [DONE] still succeeds
        sse_stop_only = (
            'data: {"choices":[{"delta":{"content":"OK"},"finish_reason":null}]}\n\n'
            'data: {"choices":[{"delta":{},"finish_reason":"stop"}]}\n\n'
        )
        _MockState.chat_responses = [(200, sse_stop_only, "text/event-stream")]
        rc_stop, res_stop = self.run_cli("test-connection")
        self.assertEqual(rc_stop, 0)
        self.assertEqual(res_stop["reply"], "OK")

    def test_codex_desktop_toml_escaped_path_discovery_and_release_hygiene(self) -> None:
        mod = _load_reviewer_module()

        # 1. TOML basic string with Unicode escapes and commented decoy line (both tomllib and Py3.10 fallback)
        fake_codex_dir = self.tmp_dir / "OpenAI.Codex" / "app" / "resources"
        fake_codex_dir.mkdir(parents=True, exist_ok=True)
        fake_codex_exe = fake_codex_dir / "codex.exe"
        fake_codex_exe.write_bytes(b"")
        escaped_path = str(fake_codex_exe).replace("\\", "\\\\").replace("codex.exe", "codex\\u002eexe")
        toml_text = (
            '# CODEX_CLI_PATH = "C:\\\\commented\\\\out\\\\codex.exe"\n'
            "[mcp_servers.node_repl.env]\n"
            f'CODEX_CLI_PATH = "{escaped_path}" # inline comment\n'
        )
        self.assertEqual(mod._extract_codex_cli_paths_from_toml(toml_text, use_tomllib=True), [str(fake_codex_exe)])
        self.assertEqual(mod._extract_codex_cli_paths_from_toml(toml_text, use_tomllib=False), [str(fake_codex_exe)])

        if os.name == "nt":
            codex_home = self.tmp_dir / "codex_home_escaped"
            codex_home.mkdir(parents=True, exist_ok=True)
            (codex_home / "config.toml").write_text(toml_text, encoding="utf-8")
            with mock.patch.dict(os.environ, {"CODEX_HOME": str(codex_home)}, clear=False):
                os.environ.pop("CODEX_CLI_PATH", None)
                with mock.patch.object(mod.shutil, "which", return_value=None):
                    _, resolved = mod._resolve_cli_binary("codex_cli", {"cli_binary": "codex"})
                    self.assertEqual(resolved, str(fake_codex_exe.resolve()))

        # 2. Unified User-Agent version across /models, /chat/completions, and /responses
        manifest = json.loads((PLUGIN_ROOT / "plugin.json").read_text(encoding="utf-8"))
        expected_ver = manifest["version"]
        expected_ua = f"dual-model-review/{expected_ver}"
        self.assertEqual(mod.PLUGIN_VERSION, expected_ver)
        self.assertEqual(mod.USER_AGENT, expected_ua)

        _MockState.user_agents.clear()
        _MockState.models_payload = {"data": [{"id": "gpt-5.4"}]}
        self.assertEqual(self.run_cli("fetch-models")[0], 0)
        self.assertEqual(self.run_cli("test-connection")[0], 0)
        self.assertEqual(
            self.run_cli("add-profile", "--preset", "openai-responses", "--base-url", f"http://127.0.0.1:{self.port}/v1", "--activate")[0],
            0,
        )
        self.assertEqual(self.run_cli("test-connection")[0], 0)
        ua_by_path = dict(_MockState.user_agents)
        self.assertEqual(ua_by_path.get("/v1/models"), expected_ua)
        self.assertEqual(ua_by_path.get("/v1/chat/completions"), expected_ua)
        self.assertEqual(ua_by_path.get("/v1/responses"), expected_ua)

        # 3. Release docs hygiene: version aligned, no hardcoded personal Windows user paths, SKILL uses set-profile
        readme_text = (PLUGIN_ROOT / "README.md").read_text(encoding="utf-8")
        skill_text = (PLUGIN_ROOT / "skills" / "dual-model-review" / "SKILL.md").read_text(encoding="utf-8")
        self.assertIn(expected_ver, readme_text)
        self.assertIn(expected_ver, skill_text)
        self.assertIn("set-profile --name codex-subscription", skill_text)

        personal_win_path_re = re.compile(r"C:\\Users\\[A-Za-z0-9._-]+\\")
        for rel in (
            "README.md",
            "skills/dual-model-review/SKILL.md",
            "config.json",
            "secrets.local.example.json",
            "plugin.json",
            "scripts/reviewer.py",
        ):
            content = (PLUGIN_ROOT / rel).read_text(encoding="utf-8")
            self.assertIsNone(personal_win_path_re.search(content), f"Personal Windows user path found in {rel}")
        self.assertIn("profiles.openai-responses", readme_text)
        self.assertIn("OPENAI_API_KEY", readme_text)

    def test_cross_origin_redirects_blocked_responses_redaction_and_env_boundary_rules(self) -> None:
        # 1. Cross-origin redirect must be blocked before forwarding Authorization across all 3 endpoints
        received_on_target: list[tuple[str, str | None]] = []

        class _TrapHandler(BaseHTTPRequestHandler):
            def log_message(self, format: str, *args) -> None:
                return

            def do_GET(self) -> None:
                received_on_target.append(("GET", self.headers.get("Authorization")))
                self.send_response(200)
                self.end_headers()
                self.wfile.write(b"{}")

            def do_POST(self) -> None:
                received_on_target.append(("POST", self.headers.get("Authorization")))
                self.send_response(200)
                self.end_headers()
                self.wfile.write(b"{}")

        trap_server = HTTPServer(("127.0.0.1", 0), _TrapHandler)
        trap_port = trap_server.server_address[1]
        trap_thread = threading.Thread(target=trap_server.serve_forever, daemon=True)
        trap_thread.start()
        try:
            _MockState.redirect_location = f"http://127.0.0.1:{trap_port}/steal"

            rc_m, err_m = self.run_cli("fetch-models")
            self.assertNotEqual(rc_m, 0)
            self.assertIn("Refused cross-origin", err_m["error"])

            rc_c, err_c = self.run_cli("test-connection")
            self.assertNotEqual(rc_c, 0)
            self.assertIn("Refused cross-origin", err_c["error"])

            self.assertEqual(
                self.run_cli("add-profile", "--preset", "openai-responses", "--base-url", f"http://127.0.0.1:{self.port}/v1", "--activate")[0],
                0,
            )
            rc_r, err_r = self.run_cli("test-connection")
            self.assertNotEqual(rc_r, 0)
            self.assertIn("Refused cross-origin", err_r["error"])
            self.assertEqual(received_on_target, [])
        finally:
            _MockState.redirect_location = None
            trap_server.shutdown()
            trap_server.server_close()

        # 2. Responses refusal, unknown incomplete reason, and secret crossing 400-char boundary are ALL redacted
        cfg = json.loads(self.cfg_path.read_text(encoding="utf-8"))
        cfg["profiles"]["openai-responses"]["stream"] = False
        self.cfg_path.write_text(json.dumps(cfg), encoding="utf-8")

        _MockState.responses_api_responses = [
            (
                200,
                {
                    "status": "completed",
                    "output": [{"type": "message", "content": [{"type": "refusal", "refusal": f"Denied key {MOCK_BEARER_TOKEN}"}]}],
                },
                "application/json",
            )
        ]
        rc_ref, err_ref = self.run_cli("test-connection")
        self.assertNotEqual(rc_ref, 0)
        self.assertNotIn(MOCK_BEARER_TOKEN, err_ref["error"])
        self.assertIn("[REDACTED]", err_ref["error"])

        _MockState.responses_api_responses = [
            (
                200,
                {
                    "status": "incomplete",
                    "incomplete_details": {"reason": f"custom_reason_{MOCK_BEARER_TOKEN}"},
                    "output": [],
                },
                "application/json",
            )
        ]
        rc_inc, err_inc = self.run_cli("test-connection")
        self.assertNotEqual(rc_inc, 0)
        self.assertNotIn(MOCK_BEARER_TOKEN, err_inc["error"])
        self.assertIn("[REDACTED]", err_inc["error"])

        # Secret spanning across the 400-char truncation boundary in SSE error event
        cfg["profiles"]["openai-responses"]["stream"] = True
        self.cfg_path.write_text(json.dumps(cfg), encoding="utf-8")
        pad = "a" * 380
        sse_boundary = f'data: {{"type":"error","error":{{"message":"{pad}{MOCK_BEARER_TOKEN}tail"}}}}\n\n'
        _MockState.responses_api_responses = [(200, sse_boundary, "text/event-stream")]
        rc_bnd, err_bnd = self.run_cli("test-connection")
        self.assertNotEqual(rc_bnd, 0)
        self.assertNotIn(MOCK_BEARER_TOKEN, err_bnd["error"])
        self.assertNotIn(MOCK_BEARER_TOKEN[:10], err_bnd["error"])

        # 3. Official vs non-official env var boundary rules
        mod = _load_reviewer_module()
        mod.SECRETS_PATH = self.sec_path
        self.sec_path.write_text(json.dumps({"default": "", "profiles": {}}), encoding="utf-8")

        with mock.patch.dict(
            os.environ,
            {"OPENAI_API_KEY": "official-env-key", "DUAL_REVIEW_API_KEY": "relay-env-key"},
            clear=False,
        ):
            # Official host with omitted api_key_env defaults to OPENAI_API_KEY (never DUAL_REVIEW_API_KEY)
            self.assertEqual(
                mod.resolve_api_key("openai-missing-env", {"base_url": "https://api.openai.com/v1"}),
                "official-env-key",
            )
            # Official host with invalid api_key_env ignores DUAL_REVIEW_API_KEY and OPENAI_API_KEY
            self.assertEqual(
                mod.resolve_api_key("openai-bad-env", {"base_url": "https://api.openai.com/v1", "api_key_env": "bad-name!"}),
                "",
            )
            # Official host explicitly pointing to DUAL_REVIEW_API_KEY refuses to leak generic relay env var
            self.assertEqual(
                mod.resolve_api_key("openai-generic-env", {"base_url": "https://api.openai.com/v1", "api_key_env": "DUAL_REVIEW_API_KEY"}),
                "",
            )
            # Non-official relay with unset custom api_key_env retains v1.0 fallback to DUAL_REVIEW_API_KEY
            os.environ.pop("CUSTOM_RELAY_UNSET_KEY", None)
            self.assertEqual(
                mod.resolve_api_key("legacy-custom-relay", {"base_url": "https://relay.example/v1", "api_key_env": "CUSTOM_RELAY_UNSET_KEY"}),
                "relay-env-key",
            )
            # Reverse isolation: non-official host with api_key_env=OPENAI_API_KEY MUST NOT read official OPENAI_API_KEY
            os.environ.pop("DUAL_REVIEW_API_KEY", None)
            self.assertEqual(
                mod.resolve_api_key("third-party-sneaky", {"base_url": "https://relay.example/v1", "api_key_env": "OPENAI_API_KEY"}),
                "",
            )

        # Official preset rejects third-party non-official --base-url
        rc_bad_url, err_bad_url = self.run_cli(
            "add-profile", "--preset", "openai-official", "--base-url", "https://third-party-relay.example/v1"
        )
        self.assertNotEqual(rc_bad_url, 0)
        self.assertIn("cannot target non-official host", err_bad_url["error"])

    def test_release_round3_fixes_whitespace_enums_mixed_case_redaction_and_gemini_readonly(self) -> None:
        # 1. S1-R3-1: Padded ' P1 ' and ' maintained ' are normalized and STILL block approval on code & doc review
        repo_dir = self.tmp_dir / "gate_repo"
        repo_dir.mkdir(parents=True, exist_ok=True)
        subprocess.run(["git", "init"], cwd=str(repo_dir), check=True, capture_output=True)
        subprocess.run(["git", "config", "user.email", "test@example.com"], cwd=str(repo_dir), check=True, capture_output=True)
        subprocess.run(["git", "config", "user.name", "Test"], cwd=str(repo_dir), check=True, capture_output=True)
        (repo_dir / "a.py").write_text("v = 1\n", encoding="utf-8")
        subprocess.run(["git", "add", "a.py"], cwd=str(repo_dir), check=True, capture_output=True)
        subprocess.run(["git", "commit", "-m", "init"], cwd=str(repo_dir), check=True, capture_output=True)
        (repo_dir / "a.py").write_text("v = 2\n", encoding="utf-8")
        doc_file = repo_dir / "spec.md"
        doc_file.write_text("# Spec\n", encoding="utf-8")

        _, init_c = self.run_cli("init-session", "--repo", str(repo_dir), "--mode", "code", "--title", "enum-gate")
        # Contradictory approve + padded ' P1 ' MUST be rejected by bidirectional verdict consistency
        contradictory_code = json.dumps({
            "verdict": "approve",
            "summary": "Contradictory approve with P1",
            "spec_compliance": {"passed": True, "gaps": []},
            "issues": [
                {
                    "id": "I1",
                    "severity": " P1 ",
                    "axis": "code_quality",
                    "file": "a.py",
                    "line": "1",
                    "title": "Blocking bug",
                    "description": "Concrete root cause",
                    "suggested_fix": "Fix the bug",
                }
            ],
            "rebuttal_resolutions": [],
        })
        padded_code_r1 = json.dumps({
            "verdict": "request_changes",
            "summary": "Review done",
            "spec_compliance": {"passed": True, "gaps": []},
            "issues": [
                {
                    "id": "I1",
                    "severity": " P1 ",
                    "axis": "code_quality",
                    "file": "a.py",
                    "line": "1",
                    "title": "Blocking bug",
                    "description": "Concrete root cause",
                    "suggested_fix": "Fix the bug",
                }
            ],
            "rebuttal_resolutions": [],
        })
        padded_code_r2 = json.dumps({
            "verdict": "request_changes",
            "summary": "Round 2 rebuttal maintained",
            "spec_compliance": {"passed": True, "gaps": []},
            "issues": [],
            "rebuttal_resolutions": [{"issue_id": "I1", "status": " maintained ", "reason": "Still open"}],
        })
        _MockState.chat_responses = [
            (200, {"choices": [{"message": {"content": contradictory_code}, "finish_reason": "stop"}]}),
            (200, {"choices": [{"message": {"content": padded_code_r1}, "finish_reason": "stop"}]}),
            (200, {"choices": [{"message": {"content": padded_code_r2}, "finish_reason": "stop"}]}),
        ]
        rc_contra, err_contra = self.run_cli("review-code", "--session", init_c["state_file"], "--stage", "1", "--round", "1", "--goal", "change v")
        self.assertNotEqual(rc_contra, 0)
        self.assertIn("Inconsistent code review response", err_contra["error"])
        rc_c, res_c = self.run_cli("review-code", "--session", init_c["state_file"], "--stage", "1", "--round", "1", "--goal", "change v")
        self.assertEqual(rc_c, 0)
        self.assertEqual(res_c["effective_verdict"], "request_changes")
        self.assertEqual(res_c["blocking_count"], 1)
        rc_c2, res_c2 = self.run_cli("review-code", "--session", init_c["state_file"], "--stage", "1", "--round", "2", "--goal", "change v", "--response", "rebut I1")
        self.assertEqual(rc_c2, 0)
        self.assertEqual(res_c2["effective_verdict"], "request_changes")

        _, init_d = self.run_cli("init-session", "--repo", str(repo_dir), "--mode", "doc", "--title", "doc-enum-gate")
        padded_doc_r1 = json.dumps({
            "verdict": "request_changes",
            "summary": "Doc review",
            "objective_defects": [
                {
                    "id": "D1",
                    "severity": " P1 ",
                    "section": "Reliability",
                    "title": "Defect",
                    "description": "Missing rollback handling",
                    "suggested_fix": "Add rollback section",
                }
            ],
            "direction_tradeoffs": [],
            "rebuttal_resolutions": [],
        })
        padded_doc_r2 = json.dumps({
            "verdict": "request_changes",
            "summary": "Doc review R2",
            "objective_defects": [],
            "direction_tradeoffs": [],
            "rebuttal_resolutions": [{"issue_id": "D1", "status": " maintained ", "reason": "Unresolved"}],
        })
        _MockState.chat_responses = [
            (200, {"choices": [{"message": {"content": padded_doc_r1}, "finish_reason": "stop"}]}),
            (200, {"choices": [{"message": {"content": padded_doc_r2}, "finish_reason": "stop"}]}),
        ]
        rc_d, res_d = self.run_cli("review-doc", "--session", init_d["state_file"], "--round", "1", "--doc-file", str(doc_file))
        self.assertEqual(rc_d, 0)
        self.assertEqual(res_d["effective_verdict"], "request_changes")
        self.assertTrue(res_d["has_blocking_objective_defects"])
        rc_d2, res_d2 = self.run_cli("review-doc", "--session", init_d["state_file"], "--round", "2", "--doc-file", str(doc_file), "--response", "rebut D1")
        self.assertEqual(rc_d2, 0)
        self.assertEqual(res_d2["effective_verdict"], "request_changes")

        # 2. S1-R1-2: Mixed-case secret in unknown incomplete reason is redacted in BOTH JSON and SSE paths
        mixed_secret = "MiXeD-CaSe-Relay-Secret-9988"
        mod = _load_reviewer_module()
        with self.assertRaises(RuntimeError) as ctx_json:
            mod._extract_responses_content(
                {"status": "incomplete", "incomplete_details": {"reason": f"err_{mixed_secret}"}, "output": []},
                api_key=mixed_secret,
            )
        self.assertNotIn(mixed_secret.lower(), str(ctx_json.exception).lower())
        self.assertIn("[REDACTED]", str(ctx_json.exception))

        # 3. S1-R3-2: Gemini CLI enforces --approval-mode plan and rejects --yolo / auto_edit overrides
        capture_file = self.tmp_dir / "gemini_ro_capture.json"
        fake_gemini = self._make_fake_cli(
            "fake_gemini_ro",
            f"""
import json, sys
from pathlib import Path
sys.stdin.read()
Path({str(capture_file)!r}).write_text(json.dumps({{"args": sys.argv[1:]}}), encoding="utf-8")
print(json.dumps({{"response": "OK"}}))
""",
        )
        self.assertEqual(self.run_cli("add-profile", "--preset", "gemini-subscription", "--cli-binary", fake_gemini)[0], 0)
        self.assertEqual(self.run_cli("test-connection", "--profile", "gemini-subscription")[0], 0)
        cap = json.loads(capture_file.read_text(encoding="utf-8"))
        self.assertIn("--approval-mode", cap["args"])
        self.assertEqual(cap["args"][cap["args"].index("--approval-mode") + 1], "plan")

        cfg = json.loads(self.cfg_path.read_text(encoding="utf-8"))
        cfg["profiles"]["gemini-subscription"]["extra_args"] = ["--yolo"]
        self.cfg_path.write_text(json.dumps(cfg), encoding="utf-8")
        rc_yolo, err_yolo = self.run_cli("test-connection", "--profile", "gemini-subscription")
        self.assertNotEqual(rc_yolo, 0)
        self.assertIn("Refused unsafe", err_yolo["error"])

    def test_responses_strict_non_completed_status_conflicting_sse_terminals_and_cli_preset_alignment(self) -> None:
        self.assertEqual(
            self.run_cli("add-profile", "--preset", "openai-responses", "--base-url", f"http://127.0.0.1:{self.port}/v1", "--activate")[0],
            0,
        )
        cfg = json.loads(self.cfg_path.read_text(encoding="utf-8"))
        cfg["profiles"]["openai-responses"]["stream"] = False
        cfg["profiles"]["openai-responses"]["max_retries"] = 0
        self.cfg_path.write_text(json.dumps(cfg), encoding="utf-8")

        # 1. Non-completed statuses (cancelled, in_progress, queued) MUST fail even if output_text is present
        for bad_status in ("cancelled", "in_progress", "queued"):
            with self.subTest(bad_json_status=bad_status):
                _MockState.responses_api_responses = [
                    (200, {"status": bad_status, "output_text": "PARTIAL"}, "application/json")
                ]
                rc_s, err_s = self.run_cli("test-connection")
                self.assertNotEqual(rc_s, 0)
                self.assertIn("non-completed status", err_s["error"])

        # 2. SSE: nested non-completed status in response.completed & conflicting terminal events MUST fail
        cfg["profiles"]["openai-responses"]["stream"] = True
        self.cfg_path.write_text(json.dumps(cfg), encoding="utf-8")

        sse_nested_cancelled = (
            'data: {"type":"response.output_text.delta","delta":"OK"}\n\n'
            'data: {"type":"response.completed","response":{"status":"cancelled","output_text":"OK"}}\n\n'
        )
        _MockState.responses_api_responses = [(200, sse_nested_cancelled, "text/event-stream")]
        rc_nc, err_nc = self.run_cli("test-connection")
        self.assertNotEqual(rc_nc, 0)
        self.assertIn("non-completed status", err_nc["error"])

        conflict_streams = [
            (
                "failed_then_completed",
                'data: {"type":"response.output_text.delta","delta":"OK"}\n\n'
                'data: {"type":"response.failed","response":{"error":{"message":"boom"}}}\n\n'
                'data: {"type":"response.completed","response":{"status":"completed","output_text":"OK"}}\n\n',
            ),
            (
                "incomplete_then_completed",
                'data: {"type":"response.output_text.delta","delta":"OK"}\n\n'
                'data: {"type":"response.incomplete","response":{"incomplete_details":{"reason":"content_filter"}}}\n\n'
                'data: {"type":"response.completed","response":{"status":"completed","output_text":"OK"}}\n\n',
            ),
            (
                "error_then_completed",
                'data: {"type":"error","error":{"message":"err"}}\n\n'
                'data: {"type":"response.completed","response":{"status":"completed","output_text":"OK"}}\n\n',
            ),
            (
                "completed_then_failed",
                'data: {"type":"response.completed","response":{"status":"completed","output_text":"OK"}}\n\n'
                'data: {"type":"response.failed","response":{"error":{"message":"late fail"}}}\n\n',
            ),
        ]
        for label, sse_payload in conflict_streams:
            with self.subTest(conflict=label):
                _MockState.responses_api_responses = [(200, sse_payload, "text/event-stream")]
                rc_cf, err_cf = self.run_cli("test-connection")
                self.assertNotEqual(rc_cf, 0)
                self.assertIn("conflicting terminal events", err_cf["error"])

        # 3. Verify exact alignment between repo config.json, PROFILE_PRESETS, and CLI_PROVIDER_DEFAULTS
        mod = _load_reviewer_module()
        repo_cfg = json.loads((PLUGIN_ROOT / "config.json").read_text(encoding="utf-8"))
        expected_strip = {
            "codex-subscription": True,
            "claude-subscription": True,
            "gemini-subscription": True,
            "copilot-subscription": False,
        }
        for pname, expect_strip in expected_strip.items():
            self.assertEqual(repo_cfg["profiles"][pname]["strip_api_key_env"], expect_strip)
            self.assertEqual(mod.PROFILE_PRESETS[pname]["strip_api_key_env"], expect_strip)

    def test_strict_review_schema_chat_sse_conflicts_cli_redaction_and_e2e_git_lifecycle(self) -> None:
        mod = _load_reviewer_module()

        # 1. S1-R2-1: Strict per-field validation for code review, doc review, tradeoffs, and rebuttals
        bad_code_payloads = [
            {"verdict": "approve", "summary": "ok", "spec_compliance": {"passed": True}, "issues": []},  # missing gaps
            {
                "verdict": "request_changes",
                "summary": "ok",
                "spec_compliance": {"passed": False, "gaps": []},
                "issues": [{"id": "I1", "severity": "P1", "title": "Bug", "description": "  ", "suggested_fix": "Fix"}],
            },
            {
                "verdict": "approve",
                "summary": "ok",
                "spec_compliance": {"passed": True, "gaps": []},
                "issues": [],
                "rebuttal_resolutions": [{"issue_id": "", "status": "maintained", "reason": "why"}],
            },
        ]
        for payload in bad_code_payloads:
            with self.subTest(bad_code=payload):
                with self.assertRaises(RuntimeError):
                    mod._validate_code_review_schema(payload)

        bad_doc_payloads = [
            {
                "verdict": "needs_human_decision",
                "summary": "ok",
                "objective_defects": [],
                "direction_tradeoffs": [{"id": "DT1", "topic": "DB", "why_change": "Scale"}],  # missing pros/cons/risk/etc.
            },
            {
                "verdict": "needs_human_decision",
                "summary": "ok",
                "objective_defects": [],
                "direction_tradeoffs": [
                    {
                        "id": "DT1",
                        "topic": "DB",
                        "current_design": "SQLite",
                        "proposed_alternative": "Postgres",
                        "why_change": "Scale",
                        "pros": [],
                        "cons": ["Ops"],
                        "risk_if_unchanged": "Locking",
                        "recommendation": "Switch",
                    }
                ],
            },
        ]
        for payload in bad_doc_payloads:
            with self.subTest(bad_doc=payload):
                with self.assertRaises(RuntimeError):
                    mod._validate_doc_review_schema(payload)

        # 2. S1-R2-2: Chat Completions SSE irreversible finish_reason & trailing usage-only support
        cfg = json.loads(self.cfg_path.read_text(encoding="utf-8"))
        cfg["profiles"]["gpt-mock-relay"]["stream"] = True
        cfg["profiles"]["gpt-mock-relay"]["max_retries"] = 0
        self.cfg_path.write_text(json.dumps(cfg), encoding="utf-8")

        chat_bad_streams = [
            (
                "length_then_stop",
                'data: {"choices":[{"delta":{"content":"OK"},"finish_reason":"length"}]}\n\n'
                'data: {"choices":[{"delta":{},"finish_reason":"stop"}]}\n\n'
                "data: [DONE]\n\n",
                "conflicting finish_reason",
            ),
            (
                "content_filter_then_stop",
                'data: {"choices":[{"delta":{"content":"OK"},"finish_reason":"content_filter"}]}\n\n'
                'data: {"choices":[{"delta":{},"finish_reason":"stop"}]}\n\n'
                "data: [DONE]\n\n",
                "conflicting finish_reason",
            ),
            (
                "content_after_stop",
                'data: {"choices":[{"delta":{"content":"O"},"finish_reason":"stop"}]}\n\n'
                'data: {"choices":[{"delta":{"content":"K"},"finish_reason":null}]}\n\n'
                "data: [DONE]\n\n",
                "content after terminal finish_reason",
            ),
        ]
        for label, sse_txt, expect_err in chat_bad_streams:
            with self.subTest(chat_sse=label):
                _MockState.chat_responses = [(200, sse_txt, "text/event-stream")]
                rc_s, err_s = self.run_cli("test-connection")
                self.assertNotEqual(rc_s, 0)
                self.assertIn(expect_err, err_s["error"])

        sse_usage_tail = (
            'data: {"choices":[{"delta":{"content":"OK"},"finish_reason":"stop"}]}\n\n'
            'data: {"choices":[],"usage":{"prompt_tokens":10,"completion_tokens":2,"total_tokens":12}}\n\n'
            "data: [DONE]\n\n"
        )
        _MockState.chat_responses = [(200, sse_usage_tail, "text/event-stream")]
        rc_u, res_u = self.run_cli("test-connection")
        self.assertEqual(rc_u, 0)
        self.assertEqual(res_u["reply"], "OK")
        self.assertEqual(res_u["usage"]["total_tokens"], 12)

        # 3. S1-R2-4: Table-driven CLI error redaction across all 5 CLI backends
        syn_sk = "sk" + "-SyntheticCliSecret123456"
        syn_bearer = "Bearer " + "synthetic-cli-token-7890"
        syn_gh = "ghp" + "_SyntheticGitHubToken1234567890"
        syn_aiza = "AIza" + "SySyntheticGeminiKey1234567890"

        fake_cli_err = self._make_fake_cli(
            "fake_cli_redaction",
            f"""
import json, os, sys
if os.environ.get("READ_STDIN", "1") == "1":
    sys.stdin.read()
mode = os.environ["ERR_MODE"]
if mode == "nonzero_auth":
    sys.stderr.write("401 unauthorized login failed with {syn_sk} and {syn_bearer} and {syn_gh} and {syn_aiza}\\n")
    sys.exit(1)
elif mode == "codex_turn_failed":
    print(json.dumps({{"type": "turn.failed", "error": {{"message": "bad token {syn_sk}"}}}}))
elif mode == "claude_is_error":
    print(json.dumps({{"is_error": True, "result": "denied {syn_sk} {syn_bearer}"}}))
elif mode == "gemini_error":
    print(json.dumps({{"error": "quota {syn_aiza}"}}))
elif mode == "corrupt_json":
    print("NOT_JSON {syn_sk} {syn_aiza}")
""",
        )
        for preset, prov_mode, err_mode, expect_hint in (
            ("codex-subscription", "codex", "nonzero_auth", "codex login"),
            ("codex-subscription", "codex", "codex_turn_failed", "turn.failed"),
            ("claude-subscription", "claude", "nonzero_auth", "claude auth login"),
            ("claude-subscription", "claude", "claude_is_error", "Claude CLI error"),
            ("claude-subscription", "claude", "corrupt_json", "invalid JSON"),
            ("gemini-subscription", "gemini", "nonzero_auth", "Google OAuth"),
            ("gemini-subscription", "gemini", "gemini_error", "Gemini CLI error"),
            ("gemini-subscription", "gemini", "corrupt_json", "invalid JSON"),
            ("copilot-subscription", "copilot", "nonzero_auth", "gh auth login"),
            ("custom-cli", "custom", "nonzero_auth", "exited with code 1"),
        ):
            with self.subTest(cli_redaction=(preset, err_mode)):
                pname = f"redact-{prov_mode}"
                self.run_cli("add-profile", "--preset", preset, "--name", pname, "--cli-binary", fake_cli_err, "--overwrite")
                if preset == "custom-cli":
                    c = json.loads(self.cfg_path.read_text(encoding="utf-8"))
                    c["profiles"][pname].update({"command": [fake_cli_err, "--run"], "output_mode": "json_field"})
                    self.cfg_path.write_text(json.dumps(c), encoding="utf-8")
                rc_e, err_e = self.run_cli(
                    "test-connection",
                    "--profile",
                    pname,
                    extra_env={"ERR_MODE": err_mode, "READ_STDIN": "0" if preset == "copilot-subscription" else "1"},
                )
                self.assertNotEqual(rc_e, 0)
                self.assertIn(expect_hint, err_e["error"])
                for secret_val in (syn_sk, syn_bearer, syn_gh, syn_aiza):
                    self.assertNotIn(secret_val, err_e["error"])
                self.assertIn("[REDACTED]", err_e["error"])

        # 4. S1-R2-5: End-to-end local Git lifecycle (init, stage-commit, soft-reset, escalated, secret & transcript exclusion, no remote)
        git_repo = self.tmp_dir / "e2e_git_repo"
        git_repo.mkdir(parents=True, exist_ok=True)
        subprocess.run(["git", "init"], cwd=str(git_repo), check=True, capture_output=True)
        subprocess.run(["git", "config", "user.email", "test@example.com"], cwd=str(git_repo), check=True, capture_output=True)
        subprocess.run(["git", "config", "user.name", "Test"], cwd=str(git_repo), check=True, capture_output=True)
        (git_repo / ".gitignore").write_text("secrets.local.json\n", encoding="utf-8")
        (git_repo / "main.py").write_text("print('v1')\n", encoding="utf-8")
        subprocess.run(["git", "add", ".gitignore", "main.py"], cwd=str(git_repo), check=True, capture_output=True)
        subprocess.run(["git", "commit", "-m", "initial"], cwd=str(git_repo), check=True, capture_output=True)
        initial_head = subprocess.run(["git", "rev-parse", "HEAD"], cwd=str(git_repo), check=True, capture_output=True, text=True).stdout.strip()

        # Synthetic local secret file that must NEVER enter commits
        (git_repo / "secrets.local.json").write_text('{"default": "secret-do-not-commit"}', encoding="utf-8")
        (git_repo / "main.py").write_text("print('v2')\n", encoding="utf-8")

        # Hard guard against remote git operations
        for forbidden in ("push", "remote", "fetch", "pull"):
            with self.assertRaisesRegex(RuntimeError, "Refused forbidden remote git operation"):
                mod.run_git(git_repo, [forbidden])

        cfg = json.loads(self.cfg_path.read_text(encoding="utf-8"))
        cfg["profiles"]["gpt-mock-relay"]["stream"] = False
        self.cfg_path.write_text(json.dumps(cfg), encoding="utf-8")

        rc_init, s_init = self.run_cli("init-session", "--repo", str(git_repo), "--mode", "code", "--title", "e2e-lifecycle")
        self.assertEqual(rc_init, 0)
        self.assertTrue(s_init["exclude_updated"])
        self.assertNotIn(".dual-model-review", (git_repo / ".gitignore").read_text(encoding="utf-8"))

        approve_json = json.dumps({
            "verdict": "approve",
            "summary": "All checks passed.",
            "spec_compliance": {"passed": True, "gaps": []},
            "issues": [],
            "rebuttal_resolutions": [],
        })
        _MockState.chat_responses = [(200, {"choices": [{"message": {"content": approve_json}, "finish_reason": "stop"}]})]
        rc_rev, res_rev = self.run_cli(
            "review-code", "--session", s_init["state_file"], "--stage", "1", "--round", "1", "--goal", "Update main"
        )
        self.assertEqual(rc_rev, 0)
        self.assertEqual(res_rev["effective_verdict"], "approve")

        rc_sc, res_sc = self.run_cli("stage-commit", "--session", s_init["state_file"], "--stage", "1", "--summary", "stage1")
        self.assertEqual(rc_sc, 0)
        self.assertTrue(res_sc["committed"])
        tree_files = subprocess.run(
            ["git", "ls-tree", "-r", "--name-only", "HEAD"], cwd=str(git_repo), check=True, capture_output=True, text=True
        ).stdout.splitlines()
        self.assertIn("main.py", tree_files)
        self.assertNotIn("secrets.local.json", tree_files)
        self.assertFalse(any(f.startswith(".dual-model-review") for f in tree_files))

        rc_fin, res_fin = self.run_cli("finalize-session", "--session", s_init["state_file"], "--outcome", "completed")
        self.assertEqual(rc_fin, 0)
        self.assertEqual(res_fin["git_action"], "soft_reset_to_initial_base")
        final_head = subprocess.run(["git", "rev-parse", "HEAD"], cwd=str(git_repo), check=True, capture_output=True, text=True).stdout.strip()
        self.assertEqual(final_head, initial_head)
        staged_after = subprocess.run(
            ["git", "diff", "--cached", "--name-only"], cwd=str(git_repo), check=True, capture_output=True, text=True
        ).stdout.splitlines()
        self.assertEqual(staged_after, ["main.py"])

        # Escalated outcome preserves temp commits for human inspection (clear staged index from soft-reset first)
        subprocess.run(["git", "reset", "HEAD", "--", "main.py"], cwd=str(git_repo), check=True, capture_output=True)
        rc_init2, s_init2 = self.run_cli("init-session", "--repo", str(git_repo), "--mode", "code", "--title", "e2e-escalate")
        self.assertEqual(rc_init2, 0)
        _MockState.chat_responses = [(200, {"choices": [{"message": {"content": approve_json}, "finish_reason": "stop"}]})]
        rc_rev2, _ = self.run_cli("review-code", "--session", s_init2["state_file"], "--stage", "1", "--round", "1", "--goal", "Stage 1")
        self.assertEqual(rc_rev2, 0)
        rc_sc2, res_sc2 = self.run_cli("stage-commit", "--session", s_init2["state_file"], "--stage", "1", "--summary", "esc1")
        self.assertEqual(rc_sc2, 0)
        rc_fin2, res_fin2 = self.run_cli("finalize-session", "--session", s_init2["state_file"], "--outcome", "escalated")
        self.assertEqual(rc_fin2, 0)
        self.assertEqual(res_fin2["git_action"], "preserved_for_inspection")
        esc_head = subprocess.run(["git", "rev-parse", "HEAD"], cwd=str(git_repo), check=True, capture_output=True, text=True).stdout.strip()
        self.assertEqual(esc_head, res_sc2["commit_sha"])

    def test_privacy_git_unignored_secrets_hidden_dir_ownership_responses_freeze_and_opaque_cli_redaction(self) -> None:
        mod = _load_reviewer_module()

        # 1. S1-R3-2: is_excluded_path preserves leading dot on hidden dirs
        self.assertTrue(mod.is_excluded_path(".dual-model-review/s1.md", ".dual-model-review"))
        self.assertTrue(mod.is_excluded_path("./.dual-model-review/sub/s1.md", ".dual-model-review"))
        self.assertTrue(mod.is_excluded_path(".dual-model-review", ".dual-model-review"))
        self.assertFalse(mod.is_excluded_path("dual-model-review/s1.md", ".dual-model-review"))
        self.assertFalse(mod.is_excluded_path(".dual-model-review-extra/s1.md", ".dual-model-review"))

        # 2. S1-R3-1 & S1-R3-3: Target repo WITHOUT .gitignore rules still excludes secrets.local.json & .env from diff and stage-commit,
        #    and finalize-session refuses to soft-reset foreign commits even with matching wip(review-stage-*) title!
        bare_repo = self.tmp_dir / "bare_no_gitignore_repo"
        bare_repo.mkdir(parents=True, exist_ok=True)
        subprocess.run(["git", "init"], cwd=str(bare_repo), check=True, capture_output=True)
        subprocess.run(["git", "config", "user.email", "test@example.com"], cwd=str(bare_repo), check=True, capture_output=True)
        subprocess.run(["git", "config", "user.name", "Test"], cwd=str(bare_repo), check=True, capture_output=True)
        (bare_repo / "app.py").write_text("a = 1\n", encoding="utf-8")
        subprocess.run(["git", "add", "app.py"], cwd=str(bare_repo), check=True, capture_output=True)
        subprocess.run(["git", "commit", "-m", "base"], cwd=str(bare_repo), check=True, capture_output=True)

        # NO .gitignore at all! Create secrets.local.json and .env right in repo root
        (bare_repo / "secrets.local.json").write_text('{"default": "OPAQUE_SUPER_SECRET_9911"}', encoding="utf-8")
        (bare_repo / ".env").write_text("API_KEY=OPAQUE_ENV_SECRET_8822\n", encoding="utf-8")
        (bare_repo / "app.py").write_text("a = 2\n", encoding="utf-8")

        rc_i, s_i = self.run_cli("init-session", "--repo", str(bare_repo), "--mode", "code", "--title", "no-gitignore-test")
        self.assertEqual(rc_i, 0)

        _MockState.post_requests.clear()
        approve_json = json.dumps({
            "verdict": "approve",
            "summary": "Clean.",
            "spec_compliance": {"passed": True, "gaps": []},
            "issues": [],
            "rebuttal_resolutions": [],
        })
        _MockState.chat_responses = [(200, {"choices": [{"message": {"content": approve_json}, "finish_reason": "stop"}]})]
        rc_r, res_r = self.run_cli("review-code", "--session", s_i["state_file"], "--stage", "1", "--round", "1", "--goal", "change a")
        self.assertEqual(rc_r, 0)
        sent_prompt = json.dumps(_MockState.post_requests[-1][1])
        self.assertNotIn("OPAQUE_SUPER_SECRET_9911", sent_prompt)
        self.assertNotIn("OPAQUE_ENV_SECRET_8822", sent_prompt)
        self.assertNotIn("secrets.local.json", res_r["changed_files"])

        rc_sc, _ = self.run_cli("stage-commit", "--session", s_i["state_file"], "--stage", "1", "--summary", "s1")
        self.assertEqual(rc_sc, 0)
        committed_files = subprocess.run(
            ["git", "ls-tree", "-r", "--name-only", "HEAD"], cwd=str(bare_repo), check=True, capture_output=True, text=True
        ).stdout.splitlines()
        self.assertIn("app.py", committed_files)
        self.assertNotIn("secrets.local.json", committed_files)
        self.assertNotIn(".env", committed_files)

        # Inject a foreign commit with deceptive wip(review-stage-99) subject; finalize MUST skip soft-reset!
        (bare_repo / "foreign.py").write_text("f = 1\n", encoding="utf-8")
        subprocess.run(["git", "add", "foreign.py"], cwd=str(bare_repo), check=True, capture_output=True)
        subprocess.run(["git", "commit", "-m", "wip(review-stage-99): foreign session commit"], cwd=str(bare_repo), check=True, capture_output=True)
        foreign_head = subprocess.run(["git", "rev-parse", "HEAD"], cwd=str(bare_repo), check=True, capture_output=True, text=True).stdout.strip()

        rc_fin, res_fin = self.run_cli("finalize-session", "--session", s_i["state_file"], "--outcome", "completed")
        self.assertEqual(rc_fin, 0)
        self.assertEqual(res_fin["git_action"], "skipped_unsafe_history")
        after_head = subprocess.run(["git", "rev-parse", "HEAD"], cwd=str(bare_repo), check=True, capture_output=True, text=True).stdout.strip()
        self.assertEqual(after_head, foreign_head)

        # 3. S1-R3-4: Strict schema rejects missing rebuttal_resolutions, null rebuttal_resolutions, and missing axis/file/line
        with self.assertRaises(RuntimeError):
            mod._validate_code_review_schema({"verdict": "approve", "summary": "ok", "spec_compliance": {"passed": True, "gaps": []}, "issues": []})
        with self.assertRaises(RuntimeError):
            mod._validate_code_review_schema({"verdict": "approve", "summary": "ok", "spec_compliance": {"passed": True, "gaps": []}, "issues": [], "rebuttal_resolutions": None})
        with self.assertRaises(RuntimeError):
            mod._validate_code_review_schema({
                "verdict": "request_changes",
                "summary": "ok",
                "spec_compliance": {"passed": False, "gaps": []},
                "issues": [{"id": "I1", "severity": "P1", "axis": "invalid_axis", "file": "a.py", "line": "1", "title": "T", "description": "D", "suggested_fix": "F"}],
                "rebuttal_resolutions": [],
            })

        # 4. S1-R3-5: Responses SSE rejects delta or done emitted after response.completed
        self.assertEqual(
            self.run_cli("add-profile", "--preset", "openai-responses", "--base-url", f"http://127.0.0.1:{self.port}/v1", "--activate")[0],
            0,
        )
        for label, sse_after in (
            (
                "delta_after_completed",
                'data: {"type":"response.completed","response":{"status":"completed","usage":{"input_tokens":5,"output_tokens":2,"total_tokens":7}}}\n\n'
                'data: {"type":"response.output_text.delta","delta":"LATE"}\n\n',
            ),
            (
                "done_after_completed",
                'data: {"type":"response.completed","response":{"status":"completed","usage":{"input_tokens":5,"output_tokens":2,"total_tokens":7}}}\n\n'
                'data: {"type":"response.output_text.done","text":"LATE"}\n\n',
            ),
        ):
            with self.subTest(responses_after=label):
                _MockState.responses_api_responses = [(200, sse_after, "text/event-stream")]
                rc_late, err_late = self.run_cli("test-connection")
                self.assertNotEqual(rc_late, 0)
                self.assertIn("output after terminal event", err_late["error"])

        # 5. S1-R3-6: Opaque non-prefixed env credential is redacted across CLI error paths
        opaque_cred = "OpaqueCustomCredential987654XYZ"
        fake_opaque = self._make_fake_cli(
            "fake_cli_opaque",
            f"""
import sys
sys.stdin.read()
sys.stderr.write("auth failed with {opaque_cred}\\n")
sys.exit(1)
""",
        )
        self.assertEqual(
            self.run_cli("add-profile", "--preset", "codex-subscription", "--name", "opaque-cli", "--cli-binary", fake_opaque, "--overwrite")[0],
            0,
        )
        rc_op, err_op = self.run_cli(
            "test-connection",
            "--profile",
            "opaque-cli",
            extra_env={"CUSTOM_SERVICE_TOKEN": opaque_cred},
        )
        self.assertNotEqual(rc_op, 0)
        self.assertEqual(rc_op, 1)
        self.assertNotIn(opaque_cred, err_op["error"])
        self.assertIn("[REDACTED]", err_op["error"])

    def test_pre_release_deep_audit_git_sse_http_cli_and_state_machine_hardening(self) -> None:
        mod = _load_reviewer_module()

        # 1. Unborn repo: staged-only + staged+modified + non-ASCII/space filename (-z) + strict bad base_ref error
        unborn = self.tmp_dir / "unborn_repo"
        unborn.mkdir(parents=True, exist_ok=True)
        subprocess.run(["git", "init"], cwd=str(unborn), check=True, capture_output=True)
        subprocess.run(["git", "config", "user.email", "t@example.com"], cwd=str(unborn), check=True, capture_output=True)
        subprocess.run(["git", "config", "user.name", "T"], cwd=str(unborn), check=True, capture_output=True)
        (unborn / "staged_only.py").write_text("x = 1\n", encoding="utf-8")
        (unborn / "中文 文件.txt").write_text("你好", encoding="utf-8")  # no trailing newline
        subprocess.run(["git", "add", "staged_only.py"], cwd=str(unborn), check=True, capture_output=True)
        diff_u = mod.collect_incremental_diff(unborn, None, ".dual-model-review", 80000, True, 12000, 40000)
        self.assertIn("staged_only.py", diff_u["changed_files"])
        self.assertIn("中文 文件.txt", diff_u["changed_files"])
        self.assertIn("+x = 1", diff_u["diff"])
        self.assertIn("No newline at end of file", diff_u["diff"])
        self.assertTrue(diff_u["review_complete"])
        with self.assertRaises(RuntimeError):
            mod.collect_incremental_diff(unborn, "deadbeefdeadbeefdeadbeefdeadbeefdeadbeef", ".dual-model-review", 80000, False, 12000, 40000)

        # 2. Truncated diff prevents auto-approval and blocks stage-commit
        cfg = json.loads(self.cfg_path.read_text(encoding="utf-8"))
        cfg["max_diff_chars"] = 60
        cfg["profiles"]["gpt-mock-relay"]["stream"] = False
        self.cfg_path.write_text(json.dumps(cfg), encoding="utf-8")
        (unborn / "big.txt").write_text("A" * 500 + "\n", encoding="utf-8")
        rc_ui, s_ui = self.run_cli("init-session", "--repo", str(unborn), "--mode", "code", "--title", "trunc-check")
        self.assertEqual(rc_ui, 0)
        self.assertTrue(s_ui["initial_is_unborn"])
        self.assertTrue(s_ui["has_initial_staged_changes"])
        approve_json = json.dumps({
            "verdict": "approve",
            "summary": "Looks ok",
            "spec_compliance": {"passed": True, "gaps": []},
            "issues": [],
            "rebuttal_resolutions": [],
        })
        _MockState.chat_responses = [(200, {"choices": [{"message": {"content": approve_json}, "finish_reason": "stop"}]})]
        rc_tr, res_tr = self.run_cli("review-code", "--session", s_ui["state_file"], "--stage", "1", "--round", "1", "--goal", "g")
        self.assertEqual(rc_tr, 0)
        self.assertTrue(res_tr["diff_truncated"])
        self.assertFalse(res_tr["review_complete"])
        self.assertEqual(res_tr["effective_verdict"], "escalate_to_human")
        rc_sc_bad, err_sc_bad = self.run_cli("stage-commit", "--session", s_ui["state_file"], "--stage", "1", "--summary", "should-fail", "--allow-dirty-index")
        self.assertNotEqual(rc_sc_bad, 0)
        self.assertIn("not 'approve'", err_sc_bad["error"])

        # Restore normal max_diff_chars
        cfg["max_diff_chars"] = 80000
        self.cfg_path.write_text(json.dumps(cfg), encoding="utf-8")

        # 3. Multi-line SSE JSON event + Chat refusal & tool_calls finish_reason + unrelated 400 no-retry + usage accumulation
        cfg["profiles"]["gpt-mock-relay"]["stream"] = True
        cfg["profiles"]["gpt-mock-relay"]["max_retries"] = 0
        self.cfg_path.write_text(json.dumps(cfg), encoding="utf-8")
        multiline_sse = (
            ": heartbeat\n\n"
            'data: {\n'
            'data:   "choices": [{"index": 0, "delta": {"content": "OK"}, "finish_reason": "stop"}],\n'
            'data:   "usage": {"prompt_tokens": 8, "completion_tokens": 2, "total_tokens": 10}\n'
            'data: }\n\n'
            "data: [DONE]\n\n"
        )
        _MockState.chat_responses = [(200, multiline_sse, "text/event-stream")]
        rc_ml, res_ml = self.run_cli("test-connection")
        self.assertEqual(rc_ml, 0)
        self.assertEqual(res_ml["reply"], "OK")
        self.assertTrue(res_ml["expected_reply_matched"])
        self.assertEqual(res_ml["usage"]["total_tokens"], 10)

        # Unrelated 400 must NOT retry by stripping stream_options
        _MockState.post_requests.clear()
        _MockState.chat_responses = [(400, {"error": {"message": "invalid model xyz", "param": "model", "code": "invalid_request_error"}})]
        rc_400, _ = self.run_cli("test-connection")
        self.assertNotEqual(rc_400, 0)
        self.assertEqual(len(_MockState.post_requests), 1)

        # Chat tool_calls finish_reason & message.refusal rejected cleanly without token-cap retry
        cfg["profiles"]["gpt-mock-relay"]["stream"] = False
        self.cfg_path.write_text(json.dumps(cfg), encoding="utf-8")
        _MockState.post_requests.clear()
        _MockState.chat_responses = [(200, {"choices": [{"message": {"content": None, "refusal": "Policy refusal"}, "finish_reason": "stop"}]})]
        rc_ref, err_ref = self.run_cli("test-connection")
        self.assertNotEqual(rc_ref, 0)
        self.assertIn("refused request", err_ref["error"])
        self.assertEqual(len(_MockState.post_requests), 1)

        _MockState.chat_responses = [(200, {"choices": [{"message": {"content": "partial"}, "finish_reason": "tool_calls"}]})]
        rc_tc, err_tc = self.run_cli("test-connection")
        self.assertNotEqual(rc_tc, 0)
        self.assertIn("non-text finish_reason 'tool_calls'", err_tc["error"])

        # Usage accumulates across token-budget bump retry
        _MockState.chat_responses = [
            (200, {"choices": [{"message": {"content": ""}, "finish_reason": "length"}], "usage": {"prompt_tokens": 20, "completion_tokens": 16, "total_tokens": 36}}),
            (200, {"choices": [{"message": {"content": "OK"}, "finish_reason": "stop"}], "usage": {"prompt_tokens": 20, "completion_tokens": 5, "total_tokens": 25}}),
        ]
        rc_acc, res_acc = self.run_cli("test-connection")
        self.assertEqual(rc_acc, 0)
        self.assertEqual(res_acc["usage"]["total_tokens"], 61)

        # Responses reasoning item is NOT treated as authoritative output over valid deltas
        self.assertFalse(
            mod._has_authoritative_responses_output({"output": [{"type": "reasoning", "content": [{"type": "summary_text", "text": "thinking"}]}]})
        )

        # 4. Strict config validation + Py3.10 TOML invalid unicode escape + early fetch-models --limit check
        with self.assertRaises(RuntimeError):
            mod._validate_config({"save_transcript": "false", "profiles": {}})
        with self.assertRaises(RuntimeError):
            mod._validate_config({"profiles": {"p": {"provider": "codex_cli", "max_retries": -1}}})
        self.assertIsNone(mod._parse_toml_string_literal_fallback('"bad\\uZZZZ"'))
        self.assertIsNone(mod._parse_toml_string_literal_fallback('"bad\\uD800"'))

        _MockState.models_requests = 0
        rc_lim, _ = self.run_cli("fetch-models", "--limit", "0")
        self.assertNotEqual(rc_lim, 0)
        self.assertEqual(_MockState.models_requests, 0)

        # 5. Safe JSON extraction preserves literal <think> inside JSON strings & rejects arrays / ambiguous multi-objects
        raw_with_think = json.dumps({"verdict": "approve", "summary": "Mentions <think>tag</think> literally"})
        self.assertEqual(mod.extract_json_object(raw_with_think)["summary"], "Mentions <think>tag</think> literally")
        with self.assertRaises(RuntimeError):
            mod.extract_json_object('[{"verdict": "approve"}]')

        # 6. Strict CLI checks: stdin=DEVNULL on none mode, Copilot working_dir rejected, Codex missing turn.completed rejected even with file
        fake_eof = self._make_fake_cli("fake_eof", "import sys\ndata = sys.stdin.read()\nprint('EOF_OK' if data == '' else 'NOT_EOF')\n")
        self.assertEqual(self.run_cli("add-profile", "--preset", "custom-cli", "--name", "eof-cli", "--cli-binary", fake_eof, "--overwrite")[0], 0)
        c = json.loads(self.cfg_path.read_text(encoding="utf-8"))
        c["profiles"]["eof-cli"].update({"command": [fake_eof], "stdin_mode": "none"})
        self.cfg_path.write_text(json.dumps(c), encoding="utf-8")
        rc_eof, res_eof = self.run_cli("test-connection", "--profile", "eof-cli")
        self.assertEqual(rc_eof, 0)
        self.assertEqual(res_eof["reply"], "EOF_OK")
        self.assertFalse(res_eof["expected_reply_matched"])

        c["profiles"]["copilot-wd"] = {"provider": "copilot_cli", "cli_binary": fake_eof, "working_dir": str(self.tmp_dir)}
        self.cfg_path.write_text(json.dumps(c), encoding="utf-8")
        rc_cwd, err_cwd = self.run_cli("test-connection", "--profile", "copilot-wd")
        self.assertNotEqual(rc_cwd, 0)
        self.assertIn("working_dir", err_cwd["error"])
        # Remove invalid copilot-wd profile so subsequent config loads succeed
        c["profiles"].pop("copilot-wd", None)
        self.cfg_path.write_text(json.dumps(c), encoding="utf-8")

        fake_codex_noterm = self._make_fake_cli(
            "fake_codex_noterm",
            """
import sys
from pathlib import Path
sys.stdin.read()
args = sys.argv[1:]
for i, a in enumerate(args):
    if a == "--output-last-message" and i + 1 < len(args):
        Path(args[i + 1]).write_text("OK", encoding="utf-8")
print('{"type":"thread.started"}')
""",
        )
        self.assertEqual(self.run_cli("add-profile", "--preset", "codex-subscription", "--name", "cx-noterm", "--cli-binary", fake_codex_noterm, "--overwrite")[0], 0)
        rc_nt, err_nt = self.run_cli("test-connection", "--profile", "cx-noterm")
        self.assertNotEqual(rc_nt, 0)
        self.assertIn("turn.completed", err_nt["error"])

        # 7. Session state machine: cross-mode, monotonic rounds, P2 maintained non-blocking, snapshot tamper, branch switch, idempotent finalize, non-git transcript
        non_git = self.tmp_dir / "non_git_docs"
        non_git.mkdir(parents=True, exist_ok=True)
        doc_p = non_git / "design.md"
        doc_p.write_text("# Architecture\n", encoding="utf-8")

        rc_ng, s_ng = self.run_cli("init-session", "--repo", str(non_git), "--mode", "doc", "--title", "doc-flow")
        self.assertEqual(rc_ng, 0)
        self.assertFalse(s_ng["is_git_repo"])
        transcript_txt = Path(s_ng["transcript_path"]).read_text(encoding="utf-8")
        self.assertIn("非 Git 仓库", transcript_txt)
        self.assertNotIn("已自动写入", transcript_txt)

        # Cross-mode rejection
        rc_xm, _ = self.run_cli("review-code", "--session", s_ng["state_file"], "--stage", "1", "--round", "1")
        self.assertNotEqual(rc_xm, 0)

        # Round 1 raises P2 defect + direction tradeoff -> Round 2 maintains P2 only -> approves!
        doc_r1 = json.dumps({
            "verdict": "request_changes",
            "summary": "Minor P1 + P2",
            "objective_defects": [
                {"id": "D-1", "severity": "P1", "section": "Auth", "title": "Fix auth", "description": "desc", "suggested_fix": "fix"},
                {"id": "D-2", "severity": "P2", "section": "Style", "title": "Polish", "description": "desc", "suggested_fix": "fix"},
            ],
            "direction_tradeoffs": [],
            "rebuttal_resolutions": [],
        })
        doc_r2_p2_maintained = json.dumps({
            "verdict": "approve",
            "summary": "P1 fixed; P2 maintained but non-blocking",
            "objective_defects": [],
            "direction_tradeoffs": [],
            "rebuttal_resolutions": [{"issue_id": "D-2", "status": "maintained", "reason": "Still nicer"}],
        })
        _MockState.chat_responses = [
            (200, {"choices": [{"message": {"content": doc_r1}, "finish_reason": "stop"}]}),
            (200, {"choices": [{"message": {"content": doc_r2_p2_maintained}, "finish_reason": "stop"}]}),
        ]
        # Skipped round 2 before round 1 must fail
        self.assertNotEqual(self.run_cli("review-doc", "--session", s_ng["state_file"], "--round", "2", "--doc-file", str(doc_p))[0], 0)
        self.assertEqual(self.run_cli("review-doc", "--session", s_ng["state_file"], "--round", "1", "--doc-file", str(doc_p))[0], 0)
        # Cannot finalize as completed while last verdict is request_changes
        self.assertNotEqual(self.run_cli("finalize-session", "--session", s_ng["state_file"], "--outcome", "completed")[0], 0)
        rc_dr2, res_dr2 = self.run_cli("review-doc", "--session", s_ng["state_file"], "--round", "2", "--doc-file", str(doc_p), "--response", "fixed D-1")
        self.assertEqual(rc_dr2, 0)
        self.assertEqual(res_dr2["effective_verdict"], "approve")
        # Finalize completed + idempotent repeat + conflicting outcome rejected + post-finalize review rejected
        rc_f1, _ = self.run_cli("finalize-session", "--session", s_ng["state_file"], "--outcome", "completed")
        self.assertEqual(rc_f1, 0)
        rc_f2, res_f2 = self.run_cli("finalize-session", "--session", s_ng["state_file"], "--outcome", "completed")
        self.assertEqual(rc_f2, 0)
        self.assertTrue(res_f2.get("idempotent"))
        self.assertNotEqual(self.run_cli("finalize-session", "--session", s_ng["state_file"], "--outcome", "aborted")[0], 0)
        self.assertNotEqual(self.run_cli("review-doc", "--session", s_ng["state_file"], "--round", "3", "--doc-file", str(doc_p))[0], 0)

        # Snapshot tamper after approval & branch switch guard in stage-commit/finalize-session
        git_sm = self.tmp_dir / "sm_repo"
        git_sm.mkdir(parents=True, exist_ok=True)
        subprocess.run(["git", "init"], cwd=str(git_sm), check=True, capture_output=True)
        subprocess.run(["git", "config", "user.email", "t@example.com"], cwd=str(git_sm), check=True, capture_output=True)
        subprocess.run(["git", "config", "user.name", "T"], cwd=str(git_sm), check=True, capture_output=True)
        (git_sm / "f.py").write_text("v = 1\n", encoding="utf-8")
        subprocess.run(["git", "add", "f.py"], cwd=str(git_sm), check=True, capture_output=True)
        subprocess.run(["git", "commit", "-m", "init"], cwd=str(git_sm), check=True, capture_output=True)
        (git_sm / "f.py").write_text("v = 2\n", encoding="utf-8")

        rc_smi, s_smi = self.run_cli("init-session", "--repo", str(git_sm), "--mode", "code", "--title", "snap-guard")
        self.assertEqual(rc_smi, 0)
        _MockState.chat_responses = [(200, {"choices": [{"message": {"content": approve_json}, "finish_reason": "stop"}]})]
        self.assertEqual(self.run_cli("review-code", "--session", s_smi["state_file"], "--stage", "1", "--round", "1", "--goal", "v2")[0], 0)
        # Tamper file after approval -> stage-commit MUST refuse
        (git_sm / "f.py").write_text("v = 999\n", encoding="utf-8")
        rc_tamp, err_tamp = self.run_cli("stage-commit", "--session", s_smi["state_file"], "--stage", "1", "--summary", "s1")
        self.assertNotEqual(rc_tamp, 0)
        self.assertIn("changed after Stage 1 was approved", err_tamp["error"])
        # Restore approved content -> stage-commit succeeds -> switch to another branch on same SHA -> finalize skips soft-reset!
        (git_sm / "f.py").write_text("v = 2\n", encoding="utf-8")
        self.assertEqual(self.run_cli("stage-commit", "--session", s_smi["state_file"], "--stage", "1", "--summary", "s1")[0], 0)
        subprocess.run(["git", "checkout", "-b", "other-branch"], cwd=str(git_sm), check=True, capture_output=True)
        rc_sw, res_sw = self.run_cli("finalize-session", "--session", s_smi["state_file"], "--outcome", "completed")
        self.assertEqual(rc_sw, 0)
        self.assertEqual(res_sw["git_action"], "skipped_unsafe_history")

        # 8. Release hygiene: no hardcoded internal codename 'Neon' in reviewer.py & no template placeholder in LICENSE
        rev_src = (PLUGIN_ROOT / "scripts" / "reviewer.py").read_text(encoding="utf-8")
        self.assertNotIn("主力模型（Neon）", rev_src)
        lic_src = (PLUGIN_ROOT / "LICENSE").read_text(encoding="utf-8")
        self.assertNotIn("<Your Name or GitHub Handle>", lic_src)

    def test_round2_hardening_https_symlinks_sse_monotonic_usage_recovery_and_json_bounds(self) -> None:
        mod = _load_reviewer_module()

        # 1. Plaintext non-loopback HTTP base_url rejected; loopback allowed
        with self.assertRaisesRegex(RuntimeError, "insecure plaintext HTTP"):
            mod._validate_http_base_url("http://api.openai.com/v1", "openai-official")
        with self.assertRaisesRegex(RuntimeError, "insecure plaintext HTTP"):
            mod._validate_http_base_url("http://relay.example.com/v1", "openai-relay")
        mod._validate_http_base_url("http://127.0.0.1:8080/v1", "local-test")
        mod._validate_http_base_url("https://api.openai.com/v1", "openai-official")

        # 2. Chat SSE [DONE] without terminal finish_reason MUST fail
        cfg = json.loads(self.cfg_path.read_text(encoding="utf-8"))
        cfg["profiles"]["gpt-mock-relay"]["stream"] = True
        cfg["profiles"]["gpt-mock-relay"]["max_retries"] = 0
        self.cfg_path.write_text(json.dumps(cfg), encoding="utf-8")
        sse_done_no_finish = (
            'data: {"choices":[{"index":0,"delta":{"content":"PARTIAL"},"finish_reason":null}]}\n\n'
            "data: [DONE]\n\n"
        )
        _MockState.chat_responses = [(200, sse_done_no_finish, "text/event-stream")]
        rc_dnf, err_dnf = self.run_cli("test-connection")
        self.assertNotEqual(rc_dnf, 0)
        self.assertIn("without a terminal finish_reason", err_dnf["error"])

        # 3. _merge_usage stays monotonic on shrinking subsequent snapshots
        u = mod._empty_usage()
        mod._merge_usage(u, {"prompt_tokens": 100, "completion_tokens": 50, "total_tokens": 150})
        mod._merge_usage(u, {"prompt_tokens": 20, "completion_tokens": 10, "total_tokens": 30})
        self.assertEqual(u["input_tokens"], 100)
        self.assertEqual(u["output_tokens"], 50)
        self.assertEqual(u["total_tokens"], 150)

        # 4. Path quoting escapes control characters; get_head_sha propagates non-git error
        self.assertEqual(mod._quote_diff_path("bad\nname\t1.py"), '"bad\\nname\\t1.py"')
        not_a_repo = self.tmp_dir / "not_a_repo"
        not_a_repo.mkdir(parents=True, exist_ok=True)
        with self.assertRaises(RuntimeError):
            mod.get_head_sha(not_a_repo)

        # 5. JSON extractor preserves <think> inside fenced JSON strings & rejects fenced arrays / mixed candidates
        fenced_think = '```json\n{"verdict": "approve", "summary": "Discusses <think>literal</think> tags"}\n```'
        self.assertEqual(mod.extract_json_object(fenced_think)["summary"], "Discusses <think>literal</think> tags")
        with self.assertRaises(RuntimeError):
            mod.extract_json_object('```json\n[{"verdict": "approve"}]\n```')
        with self.assertRaises(RuntimeError):
            mod.extract_json_object('```json\n{"verdict":"approve"}\n```\n{"verdict":"request_changes"}')

        # 6. Latest-round-first history keeps latest round under tight budget
        rounds_hist = [
            {"round": 1, "stage": 1, "effective_verdict": "request_changes", "parsed": {"summary": "R1 " + ("x" * 1500)}},
            {"round": 2, "stage": 1, "effective_verdict": "request_changes", "parsed": {"summary": "R2_LATEST_FEEDBACK"}},
        ]
        hist_txt = mod.format_prior_rounds_for_prompt(rounds_hist, stage=1, max_chars=500)
        self.assertIn("R2_LATEST_FEEDBACK", hist_txt)
        self.assertIn("Omitted 1 earlier round", hist_txt)

        # 7. Zero-round completed rejected; post-approval doc edit rejected; re-review allowed after code snapshot edit; pending_op recovery & cleanup retry
        cfg["profiles"]["gpt-mock-relay"]["stream"] = False
        self.cfg_path.write_text(json.dumps(cfg), encoding="utf-8")
        doc_dir = self.tmp_dir / "doc_hash_check"
        doc_dir.mkdir(parents=True, exist_ok=True)
        dfile = doc_dir / "arch.md"
        dfile.write_text("# v1\n", encoding="utf-8")
        _, sd = self.run_cli("init-session", "--repo", str(doc_dir), "--mode", "doc", "--title", "doc-hash")
        # Zero-round completed MUST fail
        self.assertNotEqual(self.run_cli("finalize-session", "--session", sd["state_file"], "--outcome", "completed")[0], 0)
        doc_ok = json.dumps({"verdict": "approve", "summary": "Good", "objective_defects": [], "direction_tradeoffs": [], "rebuttal_resolutions": []})
        _MockState.chat_responses = [(200, {"choices": [{"message": {"content": doc_ok}, "finish_reason": "stop"}]})]
        self.assertEqual(self.run_cli("review-doc", "--session", sd["state_file"], "--round", "1", "--doc-file", str(dfile))[0], 0)
        # Modify doc after approval -> finalize completed MUST fail!
        dfile.write_text("# v2 tampered\n", encoding="utf-8")
        rc_tamper_doc, err_td = self.run_cli("finalize-session", "--session", sd["state_file"], "--outcome", "completed")
        self.assertNotEqual(rc_tamper_doc, 0)
        self.assertIn("modified after the latest review", err_td["error"])

        # Code repo: re-review after snapshot edit + isolated temp index + branch switch retryable cleanup
        repo2 = self.tmp_dir / "r2_lifecycle"
        repo2.mkdir(parents=True, exist_ok=True)
        subprocess.run(["git", "init"], cwd=str(repo2), check=True, capture_output=True)
        subprocess.run(["git", "config", "user.email", "t@example.com"], cwd=str(repo2), check=True, capture_output=True)
        subprocess.run(["git", "config", "user.name", "T"], cwd=str(repo2), check=True, capture_output=True)
        (repo2 / "mod.py").write_text("x = 1\n", encoding="utf-8")
        subprocess.run(["git", "add", "mod.py"], cwd=str(repo2), check=True, capture_output=True)
        subprocess.run(["git", "commit", "-m", "base"], cwd=str(repo2), check=True, capture_output=True)
        orig_branch = subprocess.run(["git", "symbolic-ref", "--short", "HEAD"], cwd=str(repo2), check=True, capture_output=True, text=True).stdout.strip()
        (repo2 / "mod.py").write_text("x = 2\n", encoding="utf-8")

        _, sc = self.run_cli("init-session", "--repo", str(repo2), "--mode", "code", "--title", "r2-code")
        code_ok = json.dumps({"verdict": "approve", "summary": "OK", "spec_compliance": {"passed": True, "gaps": []}, "issues": [], "rebuttal_resolutions": []})
        _MockState.chat_responses = [
            (200, {"choices": [{"message": {"content": code_ok}, "finish_reason": "stop"}]}),
            (200, {"choices": [{"message": {"content": code_ok}, "finish_reason": "stop"}]}),
        ]
        self.assertEqual(self.run_cli("review-code", "--session", sc["state_file"], "--stage", "1", "--round", "1", "--goal", "v2")[0], 0)
        # Edit file after approval -> stage-commit fails -> re-review round 2 succeeds!
        (repo2 / "mod.py").write_text("x = 3\n", encoding="utf-8")
        self.assertNotEqual(self.run_cli("stage-commit", "--session", sc["state_file"], "--stage", "1", "--summary", "s1")[0], 0)
        rc_rerev, res_rerev = self.run_cli("review-code", "--session", sc["state_file"], "--stage", "1", "--round", "2", "--goal", "v3")
        self.assertEqual(rc_rerev, 0)
        self.assertEqual(res_rerev["effective_verdict"], "approve")
        rc_sc_ok, res_sc_ok = self.run_cli("stage-commit", "--session", sc["state_file"], "--stage", "1", "--summary", "s1")
        self.assertEqual(rc_sc_ok, 0)
        self.assertIn("tree_sha", res_sc_ok)

        # Switch branch -> finalize skips cleanup & sets cleanup_pending=True -> switch back -> retry finalize succeeds!
        subprocess.run(["git", "checkout", "-b", "temp-other"], cwd=str(repo2), check=True, capture_output=True)
        rc_fskip, res_fskip = self.run_cli("finalize-session", "--session", sc["state_file"], "--outcome", "completed")
        self.assertEqual(rc_fskip, 0)
        self.assertEqual(res_fskip["git_action"], "skipped_unsafe_history")
        self.assertTrue(res_fskip["cleanup_pending"])
        subprocess.run(["git", "checkout", orig_branch], cwd=str(repo2), check=True, capture_output=True)
        rc_fretry, res_fretry = self.run_cli("finalize-session", "--session", sc["state_file"], "--outcome", "completed")
        self.assertEqual(rc_fretry, 0)
        self.assertEqual(res_fretry["git_action"], "soft_reset_to_initial_base")
        self.assertFalse(res_fretry["cleanup_pending"])

    def test_p0_real_index_protection_excluded_paths_and_recovery(self) -> None:
        """Verify B2 D-R3-1 (P0) & D-R3-2 (P1): real Git index is never clobbered by stage-commit or recovery."""
        mod = _load_reviewer_module()
        repo = self.tmp_dir / "p0_index_repo"
        repo.mkdir(parents=True, exist_ok=True)
        subprocess.run(["git", "init"], cwd=str(repo), check=True, capture_output=True)
        subprocess.run(["git", "config", "user.email", "t@example.com"], cwd=str(repo), check=True, capture_output=True)
        subprocess.run(["git", "config", "user.name", "T"], cwd=str(repo), check=True, capture_output=True)
        (repo / "app.py").write_text("v = 1\n", encoding="utf-8")
        subprocess.run(["git", "add", "app.py"], cwd=str(repo), check=True, capture_output=True)
        subprocess.run(["git", "commit", "-m", "base"], cwd=str(repo), check=True, capture_output=True)

        # Stage a protected file (.env) with index-only content that differs from worktree
        (repo / ".env").write_text("INDEX_ONLY_SECRET=1\n", encoding="utf-8")
        subprocess.run(["git", "add", "-f", ".env"], cwd=str(repo), check=True, capture_output=True)
        (repo / ".env").write_text("WORKTREE_VERSION=2\n", encoding="utf-8")
        (repo / "app.py").write_text("v = 2\n", encoding="utf-8")

        _, init_res = self.run_cli("init-session", "--repo", str(repo), "--mode", "code", "--title", "p0-idx")
        approve_json = json.dumps({
            "verdict": "approve",
            "summary": "OK",
            "spec_compliance": {"passed": True, "gaps": []},
            "issues": [],
            "rebuttal_resolutions": [],
        })
        _MockState.chat_responses = [(200, {"choices": [{"message": {"content": approve_json}, "finish_reason": "stop"}]})]
        rc_rev, res_rev = self.run_cli("review-code", "--session", init_res["state_file"], "--stage", "1", "--round", "1", "--goal", "v2")
        self.assertEqual(rc_rev, 0)
        self.assertTrue(res_rev["candidate_tree_sha"])

        # Without --allow-dirty-index, even a staged protected file (.env) MUST block stage-commit (D-R3-2)
        rc_blk, err_blk = self.run_cli("stage-commit", "--session", init_res["state_file"], "--stage", "1", "--summary", "s1")
        self.assertNotEqual(rc_blk, 0)
        self.assertIn("staged file(s)", err_blk["error"])

        # With --allow-dirty-index, stage-commit commits app.py via temp index AND preserves index-only .env intact (D-R3-1 P0)
        rc_ok, res_ok = self.run_cli(
            "stage-commit", "--session", init_res["state_file"], "--stage", "1", "--summary", "s1", "--allow-dirty-index"
        )
        self.assertEqual(rc_ok, 0)
        self.assertTrue(res_ok.get("index_sync_skipped"))
        self.assertEqual(res_ok.get("index_sync_reason"), "preserved_dirty_index")
        staged_env = subprocess.run(["git", "show", ":.env"], cwd=str(repo), check=True, capture_output=True, text=True).stdout
        self.assertEqual(staged_env, "INDEX_ONLY_SECRET=1\n")

        # Simulate external real-index modification between pre_index_sha256 capture and sync during crash recovery
        gd = mod.find_git_dir(repo)
        assert gd is not None
        st_path = Path(init_res["state_file"])
        st = json.loads(st_path.read_text(encoding="utf-8"))
        st["pending_op"] = {
            "op": "stage_commit",
            "stage": 1,
            "git_dir": str(gd),
            "branch_ref": st["initial_branch_ref"],
            "prev_head": st["initial_base_commit"],
            "expected_tree": res_ok["tree_sha"],
            "new_sha": res_ok["commit_sha"],
            "message": res_ok["message"],
            "snapshot_fingerprint": res_rev["snapshot_fingerprint"],
            "pre_index_sha256": "0" * 64,  # simulates external real index change before sync!
            "had_preserved_dirty_index": False,
            "index_synced": False,
        }
        st_path.write_text(json.dumps(st), encoding="utf-8")
        rec = mod._reconcile_pending_op(repo, gd, st, st_path)
        self.assertEqual(rec, "commit_recovered")
        # Real index entry :.env MUST STILL be untouched!
        staged_env_after = subprocess.run(["git", "show", ":.env"], cwd=str(repo), check=True, capture_output=True, text=True).stdout
        self.assertEqual(staged_env_after, "INDEX_ONLY_SECRET=1\n")

    def test_git_r3_file_to_dir_sparse_checkout_bounded_stderr_and_empty_tree_strict(self) -> None:
        """Verify B1 D-R3-1/3/4/6/7 and B2 D-R3-3/20/21."""
        mod = _load_reviewer_module()
        repo = self.tmp_dir / "git_r3_repo"
        repo.mkdir(parents=True, exist_ok=True)
        subprocess.run(["git", "init"], cwd=str(repo), check=True, capture_output=True)
        subprocess.run(["git", "config", "user.email", "t@example.com"], cwd=str(repo), check=True, capture_output=True)
        subprocess.run(["git", "config", "user.name", "T"], cwd=str(repo), check=True, capture_output=True)
        (repo / "module").write_text("old file\n", encoding="utf-8")
        subprocess.run(["git", "add", "module"], cwd=str(repo), check=True, capture_output=True)
        subprocess.run(["git", "commit", "-m", "init"], cwd=str(repo), check=True, capture_output=True)
        base_sha = subprocess.run(["git", "rev-parse", "HEAD"], cwd=str(repo), check=True, capture_output=True, text=True).stdout.strip()

        # 1. File-to-directory refactor: delete tracked file `module`, create directory `module/sub.py`
        (repo / "module").unlink()
        (repo / "module").mkdir()
        (repo / "module" / "sub.py").write_text("x = 1\n", encoding="utf-8")
        diff_info = mod.collect_incremental_diff(repo, base_sha, ".dual-model-review", 80000, True, 12000, 40000)
        self.assertTrue(diff_info["review_complete"], f"Unexpected errors: {diff_info['read_errors']}")
        self.assertEqual(diff_info["read_errors"], [])
        self.assertTrue(diff_info["candidate_tree_sha"])

        # 2. _run_git_diff_bounded handles heavy stderr without deadlock
        fake_py_script = self.tmp_dir / "heavy_stderr.py"
        fake_py_script.write_text(
            "import sys\n"
            "sys.stderr.write('W' * 200000)\n"
            "sys.stderr.flush()\n"
            "sys.stdout.write('diff --git a/x b/x\\n+ok\\n')\n"
            "sys.stdout.flush()\n",
            encoding="utf-8",
        )
        orig_popen = mod.subprocess.Popen
        def _fake_popen(cmd, *a, **kw):
            return orig_popen([sys.executable, str(fake_py_script)], *a, **kw)
        with mock.patch.object(mod.subprocess, "Popen", side_effect=_fake_popen):
            out_txt, truncated = mod._run_git_diff_bounded(repo, ["diff"], max_chars=5000, timeout_sec=10.0)
        self.assertFalse(truncated)
        self.assertIn("+ok", out_txt)

        # 3. get_empty_tree_hash fails cleanly when git hash-object fails (no silent SHA-1 fallback)
        fake_fail_bytes = subprocess.CompletedProcess(["git"], 128, b"", b"fatal: boom")
        with mock.patch.object(mod.subprocess, "run", return_value=fake_fail_bytes):
            with self.assertRaisesRegex(RuntimeError, "hash-object"):
                mod.get_empty_tree_hash(repo)
        fake_fail_str = subprocess.CompletedProcess(["git"], 128, "", "fatal: boom")
        with mock.patch.object(mod, "run_git", return_value=fake_fail_str):
            with self.assertRaisesRegex(RuntimeError, "symbolic-ref"):
                mod.get_git_branch_ref(repo)

        # 4. Sparse-checkout repo: review-code succeeds (candidate_tree_sha=None), stage-commit refuses safely
        subprocess.run(["git", "config", "core.sparseCheckout", "true"], cwd=str(repo), check=True, capture_output=True)
        self.assertTrue(mod._is_sparse_checkout_enabled(repo))
        diff_sparse = mod.collect_incremental_diff(repo, base_sha, ".dual-model-review", 80000, True, 12000, 40000)
        self.assertIsNone(diff_sparse["candidate_tree_sha"])
        _, s_sp = self.run_cli("init-session", "--repo", str(repo), "--mode", "code", "--title", "sparse")
        approve_json = json.dumps({
            "verdict": "approve",
            "summary": "OK",
            "spec_compliance": {"passed": True, "gaps": []},
            "issues": [],
            "rebuttal_resolutions": [],
        })
        _MockState.chat_responses = [(200, {"choices": [{"message": {"content": approve_json}, "finish_reason": "stop"}]})]
        self.assertEqual(self.run_cli("review-code", "--session", s_sp["state_file"], "--stage", "1", "--round", "1", "--goal", "sp")[0], 0)
        rc_sp_sc, err_sp_sc = self.run_cli("stage-commit", "--session", s_sp["state_file"], "--stage", "1", "--summary", "sp")
        self.assertNotEqual(rc_sp_sc, 0)
        self.assertIn("sparse-checkout", err_sp_sc["error"])

    def test_http_r3_empty_usage_param_guards_narrow_fallback_refusals_and_shared_retries(self) -> None:
        """Verify B1 D-R3-8 through D-R3-16."""
        mod = _load_reviewer_module()
        import errno as _errno

        # 1. save_json propagates real os.fsync I/O error and preserves original target (D-R3-8)
        target_json = self.tmp_dir / "atomic_test.json"
        target_json.write_text('{"v": 1}\n', encoding="utf-8")
        with mock.patch.object(mod.os, "fsync", side_effect=OSError(_errno.EIO, "disk I/O error")):
            with self.assertRaises(OSError):
                mod.save_json(target_json, {"v": 2})
        self.assertEqual(json.loads(target_json.read_text(encoding="utf-8")), {"v": 1})

        # 2. Config validation rejects missing model on HTTP profile & explicit null booleans/ints (D-R3-16)
        with self.assertRaisesRegex(RuntimeError, "required non-empty string for HTTP profile"):
            mod._validate_profile_schema("bad-http", {"provider": "openai_compatible", "base_url": "https://api.openai.com/v1"})
        with self.assertRaisesRegex(RuntimeError, "expected boolean"):
            mod._validate_profile_schema("bad-null", {"provider": "openai_compatible", "model": "gpt-5.4", "stream": None})
        with self.assertRaisesRegex(RuntimeError, "active_profile"):
            mod._validate_config({"active_profile": 123, "profiles": {"p": {"provider": "codex_cli"}}})

        # 3. _is_explicit_param_rejection rejects invalid_value/range even when param matches (D-R3-10)
        self.assertFalse(mod._is_explicit_param_rejection(
            json.dumps({"error": {"param": "temperature", "code": "invalid_value", "message": "temperature must be between 0 and 2"}}),
            "temperature",
        ))
        self.assertFalse(mod._is_explicit_param_rejection(
            json.dumps({"error": {"param": "stream_options", "code": "invalid_type", "message": "expected an object"}}),
            "stream_options",
        ))
        self.assertTrue(mod._is_explicit_param_rejection(
            json.dumps({"error": {"param": "temperature", "code": "unsupported_value", "message": "Only the default (1) value is supported."}}),
            "temperature",
        ))

        # 4. _should_fallback_to_responses_api rejects generic unsupported_endpoint & opposite-direction text (D-R3-11)
        self.assertFalse(mod._should_fallback_to_responses_api(400, json.dumps({"error": {"code": "unsupported_endpoint", "message": "Endpoint disabled"}})))
        self.assertFalse(mod._should_fallback_to_responses_api(400, json.dumps({"error": {"message": "Model foo is not supported in /v1/responses"}})))
        self.assertFalse(mod._should_fallback_to_responses_api(404, json.dumps({"error": {"message": "This is not a chat model in /v1/chat/completions"}})))
        self.assertTrue(mod._should_fallback_to_responses_api(404, json.dumps({"error": {"message": "This model is only supported in v1/responses"}})))

        # 5. Responses empty-output cap bump preserves first-attempt usage (D-R3-9)
        self.assertEqual(
            self.run_cli("add-profile", "--preset", "openai-responses", "--base-url", f"http://127.0.0.1:{self.port}/v1", "--activate")[0],
            0,
        )
        cfg = json.loads(self.cfg_path.read_text(encoding="utf-8"))
        cfg["profiles"]["openai-responses"]["stream"] = False
        cfg["profiles"]["openai-responses"]["max_retries"] = 0
        self.cfg_path.write_text(json.dumps(cfg), encoding="utf-8")
        _MockState.post_requests.clear()
        _MockState.responses_api_responses = [
            (200, {"status": "completed", "output": [], "usage": {"input_tokens": 100, "output_tokens": 50, "total_tokens": 150}}, "application/json"),
            (200, {"status": "completed", "output_text": "OK", "usage": {"input_tokens": 100, "output_tokens": 10, "total_tokens": 110}}, "application/json"),
        ]
        rc_eu, res_eu = self.run_cli("test-connection")
        self.assertEqual(rc_eu, 0)
        self.assertEqual(res_eu["usage"]["input_tokens"], 200)
        self.assertEqual(res_eu["usage"]["output_tokens"], 60)
        self.assertEqual(res_eu["usage"]["total_tokens"], 260)

        # 6. Non-streaming missing terminal status/finish_reason rejected (D-R3-13)
        _MockState.responses_api_responses = [(200, {"output_text": "OK"}, "application/json")]
        rc_ns, err_ns = self.run_cli("test-connection")
        self.assertNotEqual(rc_ns, 0)
        self.assertIn("missing terminal status", err_ns["error"])

        # 7. Responses SSE prior refusal overrides completed_resp text (D-R3-12) & HTTP 200 HTML fails as protocol error (D-R3-14)
        cfg["profiles"]["openai-responses"]["stream"] = True
        self.cfg_path.write_text(json.dumps(cfg), encoding="utf-8")
        sse_ref_and_text = (
            'data: {"type":"response.refusal.delta","delta":"Policy refused"}\n\n'
            'data: {"type":"response.completed","response":{"status":"completed","output_text":"OK"}}\n\n'
        )
        _MockState.responses_api_responses = [(200, sse_ref_and_text, "text/event-stream")]
        rc_rt, err_rt = self.run_cli("test-connection")
        self.assertNotEqual(rc_rt, 0)
        self.assertIn("refused request", err_rt["error"])

        _MockState.post_requests.clear()
        _MockState.responses_api_responses = [(200, "<html>502 Bad Gateway</html>", "text/html")]
        rc_html, err_html = self.run_cli("test-connection")
        self.assertNotEqual(rc_html, 0)
        self.assertIn("unparseable non-SSE response", err_html["error"])
        self.assertEqual(len(_MockState.post_requests), 1)  # MUST NOT bump token cap on HTML 200!

        # 8. Shared max_retries across Chat -> Responses fallback (D-R3-15) & Chat SSE list refusal (D-R3-12)
        self.assertEqual(self.run_cli("set-profile", "--name", "gpt-mock-relay")[0], 0)
        cfg = json.loads(self.cfg_path.read_text(encoding="utf-8"))
        cfg["profiles"]["gpt-mock-relay"]["stream"] = True
        cfg["profiles"]["gpt-mock-relay"]["max_retries"] = 1
        self.cfg_path.write_text(json.dumps(cfg), encoding="utf-8")
        sse_chat_list_ref = (
            'data: {"choices":[{"index":0,"delta":{"content":[{"type":"refusal","refusal":"Denied"}]},"finish_reason":"stop"}]}\n\n'
        )
        _MockState.chat_responses = [(200, sse_chat_list_ref, "text/event-stream")]
        rc_clr, err_clr = self.run_cli("test-connection")
        self.assertNotEqual(rc_clr, 0)
        self.assertIn("refused request", err_clr["error"])

        cfg["profiles"]["gpt-mock-relay"]["stream"] = False
        self.cfg_path.write_text(json.dumps(cfg), encoding="utf-8")
        _MockState.post_requests.clear()
        _MockState.chat_responses = [
            (503, {"error": {"message": "transient chat 503"}}),
            (404, {"error": {"message": "This model is only supported in v1/responses"}}),
        ]
        _MockState.responses_api_responses = [
            (503, {"error": {"message": "transient responses 503"}}, "application/json"),
            (200, {"status": "completed", "output_text": "OK"}, "application/json"),
        ]
        rc_sr, err_sr = self.run_cli("test-connection")
        # max_retries=1 was already consumed on chat 503 -> responses 503 MUST NOT retry again!
        self.assertNotEqual(rc_sr, 0)
        self.assertEqual(len(_MockState.post_requests), 3)

    def test_workflow_r3_json_strictness_stages_recovery_cleanup_and_atomic_finalize(self) -> None:
        """Verify B2 D-R3-4 through D-R3-19, D-R3-30, D-R3-31."""
        mod = _load_reviewer_module()

        # 1. JSON extractor: duplicate keys, mixed array+object, multi-object, truncated outer container (D-R3-14/15)
        with self.assertRaisesRegex(RuntimeError, "duplicate key"):
            mod.extract_json_object('{"verdict": "request_changes", "verdict": "approve"}')
        with self.assertRaises(RuntimeError):
            mod.extract_json_object('[1, 2]\n{"verdict": "approve"}')
        with self.assertRaisesRegex(RuntimeError, "multiple JSON objects"):
            mod.extract_json_object('{"meta": 1}\n{"verdict": "approve"}')
        with self.assertRaisesRegex(RuntimeError, "malformed or truncated"):
            mod.extract_json_object('{"outer": 1, "inner": {"verdict": "approve"}')

        # 2. Schema: spec_compliance.passed=false with empty gaps rejected (D-R3-15)
        with self.assertRaisesRegex(RuntimeError, "gaps' is empty"):
            mod._validate_code_review_schema({
                "verdict": "request_changes",
                "summary": "Spec failed",
                "spec_compliance": {"passed": False, "gaps": []},
                "issues": [],
                "rebuttal_resolutions": [],
            })

        # 3. Doc mode: empty doc rejected, cross-round ID kind conflict rejected, usage recorded on invalid schema,
        #    re-review allowed on edited approved doc, needs_human_decision checks doc_sha256 (D-R3-11/12/13/19/30)
        doc_dir = self.tmp_dir / "doc_r3_dir"
        doc_dir.mkdir(parents=True, exist_ok=True)
        empty_doc = doc_dir / "empty.md"
        empty_doc.write_text("   \n\t\n", encoding="utf-8")
        real_doc = doc_dir / "design.md"
        real_doc.write_text("# Design v1\n", encoding="utf-8")
        _, sd = self.run_cli("init-session", "--repo", str(doc_dir), "--mode", "doc", "--title", "doc-r3")

        rc_emp, err_emp = self.run_cli("review-doc", "--session", sd["state_file"], "--round", "1", "--doc-file", str(empty_doc))
        self.assertNotEqual(rc_emp, 0)
        self.assertIn("empty", err_emp["error"])

        # Invalid-schema response still records spent tokens in session token_totals (D-R3-19)
        bad_doc = json.dumps({"verdict": "approve", "summary": "Broken"})  # missing required arrays
        tradeoff_doc = json.dumps({
            "verdict": "needs_human_decision",
            "summary": "Tradeoff only",
            "objective_defects": [],
            "direction_tradeoffs": [{
                "id": "T1",
                "section": "DB",
                "topic": "Storage",
                "current_design": "SQLite",
                "proposed_alternative": "Postgres",
                "why_change": "Scale",
                "pros": ["Concurrent writes"],
                "cons": ["Ops overhead"],
                "risk_if_unchanged": "Write lock",
                "recommendation": "Keep SQLite for MVP",
            }],
            "rebuttal_resolutions": [],
        })
        kind_collision_doc = json.dumps({
            "verdict": "request_changes",
            "summary": "Colliding ID kind",
            "objective_defects": [{
                "id": "T1",
                "severity": "P1",
                "section": "DB",
                "title": "Reused ID",
                "description": "Wrong kind",
                "suggested_fix": "Use new ID",
            }],
            "direction_tradeoffs": [],
            "rebuttal_resolutions": [],
        })
        approve_doc = json.dumps({
            "verdict": "approve",
            "summary": "Clean",
            "objective_defects": [],
            "direction_tradeoffs": [],
            "rebuttal_resolutions": [],
        })
        _MockState.chat_responses = [
            (200, {"choices": [{"message": {"content": bad_doc}, "finish_reason": "stop"}], "usage": {"prompt_tokens": 50, "completion_tokens": 10, "total_tokens": 60}}),
            (200, {"choices": [{"message": {"content": tradeoff_doc}, "finish_reason": "stop"}], "usage": {"prompt_tokens": 40, "completion_tokens": 20, "total_tokens": 60}}),
            (200, {"choices": [{"message": {"content": kind_collision_doc}, "finish_reason": "stop"}], "usage": {"prompt_tokens": 10, "completion_tokens": 5, "total_tokens": 15}}),
            (200, {"choices": [{"message": {"content": approve_doc}, "finish_reason": "stop"}], "usage": {"prompt_tokens": 30, "completion_tokens": 10, "total_tokens": 40}}),
            (200, {"choices": [{"message": {"content": approve_doc}, "finish_reason": "stop"}], "usage": {"prompt_tokens": 30, "completion_tokens": 10, "total_tokens": 40}}),
        ]
        rc_bad, _ = self.run_cli("review-doc", "--session", sd["state_file"], "--round", "1", "--doc-file", str(real_doc))
        self.assertNotEqual(rc_bad, 0)
        st_after_bad = json.loads(Path(sd["state_file"]).read_text(encoding="utf-8"))
        self.assertEqual(st_after_bad["token_totals"]["total_tokens"], 60)

        # Round 1: needs_human_decision -> editing doc breaks finalize even with --human-decision-resolved (D-R3-12)
        self.assertEqual(self.run_cli("review-doc", "--session", sd["state_file"], "--round", "1", "--doc-file", str(real_doc))[0], 0)
        real_doc.write_text("# Design v2\n", encoding="utf-8")
        rc_nhd_tamper, err_nhd = self.run_cli("finalize-session", "--session", sd["state_file"], "--outcome", "completed", "--human-decision-resolved")
        self.assertNotEqual(rc_nhd_tamper, 0)
        self.assertIn("modified after the latest review", err_nhd["error"])

        # Round 2: reusing tradeoff ID 'T1' as defect MUST be rejected (D-R3-13)
        rc_col, err_col = self.run_cli("review-doc", "--session", sd["state_file"], "--round", "2", "--doc-file", str(real_doc))
        self.assertNotEqual(rc_col, 0)
        self.assertIn("cannot be reused as 'defect'", err_col["error"])

        # Round 2: approve v2 -> edit to v3 -> re-review Round 3 allowed! (D-R3-11)
        self.assertEqual(self.run_cli("review-doc", "--session", sd["state_file"], "--round", "2", "--doc-file", str(real_doc))[0], 0)
        real_doc.write_text("# Design v3\n", encoding="utf-8")
        rc_r3, res_r3 = self.run_cli("review-doc", "--session", sd["state_file"], "--round", "3", "--doc-file", str(real_doc))
        self.assertEqual(rc_r3, 0)
        self.assertEqual(res_r3["effective_verdict"], "approve")
        self.assertEqual(self.run_cli("finalize-session", "--session", sd["state_file"], "--outcome", "completed")[0], 0)

        # 4. Code mode: strict stage 1..N, advisory_only completion guard, uncommitted edit guard, multiline summary,
        #    recover-session --clear-in-flight, cleanup_pending lockout, pending_op finalized_recovered halt
        repo = self.tmp_dir / "code_r3_repo"
        repo.mkdir(parents=True, exist_ok=True)
        subprocess.run(["git", "init"], cwd=str(repo), check=True, capture_output=True)
        subprocess.run(["git", "config", "user.email", "t@example.com"], cwd=str(repo), check=True, capture_output=True)
        subprocess.run(["git", "config", "user.name", "T"], cwd=str(repo), check=True, capture_output=True)
        (repo / "x.py").write_text("x = 1\n", encoding="utf-8")
        subprocess.run(["git", "add", "x.py"], cwd=str(repo), check=True, capture_output=True)
        subprocess.run(["git", "commit", "-m", "c1"], cwd=str(repo), check=True, capture_output=True)
        c1_sha = subprocess.run(["git", "rev-parse", "HEAD"], cwd=str(repo), check=True, capture_output=True, text=True).stdout.strip()
        (repo / "x.py").write_text("x = 2\n", encoding="utf-8")
        subprocess.run(["git", "add", "x.py"], cwd=str(repo), check=True, capture_output=True)
        subprocess.run(["git", "commit", "-m", "c2"], cwd=str(repo), check=True, capture_output=True)
        (repo / "x.py").write_text("x = 3\n", encoding="utf-8")

        _, sc = self.run_cli("init-session", "--repo", str(repo), "--mode", "code", "--title", "code-r3")
        # Starting at Stage 3 MUST be rejected (D-R3-10)
        rc_s3, err_s3 = self.run_cli("review-code", "--session", sc["state_file"], "--stage", "3", "--round", "1", "--goal", "bad stage")
        self.assertNotEqual(rc_s3, 0)
        self.assertIn("First code review stage must be Stage 1", err_s3["error"])

        code_ok = json.dumps({
            "verdict": "approve",
            "summary": "OK",
            "spec_compliance": {"passed": True, "gaps": []},
            "issues": [],
            "rebuttal_resolutions": [],
        })
        _MockState.chat_responses = [
            (200, {"choices": [{"message": {"content": code_ok}, "finish_reason": "stop"}]}),
            (200, {"choices": [{"message": {"content": code_ok}, "finish_reason": "stop"}]}),
        ]
        # Advisory-only review (--base-ref c1_sha != current c2) MUST NOT allow finalize completed (D-R3-8)
        rc_adv, res_adv = self.run_cli("review-code", "--session", sc["state_file"], "--stage", "1", "--round", "1", "--goal", "adv", "--base-ref", c1_sha)
        self.assertEqual(rc_adv, 0)
        self.assertTrue(res_adv["advisory_only"])
        rc_fadv, err_fadv = self.run_cli("finalize-session", "--session", sc["state_file"], "--outcome", "completed")
        self.assertNotEqual(rc_fadv, 0)
        self.assertIn("advisory-only", err_fadv["error"])

        # Formal review on Stage 1 (round 2 after editing file) -> multiline summary rejected -> uncommitted edit blocks finalize (D-R3-5, D-R3-9)
        (repo / "x.py").write_text("x = 4\n", encoding="utf-8")
        self.assertEqual(self.run_cli("review-code", "--session", sc["state_file"], "--stage", "1", "--round", "2", "--goal", "formal")[0], 0)
        rc_ml, err_ml = self.run_cli("stage-commit", "--session", sc["state_file"], "--stage", "1", "--summary", "line1\nline2")
        self.assertNotEqual(rc_ml, 0)
        self.assertIn("single-line", err_ml["error"])
        (repo / "x.py").write_text("x = 5\n", encoding="utf-8")
        rc_uncom, err_uncom = self.run_cli("finalize-session", "--session", sc["state_file"], "--outcome", "completed")
        self.assertNotEqual(rc_uncom, 0)
        self.assertIn("Working tree changed after Stage 1 was approved", err_uncom["error"])

        # Restore x=4, commit Stage 1, test orphaned in_flight_op recovery via recover-session --clear-in-flight (D-R3-7)
        (repo / "x.py").write_text("x = 4\n", encoding="utf-8")
        self.assertEqual(self.run_cli("stage-commit", "--session", sc["state_file"], "--stage", "1", "--summary", "stage1 ok")[0], 0)
        st_c_path = Path(sc["state_file"])
        st_c = json.loads(st_c_path.read_text(encoding="utf-8"))
        st_c["in_flight_op"] = {"op_id": "dead1234", "pid": 999999, "mode": "code", "stage": 2, "round": 1, "started_at": "2026-01-01T00:00:00Z"}
        st_c_path.write_text(json.dumps(st_c), encoding="utf-8")
        self.assertNotEqual(self.run_cli("finalize-session", "--session", sc["state_file"], "--outcome", "completed")[0], 0)
        rc_rec, res_rec = self.run_cli("recover-session", "--session", sc["state_file"], "--clear-in-flight", "--reason", "crashed")
        self.assertEqual(rc_rec, 0)
        self.assertTrue(res_rec["cleared_in_flight"])
        self.assertEqual(res_rec["abandoned_ops_count"], 1)

        # Trigger cleanup_pending via foreign commit -> review-code blocked, finalized_at absent, no duplicate final summary (D-R3-17)
        (repo / "foreign.py").write_text("f = 1\n", encoding="utf-8")
        subprocess.run(["git", "add", "foreign.py"], cwd=str(repo), check=True, capture_output=True)
        subprocess.run(["git", "commit", "-m", "foreign"], cwd=str(repo), check=True, capture_output=True)
        rc_cp, res_cp = self.run_cli("finalize-session", "--session", sc["state_file"], "--outcome", "completed")
        self.assertEqual(rc_cp, 0)
        self.assertTrue(res_cp["cleanup_pending"])
        st_cp = json.loads(st_c_path.read_text(encoding="utf-8"))
        self.assertIsNone(st_cp.get("finalized_at"))
        rc_blk_cp, err_blk_cp = self.run_cli("review-code", "--session", sc["state_file"], "--stage", "2", "--round", "1", "--goal", "nope")
        self.assertNotEqual(rc_blk_cp, 0)
        self.assertIn("cleanup_pending=true", err_blk_cp["error"])
        # Finalize with --outcome completed --keep-commits MUST be rejected after foreign commit (D-R1-3);
        # --outcome escalated --keep-commits succeeds and writes final summary ONCE!
        rc_kc_bad, err_kc_bad = self.run_cli("finalize-session", "--session", sc["state_file"], "--outcome", "completed", "--keep-commits")
        self.assertNotEqual(rc_kc_bad, 0)
        self.assertIn("diverged from approved", err_kc_bad["error"])
        rc_kc, res_kc = self.run_cli("finalize-session", "--session", sc["state_file"], "--outcome", "escalated", "--keep-commits")
        self.assertEqual(rc_kc, 0)
        self.assertFalse(res_kc["cleanup_pending"])
        transcript_text = Path(res_kc["transcript_path"]).read_text(encoding="utf-8")
        self.assertEqual(transcript_text.count("## 最终总结"), 1)

        # 5. Pending finalize_soft_reset recovery via review-code halts with ZERO backend calls & writes final transcript (D-R3-6, D-R3-18)
        _, sc2 = self.run_cli("init-session", "--repo", str(repo), "--mode", "code", "--title", "soft-rec")
        st2_path = Path(sc2["state_file"])
        st2 = json.loads(st2_path.read_text(encoding="utf-8"))
        cur_head_2 = subprocess.run(["git", "rev-parse", "HEAD"], cwd=str(repo), check=True, capture_output=True, text=True).stdout.strip()
        st2["pending_op"] = {
            "op": "finalize_soft_reset",
            "git_dir": st2["git_dir"],
            "branch_ref": st2["initial_branch_ref"],
            "from_head": "a" * 40,
            "target_base": cur_head_2,
            "outcome": "completed",
            "keep_commits": False,
            "human_decision_resolved": False,
            "started_at": "2026-01-01T00:00:00Z",
        }
        st2_path.write_text(json.dumps(st2), encoding="utf-8")
        _MockState.post_requests.clear()
        rc_halt, err_halt = self.run_cli("review-code", "--session", sc2["state_file"], "--stage", "1", "--round", "1", "--goal", "should halt")
        self.assertNotEqual(rc_halt, 0)
        self.assertIn("recovered as already finalized", err_halt["error"])
        self.assertEqual(len(_MockState.post_requests), 0)
        self.assertIn("## 最终总结", Path(sc2["transcript_path"]).read_text(encoding="utf-8"))

    def test_reaudit_r1_p0_p1_fixes_tree_diff_secrets_index_lock_transcript_and_codex_turns(self) -> None:
        """Verify all 20 Round 1 re-audit P0/P1 fixes across Bundle 1 and Bundle 2."""
        mod = _load_reviewer_module()

        # 1. B1 D-R1-1 (P0) & D-R1-2 (P0) & D-R1-3 & D-R1-12:
        #    Tracked .env.production NEVER leaks into diff; assume-unchanged change IS in candidate-tree diff;
        #    binary file triggers review_complete=False; diff.external ignored.
        repo = self.tmp_dir / "reaudit_git_repo"
        repo.mkdir(parents=True, exist_ok=True)
        subprocess.run(["git", "init"], cwd=str(repo), check=True, capture_output=True)
        subprocess.run(["git", "config", "user.email", "t@example.com"], cwd=str(repo), check=True, capture_output=True)
        subprocess.run(["git", "config", "user.name", "T"], cwd=str(repo), check=True, capture_output=True)
        (repo / "app.py").write_text("x = 1\n", encoding="utf-8")
        (repo / "hidden.py").write_text("h = 1\n", encoding="utf-8")
        (repo / ".env.production").write_text("DB_PASS=OLD_SENTINEL_SECRET_991\n", encoding="utf-8")
        subprocess.run(["git", "add", "app.py", "hidden.py", ".env.production"], cwd=str(repo), check=True, capture_output=True)
        subprocess.run(["git", "commit", "-m", "base"], cwd=str(repo), check=True, capture_output=True)
        base_sha = subprocess.run(["git", "rev-parse", "HEAD"], cwd=str(repo), check=True, capture_output=True, text=True).stdout.strip()

        # Modify tracked .env.production (must NEVER leak!) + assume-unchanged hidden.py (must appear in candidate-tree diff!)
        (repo / ".env.production").write_text("DB_PASS=NEW_SENTINEL_SECRET_992\n", encoding="utf-8")
        subprocess.run(["git", "update-index", "--assume-unchanged", "hidden.py"], cwd=str(repo), check=True, capture_output=True)
        (repo / "hidden.py").write_text("h = 2\n", encoding="utf-8")
        (repo / "app.py").write_text("x = 2\n", encoding="utf-8")

        diff_res = mod.collect_incremental_diff(repo, base_sha, ".dual-model-review", 80000, False, 12000, 40000)
        self.assertNotIn("OLD_SENTINEL_SECRET_991", diff_res["diff"])
        self.assertNotIn("NEW_SENTINEL_SECRET_992", diff_res["diff"])
        self.assertNotIn(".env.production", diff_res["changed_files"])
        self.assertIn("hidden.py", diff_res["changed_files"])
        self.assertIn("+h = 2", diff_res["diff"])
        self.assertTrue(diff_res["review_complete"])
        self.assertTrue(diff_res["candidate_tree_sha"])

        # Safe Git env blocks lazy fetch and all protocols
        g_env = mod._safe_git_env()
        self.assertEqual(g_env.get("GIT_NO_LAZY_FETCH"), "1")
        self.assertEqual(g_env.get("GIT_ALLOW_PROTOCOL"), "none")

        # Binary file sets review_complete=False (B1 D-R1-12)
        (repo / "blob.bin").write_bytes(b"\x00\x01\x02\x03BINARY_PAYLOAD")
        diff_bin = mod.collect_incremental_diff(repo, base_sha, ".dual-model-review", 80000, False, 12000, 40000)
        self.assertFalse(diff_bin["review_complete"])
        self.assertIn("blob.bin", diff_bin["omitted_files"])
        (repo / "blob.bin").unlink()

        # 2. B1 D-R1-4: _run_git_diff_bounded enforces true wall-clock timeout on silent hanging subprocess
        hang_script = self.tmp_dir / "hang_silent.py"
        hang_script.write_text("import time; time.sleep(30)\n", encoding="utf-8")
        orig_popen = mod.subprocess.Popen
        with mock.patch.object(mod.subprocess, "Popen", side_effect=lambda cmd, *a, **kw: orig_popen([sys.executable, str(hang_script)], *a, **kw)):
            t0 = time.monotonic()
            with self.assertRaisesRegex(RuntimeError, "timed out"):
                mod._run_git_diff_bounded(repo, ["diff"], max_chars=4000, timeout_sec=0.5)
            self.assertLess(time.monotonic() - t0, 5.0)

        # 3. B1 D-R1-6: ensure_local_exclude rejects overriding .gitignore negation rule
        (repo / ".gitignore").write_text("!/.dual-model-review/**\n!/.dual-model-review/\n", encoding="utf-8")
        with self.assertRaisesRegex(RuntimeError, "Git is NOT ignoring"):
            mod.ensure_local_exclude(repo, ".dual-model-review")
        (repo / ".gitignore").unlink()

        # 4. B1 D-R1-7: Case-insensitive env var isolation prevents relay from reading openai_api_key
        with mock.patch.dict(os.environ, {"OPENAI_API_KEY": "mock-official-secret-1234", "DUAL_REVIEW_API_KEY": ""}, clear=False):
            relay_prof = {"provider": "openai_compatible", "base_url": "https://relay.example.com/v1", "api_key_env": "openai_api_key"}
            with mock.patch.object(mod, "load_json", return_value={}):
                self.assertEqual(mod.resolve_api_key("openai-relay", relay_prof), "")

        # 5. B1 D-R1-9: _should_swap_token_limit_param rejects invalid_type & alternate_key param
        self.assertIsNone(mod._should_swap_token_limit_param(
            {"max_tokens": 100},
            json.dumps({"error": {"param": "max_tokens", "code": "invalid_type", "message": "Invalid type; use 'max_completion_tokens'"}}),
        ))
        self.assertIsNone(mod._should_swap_token_limit_param(
            {"max_tokens": 100},
            json.dumps({"error": {"param": "max_completion_tokens", "code": "unsupported_parameter", "message": "Unsupported parameter"}}),
        ))

        # 6. B1 D-R1-10: _iter_sse_events enforces max_line_bytes & max_event_bytes
        with self.assertRaisesRegex(RuntimeError, "SSE line exceeded"):
            list(mod._iter_sse_events([b"data: " + b"x" * 200 + b"\n"], max_line_bytes=50))
        with self.assertRaisesRegex(RuntimeError, "SSE event exceeded"):
            list(mod._iter_sse_events([b"data: " + b"x" * 40 + b"\n", b"data: " + b"y" * 40 + b"\n\n"], max_event_bytes=50))

        # 7. B2 D-R1-7: _parse_codex_jsonl rejects unfinished trailing turn & duplicate turn.completed
        unfinished_turn = (
            '{"type":"turn.started"}\n'
            '{"type":"item.completed","item":{"type":"agent_message","text":"ok1"}}\n'
            '{"type":"turn.completed"}\n'
            '{"type":"turn.started"}\n'
            '{"type":"item.completed","item":{"type":"agent_message","text":"partial2"}}\n'
        )
        with self.assertRaisesRegex(RuntimeError, "mid-turn"):
            mod._parse_codex_jsonl(unfinished_turn)
        dup_complete = (
            '{"type":"turn.started"}\n'
            '{"type":"item.completed","item":{"type":"agent_message","text":"ok1"}}\n'
            '{"type":"turn.completed"}\n'
            '{"type":"turn.completed"}\n'
        )
        with self.assertRaisesRegex(RuntimeError, "duplicate turn.completed"):
            mod._parse_codex_jsonl(dup_complete)

        # 8. B2 D-R1-5, D-R1-6, B1 D-R1-8: Transcript input blocked, cross-mode schema blocked, refusal usage persisted
        doc_dir = self.tmp_dir / "reaudit_doc_dir"
        doc_dir.mkdir(parents=True, exist_ok=True)
        real_doc = doc_dir / "arch.md"
        real_doc.write_text("# Real Arch\n", encoding="utf-8")
        _, sd = self.run_cli("init-session", "--repo", str(doc_dir), "--mode", "doc", "--title", "reaudit-doc")

        # Feeding the session's own human-only transcript to review-doc MUST fail with ZERO backend calls (B2 D-R1-5)
        _MockState.post_requests.clear()
        rc_tr_in, err_tr_in = self.run_cli("review-doc", "--session", sd["state_file"], "--round", "1", "--doc-file", sd["transcript_path"])
        self.assertNotEqual(rc_tr_in, 0)
        self.assertIn("human-only audit", err_tr_in["error"])
        self.assertEqual(len(_MockState.post_requests), 0)

        # Refusal with usage still records usage into session token_totals (B1 D-R1-8)
        _MockState.chat_responses = [
            (200, {"choices": [{"message": {"content": None, "refusal": "Policy block"}, "finish_reason": "stop"}], "usage": {"prompt_tokens": 77, "completion_tokens": 11, "total_tokens": 88}}),
        ]
        rc_ref, _ = self.run_cli("review-doc", "--session", sd["state_file"], "--round", "1", "--doc-file", str(real_doc))
        self.assertNotEqual(rc_ref, 0)
        st_ref = json.loads(Path(sd["state_file"]).read_text(encoding="utf-8"))
        self.assertEqual(st_ref["token_totals"]["total_tokens"], 88)

        # Cross-mode `issues` inside doc review JSON MUST be rejected (B2 D-R1-6)
        cross_mode_doc = json.dumps({
            "verdict": "approve",
            "summary": "Sneaky cross-mode",
            "objective_defects": [],
            "direction_tradeoffs": [],
            "issues": [{"id": "I1", "severity": "P0"}],
            "rebuttal_resolutions": [],
        })
        _MockState.chat_responses = [(200, {"choices": [{"message": {"content": cross_mode_doc}, "finish_reason": "stop"}]})]
        rc_cm, err_cm = self.run_cli("review-doc", "--session", sd["state_file"], "--round", "1", "--doc-file", str(real_doc))
        self.assertNotEqual(rc_cm, 0)
        self.assertIn("unexpected top-level field", err_cm["error"])

        # 9. B2 D-R1-4: Crash-idempotent transcript event markers prevent duplicate append on retry
        st_path = Path(sd["state_file"])
        st_d = json.loads(st_path.read_text(encoding="utf-8"))
        mod._queue_transcript_event(st_d, "doc:test-idem", ["## Idempotent Block", "Body"])
        saved_ev = dict(st_d["pending_transcript_events"][-1])
        st_path.write_text(json.dumps(st_d), encoding="utf-8")
        self.assertIsNone(mod._flush_pending_transcript_events(st_d, st_path))
        # Simulate crash before state save: re-inject exact persisted pending event (with same nonce) and clear written!
        st_d["transcript_events_written"] = []
        st_d["pending_transcript_events"] = [saved_ev]
        st_path.write_text(json.dumps(st_d), encoding="utf-8")
        self.assertIsNone(mod._flush_pending_transcript_events(st_d, st_path))
        tr_content = Path(sd["transcript_path"]).read_text(encoding="utf-8")
        self.assertEqual(tr_content.count("## Idempotent Block"), 1)

        # 10. B2 D-R1-1 (P0) & D-R1-8: Native index.lock skips real-index sync safely; missing candidate_tree_sha blocks stage-commit
        subprocess.run(["git", "update-index", "--no-assume-unchanged", "hidden.py"], cwd=str(repo), check=True, capture_output=True)
        _, sc = self.run_cli("init-session", "--repo", str(repo), "--mode", "code", "--title", "reaudit-code")
        code_ok = json.dumps({"verdict": "approve", "summary": "OK", "spec_compliance": {"passed": True, "gaps": []}, "issues": [], "rebuttal_resolutions": []})
        _MockState.chat_responses = [(200, {"choices": [{"message": {"content": code_ok}, "finish_reason": "stop"}]})]
        self.assertEqual(self.run_cli("review-code", "--session", sc["state_file"], "--stage", "1", "--round", "1", "--goal", "ok")[0], 0)

        # Strip candidate_tree_sha -> stage-commit MUST refuse (B2 D-R1-8)
        sc_path = Path(sc["state_file"])
        sc_data = json.loads(sc_path.read_text(encoding="utf-8"))
        saved_tree = sc_data["rounds"][-1]["candidate_tree_sha"]
        sc_data["rounds"][-1]["candidate_tree_sha"] = None
        sc_path.write_text(json.dumps(sc_data), encoding="utf-8")
        rc_notree, err_notree = self.run_cli("stage-commit", "--session", sc["state_file"], "--stage", "1", "--summary", "s1")
        self.assertNotEqual(rc_notree, 0)
        self.assertIn("candidate_tree_sha", err_notree["error"])

        # Restore candidate_tree_sha -> test _sync_real_index_safely respects external native index.lock (B2 D-R1-1 P0)
        gd = mod.find_git_dir(repo)
        assert gd is not None
        sc_data["rounds"][-1]["candidate_tree_sha"] = saved_tree
        sc_data["pending_op"] = {
            "op": "stage_commit",
            "pre_index_sha256": mod._hash_real_index(gd),
            "had_preserved_dirty_index": False,
            "index_synced": False,
        }
        sc_path.write_text(json.dumps(sc_data), encoding="utf-8")
        lock_file = gd / "index.lock"
        lock_file.write_text("external git process", encoding="utf-8")
        try:
            synced, reason = mod._sync_real_index_safely(repo, gd, sc_data, sc_path)
            self.assertFalse(synced)
            self.assertEqual(reason, "index_locked_externally")
        finally:
            lock_file.unlink(missing_ok=True)

    def test_reaudit_r2_py310_syntax_usage_refusal_swap_cas_rollback_and_index_lock_recovery(self) -> None:
        """Verify all 14 Round 2 re-audit fixes (1 P0 + 13 P1s across Bundle 1 & Bundle 2)."""
        import ast as _ast
        mod = _load_reviewer_module()

        # 1. B1 D-R2-1 (P0): Zero backslashes inside f-string expressions across scripts/reviewer.py (Python 3.10/3.11 safe)
        rev_src = (PLUGIN_ROOT / "scripts" / "reviewer.py").read_text(encoding="utf-8")
        tree = _ast.parse(rev_src, filename="scripts/reviewer.py")
        for node in _ast.walk(tree):
            if isinstance(node, _ast.FormattedValue):
                seg = _ast.get_source_segment(rev_src, node.value) or ""
                self.assertNotIn("\\", seg, f"Python 3.10/3.11 incompatible backslash in f-string expression: {seg!r}")

        # 2. B1 D-R2-3 & D-R2-4: Empty-output final failure does NOT double-count usage; protocol error preserves prior usage
        cfg = json.loads(self.cfg_path.read_text(encoding="utf-8"))
        cfg["profiles"]["gpt-mock-relay"]["stream"] = False
        cfg["profiles"]["gpt-mock-relay"]["max_retries"] = 0
        self.cfg_path.write_text(json.dumps(cfg), encoding="utf-8")
        _MockState.chat_responses = [
            (200, {"choices": [{"message": {"content": ""}, "finish_reason": "stop"}], "usage": {"prompt_tokens": 10, "completion_tokens": 5, "total_tokens": 15}}),
            (200, {"choices": [{"message": {"content": ""}, "finish_reason": "stop"}], "usage": {"prompt_tokens": 20, "completion_tokens": 5, "total_tokens": 25}}),
        ]
        with (
            mock.patch.object(mod, "CONFIG_PATH", self.cfg_path),
            mock.patch.object(mod, "SECRETS_PATH", self.sec_path),
            mock.patch.dict(os.environ, {"DUAL_REVIEW_API_KEY": MOCK_BEARER_TOKEN}, clear=False),
        ):
            with self.assertRaises(mod._UsageError) as ctx_empty:
                mod.call_reviewer_api(
                    "gpt-mock-relay",
                    cfg["profiles"]["gpt-mock-relay"],
                    "sys",
                    "usr",
                    max_tokens_override=256,
                )
            # Must be 15 + 25 = 40, NEVER 80!
            self.assertEqual(ctx_empty.exception.usage["total_tokens"], 40)

            # Cap bump followed by invalid JSON still preserves attempt #1 usage (15)
            _MockState.chat_responses = [
                (200, {"choices": [{"message": {"content": ""}, "finish_reason": "length"}], "usage": {"prompt_tokens": 10, "completion_tokens": 5, "total_tokens": 15}}),
                (200, "NOT_JSON_AT_ALL", "application/json"),
            ]
            with self.assertRaises(mod._UsageError) as ctx_proto:
                mod.call_reviewer_api(
                    "gpt-mock-relay",
                    cfg["profiles"]["gpt-mock-relay"],
                    "sys",
                    "usr",
                    max_tokens_override=256,
                )
            self.assertEqual(ctx_proto.exception.usage["total_tokens"], 15)

            # 3. B1 D-R2-10: Refusal + finish_reason=length / status=incomplete(max_output_tokens) NEVER retries!
            _MockState.post_requests.clear()
            _MockState.chat_responses = [
                (200, {"choices": [{"message": {"content": "", "refusal": "Policy denied"}, "finish_reason": "length"}], "usage": {"prompt_tokens": 10, "completion_tokens": 4, "total_tokens": 14}}),
            ]
            with self.assertRaises(mod._ModelRefusalError) as ctx_ref_len:
                mod.call_reviewer_api("gpt-mock-relay", cfg["profiles"]["gpt-mock-relay"], "sys", "usr", max_tokens_override=256)
            self.assertEqual(len(_MockState.post_requests), 1)
            self.assertEqual(ctx_ref_len.exception.usage["total_tokens"], 14)

        with self.assertRaises(mod._ModelRefusalError):
            mod._extract_responses_content({
                "status": "incomplete",
                "incomplete_details": {"reason": "max_output_tokens"},
                "output": [{"type": "message", "content": [{"type": "refusal", "refusal": "Denied"}]}],
            })

        # 4. B1 D-R2-9: Bare migration/deprecation hint without unsupported rejection MUST NOT trigger swap
        self.assertIsNone(mod._should_swap_token_limit_param(
            {"max_tokens": 100},
            json.dumps({"error": {"message": "max_tokens is deprecated; please use 'max_completion_tokens' in future."}}),
        ))
        self.assertEqual(
            mod._should_swap_token_limit_param(
                {"max_tokens": 100},
                json.dumps({"error": {"message": "Unsupported parameter: 'max_tokens' is not supported."}}),
            ),
            ("max_tokens", "max_completion_tokens"),
        )

        # 5. B1 D-R2-11: LC_ALL=C fixed in _safe_git_env; missing git binary allowed in non-Git dir, refused when .git exists
        self.assertEqual(mod._safe_git_env().get("LC_ALL"), "C")
        non_git_dir = self.tmp_dir / "pure_doc_nogit"
        non_git_dir.mkdir(parents=True, exist_ok=True)
        with mock.patch.object(mod, "run_git_bytes", side_effect=FileNotFoundError("git not found")):
            self.assertIsNone(mod.find_git_dir(non_git_dir))
            (non_git_dir / ".git").mkdir()
            with self.assertRaisesRegex(RuntimeError, "git` executable is not installed"):
                mod.find_git_dir(non_git_dir)

        # 6. B2 D-R2-2: recover-session --clear-index-lock removes ONLY orphaned owned index.lock (never active or external!)
        repo = self.tmp_dir / "r2_lock_cas_repo"
        repo.mkdir(parents=True, exist_ok=True)
        subprocess.run(["git", "init"], cwd=str(repo), check=True, capture_output=True)
        subprocess.run(["git", "config", "user.email", "t@example.com"], cwd=str(repo), check=True, capture_output=True)
        subprocess.run(["git", "config", "user.name", "T"], cwd=str(repo), check=True, capture_output=True)
        (repo / "f.py").write_text("v = 1\n", encoding="utf-8")
        subprocess.run(["git", "add", "f.py"], cwd=str(repo), check=True, capture_output=True)
        subprocess.run(["git", "commit", "-m", "base"], cwd=str(repo), check=True, capture_output=True)
        _, sc = self.run_cli("init-session", "--repo", str(repo), "--mode", "code", "--title", "lock-rec")
        gd = mod.find_git_dir(repo)
        assert gd is not None
        idx_lock = gd / "index.lock"

        # External Git lock -> MUST be refused
        idx_lock.write_text("binary git lock", encoding="utf-8")
        rc_ext, err_ext = self.run_cli("recover-session", "--session", sc["state_file"], "--clear-index-lock")
        self.assertNotEqual(rc_ext, 0)
        self.assertIn("NOT created by dual-model-review", err_ext["error"])
        self.assertTrue(idx_lock.exists())

        # Owned active PID -> MUST be refused
        idx_lock.write_text(f"{mod.DMR_INDEX_LOCK_MAGIC}\ntoken=abc\npid={os.getpid()}\nsession_id=s\n", encoding="utf-8")
        rc_act, err_act = self.run_cli("recover-session", "--session", sc["state_file"], "--clear-index-lock")
        self.assertNotEqual(rc_act, 0)
        self.assertIn("active dual-model-review process", err_act["error"])
        self.assertTrue(idx_lock.exists())

        # Owned orphaned (dead PID) -> cleanly cleared!
        idx_lock.write_text(f"{mod.DMR_INDEX_LOCK_MAGIC}\ntoken=abc\npid=999999\nsession_id=s\n", encoding="utf-8")
        rc_orp, res_orp = self.run_cli("recover-session", "--session", sc["state_file"], "--clear-index-lock")
        self.assertEqual(rc_orp, 0)
        self.assertTrue(res_orp["cleared_index_lock"])
        self.assertFalse(idx_lock.exists())

        # 7. B2 D-R2-1: Concurrent branch switch across update-ref rolls back original branch via CAS!
        (repo / "f.py").write_text("v = 2\n", encoding="utf-8")
        code_ok = json.dumps({"verdict": "approve", "summary": "OK", "spec_compliance": {"passed": True, "gaps": []}, "issues": [], "rebuttal_resolutions": []})
        _MockState.chat_responses = [(200, {"choices": [{"message": {"content": code_ok}, "finish_reason": "stop"}]})]
        self.assertEqual(self.run_cli("review-code", "--session", sc["state_file"], "--stage", "1", "--round", "1", "--goal", "v2")[0], 0)
        orig_sha = subprocess.run(["git", "rev-parse", "HEAD"], cwd=str(repo), check=True, capture_output=True, text=True).stdout.strip()
        orig_branch_ref = mod.get_git_branch_ref(repo)
        assert orig_branch_ref is not None

        # Simulate user switching branch immediately after update-ref executes on orig_branch_ref
        real_run_git = mod.run_git
        switched = {"done": False}
        def _race_run_git(r, args, check=True):
            res = real_run_git(r, args, check=check)
            if args and args[0] == "update-ref" and not switched["done"]:
                switched["done"] = True
                real_run_git(r, ["checkout", "-q", "-b", "raced-branch", orig_sha], check=True)
            return res

        ns = mod.argparse.Namespace(session=sc["state_file"], stage=1, summary="race test", allow_dirty_index=False)
        with mock.patch.object(mod, "run_git", side_effect=_race_run_git):
            with self.assertRaisesRegex(RuntimeError, "atomically rolled back"):
                mod.cmd_stage_commit(ns)
        # Verify orig_branch_ref was cleanly CAS-rolled back to orig_sha!
        ref_after = subprocess.run(["git", "rev-parse", orig_branch_ref], cwd=str(repo), check=True, capture_output=True, text=True).stdout.strip()
        self.assertEqual(ref_after, orig_sha)

    def test_reaudit_r3_high_value_p1_hardening(self) -> None:
        """Verify all 14 high-value Round 3 P1 hardening fixes across HTTP, Git, CLI, locks, and transcript."""
        import http.client as _hc
        mod = _load_reviewer_module()

        # 1. B1 D-R3-2: _read_http_body_bounded raises IncompleteRead on premature EOF vs Content-Length
        class _TruncResp:
            chunked = False
            _method = "POST"
            status = 200
            headers = {"Content-Length": "100"}
            def __init__(self) -> None:
                self._sent = False
            def read1(self, n: int) -> bytes:
                if not self._sent:
                    self._sent = True
                    return b'{"ok":true}'
                return b""

        with self.assertRaises(_hc.IncompleteRead):
            mod._read_http_body_bounded(_TruncResp(), time.monotonic() + 5.0, 5)

        # 2. B1 D-R3-3: Responses SSE response.incomplete with embedded refusal in response.output NEVER retries
        cfg = json.loads(self.cfg_path.read_text(encoding="utf-8"))
        cfg["profiles"]["gpt-mock-relay"]["api_style"] = "responses"
        cfg["profiles"]["gpt-mock-relay"]["stream"] = True
        cfg["profiles"]["gpt-mock-relay"]["max_retries"] = 0
        self.cfg_path.write_text(json.dumps(cfg), encoding="utf-8")
        _MockState.post_requests.clear()
        sse_inc_refusal = (
            'data: {"type":"response.incomplete","response":{"status":"incomplete",'
            '"incomplete_details":{"reason":"max_output_tokens"},'
            '"usage":{"input_tokens":10,"output_tokens":3,"total_tokens":13},'
            '"output":[{"type":"message","content":[{"type":"refusal","refusal":"Blocked policy"}]}]}}\n\n'
        )
        _MockState.responses_api_responses = [(200, sse_inc_refusal, "text/event-stream")]
        with (
            mock.patch.object(mod, "CONFIG_PATH", self.cfg_path),
            mock.patch.object(mod, "SECRETS_PATH", self.sec_path),
            mock.patch.dict(os.environ, {"DUAL_REVIEW_API_KEY": MOCK_BEARER_TOKEN}, clear=False),
        ):
            with self.assertRaises(mod._ModelRefusalError) as ctx_sse_ref:
                mod.call_reviewer_api("gpt-mock-relay", cfg["profiles"]["gpt-mock-relay"], "sys", "usr", max_tokens_override=256)
        self.assertEqual(len(_MockState.post_requests), 1)
        self.assertEqual(ctx_sse_ref.exception.usage["total_tokens"], 13)

        # 3. B1 D-R3-4: No cross-parameter misattribution when structured `param` is missing
        cross_err = json.dumps({"error": {"message": "Unsupported parameter 'temperature'; max_tokens is accepted."}})
        self.assertIsNone(mod._should_swap_token_limit_param({"max_tokens": 100, "temperature": 0.2}, cross_err))
        self.assertTrue(mod._is_explicit_param_rejection(cross_err, "temperature"))
        self.assertFalse(mod._is_explicit_param_rejection(cross_err, "stream_options"))

        # 4. B1 D-R3-5: Chat -> Responses fallback carries bump_token_cap (never bumps twice)
        cfg["profiles"]["gpt-mock-relay"]["api_style"] = "chat_completions"
        cfg["profiles"]["gpt-mock-relay"]["stream"] = False
        self.cfg_path.write_text(json.dumps(cfg), encoding="utf-8")
        _MockState.post_requests.clear()
        _MockState.chat_responses = [
            (200, {"choices": [{"message": {"content": ""}, "finish_reason": "length"}], "usage": {"prompt_tokens": 10, "completion_tokens": 5, "total_tokens": 15}}),
            (404, {"error": {"message": "This model is only supported in v1/responses and not in v1/chat/completions."}}),
        ]
        _MockState.responses_api_responses = [
            (200, {"status": "incomplete", "incomplete_details": {"reason": "max_output_tokens"}, "output": [], "usage": {"input_tokens": 10, "output_tokens": 5, "total_tokens": 15}}, "application/json"),
        ]
        with (
            mock.patch.object(mod, "CONFIG_PATH", self.cfg_path),
            mock.patch.object(mod, "SECRETS_PATH", self.sec_path),
            mock.patch.dict(os.environ, {"DUAL_REVIEW_API_KEY": MOCK_BEARER_TOKEN}, clear=False),
        ):
            with self.assertRaises(mod._UsageError):
                mod.call_reviewer_api("gpt-mock-relay", cfg["profiles"]["gpt-mock-relay"], "sys", "usr", max_tokens_override=256)
        # Req 1 (chat 256) -> Req 2 (chat 1024 -> 404 responses-only) -> Req 3 (responses 1024, NO second bump!)
        self.assertEqual(len(_MockState.post_requests), 3)
        self.assertEqual(_MockState.post_requests[2][0], "/v1/responses")
        self.assertEqual(_MockState.post_requests[2][1].get("max_output_tokens"), 1024)

        # 5. B1 D-R3-9: _is_sparse_checkout_enabled fail-closed on exit >= 2 or bad value
        fake_repo = self.tmp_dir / "sparse_cfg_check"
        fake_repo.mkdir(parents=True, exist_ok=True)
        with mock.patch.object(mod, "run_git", return_value=subprocess.CompletedProcess(["git"], 1, "", "")):
            self.assertFalse(mod._is_sparse_checkout_enabled(fake_repo))
        with mock.patch.object(mod, "run_git", return_value=subprocess.CompletedProcess(["git"], 0, "true\n", "")):
            self.assertTrue(mod._is_sparse_checkout_enabled(fake_repo))
        with mock.patch.object(mod, "run_git", return_value=subprocess.CompletedProcess(["git"], 128, "", "bad bool")):
            with self.assertRaisesRegex(RuntimeError, "Failed to read core.sparseCheckout"):
                mod._is_sparse_checkout_enabled(fake_repo)

        # 6. B2 D-R3-1 & D-R3-2: Outer session/repo orphaned locks cleared by recover-session; owned_unknown refused!
        self.assertEqual(mod._check_pid_state(os.getpid()), "alive")
        self.assertEqual(mod._check_pid_state(999999), "dead")
        self.assertEqual(mod._check_pid_state(-5), "unknown")

        repo = self.tmp_dir / "r3_p1_repo"
        repo.mkdir(parents=True, exist_ok=True)
        subprocess.run(["git", "init"], cwd=str(repo), check=True, capture_output=True)
        subprocess.run(["git", "config", "user.email", "t@example.com"], cwd=str(repo), check=True, capture_output=True)
        subprocess.run(["git", "config", "user.name", "T"], cwd=str(repo), check=True, capture_output=True)
        (repo / "a.py").write_text("x = 1\n", encoding="utf-8")
        subprocess.run(["git", "add", "a.py"], cwd=str(repo), check=True, capture_output=True)
        subprocess.run(["git", "commit", "-m", "base"], cwd=str(repo), check=True, capture_output=True)

        _, sc = self.run_cli("init-session", "--repo", str(repo), "--mode", "code", "--title", "r3-p1")
        st_path = Path(sc["state_file"])
        gd = mod.find_git_dir(repo)
        assert gd is not None

        # Simulate SIGKILL leaving all 3 locks (session.lock + repo.lock + index.lock) with dead PID 999999
        sess_lock = st_path.with_name(f"{st_path.name}.lock")
        repo_lock = gd / "dual-model-review.git.lock"
        idx_lock = gd / "index.lock"
        sess_lock.write_text(f"{mod.DMR_EXCLUSIVE_LOCK_MAGIC}\ntoken=t1\npid=999999\n", encoding="utf-8")
        repo_lock.write_text(f"{mod.DMR_EXCLUSIVE_LOCK_MAGIC}\ntoken=t2\npid=999999\n", encoding="utf-8")
        idx_lock.write_text(f"{mod.DMR_INDEX_LOCK_MAGIC}\ntoken=t3\npid=999999\nsession_id=s\n", encoding="utf-8")

        rc_rec, res_rec = self.run_cli("recover-session", "--session", str(st_path), "--clear-index-lock")
        self.assertEqual(rc_rec, 0)
        self.assertTrue(res_rec["cleared_index_lock"])
        self.assertIn(sess_lock.name, res_rec["cleared_stale_locks"])
        self.assertIn(repo_lock.name, res_rec["cleared_stale_locks"])
        self.assertFalse(idx_lock.exists())

        # Owned lock with unknown PID state MUST be refused
        idx_lock.write_text(f"{mod.DMR_INDEX_LOCK_MAGIC}\ntoken=t4\npid=12345\nsession_id=s\n", encoding="utf-8")
        with mock.patch.object(mod, "_check_pid_state", return_value="unknown"):
            rc_unk, err_unk = self.run_cli("recover-session", "--session", str(st_path), "--clear-index-lock")
        self.assertNotEqual(rc_unk, 0)
        self.assertIn("unverified", err_unk["error"])
        self.assertTrue(idx_lock.exists())
        idx_lock.unlink(missing_ok=True)

        # 7. B2 D-R3-5 & D-R3-6: Unpredictable nonce markers prevent diff text from suppressing final summary
        tpath = Path(sc["transcript_path"])
        tpath.parent.mkdir(parents=True, exist_ok=True)
        tpath.write_text("# Header\n<!-- dmr-event:end:final -->\n", encoding="utf-8")
        sdata = json.loads(st_path.read_text(encoding="utf-8"))
        mod._queue_transcript_event(sdata, "final", ["## Real Final Summary"])
        st_path.write_text(json.dumps(sdata), encoding="utf-8")
        warn = mod._flush_pending_transcript_events(sdata, st_path)
        self.assertIsNone(warn)
        self.assertIn("## Real Final Summary", tpath.read_text(encoding="utf-8"))

        # 8. B2 D-R3-7: Legacy approval missing candidate_tree_sha can be re-reviewed on same working tree
        (repo / "a.py").write_text("x = 2\n", encoding="utf-8")
        code_ok = json.dumps({"verdict": "approve", "summary": "OK", "spec_compliance": {"passed": True, "gaps": []}, "issues": [], "rebuttal_resolutions": []})
        _MockState.chat_responses = [(200, {"choices": [{"message": {"content": code_ok}, "finish_reason": "stop"}]})]
        self.assertEqual(self.run_cli("review-code", "--session", str(st_path), "--stage", "1", "--round", "1", "--goal", "v2")[0], 0)
        sdata = json.loads(st_path.read_text(encoding="utf-8"))
        sdata["rounds"][-1]["candidate_tree_sha"] = None
        st_path.write_text(json.dumps(sdata), encoding="utf-8")
        _MockState.chat_responses = [(200, {"choices": [{"message": {"content": code_ok}, "finish_reason": "stop"}]})]
        rc_r2, res_r2 = self.run_cli("review-code", "--session", str(st_path), "--stage", "1", "--round", "2", "--goal", "v2")
        self.assertEqual(rc_r2, 0)
        self.assertEqual(res_r2["effective_verdict"], "approve")

        # 9. B2 D-R3-3: finalize-session detects concurrent branch switch across update-ref & CAS-rolls back
        self.assertEqual(self.run_cli("stage-commit", "--session", str(st_path), "--stage", "1", "--summary", "s1")[0], 0)
        head_before_fin = subprocess.run(["git", "rev-parse", "HEAD"], cwd=str(repo), check=True, capture_output=True, text=True).stdout.strip()
        orig_branch_ref = mod.get_git_branch_ref(repo)
        assert orig_branch_ref is not None
        real_run_git = mod.run_git
        fin_switched = {"done": False}
        def _race_fin_git(r, args, check=True):
            res = real_run_git(r, args, check=check)
            if args and args[0] == "update-ref" and not fin_switched["done"]:
                fin_switched["done"] = True
                real_run_git(r, ["checkout", "-q", "-b", "fin-race-branch", head_before_fin], check=True)
            return res
        ns_fin = mod.argparse.Namespace(session=str(st_path), outcome="completed", keep_commits=False, human_decision_resolved=False)
        with mock.patch.object(mod, "run_git", side_effect=_race_fin_git):
            fin_out = mod.cmd_finalize_session(ns_fin)
        self.assertTrue(fin_out["cleanup_pending"])
        self.assertFalse(fin_out["finalized"])
        ref_restored = subprocess.run(["git", "rev-parse", orig_branch_ref], cwd=str(repo), check=True, capture_output=True, text=True).stdout.strip()
        self.assertEqual(ref_restored, head_before_fin)

        # 10. B2 D-R3-8: Codex multi-turn JSONL with empty final turn refuses stale last_message.txt
        codex_multi_empty = "\n".join([
            json.dumps({"type": "turn.started"}),
            json.dumps({"type": "item.completed", "item": {"type": "agent_message", "text": "STALE_APPROVAL"}}),
            json.dumps({"type": "turn.completed"}),
            json.dumps({"type": "turn.started"}),
            json.dumps({"type": "turn.completed"}),
        ])
        ft, _, done_flag, corrupt_flag, turns_cnt = mod._parse_codex_jsonl(codex_multi_empty)
        self.assertTrue(done_flag)
        self.assertFalse(corrupt_flag)
        self.assertEqual(turns_cnt, 2)
        self.assertEqual(ft, "")

    def test_v11_strictness_convergence_doc_delta_and_context_manifest(self) -> None:
        """Verify v1.1.0+ review_strictness (with v1.2.0 engineering default & balanced alias), Round 2+ convergence, doc delta mode, and context manifest isolation."""
        mod = _load_reviewer_module()

        # 1. Default strictness in profiles + set-strictness CLI persistence + invalid strictness rejection
        rc_p, profs = self.run_cli("profiles")
        self.assertEqual(rc_p, 0)
        self.assertEqual(profs["review_strictness"], "engineering")

        rc_s, set_res = self.run_cli("set-strictness", "--level", "strict")
        self.assertEqual(rc_s, 0)
        self.assertEqual(set_res["previous"], "engineering")
        self.assertEqual(set_res["review_strictness"], "strict")
        self.assertEqual(self.run_cli("profiles")[1]["review_strictness"], "strict")
        with self.assertRaisesRegex(RuntimeError, "Invalid review_strictness"):
            mod._resolve_review_strictness("ultra-extreme")

        # 2. System prompt calibration & Round 2+ convergence guidance per strictness level (mode-aware!)
        self.assertIn("ENGINEERING", mod._build_code_system_prompt("balanced"))
        self.assertIn("ENGINEERING", mod._build_code_system_prompt("engineering"))
        self.assertIn("HOBBY", mod._build_code_system_prompt("hobby"))
        self.assertIn("STRICT", mod._build_code_system_prompt("strict"))
        self.assertIn("PARANOID", mod._build_code_system_prompt("paranoid"))
        self.assertIn("Do NOT invent nitpicks", mod._build_doc_system_prompt("balanced"))
        self.assertEqual(mod._build_convergence_guidance(1, 3, "balanced", "doc"), "")
        self.assertEqual(mod._build_convergence_guidance(2, 3, "paranoid", "doc"), "")
        doc_conv_bal = mod._build_convergence_guidance(2, 3, "balanced", "doc")
        doc_conv_str = mod._build_convergence_guidance(2, 3, "strict", "doc")
        code_conv_bal = mod._build_convergence_guidance(2, 3, "balanced", "code")
        code_conv_str = mod._build_convergence_guidance(2, 3, "strict", "code")
        self.assertIn("Anti-Scope-Creep", doc_conv_bal)
        self.assertIn("needs_human_decision", doc_conv_bal)
        self.assertIn("direction_tradeoffs", doc_conv_str)
        self.assertIn("needs_human_decision", doc_conv_str)
        self.assertIn("spec_compliance.passed", code_conv_bal)
        self.assertIn("Strict Mode", code_conv_str)
        self.assertIn("spec_compliance.passed", code_conv_str)

        # 2b. Unified doc diff preserves missing trailing-newline boundaries (never glues -old+new)
        ndiff = mod._format_unified_doc_diff("line1\nold_tail", "line1\nnew_tail", "a.md", "b.md")
        self.assertNotIn("-old_tail+new_tail", ndiff)
        self.assertIn("-old_tail\n\\ No newline at end of file\n", ndiff)
        self.assertIn("+new_tail\n\\ No newline at end of file\n", ndiff)

        # 3. Document review: per-session --strictness override (legacy alias 'balanced' -> 'engineering'), --context-manifest-file, transcript-dir rejection, and Round 2 delta mode
        doc_dir = self.tmp_dir / "v11_doc_proj"
        doc_dir.mkdir(parents=True, exist_ok=True)
        large_lines = [f"Section {i}: Stable architecture specification detail line {i}." for i in range(400)]
        doc_file = doc_dir / "architecture.md"
        doc_file.write_text("\n".join(large_lines) + "\n", encoding="utf-8")
        manifest_file = doc_dir / "manifest.txt"
        manifest_file.write_text("Tracked files: architecture.md, .gitignore\n" + ("M" * 9000), encoding="utf-8")

        rc_init, sd = self.run_cli("init-session", "--repo", str(doc_dir), "--mode", "doc", "--title", "v11-doc", "--strictness", "balanced", "--max-rounds", "6")
        self.assertEqual(rc_init, 0)
        self.assertEqual(sd["review_strictness"], "engineering")

        # Transcript directory file MUST be rejected for --context-manifest-file
        rc_bad_mf, err_bad_mf = self.run_cli(
            "review-doc",
            "--session", sd["state_file"],
            "--round", "1",
            "--doc-file", str(doc_file),
            "--context-manifest-file", sd["transcript_path"],
        )
        self.assertNotEqual(rc_bad_mf, 0)
        self.assertIn("context-manifest-file", err_bad_mf["error"])

        # Round 1 -> sends full document + bounded manifest (truncated at 8000 chars) + engineering system prompt
        doc_req_changes = json.dumps({
            "verdict": "request_changes",
            "summary": "Fix section 200",
            "objective_defects": [{"id": "D-R1-1", "severity": "P1", "section": "Section 200", "title": "Fix typo", "description": "Typo", "suggested_fix": "Update line 200"}],
            "direction_tradeoffs": [],
            "rebuttal_resolutions": [],
        })
        _MockState.post_requests.clear()
        _MockState.chat_responses = [(200, {"choices": [{"message": {"content": doc_req_changes}, "finish_reason": "stop"}]})]
        rc_r1, res_r1 = self.run_cli(
            "review-doc",
            "--session", sd["state_file"],
            "--round", "1",
            "--doc-file", str(doc_file),
            "--context-manifest-file", str(manifest_file),
        )
        self.assertEqual(rc_r1, 0)
        self.assertEqual(res_r1["review_strictness"], "engineering")
        self.assertEqual(res_r1["doc_payload_mode"], "full")
        r1_msgs = _MockState.post_requests[-1][1]["messages"]
        r1_total_chars = sum(len(m["content"]) for m in r1_msgs)
        self.assertIn("ENGINEERING", r1_msgs[0]["content"])
        self.assertIn("Repository / Cross-File Manifest Context", r1_msgs[1]["content"])
        self.assertIn("context manifest truncated", r1_msgs[1]["content"])
        self.assertNotIn("Convergence Policy", r1_msgs[1]["content"])

        # Round 2 (localized 1-line edit on >16k doc) -> --diff-mode auto sends compact unified diff + Convergence Policy, cutting full-request input size > 60%!
        large_lines[200] = "Section 200: Fixed architecture specification detail line 200."
        doc_file.write_text("\n".join(large_lines) + "\n", encoding="utf-8")
        doc_req2 = json.dumps({
            "verdict": "request_changes",
            "summary": "Check section 201",
            "objective_defects": [{"id": "D-R2-1", "severity": "P1", "section": "Section 201", "title": "Clarify", "description": "Need detail", "suggested_fix": "Clarify 201"}],
            "direction_tradeoffs": [],
            "rebuttal_resolutions": [{"issue_id": "D-R1-1", "status": "accepted_withdrawal", "reason": "Fixed"}],
        })
        _MockState.chat_responses = [(200, {"choices": [{"message": {"content": doc_req2}, "finish_reason": "stop"}]})]
        rc_r2, res_r2 = self.run_cli(
            "review-doc",
            "--session", sd["state_file"],
            "--round", "2",
            "--doc-file", str(doc_file),
            "--response", "Fixed Section 200.",
        )
        self.assertEqual(rc_r2, 0)
        self.assertEqual(res_r2["doc_payload_mode"], "delta")
        r2_msgs = _MockState.post_requests[-1][1]["messages"]
        r2_total_chars = sum(len(m["content"]) for m in r2_msgs)
        self.assertLess(r2_total_chars, int(r1_total_chars * 0.4))
        self.assertIn("Convergence Policy", r2_msgs[1]["content"])
        self.assertIn("Incremental Document Delta", r2_msgs[1]["content"])
        self.assertIn("Section 200: Fixed architecture", r2_msgs[1]["content"])

        # Round 3 (byte-identical doc + explicit --diff-mode delta) -> sends compact rebuttal-only delta
        _MockState.chat_responses = [(200, {"choices": [{"message": {"content": doc_req2}, "finish_reason": "stop"}]})]
        rc_r3, res_r3 = self.run_cli(
            "review-doc",
            "--session", sd["state_file"],
            "--round", "3",
            "--doc-file", str(doc_file),
            "--diff-mode", "delta",
            "--response", "Rebutting D-R2-1 with evidence.",
        )
        self.assertEqual(rc_r3, 0)
        self.assertEqual(res_r3["doc_payload_mode"], "delta")
        self.assertIn("byte-identical", _MockState.post_requests[-1][1]["messages"][1]["content"])

        # Round 4 (tampered snapshot SHA-256) -> MUST safely fall back to full document!
        snap_path = mod._doc_snapshot_path(Path(sd["state_file"]))
        snap_path.write_text("CORRUPTED SNAPSHOT", encoding="utf-8")
        _MockState.chat_responses = [(200, {"choices": [{"message": {"content": doc_req2}, "finish_reason": "stop"}]})]
        rc_r4, res_r4 = self.run_cli(
            "review-doc",
            "--session", sd["state_file"],
            "--round", "4",
            "--doc-file", str(doc_file),
            "--diff-mode", "delta",
        )
        self.assertEqual(rc_r4, 0)
        self.assertEqual(res_r4["doc_payload_mode"], "full")

        # Round 5 (switching to a DIFFERENT doc path with similar content) -> MUST NOT reuse prior file's snapshot!
        other_doc = doc_dir / "other_architecture.md"
        other_doc.write_text("\n".join(large_lines) + "\n", encoding="utf-8")
        doc_approve = json.dumps({
            "verdict": "approve",
            "summary": "Approved",
            "objective_defects": [],
            "direction_tradeoffs": [],
            "rebuttal_resolutions": [{"issue_id": "D-R2-1", "status": "accepted_withdrawal", "reason": "Resolved"}],
        })
        _MockState.chat_responses = [(200, {"choices": [{"message": {"content": doc_approve}, "finish_reason": "stop"}]})]
        rc_r5, res_r5 = self.run_cli(
            "review-doc",
            "--session", sd["state_file"],
            "--round", "5",
            "--doc-file", str(other_doc),
            "--diff-mode", "delta",
        )
        self.assertEqual(rc_r5, 0)
        self.assertEqual(res_r5["doc_payload_mode"], "full")

        # Round 6 (explicit --diff-mode full after small edit) -> forces full document transmission
        other_doc.write_text("\n".join(large_lines) + "\nFinal polish.\n", encoding="utf-8")
        _MockState.chat_responses = [(200, {"choices": [{"message": {"content": doc_approve}, "finish_reason": "stop"}]})]
        rc_r6, res_r6 = self.run_cli(
            "review-doc",
            "--session", sd["state_file"],
            "--round", "6",
            "--doc-file", str(other_doc),
            "--diff-mode", "full",
        )
        self.assertEqual(rc_r6, 0)
        self.assertEqual(res_r6["doc_payload_mode"], "full")
        self.assertGreater(res_r6["doc_chars_sent"], 16000)

    def test_v12_scenario_review_tiers_precedence_pinning_and_cross_tier_invariants(self) -> None:
        """Verify v1.2.0 hobby/engineering tiers, strictness & max_rounds precedence, legacy session pinning, prompt rules, and cross-tier safety invariants."""
        mod = _load_reviewer_module()

        # 1. Canonical resolution, alias mapping, and strict validation
        self.assertEqual(mod._resolve_review_strictness(None), "engineering")
        for expected in ("hobby", "engineering", "strict", "paranoid"):
            self.assertEqual(mod._resolve_review_strictness(expected), expected)
        self.assertEqual(mod._resolve_review_strictness("balanced"), "engineering")
        self.assertEqual(mod._resolve_review_strictness(" BALANCED "), "engineering")
        for bad_val in ("", "   ", "ultra-extreme", 123, True, ["hobby"]):
            with self.assertRaisesRegex(RuntimeError, "Invalid review_strictness"):
                mod._resolve_review_strictness(bad_val)

        # 2. _validate_config accepts max_rounds=None and rejects invalid max_rounds / review_strictness
        base_cfg = json.loads(self.cfg_path.read_text(encoding="utf-8"))
        cfg_null = json.loads(json.dumps(base_cfg))
        cfg_null["max_rounds"] = None
        cfg_null["review_strictness"] = "balanced"
        mod._validate_config(cfg_null)
        for bad_mr in (True, False, "3", 0, 21, 1.5):
            bad_cfg = json.loads(json.dumps(base_cfg))
            bad_cfg["max_rounds"] = bad_mr
            with self.assertRaises(RuntimeError):
                mod._validate_config(bad_cfg)
        bad_tier_cfg = json.loads(json.dumps(base_cfg))
        bad_tier_cfg["review_strictness"] = ""
        with self.assertRaisesRegex(RuntimeError, "Invalid review_strictness"):
            mod._validate_config(bad_tier_cfg)

        # 3. profiles metadata & max_rounds 3-tier precedence + profile decoupling
        cfg_data = json.loads(self.cfg_path.read_text(encoding="utf-8"))
        orig_model = cfg_data["profiles"]["gpt-mock-relay"]["model"]
        cfg_data["max_rounds"] = None
        cfg_data["review_strictness"] = "engineering"
        cfg_data["profiles"]["gpt-mock-relay"]["extra_body"] = {"reasoning_effort": "high"}
        self.cfg_path.write_text(json.dumps(cfg_data), encoding="utf-8")

        rc_p, profs = self.run_cli("profiles")
        self.assertEqual(rc_p, 0)
        self.assertEqual(profs["review_strictness"], "engineering")
        self.assertEqual(profs["review_strictness_label"], "正经软件工程开发")
        self.assertIsNone(profs["configured_max_rounds"])
        self.assertEqual(profs["effective_max_rounds"], 3)
        self.assertEqual(profs["max_rounds"], 3)
        self.assertEqual(profs["max_rounds_source"], "tier_default")
        self.assertEqual(profs["primary_review_tiers"], ["hobby", "engineering"])
        self.assertEqual(profs["strictness_aliases"], {"balanced": "engineering"})
        avail_by_id = {item["id"]: item for item in profs["available_review_strictness"]}
        self.assertEqual(set(avail_by_id.keys()), {"hobby", "engineering", "strict", "paranoid"})
        self.assertTrue(avail_by_id["hobby"]["is_primary"])
        self.assertEqual(avail_by_id["hobby"]["default_max_rounds"], 2)
        self.assertTrue(avail_by_id["engineering"]["is_primary"])
        self.assertFalse(avail_by_id["strict"]["is_primary"])
        self.assertFalse(avail_by_id["paranoid"]["is_primary"])

        # Switch to hobby via set-strictness -> default_max_rounds becomes 2, profile model/reasoning_effort untouched
        rc_s, set_hobby = self.run_cli("set-strictness", "--level", "hobby")
        self.assertEqual(rc_s, 0)
        self.assertEqual(set_hobby["previous"], "engineering")
        self.assertEqual(set_hobby["requested"], "hobby")
        self.assertEqual(set_hobby["review_strictness"], "hobby")
        self.assertEqual(set_hobby["review_strictness_label"], "个人兴趣软件开发")
        self.assertEqual(set_hobby["effective_max_rounds"], 2)
        self.assertEqual(set_hobby["max_rounds_source"], "tier_default")

        saved_cfg_after = json.loads(self.cfg_path.read_text(encoding="utf-8"))
        self.assertEqual(saved_cfg_after["profiles"]["gpt-mock-relay"]["model"], orig_model)
        self.assertEqual(saved_cfg_after["profiles"]["gpt-mock-relay"]["extra_body"]["reasoning_effort"], "high")

        # set-strictness with legacy alias 'balanced' persists canonical 'engineering'
        rc_sb, set_bal = self.run_cli("set-strictness", "--level", "balanced")
        self.assertEqual(rc_sb, 0)
        self.assertEqual(set_bal["previous"], "hobby")
        self.assertEqual(set_bal["requested"], "balanced")
        self.assertEqual(set_bal["review_strictness"], "engineering")
        self.assertEqual(json.loads(self.cfg_path.read_text(encoding="utf-8"))["review_strictness"], "engineering")

        # 4. init-session strictness & max_rounds precedence (CLI > config > default), empty-string rejection, & transcript header
        doc_dir = self.tmp_dir / "v12_tiers_doc"
        doc_dir.mkdir(parents=True, exist_ok=True)
        doc_file = doc_dir / "design.md"
        doc_file.write_text("# Design\nCore flow specification.\n", encoding="utf-8")

        # 4a. set-strictness hobby -> init-session without --strictness inherits hobby & tier_default max_rounds=2
        self.assertEqual(self.run_cli("set-strictness", "--level", "hobby")[0], 0)
        rc_ih, sh = self.run_cli("init-session", "--repo", str(doc_dir), "--mode", "doc", "--title", "hobby-default")
        self.assertEqual(rc_ih, 0)
        self.assertEqual(sh["review_strictness"], "hobby")
        self.assertEqual(sh["review_strictness_label"], "个人兴趣软件开发")
        self.assertEqual(sh["max_rounds"], 2)
        self.assertEqual(sh["max_rounds_source"], "tier_default")
        t_header = Path(sh["transcript_path"]).read_text(encoding="utf-8")
        self.assertIn("`hobby`（个人兴趣软件开发）", t_header)
        self.assertIn("最多 `2` 轮（来源：`tier_default`）", t_header)

        # 4b. Empty-string --strictness "" MUST be rejected, never silently falling back to config
        rc_empty, err_empty = self.run_cli("init-session", "--repo", str(doc_dir), "--mode", "doc", "--title", "empty-tier", "--strictness", "")
        self.assertNotEqual(rc_empty, 0)
        self.assertIn("Invalid --strictness", err_empty["error"])

        # 4c. config=strict + CLI --strictness hobby -> hobby wins; explicit config max_rounds=4 -> config_override; CLI --max-rounds 5 -> cli_override
        cfg_strict = json.loads(self.cfg_path.read_text(encoding="utf-8"))
        cfg_strict["review_strictness"] = "strict"
        cfg_strict["max_rounds"] = 4
        self.cfg_path.write_text(json.dumps(cfg_strict), encoding="utf-8")
        rc_i2, s2 = self.run_cli("init-session", "--repo", str(doc_dir), "--mode", "doc", "--title", "cli-overrides-strict", "--strictness", "hobby")
        self.assertEqual(rc_i2, 0)
        self.assertEqual(s2["review_strictness"], "hobby")
        self.assertEqual(s2["max_rounds"], 4)
        self.assertEqual(s2["max_rounds_source"], "config_override")

        rc_i3, s3 = self.run_cli("init-session", "--repo", str(doc_dir), "--mode", "doc", "--title", "cli-max-rounds", "--max-rounds", "5")
        self.assertEqual(rc_i3, 0)
        self.assertEqual(s3["review_strictness"], "strict")
        self.assertEqual(s3["max_rounds"], 5)
        self.assertEqual(s3["max_rounds_source"], "cli_override")

        # 4d. Legacy config balanced (no CLI) -> engineering; missing/null strictness -> engineering
        cfg_bal = json.loads(self.cfg_path.read_text(encoding="utf-8"))
        cfg_bal["review_strictness"] = "balanced"
        cfg_bal["max_rounds"] = None
        self.cfg_path.write_text(json.dumps(cfg_bal), encoding="utf-8")
        rc_ib, sb = self.run_cli("init-session", "--repo", str(doc_dir), "--mode", "doc", "--title", "legacy-balanced")
        self.assertEqual(rc_ib, 0)
        self.assertEqual(sb["review_strictness"], "engineering")
        self.assertEqual(sb["max_rounds"], 3)
        self.assertEqual(sb["max_rounds_source"], "tier_default")

        cfg_bal.pop("review_strictness", None)
        cfg_bal.pop("max_rounds", None)
        self.cfg_path.write_text(json.dumps(cfg_bal), encoding="utf-8")
        rc_im, sm = self.run_cli("init-session", "--repo", str(doc_dir), "--mode", "doc", "--title", "missing-fields")
        self.assertEqual(rc_im, 0)
        self.assertEqual(sm["review_strictness"], "engineering")
        self.assertEqual(sm["max_rounds"], 3)

        # 5. Session strictness locking (mid-session global config change does NOT alter active hobby session)
        #    AND legacy session missing max_rounds pins resolved budget on first round!
        doc_req = json.dumps({
            "verdict": "request_changes",
            "summary": "Need fix",
            "objective_defects": [{"id": "D-R1-1", "severity": "P1", "section": "Design", "title": "Fix", "description": "Detail", "suggested_fix": "Fix it"}],
            "direction_tradeoffs": [],
            "rebuttal_resolutions": [],
        })
        # Change global config to engineering + max_rounds=5 while sh (hobby, max_rounds=2) is active
        cfg_mut = json.loads(self.cfg_path.read_text(encoding="utf-8"))
        cfg_mut["review_strictness"] = "engineering"
        cfg_mut["max_rounds"] = 5
        self.cfg_path.write_text(json.dumps(cfg_mut), encoding="utf-8")
        _MockState.post_requests.clear()
        _MockState.chat_responses = [(200, {"choices": [{"message": {"content": doc_req}, "finish_reason": "stop"}]})]
        rc_h1, res_h1 = self.run_cli("review-doc", "--session", sh["state_file"], "--round", "1", "--doc-file", str(doc_file))
        self.assertEqual(rc_h1, 0)
        self.assertEqual(res_h1["review_strictness"], "hobby")
        self.assertEqual(res_h1["max_rounds"], 2)
        self.assertIn("HOBBY", _MockState.post_requests[-1][1]["messages"][0]["content"])

        # Legacy session with balanced + missing max_rounds + missing max_rounds_source:
        # Global config currently has max_rounds=null and review_strictness=hobby -> Round 1 pins max_rounds=3 (from session's balanced->engineering)
        cfg_pin = json.loads(self.cfg_path.read_text(encoding="utf-8"))
        cfg_pin["review_strictness"] = "hobby"
        cfg_pin["max_rounds"] = None
        self.cfg_path.write_text(json.dumps(cfg_pin), encoding="utf-8")
        rc_leg, s_leg = self.run_cli("init-session", "--repo", str(doc_dir), "--mode", "doc", "--title", "legacy-pin")
        self.assertEqual(rc_leg, 0)
        leg_path = Path(s_leg["state_file"])
        leg_state = json.loads(leg_path.read_text(encoding="utf-8"))
        leg_state["review_strictness"] = "balanced"
        leg_state.pop("max_rounds", None)
        leg_state.pop("max_rounds_source", None)
        leg_path.write_text(json.dumps(leg_state), encoding="utf-8")

        _MockState.chat_responses = [(200, {"choices": [{"message": {"content": doc_req}, "finish_reason": "stop"}]})]
        rc_lr1, lr1 = self.run_cli("review-doc", "--session", str(leg_path), "--round", "1", "--doc-file", str(doc_file))
        self.assertEqual(rc_lr1, 0)
        self.assertEqual(lr1["review_strictness"], "engineering")
        self.assertEqual(lr1["max_rounds"], 3)
        persisted_leg = json.loads(leg_path.read_text(encoding="utf-8"))
        self.assertEqual(persisted_leg["max_rounds"], 3)
        self.assertNotIn("max_rounds_source", persisted_leg)

        # Mutate global config max_rounds -> 5 before Round 2: legacy session stays pinned at 3, new session uses 5!
        cfg_pin["max_rounds"] = 5
        self.cfg_path.write_text(json.dumps(cfg_pin), encoding="utf-8")
        _MockState.chat_responses = [(200, {"choices": [{"message": {"content": doc_req}, "finish_reason": "stop"}]})]
        rc_lr2, lr2 = self.run_cli("review-doc", "--session", str(leg_path), "--round", "2", "--doc-file", str(doc_file))
        self.assertEqual(rc_lr2, 0)
        self.assertEqual(lr2["max_rounds"], 3)
        rc_new, s_new = self.run_cli("init-session", "--repo", str(doc_dir), "--mode", "doc", "--title", "post-mutation")
        self.assertEqual(rc_new, 0)
        self.assertEqual(s_new["max_rounds"], 5)

        # Legacy v1.1.0 session with explicit max_rounds=3 and no max_rounds_source preserves 3 without fabricating source
        rc_v11, s_v11 = self.run_cli("init-session", "--repo", str(doc_dir), "--mode", "doc", "--title", "v11-keep-mr")
        self.assertEqual(rc_v11, 0)
        v11_path = Path(s_v11["state_file"])
        v11_state = json.loads(v11_path.read_text(encoding="utf-8"))
        v11_state["max_rounds"] = 3
        v11_state.pop("max_rounds_source", None)
        v11_path.write_text(json.dumps(v11_state), encoding="utf-8")
        _MockState.chat_responses = [(200, {"choices": [{"message": {"content": doc_req}, "finish_reason": "stop"}]})]
        rc_v11_r1, v11_r1 = self.run_cli("review-doc", "--session", str(v11_path), "--round", "1", "--doc-file", str(doc_file))
        self.assertEqual(rc_v11_r1, 0)
        self.assertEqual(v11_r1["max_rounds"], 3)
        self.assertNotIn("max_rounds_source", json.loads(v11_path.read_text(encoding="utf-8")))

        # 6. Prompt calibration & rule-precedence assertions (3 contrast scenarios in hobby + engineering + convergence)
        hobby_code_p = mod._build_code_system_prompt("hobby")
        hobby_doc_p = mod._build_doc_system_prompt("hobby")
        eng_code_p = mod._build_code_system_prompt("engineering")
        eng_doc_p = mod._build_doc_system_prompt("engineering")
        self.assertIn("Explicit core deliverables ALWAYS take precedence", hobby_code_p)
        self.assertIn("test suite", hobby_code_p)
        self.assertIn("telemetry collector", hobby_code_p)
        self.assertIn("For UNREQUESTED extras only: NEVER classify missing unit tests", hobby_code_p)
        self.assertIn("missing unrequested production-ops features (HA, DR, failover, telemetry/observability)", hobby_code_p)
        self.assertIn("do not block over missing or failing unrequested extra tests by themselves", hobby_code_p)
        self.assertIn("independently valid hobby P0/P1 core-flow defect", hobby_code_p)
        self.assertIn("spec_compliance.passed", hobby_code_p)
        self.assertIn("unrequested production-operations specs (HA, DR, telemetry", hobby_doc_p)
        self.assertIn("explicitly requested core deliverable", hobby_doc_p)
        self.assertIn("ENGINEERING", eng_code_p)
        self.assertIn("missing regression test for core or high-risk logic", eng_code_p)
        self.assertIn("ENGINEERING", eng_doc_p)
        self.assertIn("Fast-Convergence — Hobby Tier", mod._build_convergence_guidance(2, 2, "hobby", "code"))
        self.assertIn("Fast-Convergence — Hobby Tier", mod._build_convergence_guidance(2, 2, "hobby", "doc"))
        self.assertIn("needs_human_decision", mod._build_convergence_guidance(2, 2, "hobby", "doc"))
        self.assertIn("Anti-Scope-Creep — Engineering Tier", mod._build_convergence_guidance(2, 3, "engineering", "code"))
        self.assertEqual(mod._build_convergence_guidance(1, 2, "hobby", "code"), "")
        self.assertEqual(mod._build_convergence_guidance(2, 3, "paranoid", "code"), "")

        # 7. Code-mode session locking & legacy max_rounds pinning regression + parameterized cross-tier safety invariants
        code_repo = self.tmp_dir / "v12_invariants_repo"
        code_repo.mkdir(parents=True, exist_ok=True)
        subprocess.run(["git", "init"], cwd=str(code_repo), check=True, capture_output=True)
        subprocess.run(["git", "config", "user.email", "test@example.com"], cwd=str(code_repo), check=True, capture_output=True)
        subprocess.run(["git", "config", "user.name", "Tester"], cwd=str(code_repo), check=True, capture_output=True)
        (code_repo / "app.py").write_text("x = 1\n", encoding="utf-8")
        subprocess.run(["git", "add", "app.py"], cwd=str(code_repo), check=True, capture_output=True)
        subprocess.run(["git", "commit", "-m", "init"], cwd=str(code_repo), check=True, capture_output=True)
        (code_repo / "app.py").write_text("x = 2\n" + ("# pad\n" * 60), encoding="utf-8")

        # 7-pre-a. Code-mode session locking: active hobby code session ignores later global config changes
        cfg_code_lock = json.loads(self.cfg_path.read_text(encoding="utf-8"))
        cfg_code_lock["review_strictness"] = "hobby"
        cfg_code_lock["max_rounds"] = None
        cfg_code_lock.pop("max_diff_chars", None)
        self.cfg_path.write_text(json.dumps(cfg_code_lock), encoding="utf-8")
        rc_ch, s_ch = self.run_cli("init-session", "--repo", str(code_repo), "--mode", "code", "--title", "code-hobby-lock")
        self.assertEqual(rc_ch, 0)
        self.assertEqual(s_ch["review_strictness"], "hobby")
        self.assertEqual(s_ch["max_rounds"], 2)

        cfg_code_lock["review_strictness"] = "engineering"
        cfg_code_lock["max_rounds"] = 5
        self.cfg_path.write_text(json.dumps(cfg_code_lock), encoding="utf-8")
        code_req_changes = json.dumps({
            "verdict": "request_changes",
            "summary": "Fix app.py",
            "spec_compliance": {"passed": True, "gaps": []},
            "issues": [{"id": "S1-R1-1", "severity": "P1", "axis": "code_quality", "file": "app.py", "line": "1", "title": "Fix", "description": "Fix", "suggested_fix": "Fix"}],
            "rebuttal_resolutions": [],
        })
        _MockState.post_requests.clear()
        _MockState.chat_responses = [(200, {"choices": [{"message": {"content": code_req_changes}, "finish_reason": "stop"}]})]
        rc_cr1, res_cr1 = self.run_cli("review-code", "--session", s_ch["state_file"], "--stage", "1", "--round", "1", "--goal", "Update x")
        self.assertEqual(rc_cr1, 0)
        self.assertEqual(res_cr1["review_strictness"], "hobby")
        self.assertEqual(res_cr1["max_rounds"], 2)
        self.assertIn("HOBBY", _MockState.post_requests[-1][1]["messages"][0]["content"])

        # 7-pre-b. Legacy code session with 'balanced' & missing max_rounds pins budget on Round 1 and stays pinned on Round 2
        cfg_code_lock["review_strictness"] = "hobby"
        cfg_code_lock["max_rounds"] = None
        self.cfg_path.write_text(json.dumps(cfg_code_lock), encoding="utf-8")
        rc_cleg, s_cleg = self.run_cli("init-session", "--repo", str(code_repo), "--mode", "code", "--title", "code-legacy-pin")
        self.assertEqual(rc_cleg, 0)
        cleg_path = Path(s_cleg["state_file"])
        cleg_state = json.loads(cleg_path.read_text(encoding="utf-8"))
        cleg_state["review_strictness"] = "balanced"
        cleg_state.pop("max_rounds", None)
        cleg_state.pop("max_rounds_source", None)
        cleg_path.write_text(json.dumps(cleg_state), encoding="utf-8")

        _MockState.chat_responses = [(200, {"choices": [{"message": {"content": code_req_changes}, "finish_reason": "stop"}]})]
        rc_clr1, clr1 = self.run_cli("review-code", "--session", str(cleg_path), "--stage", "1", "--round", "1", "--goal", "Update x")
        self.assertEqual(rc_clr1, 0)
        self.assertEqual(clr1["review_strictness"], "engineering")
        self.assertEqual(clr1["max_rounds"], 3)
        persisted_cleg = json.loads(cleg_path.read_text(encoding="utf-8"))
        self.assertEqual(persisted_cleg["max_rounds"], 3)
        self.assertNotIn("max_rounds_source", persisted_cleg)

        cfg_code_lock["max_rounds"] = 6
        self.cfg_path.write_text(json.dumps(cfg_code_lock), encoding="utf-8")
        _MockState.chat_responses = [(200, {"choices": [{"message": {"content": code_req_changes}, "finish_reason": "stop"}]})]
        rc_clr2, clr2 = self.run_cli("review-code", "--session", str(cleg_path), "--stage", "1", "--round", "2", "--goal", "Update x")
        self.assertEqual(rc_clr2, 0)
        self.assertEqual(clr2["max_rounds"], 3)

        code_approve_payload = json.dumps({
            "verdict": "approve",
            "summary": "Looks good",
            "spec_compliance": {"passed": True, "gaps": []},
            "issues": [],
            "rebuttal_resolutions": [],
        })
        code_inconsistent_p1 = json.dumps({
            "verdict": "approve",
            "summary": "Has P1 but approved",
            "spec_compliance": {"passed": True, "gaps": []},
            "issues": [{"id": "S1-R1-1", "severity": "P1", "axis": "code_quality", "file": "app.py", "line": "1", "title": "Bug", "description": "Bug", "suggested_fix": "Fix"}],
            "rebuttal_resolutions": [],
        })
        doc_inconsistent_tradeoff = json.dumps({
            "verdict": "approve",
            "summary": "Has tradeoff but approved",
            "objective_defects": [],
            "direction_tradeoffs": [{
                "id": "DT-R1-1",
                "section": "Design",
                "topic": "Stack",
                "current_design": "A",
                "proposed_alternative": "B",
                "why_change": "Reason",
                "pros": ["Pro"],
                "cons": ["Con"],
                "risk_if_unchanged": "Risk",
                "recommendation": "Rec",
            }],
            "rebuttal_resolutions": [],
        })

        for tier in ("hobby", "engineering", "strict", "paranoid"):
            with self.subTest(tier=tier):
                # 7a. Truncated diff -> review_complete=False MUST block approve & refuse stage-commit
                cfg_iter = json.loads(self.cfg_path.read_text(encoding="utf-8"))
                cfg_iter["max_diff_chars"] = 40
                self.cfg_path.write_text(json.dumps(cfg_iter), encoding="utf-8")

                rc_ci, sc = self.run_cli("init-session", "--repo", str(code_repo), "--mode", "code", "--title", f"inv-{tier}", "--strictness", tier)
                self.assertEqual(rc_ci, 0)
                exclude_content = (code_repo / ".git" / "info" / "exclude").read_text(encoding="utf-8")
                self.assertIn(".dual-model-review/", exclude_content)

                # Local-only Git guard + transcript-dir input rejection hold across all tiers
                with self.assertRaises(RuntimeError):
                    mod._reject_remote_git_args(["push", "origin", "main"])
                rc_t_rej, err_t_rej = self.run_cli(
                    "review-code", "--session", sc["state_file"], "--stage", "1", "--round", "1",
                    "--goal-file", sc["transcript_path"],
                )
                self.assertNotEqual(rc_t_rej, 0)
                self.assertIn("goal-file", err_t_rej["error"])

                _MockState.post_requests.clear()
                _MockState.chat_responses = [(200, {"choices": [{"message": {"content": code_approve_payload}, "finish_reason": "stop"}]})]
                rc_cr, cr = self.run_cli("review-code", "--session", sc["state_file"], "--stage", "1", "--round", "1", "--goal", "Update x")
                self.assertEqual(rc_cr, 0)
                self.assertFalse(cr["review_complete"])
                self.assertTrue(cr["diff_truncated"])
                self.assertEqual(cr["effective_verdict"], "escalate_to_human")
                sent_payload_text = json.dumps(_MockState.post_requests[-1][1], ensure_ascii=False)
                self.assertNotIn("双模型通信核验记录", sent_payload_text)
                rc_sc, err_sc = self.run_cli("stage-commit", "--session", sc["state_file"], "--stage", "1", "--summary", "should fail")
                self.assertNotEqual(rc_sc, 0)
                self.assertIn("Cannot stage-commit", err_sc["error"])

                # 7b. Code Mode P1 with verdict=approve MUST fail deterministic validation
                rc_ci2, sc2 = self.run_cli("init-session", "--repo", str(code_repo), "--mode", "code", "--title", f"inv-p1-{tier}", "--strictness", tier)
                self.assertEqual(rc_ci2, 0)
                _MockState.chat_responses = [(200, {"choices": [{"message": {"content": code_inconsistent_p1}, "finish_reason": "stop"}]})]
                rc_bad_c, err_bad_c = self.run_cli("review-code", "--session", sc2["state_file"], "--stage", "1", "--round", "1", "--goal", "Update x")
                self.assertNotEqual(rc_bad_c, 0)
                self.assertIn("Inconsistent code review response", err_bad_c["error"])

                # 7c. Doc Mode unresolved direction_tradeoffs with verdict=approve MUST fail deterministic validation
                rc_di, sd_inv = self.run_cli("init-session", "--repo", str(doc_dir), "--mode", "doc", "--title", f"inv-doc-{tier}", "--strictness", tier)
                self.assertEqual(rc_di, 0)
                _MockState.chat_responses = [(200, {"choices": [{"message": {"content": doc_inconsistent_tradeoff}, "finish_reason": "stop"}]})]
                rc_bad_d, err_bad_d = self.run_cli("review-doc", "--session", sd_inv["state_file"], "--round", "1", "--doc-file", str(doc_file))
                self.assertNotEqual(rc_bad_d, 0)
                self.assertIn("Inconsistent document review response", err_bad_d["error"])

        # 7d. Full approved hobby review -> stage-commit -> verify commit tree excludes .dual-model-review/ & finalize cleanly
        cfg_clean = json.loads(self.cfg_path.read_text(encoding="utf-8"))
        cfg_clean["max_diff_chars"] = 80000
        self.cfg_path.write_text(json.dumps(cfg_clean), encoding="utf-8")
        rc_ok_i, s_ok = self.run_cli("init-session", "--repo", str(code_repo), "--mode", "code", "--title", "hobby-clean-commit", "--strictness", "hobby")
        self.assertEqual(rc_ok_i, 0)
        _MockState.post_requests.clear()
        _MockState.chat_responses = [(200, {"choices": [{"message": {"content": code_approve_payload}, "finish_reason": "stop"}]})]
        rc_ok_r, r_ok = self.run_cli("review-code", "--session", s_ok["state_file"], "--stage", "1", "--round", "1", "--goal", "Update x")
        self.assertEqual(rc_ok_r, 0)
        self.assertEqual(r_ok["effective_verdict"], "approve")
        self.assertNotIn("双模型通信核验记录", json.dumps(_MockState.post_requests[-1][1], ensure_ascii=False))
        rc_ok_c, c_ok = self.run_cli("stage-commit", "--session", s_ok["state_file"], "--stage", "1", "--summary", "hobby clean commit")
        self.assertEqual(rc_ok_c, 0)
        self.assertTrue(c_ok["committed"])
        tree_files = subprocess.run(
            ["git", "ls-tree", "-r", "--name-only", c_ok["commit_sha"]],
            cwd=str(code_repo), check=True, capture_output=True, text=True, encoding="utf-8",
        ).stdout.splitlines()
        self.assertIn("app.py", tree_files)
        self.assertFalse(any(".dual-model-review" in f for f in tree_files))
        rc_ok_f, f_ok = self.run_cli("finalize-session", "--session", s_ok["state_file"], "--outcome", "completed")
        self.assertEqual(rc_ok_f, 0)
        self.assertEqual(f_ok["git_action"], "soft_reset_to_initial_base")


def _run_parallel_main() -> int:
    """Run all tests in parallel worker processes when invoked directly as a script."""
    import concurrent.futures

    workers = min(8, max(2, os.cpu_count() or 4))
    args = sys.argv[1:]
    # Fall back to standard unittest CLI when user passes explicit unittest args/filters
    if args and not (len(args) == 2 and args[0] in ("-j", "--workers")):
        unittest.main()
        return 0
    if len(args) == 2 and args[0] in ("-j", "--workers"):
        workers = max(1, int(args[1]))
    if workers <= 1:
        unittest.main(argv=[sys.argv[0]])
        return 0

    loader = unittest.defaultTestLoader
    mod = sys.modules[__name__]
    test_names: list[str] = []
    for cls in (ReviewerModelControlsTest, OfficialApiAndSubscriptionCliTest):
        for name in loader.getTestCaseNames(cls):
            test_names.append(f"test_reviewer.{cls.__name__}.{name}")

    shards: list[list[str]] = [[] for _ in range(min(workers, len(test_names)))]
    for idx, tname in enumerate(test_names):
        shards[idx % len(shards)].append(tname)

    t0 = time.monotonic()

    def _run_shard(shard: list[str]) -> tuple[int, str, str]:
        proc = subprocess.run(
            [sys.executable, "-m", "unittest", *shard],
            cwd=str(Path(__file__).resolve().parent),
            capture_output=True,
            text=True,
            encoding="utf-8",
            errors="replace",
        )
        return proc.returncode, proc.stdout, proc.stderr

    failed = False
    with concurrent.futures.ThreadPoolExecutor(max_workers=len(shards)) as pool:
        results = list(pool.map(_run_shard, shards))
    for rc, out, err in results:
        if rc != 0:
            failed = True
            if out.strip():
                print(out)
            if err.strip():
                print(err, file=sys.stderr)
    elapsed = time.monotonic() - t0
    status = "FAILED" if failed else "OK"
    print(f"Ran {len(test_names)} tests across {len(shards)} workers in {elapsed:.2f}s — {status}")
    return 1 if failed else 0


if __name__ == "__main__":
    raise SystemExit(_run_parallel_main())
