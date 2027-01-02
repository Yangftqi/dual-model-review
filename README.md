# Dual-Model Review Workflow (`dual-model-review` v1.2.0)

An opt-in **Antigravity (AGY)** plugin (v1.2.0) that pairs AGY's primary model as the implementer with an independent external reviewer — prioritizing **official LLM subscription CLIs** and the **official OpenAI API**, with **third-party OpenAI-compatible relays** available as an optional fallback.

The orchestration engine (`scripts/reviewer.py`) runs locally with **zero third-party Python dependencies** (Python 3.10+ standard library only). All workflow orchestration, local Git staging/commits, session state management, and human-only audit transcripts stay strictly on your local machine; **only the explicit review payload is transmitted to the external reviewer backend you select** (in Code Mode: incremental Git diffs, bounded surrounding file context unless `--no-context` is set, milestone goals/acceptance criteria, concise local test summaries, and primary-model responses; in Document Mode: the finalized document content, locked user constraints, and revision/rebuttal notes).

> **中文简介**：一款面向 Antigravity (AGY) 的按需启用双模型协作插件（v1.2.0）——由 AGY 主力模型负责开发与修改，外部审阅模型负责独立严格审阅与多轮闭环（内置**场景化分档审阅强度**：`hobby` 个人兴趣软件开发默认 `2` 轮快速收敛 / `engineering` 正经软件工程开发默认 `3` 轮务实严谨，亦可通过 `config.json` 或 `--max-rounds` 显式锁定 `1–20` 轮）。**默认首选官方路径**（支持 ChatGPT / Claude / Gemini / GitHub Copilot 官方订阅 CLI 与 OpenAI 官方 API），同时保留第三方 OpenAI 兼容中转站作为可选备选。
>
> **本地编排与外部推理边界说明**：工作流编排、本地 Git 暂存/阶段提交、会话状态机以及默认生成的双模型通信核验文档（`.dual-model-review/`，在 Git 仓库中自动写入 `.git/info/exclude`、不进入 Git 且不回读进 LLM 上下文；非 Git 文档目录仅创建本地会话文件）均在本地执行与存储，绝不擅自推送远程仓库；**审阅推理本身由你所选的外部审阅后端完成**，仅发送增量代码 Diff 与受限上下文、里程碑目标与本地测试摘要，或已确认定稿的文档内容与约束说明。

---

## Table of Contents

- [Supported Reviewer Backends (Official-First)](#supported-reviewer-backends-official-first)
- [Core Workflow Modes](#core-workflow-modes)
- [Scenario-Oriented Review Intensity Tiers](#scenario-oriented-review-intensity-tiers)
- [Enforcement & Trust Boundary Matrix](#enforcement--trust-boundary-matrix)
- [Requirements](#requirements)
- [Installation](#installation)
- [Quick Setup](#quick-setup)
- [Usage in Antigravity](#usage-in-antigravity)
- [CLI Subcommand Reference](#cli-subcommand-reference)
- [Security & Privacy](#security--privacy)
- [Verification & Testing Matrix](#verification--testing-matrix)
- [Project Structure](#project-structure)
- [License](#license)

---

## Supported Reviewer Backends (Official-First)

### 1. Official Subscription CLIs (Primary Recommended — Reuse Existing Subscriptions)

No separate API billing or API keys are required. Authenticate once with your official vendor subscription; `scripts/reviewer.py` invokes the four built-in official CLIs non-interactively with provider-native read-only or tool-restricted flags (`codex`: `--sandbox read-only`; `claude`: `--tools=`; `gemini`: `--approval-mode plan`; `copilot`: `--available-tools=view` inside an isolated temporary directory) and passes large diffs safely over `stdin` or temporary files.

By default, `codex_cli`, `claude_cli`, and `gemini_cli` strip conflicting pay-as-you-go API-key environment variables (`strip_api_key_env: true`) so reviews consume your subscription quota rather than billing API keys (`copilot_cli` relies on GitHub CLI/Copilot auth tokens and intentionally leaves `strip_api_key_env: false`).

| Preset / Profile | Provider | Official Subscription | Install & Authentication Command | Supported `reasoning_effort` |
| :--- | :--- | :--- | :--- | :--- |
| `codex-subscription` *(Default)* | `codex_cli` | ChatGPT Plus / Pro / Business / Enterprise | `npm i -g @openai/codex` then `codex login` | `minimal`, `low`, `medium`, `high`, `xhigh` |
| `claude-subscription` | `claude_cli` | Claude Pro / Max / Team / Enterprise | Install Claude Code then `claude auth login` (or `/login` in interactive Claude Code) | `low`, `medium`, `high`, `xhigh`, `max` |
| `gemini-subscription` | `gemini_cli` | Google AI Pro / Ultra / Google OAuth | `npm i -g @google/gemini-cli` then `gemini` (Google OAuth) | Provider default |
| `copilot-subscription` | `copilot_cli` | GitHub Copilot Pro / Pro+ / Business / Enterprise | Install GitHub Copilot CLI then `copilot` / `gh auth login` | Provider default |

> **User-Trusted Custom CLI Adapter (`custom-cli` / `custom_cli`)**: For other local CLIs, `custom_cli` executes your configured `command` argv template inside a temporary directory. **`custom_cli` does not enforce an OS-level sandbox on its own** — treat it as a user-trusted adapter and include any read-only or sandboxing flags explicitly in `command`. When `stdin_mode` is set to `"none"` (instead of `"combined"` or `"user_only"`), the child process's `stdin` is explicitly closed via `subprocess.DEVNULL`.

### 2. Official OpenAI API (Primary Recommended — Direct Platform Billing)

| Preset / Profile | Provider | Endpoint | API Style | Default Model | Best For |
| :--- | :--- | :--- | :--- | :--- | :--- |
| `openai-official` | `openai_compatible` | `https://api.openai.com/v1` | `chat_completions` (`/v1/chat/completions`) | `gpt-5.4` | `gpt-5.4`, `gpt-5.4-mini`, `o3`, `o4-mini`, `gpt-4.1` |
| `openai-responses` | `openai_compatible` | `https://api.openai.com/v1` | `responses` (`/v1/responses`) | `gpt-5.4-pro` | Responses-only models (`gpt-5.4-pro`, `o3-pro`, `o1-pro`) |

Both official API profiles read `OPENAI_API_KEY` from the environment or from `secrets.local.json` under `profiles.openai-official` and `profiles.openai-responses`.

#### HTTP API Compatibility & Recovery Guarantees

- **Token-Limit Normalization & Reasoning Floor**: Automatically normalizes `max_tokens` / `max_completion_tokens` / `max_output_tokens` across Chat Completions and Responses APIs with a reasoning-safe floor (`>= 256`).
- **Bounded One-Time Token-Cap Bump (`-> 1024`)**: When an active output token cap `< 1024` is configured (such as connectivity probes or a user-configured low cap) and the response completes empty or terminates with `max_output_tokens` / `length`, the engine performs a single bounded retry bumped to `1024`. Default review profiles leave output tokens uncapped unless explicitly configured.
- **Strict Explicit-Rejection HTTP 400 Recovery**: Translates between `max_tokens` and `max_completion_tokens` or strips an unsupported `temperature` / `stream_options` field **only** when the server's HTTP 400 error explicitly rejects that parameter as unsupported/disallowed (never masking `invalid_value`, `invalid_type`, range errors, or genuine `reasoning_effort` validation failures).
- **Narrow Chat-to-Responses Fallback**: Falls back from `/v1/chat/completions` to `/v1/responses` only when the endpoint explicitly reports that the requested model requires `/v1/responses`, sharing the logical `max_retries` transient retry budget across the fallback.
- **Multi-Line SSE Streaming & Strict Output Validation**: Parses multi-line `data:` Server-Sent Events (with comments, CRLF, and OpenAI `[DONE]` handling), rejects malformed/non-JSON HTTP 200 bodies as protocol errors, enforces explicit terminal completion states on both streaming and non-streaming responses (`finish_reason` / `status="completed"`), and handles model refusals consistently across streaming and non-streaming paths.
- **Transient Fault Tolerance & Accounting**: Retries transient network errors, retryable HTTP status codes, and `http.client.HTTPException` failures within a shared `max_retries` budget, while accumulating exact prompt, completion, reasoning, and total token usage across retries, empty-output cap bumps, and fallbacks (and recording backend token usage even if response schema validation later fails).

### 3. Third-Party OpenAI-Compatible Relay (Optional Fallback Candidate)

| Preset / Profile | Provider | Placeholder Base URL | API Key Source |
| :--- | :--- | :--- | :--- |
| `openai-relay` | `openai_compatible` | `https://your-openai-compatible-relay.example/v1` | `DUAL_REVIEW_API_KEY` or `secrets.local.json` (`profiles.openai-relay`) |

> Replace `https://your-openai-compatible-relay.example/v1` with your own OpenAI-compatible relay endpoint before activating this profile. `scripts/reviewer.py` refuses to send requests to placeholder domains.

---

## Core Workflow Modes

1. **Mode A — Architecture & Technical Document Review (Post-Finalization Only)**
   - **Zero spend during drafting**: No external reviewer calls occur while brainstorming or iterating; review triggers only after you explicitly confirm the document is finalized.
   - **Objective Defects vs. Direction Tradeoffs**: Automatically addresses verified `P0`/`P1` `objective_defects` for up to the session's `max_rounds` (default `3`, configurable `1–20`), while **pausing for human arbitration** on `direction_tradeoffs` (requiring structured `why_change`, `pros`, `cons`, and `risk_if_unchanged` explanations so the reviewer never unilaterally overturns user-locked architecture or scope).
2. **Mode B — Code Development & Milestone Review (Automated Loop)**
   - **Milestone-scoped incremental diffs**: Reviews self-contained stages rather than every edit, auditing both specification compliance and code quality/security/testing.
   - **Local verification before review**: Requires passing local lint, typecheck, build, and tests prior to calling the reviewer.
   - **Verify-before-fixing & configurable circuit breaker**: Primary model verifies every reported defect against real local source code, submits evidence-backed rebuttals for false positives, and escalates to the user if unresolved by `max_rounds` (default `3`).
   - **Clean local Git lifecycle**: Snapshots each approved milestone as a local temporary commit (`wip(review-stage-N): ...`) so the next stage diffs only incremental changes, then runs a verified atomic `git update-ref` back to `<initial_base_commit>` on completion when an initial baseline commit exists (equivalent to `git reset --soft`; when the real index was synced cleanly, all approved edits remain staged, whereas when `--allow-dirty-index` was used or external index changes skipped sync, your original staging boundary is preserved and `git status` should be checked before committing; unborn repositories preserve local stage commits safely).
3. **Human-Only Audit Transcripts (Default ON, Toggleable)**
   - Writes structured Markdown review logs to `<project>/.dual-model-review/<session>.md`. Inside Git repositories, `.dual-model-review/` is auto-excluded via `.git/info/exclude` (never modifying `.gitignore`); in non-Git document directories, only local session files are created, and transcripts are never read back into LLM context.

---

## Scenario-Oriented Review Intensity Tiers

`v1.2.0` introduces intuitive, scenario-oriented review intensity tiers backed by an extensible data-driven registry (`REVIEW_STRICTNESS_PROFILES`):

| Tier | Label | Best For | Default `max_rounds` *(when `config.max_rounds` is `null`)* | Blocking Bar & Round 2+ Convergence | Advisory `reasoning_effort` *(not auto-modified)* |
| :--- | :--- | :--- | :---: | :--- | :--- |
| `hobby` | 个人兴趣软件开发 | Personal tools, side projects, demos, rapid prototypes / vibe coding | `2` | Narrow P1 bar: blocks crashes, broken primary flow, data loss, real secret leaks, and missing explicitly requested core deliverables; **never blocks on unrequested extra tests, style/refactoring nitpicks, or unrequested HA/DR/telemetry**. Fast-Convergence hard freeze on Round 2. | `low` / `medium` |
| `engineering` *(Default)* | 正经软件工程开发 | Production services, open-source releases, team & long-term engineering | `3` | Pragmatic senior-engineer bar: logic bugs, error/rollback handling, realistic boundary/concurrency risks, API/schema contracts, core regression tests, and security/performance defects; ultra-low-probability second-order crash stacking stays P2. Anti-Scope-Creep freeze on Round 2+. | `medium` / `high` |

- **Backward compatibility & advanced levels**: Existing v1.1.0 configs with `"review_strictness": "balanced"` seamlessly normalize to `"engineering"`. Advanced non-primary levels (`strict` and `paranoid`) remain supported.
- **`max_rounds` resolution precedence**: `init-session --max-rounds N` (`cli_override`) > explicit integer in `config.json` (`config_override`) > active tier default (`tier_default`, when `config.json` sets `"max_rounds": null` or omits `max_rounds`).
- **Engine invariants never weaken**: Even in `hobby` tier, local-only Git restrictions, `.dual-model-review/` transcript isolation, `review_complete` truncation gates, and deterministic JSON schema/verdict consistency checks remain 100% enforced.

---

## Enforcement & Trust Boundary Matrix

| Responsibility Layer | Guarantees & Controls |
| :--- | :--- |
| **Programmatically Enforced by `scripts/reviewer.py`** | - **Local Git hardening**: Explicitly blocks remote subcommands (`push`, `remote`, `fetch`, `pull`, `clone`, `ls-remote`), sets `GIT_NO_LAZY_FETCH=1`, `GIT_ALLOW_PROTOCOL=none`, `GIT_TERMINAL_PROMPT=0`, and `LC_ALL=C` on Git subprocesses, and passes `--no-ext-diff --no-textconv --ignore-submodules=none` on review diffs (repository-configured Git clean/smudge filters and hooks remain part of the user's trusted local Git environment).<br>- **Session state machine, recovery & owner-verified locking**: Enforces session `mode` matching (`code` vs. `doc`), finalized-session immutability (with idempotent re-finalization), `cleanup_pending` isolation, strict monotonic stages (`1..N`) & round progression, in-flight operation reservation with PID tracking and explicit `recover-session --clear-in-flight` recovery, immediate backend token accounting before schema validation, strict duplicate-JSON-key & bidirectional verdict consistency checks, completion preconditions (rejecting zero-round `completed`, `advisory_only` approvals, uncommitted post-approval edits, or post-review document edits on both `approve` and `needs_human_decision`), and unified `(session_lock, repo_git_lock)` ordering.<br>- **Atomic JSON persistence**: Writes configuration and session state via serialize -> temporary file -> `fsync` (propagating real I/O errors) -> `os.replace`, plus an idempotent transcript event ledger.<br>- **Configurable circuit breaker**: Enforces the session's `max_rounds` (default `3`, configurable `1–20` via `config.json` or `--max-rounds`) and escalates unresolved reviews (`effective_verdict: "escalate_to_human"`).<br>- **`review_complete` gate & stable snapshot binding**: Verifies pre/post snapshot consistency during diff collection, handles gitlink submodules and file-to-directory refactors cleanly, bounds file enumeration and diff stats, and automatically escalates incomplete reviews (`diff_truncated`, `omitted_files`, or `read_errors`) so unreviewed changes cannot be approved or committed (`context_truncated` is persisted separately as advisory metadata).<br>- **Immutable candidate tree, sparse-checkout guard & real-index protection**: `stage-commit` inspects ALL live real-index staged entries (without path exclusions), refuses automatic commits on sparse-checkout repos or dirty indexes (unless `--allow-dirty-index`), verifies both snapshot fingerprint and immutable `candidate_tree_sha` (`--no-renames`), commits via `git commit-tree` + atomic `git update-ref`, reconciles interrupted `pending_op` states with branch/worktree verification, and ONLY syncs the real Git index when its pre-commit SHA-256 hash is verified unmodified.<br>- **Atomic soft-reset equivalence**: Verifies worktree identity, branch identity, and session commit ownership before executing an atomic compare-and-swap `git update-ref` back to `initial_base_commit` (preserving working tree and index identically to `git reset --soft`); keeps cleanup retryable if external Git changes are detected.<br>- **Unborn-repository & non-Git safety**: Computes empty-tree diffs when `HEAD` has no initial commit, preserves stage commits (`git_action: "kept_unborn_repo"`) on unborn repos, and only writes `.git/info/exclude` inside Git repositories.<br>- **Secret isolation, HTTPS enforcement, symlink safety & redirect protection**: Enforces `https://` for non-loopback HTTP endpoints, blocks cross-origin HTTP redirects, refuses out-of-repo symlinks/special files, keeps API keys out of `config.json`, redacts secrets from error output, strips conflicting API-key env vars for subscription CLIs (`codex_cli`/`claude_cli`/`gemini_cli`), and never uses `shell=True`. |
| **Workflow Practices Orchestrated by `skills/dual-model-review/SKILL.md`** | - **Strict opt-in activation**: Loaded via progressive-disclosure Skill metadata only when explicitly requested by the user (no `always_on` rules, no background MCP server).<br>- **Local verification gate**: Running local lint, typecheck, build, and tests before invoking `review-code`.<br>- **Verify-before-fixing**: Checking reviewer findings against local source code and supplying evidence-backed rebuttals for false positives.<br>- **Document trigger & human arbitration**: Deferring `review-doc` until user-confirmed finalization and pausing to present `direction_tradeoffs` for user arbitration.<br>- **Transcript context isolation**: Never reading `.dual-model-review/` files back into model context and never executing remote hosting commands (such as `gh pr create`) during an active session. |
| **External Environment Verified by the User** | - Installing, authenticating, and maintaining local vendor CLIs (`codex`, `claude`, `gemini`, `copilot`) and active subscriptions.<br>- Managing live vendor API accounts, billing limits, and data-handling policies for OpenAI API or any optional third-party relay.<br>- Supplying read-only/sandbox flags inside `command` if opting into `custom-cli`.<br>- Reviewing final staged changes locally and running `git commit` / `git push` manually. |

---

## Requirements

- **Antigravity (AGY)**
- **Python 3.10+** (standard library only — no `pip install` required)
- **Git** (required for Code Milestone Mode)
- At least one configured reviewer backend:
  - An **official subscription CLI** (`codex`, `claude`, `gemini`, or `copilot`) signed in with your subscription, **or**
  - An **official OpenAI API key** (`OPENAI_API_KEY`), **or**
  - *(Optional)* A third-party OpenAI-compatible relay URL and API key.

---

## Installation

Install the plugin into your global Antigravity plugins directory:

- **Windows**: `%USERPROFILE%\.gemini\config\plugins\dual-model-review`
- **macOS / Linux**: `~/.gemini/config/plugins/dual-model-review`

### Option 1: Install from a Local Checkout or Extracted Release Archive

**Windows PowerShell**
```powershell
$Target = Join-Path $env:USERPROFILE ".gemini\config\plugins\dual-model-review"
New-Item -ItemType Directory -Force -Path (Split-Path $Target) | Out-Null
# Run from inside the extracted release archive or local checkout directory:
Copy-Item -Recurse -Force -Path "." -Destination $Target
```

**macOS / Linux (Bash / Zsh)**
```bash
TARGET="$HOME/.gemini/config/plugins/dual-model-review"
mkdir -p "$(dirname "$TARGET")"
# Run from inside the extracted release archive or local checkout directory:
cp -R . "$TARGET"
```

### Option 2: Clone from the Git Repository

**Windows PowerShell**
```powershell
git clone https://github.com/Yangftqi/dual-model-review.git (Join-Path $env:USERPROFILE ".gemini\config\plugins\dual-model-review")
```

**macOS / Linux (Bash / Zsh)**
```bash
git clone https://github.com/Yangftqi/dual-model-review.git "$HOME/.gemini/config/plugins/dual-model-review"
```

---

## Quick Setup

First, point a shell variable to `scripts/reviewer.py` and inspect available profiles and CLI status (requires Python 3.10+):

**Windows PowerShell**
```powershell
$REV = Join-Path $env:USERPROFILE ".gemini\config\plugins\dual-model-review\scripts\reviewer.py"
python $REV profiles
```

**macOS / Linux (Bash / Zsh)**
```bash
REV="$HOME/.gemini/config/plugins/dual-model-review/scripts/reviewer.py"
python3 "$REV" profiles
```

### Path A (Recommended): Official Subscription CLI

1. Install and sign in to your vendor CLI:
   - **Codex CLI (ChatGPT subscription)**: `codex login`
   - **Claude Code CLI (Claude subscription)**: `claude auth login` (or `/login` in interactive Claude Code)
   - **Gemini CLI (Google AI / OAuth)**: `gemini`
   - **GitHub Copilot CLI**: `copilot` / `gh auth login`
2. Select the matching profile (`codex-subscription` is active by default), test connectivity, and optionally customize the model or `reasoning_effort`:

**Windows PowerShell**
```powershell
python $REV set-profile --name codex-subscription      # or claude-subscription / gemini-subscription / copilot-subscription
python $REV test-connection
python $REV fetch-models
python $REV configure-model --model "gpt-5.4" --reasoning-effort high --verify
```

**macOS / Linux (Bash / Zsh)**
```bash
python3 "$REV" set-profile --name codex-subscription   # or claude-subscription / gemini-subscription / copilot-subscription
python3 "$REV" test-connection
python3 "$REV" fetch-models
python3 "$REV" configure-model --model "gpt-5.4" --reasoning-effort high --verify
```

### Path B (Recommended): Official OpenAI API

1. Provide your API key using either method (never place raw keys in `config.json`):
   - **Environment variable (shared by both official profiles)**: set `OPENAI_API_KEY`.
   - **Local secret file**: copy `secrets.local.example.json` to `secrets.local.json` (gitignored) inside the plugin directory and populate `profiles.openai-official` and/or `profiles.openai-responses`.
2. Activate `openai-official` (Chat Completions, default `gpt-5.4`) or `openai-responses` (Responses API, default `gpt-5.4-pro`) and verify connectivity (model override via `configure-model` is optional):

**Windows PowerShell**
```powershell
$env:OPENAI_API_KEY = "YOUR_OPENAI_API_KEY_HERE"   # Or configure secrets.local.json (profiles.openai-official / profiles.openai-responses)
python $REV set-profile --name openai-official          # Or: openai-responses (keeps default gpt-5.4-pro)
python $REV test-connection
python $REV fetch-models --filter gpt --limit 20
# Optional: customize model or reasoning_effort on the active profile
# python $REV configure-model --model "gpt-5.4" --reasoning-effort high --verify       # for openai-official
# python $REV configure-model --model "gpt-5.4-pro" --reasoning-effort high --verify   # for openai-responses
```

**macOS / Linux (Bash / Zsh)**
```bash
export OPENAI_API_KEY="YOUR_OPENAI_API_KEY_HERE"   # Or configure secrets.local.json (profiles.openai-official / profiles.openai-responses)
python3 "$REV" set-profile --name openai-official       # Or: openai-responses (keeps default gpt-5.4-pro)
python3 "$REV" test-connection
python3 "$REV" fetch-models --filter gpt --limit 20
# Optional: customize model or reasoning_effort on the active profile
# python3 "$REV" configure-model --model "gpt-5.4" --reasoning-effort high --verify       # for openai-official
# python3 "$REV" configure-model --model "gpt-5.4-pro" --reasoning-effort high --verify   # for openai-responses
```

### Path C (Optional Candidate): Third-Party OpenAI-Compatible Relay

Replace `https://your-openai-compatible-relay.example/v1` with your own OpenAI-compatible relay endpoint, and store your key in `DUAL_REVIEW_API_KEY` or `secrets.local.json` (`profiles.openai-relay`):

**Windows PowerShell**
```powershell
python $REV add-profile --preset openai-relay --base-url "https://your-openai-compatible-relay.example/v1" --activate --overwrite
$env:DUAL_REVIEW_API_KEY = "your-relay-key"   # Or configure secrets.local.json (profiles.openai-relay)
python $REV test-connection
```

**macOS / Linux (Bash / Zsh)**
```bash
python3 "$REV" add-profile --preset openai-relay --base-url "https://your-openai-compatible-relay.example/v1" --activate --overwrite
export DUAL_REVIEW_API_KEY="your-relay-key"   # Or configure secrets.local.json (profiles.openai-relay)
python3 "$REV" test-connection
```

---

## Usage in Antigravity

Because `dual-model-review` is strictly opt-in, activate it explicitly in conversations where you want automated cross-model review. Example prompts (matching `plugin.json` `suggestedPrompts`):

- **Code Development Milestone Mode**:
  - `"本对话启用双模型审阅工作流（代码开发阶段审阅模式）"`
  - English equivalent: `"Enable dual-model review workflow in code development milestone mode for this conversation."`
- **Architecture / Tech Document Review Mode (Post-Finalization)**:
  - `"本对话启用双模型审阅工作流（架构方案/技术文档定稿评审模式）"`
  - English equivalent: `"Enable dual-model review workflow in document finalization review mode; wait until I confirm the doc is finalized before reviewing."`
- **Inspect / Switch Reviewer Backend & Connectivity**:
  - `"查看当前双模型审阅配置，优先切换或测试官方订阅 CLI / 官方 API 连通性"`
  - English equivalent: `"Check dual-model review profiles, switch reviewer backend/model or reasoning effort, and test connectivity."`

---

## CLI Subcommand Reference

All 14 subcommands of `scripts/reviewer.py` return structured JSON on `stdout` (or JSON error objects on `stderr` with exit code `1`):

| Subcommand | Purpose | Key Options |
| :--- | :--- | :--- |
| `profiles` | List configured profiles, provider/auth mode, CLI availability, active model, `reasoning_effort`, `review_strictness`, and built-in presets. | *(none)* |
| `add-profile` | Create or reset a profile from a built-in preset (`codex-subscription`, `claude-subscription`, `gemini-subscription`, `copilot-subscription`, `openai-official`, `openai-responses`, `custom-cli`, `openai-relay`). | `--preset`, `--name`, `--display-name`, `--model`, `--base-url`, `--api-style`, `--cli-binary`, `--reasoning-effort`, `--activate`, `--overwrite` |
| `set-profile` | Switch `active_profile` in `config.json`. | `--name` |
| `fetch-models` | Query `/v1/models` for HTTP API profiles or return the curated model catalog for subscription CLI profiles. | `--profile`, `--filter`, `--limit` (`>= 1`) |
| `configure-model` | Update model ID, `reasoning_effort` (`none`..`max` or `default`/`clear`), API style, token-cap parameter, or CLI binary; with `--verify`, validates connectivity before writing `config.json`. | `--profile`, `--model`, `--reasoning-effort`, `--display-name`, `--api-style`, `--max-tokens-param`, `--cli-binary`, `--verify` |
| `toggle-transcript` | Set the global `save_transcript` default in `config.json`. | `--state on\|off` |
| `set-strictness` | Set default review intensity tier in `config.json` (`hobby`: 个人兴趣软件开发, default 2 rounds; `engineering` [default]: 正经软件工程开发, default 3 rounds; alias `balanced -> engineering`; advanced `strict` / `paranoid`). | `--level hobby\|engineering\|strict\|paranoid` (alias `balanced`) |
| `test-connection` | Run a lightweight end-to-end connectivity probe against the active or specified reviewer backend. | `--profile` |
| `init-session` | Initialize a `code` or `doc` review session, record initial Git state (in Git repos), ensure `.git/info/exclude` (in Git repos), and create state/transcript paths. | `--repo`, `--mode code\|doc`, `--title`, `--profile`, `--max-rounds` (`1..20`, overrides config/tier default), `--strictness hobby\|engineering\|strict\|paranoid`, `--no-transcript` / `--with-transcript` |
| `review-code` | Send incremental Git diffs, bounded file context, milestone goal, local test summary, and optional rebuttal to the external reviewer for a given stage and round (with Round 2+ convergence guidance). | `--session`, `--stage`, `--round`, `--goal` / `--goal-file`, `--test-output` / `--test-output-file`, `--response` / `--response-file`, `--base-ref`, `--profile`, `--no-context` |
| `stage-commit` | Create a local temporary baseline commit (`wip(review-stage-N): ...`) after verifying approval, snapshot fingerprint, immutable candidate tree, and live real-index safety. | `--session`, `--stage`, `--summary` (single-line), `--allow-dirty-index` |
| `review-doc` | Send a finalized architecture or technical document (or compact unified delta on Round 2+ via `--diff-mode auto\|full\|delta`), optional cross-file manifest, locked constraints, and rebuttal notes for structured defect vs. tradeoff review. | `--session`, `--round`, `--doc-file`, `--constraints` / `--constraints-file`, `--response` / `--response-file`, `--profile`, `--diff-mode auto\|full\|delta`, `--context-manifest-file` |
| `recover-session` | Safely clear confirmed dead-PID orphaned locks, inspect or reconcile interrupted `pending_op` Git operations, flush pending transcript events, or clear an orphaned `in_flight_op` into `abandoned_ops`. | `--session`, `--clear-in-flight`, `--clear-index-lock`, `--reason` |
| `finalize-session` | Finalize a session (`completed`, `escalated`, or `aborted`), enforce completion preconditions, and atomically reset temporary stage commits back to `initial_base_commit` when verified safe. | `--session`, `--outcome completed\|escalated\|aborted`, `--keep-commits`, `--human-decision-resolved` |

---

## Security & Privacy

- **Explicit Data Boundary**: Local orchestration, state files, Git operations, and audit transcripts remain local; only the review payload (incremental diffs/bounded context/goals/test summaries in Code Mode, or finalized document/constraints in Document Mode) is sent to your chosen external reviewer backend.
- **Secret Isolation, HTTPS Enforcement & Redaction**: Raw API keys are stored only in `secrets.local.json` (gitignored) or environment variables — never in `config.json`, never written to transcripts, and redacted from error messages. Non-loopback HTTP API endpoints enforce `https://` (plain `http://` is permitted only on loopback hosts for local testing), and cross-origin HTTP redirects are blocked before forwarding `Authorization` headers.
- **Repository Boundary & Symlink Protection**: Diff and context collection uses `lstat` to avoid dereferencing symlinks into external files outside the repository root, rejects/omits out-of-repo symlinks and non-regular special files (`review_complete: false`), and quotes control characters in synthetic diff paths.
- **Subscription Quota Isolation**: `codex_cli`, `claude_cli`, and `gemini_cli` strip conflicting API-key environment variables (`CODEX_API_KEY`/`OPENAI_API_KEY`/`OPENAI_BASE_URL`, `ANTHROPIC_*`, `GEMINI_API_KEY`/`GOOGLE_API_KEY`) by default (`strip_api_key_env: true`). `copilot_cli` keeps `strip_api_key_env: false` by default to preserve GitHub CLI/Copilot authentication.
- **Safe Subprocess Execution**: Never uses `shell=True`. On Windows, standard npm `.cmd` shims are resolved directly to `[node.exe, script.js]`, and any remaining `.cmd`/`.bat` invocations reject unsafe `cmd.exe` metacharacters before spawning.
- **Non-Intrusive Git Hygiene**: Remote Git commands (`push`, `remote`, `fetch`, `pull`) are blocked in `scripts/reviewer.py`, and `.dual-model-review/` is excluded locally via `.git/info/exclude` without modifying project `.gitignore` files.

---

## Verification & Testing Matrix

| Verification Layer | Command / Scope | External Quota Used | What Is Verified |
| :--- | :--- | :--- | :--- |
| **Automated Unit & Mock-Server Tests** | Windows: `python -m unittest discover -s tests -v`<br>macOS / Linux: `python3 -m unittest discover -s tests -v` | None (zero external calls) | Local mock OpenAI HTTP server (`/v1/models`, `/v1/chat/completions`, `/v1/responses`), token normalization & reasoning floor, bounded one-time `< 1024 -> 1024` retry, explicit-rejection HTTP 400 recovery, narrow Chat -> Responses fallback, multi-line SSE parsing, refusal/non-text `finish_reason` handling, transient `http.client.HTTPException` retries, cumulative token accounting, fake CLI adapters, `custom_cli` `stdin_mode: none` (`DEVNULL`), secret redaction, cross-origin redirect blocking, and release doc hygiene. |
| **Real Local Git Lifecycle Integration Tests** *(included in the `unittest` suite above)* | Executed automatically by `tests/test_reviewer.py` in isolated temporary Git repositories | None (zero external calls) | End-to-end `init-session` -> `review-code` -> `stage-commit` -> `finalize-session` lifecycle, incremental diffs, unborn-repo empty-tree diffs & `kept_unborn_repo`, dirty-index protection & `--allow-dirty-index`, post-approval snapshot fingerprint mismatch rejection, branch/commit-SHA ownership verification before `git reset --soft`, remote Git command blocking, `.git/info/exclude` isolation, and exclusive session locking. |
| **Live Vendor CLI & API Checks** *(run by the user)* | `test-connection` and `configure-model --verify` | Minimal probe on your active subscription or API account | End-to-end authentication, network reachability, and model/`reasoning_effort` compatibility against live OpenAI, Anthropic, Google, GitHub Copilot, or optional relay endpoints. |

---

## Project Structure

```text
dual-model-review/
├── plugin.json                    # Antigravity plugin manifest (v1.2.0) & suggested prompts
├── config.json                    # Reviewer profiles (official-first defaults) & workflow limits
├── secrets.local.example.json     # Template for optional local API keys (copy to secrets.local.json)
├── assets/
│   └── logo.svg                   # Plugin icon
├── scripts/
│   └── reviewer.py                # Zero-dependency local orchestration engine (Python 3.10+)
├── skills/
│   └── dual-model-review/
│       └── SKILL.md               # Progressive-disclosure AGY skill instructions
├── tests/
│   └── test_reviewer.py           # Zero-dependency unit, mock-HTTP, fake-CLI & local Git tests
├── LICENSE                        # MIT License
└── README.md                      # Documentation

# Runtime directory created inside reviewed projects (auto-excluded via .git/info/exclude in Git repos):
<project>/
└── .dual-model-review/
    ├── <session>.md               # Human-only Markdown audit transcript (never read into LLM context)
    └── .state/<session>.json      # Atomic session state & exclusive lockfile
```

---

## License

MIT — see [LICENSE](./LICENSE).
