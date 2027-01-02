---
name: dual-model-review
description: >-
  Opt-in dual-model development and review workflow (primary AGY model executes;
  external official subscription CLI such as Codex/Claude/Gemini/Copilot or
  official OpenAI API audits in an automated loop up to max_rounds, default 3,
  with third-party OpenAI-compatible relays as an optional fallback). ONLY
  activate when the user explicitly declares or requests this workflow in the
  current conversation (e.g. "启用双模型审阅", "开启双模型工作流",
  "切换官方订阅审阅", "拉取/切换审阅模型", "调整审阅思考强度",
  "测试审阅连通性"). Never activate unprompted in normal daily conversations to
  avoid unnecessary external usage.
---

# Dual-Model Review Workflow (v1.2.0)

This skill orchestrates a local, cost-controlled, cross-model execution and review loop using `scripts/reviewer.py` inside the installed plugin directory:

- **Windows**: `%USERPROFILE%\.gemini\config\plugins\dual-model-review\scripts\reviewer.py`
- **macOS / Linux**: `~/.gemini/config/plugins/dual-model-review/scripts/reviewer.py`

## Recommended Reviewer Priority (Official-First)

When guiding the user to set up or switch reviewer backends, always recommend official paths first:

1. **Official Subscription CLIs (Primary Recommended — No Separate API Billing)**:
   - `codex-subscription` (`codex_cli`): ChatGPT Plus / Pro / Business / Enterprise via `codex login`
   - `claude-subscription` (`claude_cli`): Claude Pro / Max / Team / Enterprise via `claude auth login` (or `/login` in interactive Claude Code)
   - `gemini-subscription` (`gemini_cli`): Google AI Pro / Ultra / Google OAuth via `gemini`
   - `copilot-subscription` (`copilot_cli`): GitHub Copilot Pro / Pro+ / Business / Enterprise via `copilot` / `gh auth login`
   - `custom-cli` (`custom_cli`): User-trusted custom command adapter for other local CLIs (does not enforce an OS sandbox automatically; configure any read-only flags in `command`)
2. **Official OpenAI API (Primary Recommended — Direct Platform Billing)**:
   - `openai-official` (`https://api.openai.com/v1`, Chat Completions with automatic `max_completion_tokens` and reasoning-floor handling)
   - `openai-responses` (`https://api.openai.com/v1`, Responses API for `*-pro` models such as `gpt-5.4-pro`, `o3-pro`)
3. **Third-Party OpenAI-Compatible Relay (Optional Fallback Candidate)**:
   - `openai-relay` (or any custom relay profile using `provider: "openai_compatible"`)

## Non-Negotiable Guardrails

1. **Opt-In Only**: Run this workflow ONLY in conversations where the user explicitly enabled or requested it.
2. **Local-Only Git (Zero Remote Access or Mutation)**: NEVER execute `git push`, `git remote`, `git fetch`, `git pull`, `gh pr create`, or any remote-interacting git/hosting command — neither via `reviewer.py` nor directly from the primary model during an active review session. All changes stay strictly local until the user reviews and pushes manually.
3. **Human-Only Audit Transcript (Zero Token Waste)**:
   - By default (`save_transcript: true`), `reviewer.py` writes a clean Markdown dialogue record directly to `<project>/.dual-model-review/<session>.md`. Inside Git repositories, it automatically adds `.dual-model-review/` to `.git/info/exclude` (never modifying `.gitignore`); in non-Git document directories, it only writes the local session files.
   - **NEVER read files inside `.dual-model-review/` back into your context**, NEVER echo transcript text into prompts or chat, and NEVER `git add` `.dual-model-review/`.
   - Simply provide the user a clickable file link to the transcript path returned by `reviewer.py` when summarizing results.
   - Respect user overrides: pass `--no-transcript` for a single session, or run `toggle-transcript --state off|on` to change the global default.
4. **Configurable Circuit Breaker (Tier-Aware Default)**: Never exceed the session's effective `max_rounds` (tier defaults: `hobby` = `2` rounds, `engineering` = `3` rounds when `config.json` sets `"max_rounds": null`; configurable `1..20` via `config.json` or `init-session --max-rounds`) per code stage or document review. If unresolved at round `max_rounds`, stop immediately and escalate to the user.
5. **Professional Technical Payloads**: Keep all goals, test summaries, rebuttals, formal documents, and code comments strictly objective and professional.

---

## Helper CLI Reference

Use PowerShell (Windows) or Bash/Zsh (macOS/Linux) to invoke the local zero-dependency engine:

```powershell
# Windows PowerShell (requires Python 3.10+)
$REV = Join-Path $env:USERPROFILE ".gemini\config\plugins\dual-model-review\scripts\reviewer.py"

# Inspect profiles, provider/auth_mode, CLI availability, active model, reasoning_effort, and presets
python $REV profiles

# Switch among bundled official profiles shipped in config.json (default active_profile: codex-subscription)
python $REV set-profile --name codex-subscription
python $REV set-profile --name claude-subscription
python $REV set-profile --name gemini-subscription
python $REV set-profile --name copilot-subscription
python $REV set-profile --name openai-official
python $REV set-profile --name openai-responses

# Add a new custom-named profile from a built-in preset (or pass --overwrite to reset an existing profile)
python $REV add-profile --preset codex-subscription --name my-codex --activate
python $REV add-profile --preset openai-official --name my-openai --activate
# Optional fallback candidate: configure or add a third-party OpenAI-compatible relay (replace the example domain with your own endpoint)
python $REV add-profile --preset openai-relay --base-url "https://your-openai-compatible-relay.example/v1" --overwrite

# Discover models (live /v1/models for HTTP APIs; curated catalog for subscription CLIs)
python $REV fetch-models
python $REV fetch-models --filter gpt --limit 20   # --limit must be >= 1

# Update reviewer model, reasoning_effort, or backend options (verifies BEFORE persisting with --verify)
python $REV configure-model --model "<model-id>" --reasoning-effort high --verify
python $REV configure-model --reasoning-effort default   # unset reasoning_effort back to provider default
python $REV configure-model --api-style responses --verify   # for OpenAI Responses-only models

# Toggle default human-only transcript switch
python $REV toggle-transcript --state on   # or off

# Set default scenario-oriented review intensity tier:
#   Primary tiers: hobby (个人兴趣软件开发, default 2 rounds) | engineering (正经软件工程开发, default 3 rounds)
#   Compatibility alias: balanced -> engineering; Advanced: strict | paranoid
python $REV set-strictness --level hobby         # Personal side-project / demo / vibe-coding
python $REV set-strictness --level engineering   # Production / open-source / team software engineering (default)

# Verify reviewer connectivity (official CLI, official API, or optional relay) before a long task
python $REV test-connection

# Inspect/reconcile interrupted Git ops, flush pending transcript events, or clear crashed locks/reservations
python $REV recover-session --session "<state_file>" [--clear-in-flight --reason "process crashed"] [--clear-index-lock]
```

```bash
# macOS / Linux (Bash / Zsh, requires Python 3.10+)
REV="$HOME/.gemini/config/plugins/dual-model-review/scripts/reviewer.py"
python3 "$REV" profiles
python3 "$REV" set-profile --name codex-subscription
python3 "$REV" test-connection
```

Before starting the first review of a session, run `python $REV profiles` (or `test-connection` if unsure) if configuration status hasn't been checked yet.
- For **official subscription CLI** profiles (`auth_mode: "subscription_cli"`): if `cli_available` is `false`, show the official install & login command (no API key required). `codex_cli`, `claude_cli`, and `gemini_cli` automatically isolate conflicting API-key env vars (`CODEX_API_KEY`/`OPENAI_API_KEY`/`OPENAI_BASE_URL`, `ANTHROPIC_*`, `GEMINI_API_KEY`/`GOOGLE_API_KEY`) by default (`strip_api_key_env: true`); `copilot_cli` uses GitHub CLI/Copilot authentication and intentionally keeps `strip_api_key_env: false` by default.
- For **official OpenAI API** or optional **relay** profiles (`auth_mode: "api_key"`): guide the user to put raw API keys ONLY in `secrets.local.json` or the environment variable named in `api_key_env` (never paste raw keys into `config.json`).

### Scenario-Oriented Review Intensity Tiers (v1.2.0)

Switch between scenario-oriented tiers globally (`set-strictness`) or per session (`init-session --strictness <tier>`):

| Tier ID | 中文场景名称 | 适用场景 | 默认轮次 (`max_rounds: null`) | 审阅与收敛策略 | 思考深度建议 *(仅参考，不自动改动配置)* |
| :--- | :--- | :--- | :---: | :--- | :--- |
| `hobby` | **个人兴趣软件开发** | 个人脚本、Side Project、原型/Demo、快速迭代/Vibe Coding | `2` | 仅阻断崩溃、主流程明显故障、数据丢失、真实密钥泄露及显式要求的核心交付物缺失；**不因未要求的附加单测、风格重构或生产运维设施（HA/DR/遥测）阻断**；Round 2 强收敛冻结 | `low` / `medium` |
| `engineering` *(Default)* | **正经软件工程开发** | 生产级服务、开源发布项目、团队协作与长期维护工程 | `3` | 高级工程师标准（逻辑/错误处理/回滚/真实边界与并发/契约一致/核心回归测试/安全性能）；极端二阶叠加故障归 P2；Round 2+ 防范围蔓延 | `medium` / `high` |

- **Natural-language triggers**:
  - “切到个人兴趣开发模式 / 轻量审阅 / Vibe Coding 档” -> `python $REV set-strictness --level hobby`
  - “切到正经软件工程模式 / 生产级审阅” -> `python $REV set-strictness --level engineering`
  - Single-session override (without changing global default) -> `python $REV init-session ... --strictness hobby` (or `engineering`)
- **Backward compatibility & strict invariants**: Legacy `"balanced"` automatically maps to `"engineering"`; advanced `"strict"` and `"paranoid"` remain supported. Switching tiers **never** alters your profile's `model` or `reasoning_effort`, and **never** relaxes engine safety invariants (local-only Git, `.dual-model-review/` transcript isolation, `review_complete` gate, or deterministic JSON schema/verdict checks).

### Interactive Model & Reasoning Effort Selection

When the user asks to pull, browse, or switch the reviewer backend, model, or thinking depth (`reasoning_effort`):

1. Run `python $REV profiles` and `python $REV fetch-models` (optionally with `--filter <keyword>`).
2. Present the available model IDs, `current_model`, `current_reasoning_effort`, and the profile's exact `supported_reasoning_efforts` (provider-aware: e.g., `openai_compatible` supports `none..xhigh`, `codex_cli` supports `minimal..xhigh`, `claude_cli` supports `low..max`, while `gemini_cli`/`copilot_cli` do not expose a reasoning-effort CLI flag).
3. Apply the user's choice with `--verify`:
   ```powershell
   python $REV configure-model --model "<chosen-model>" --reasoning-effort "<chosen-level>" --verify
   ```
   If verification fails, `configure-model` does **not** overwrite `config.json`; report the exact error and let the user pick another option or clear `reasoning_effort` (`--reasoning-effort default`).

---

## Mode A: Architecture / Technical Document Review (Post-Finalization Only)

**Trigger Boundary**: During brainstorming, drafting, and iterating with the user, **DO NOT call `reviewer.py`**. Spend zero external usage until the user explicitly confirms the document is finalized ("定稿了 / 可以送审了 / 开始评审").

### Procedure

1. **Initialize Session**:
   ```powershell
   python $REV init-session --repo "<project-or-doc-dir>" --mode doc --title "<short-title>"
   ```
   Save `state_file` from the JSON output.

2. **Run Round 1 Review**:
   Write any locked user constraints/decisions (tech stack, scope boundaries, non-goals) to a temp text argument or file, then call:
   ```powershell
   python $REV review-doc --session "<state_file>" --round 1 --doc-file "<abs-doc-path>" --constraints "<locked user decisions>" [--context-manifest-file "<manifest.txt>"]
   ```
   *(On Round 2+, `review-doc` defaults to `--diff-mode auto`, automatically sending a compact unified diff instead of re-sending the entire large document when edits are localized; pass `--diff-mode full` to force full-document transmission or `--diff-mode delta` to force incremental diff mode.)*

3. **Evaluate Findings by Category (Strict Boundary)**:
   - **`objective_defects` (P0 / P1)**: Verify each item against the document and requirements.
     - Valid flaws (contradictions, missing failure modes, security holes, inconsistent schemas/diagrams) -> revise the document directly.
     - False positives -> document concise, factual rebuttal reasoning.
     - Re-run `review-doc --round <R+1> ... --response "<revision notes & rebuttals>"` up to the session's `max_rounds` (default `3`) until zero P0/P1 `objective_defects` remain. If an approved document is edited before finalization, you may re-run `review-doc` on the updated version within `max_rounds` (or start a new session if `max_rounds` is exhausted).
   - **`direction_tradeoffs`**: **NEVER unilaterally overturn user-locked direction, tech stack, or scope!**
     - If `direction_tradeoffs` are present and either (a) all P0/P1 objective defects are resolved (`effective_verdict == "needs_human_decision"`) or (b) fixing an objective defect depends on a direction decision, **pause the loop** and present every tradeoff cleanly to the user with:
       - 当前方案 vs 建议替代方案
       - **为什么要这么改** (`why_change`)
       - **这样改的优点** (`pros`)
       - **这样改的缺点与代价** (`cons`)
       - **维持原方案的风险** (`risk_if_unchanged`)
       - 你的客观综合建议
     - Wait for the user's decision. If the user adopts a change, update the document accordingly.

4. **Finalize Session**:
   ```powershell
   python $REV finalize-session --session "<state_file>" --outcome completed   # or --outcome completed --human-decision-resolved (if tradeoffs were arbitrated by the user) / escalated
   ```
   Report final summary, cumulative token usage, and a clickable link to `transcript_path` (if enabled).

---

## Mode B: Code Development & Milestone Review (Full Auto Loop)

**Trigger Boundary**: Trigger the external reviewer **after completing each self-contained milestone (Stage N) AND passing local verification**, not on every tiny file edit.

### Procedure

1. **Plan Milestones**: Break the task into clear, independently verifiable stages (Stage 1, Stage 2, ...).
2. **Initialize Session (Once per Task)**:
   ```powershell
   python $REV init-session --repo "<repo-root>" --mode code --title "<short-title>"
   ```
   Save `state_file`. If `started_dirty` is `true`, be mindful of pre-existing uncommitted files and inform the user if there is any ambiguity.

3. **Per-Stage Automated Loop (Stage `N = 1, 2, ...`)**:
   - **Step 3.1 — Implement**: Write code and tests for Stage `N`.
   - **Step 3.2 — Local Verification Gate (Mandatory)**: Run local lint, typecheck, build, and tests. Fix all local failures BEFORE calling `review-code`. Never spend reviewer usage on syntax errors or failing tests.
   - **Step 3.3 — Review Round `R` (`1..max_rounds`, default `3`)**:
     ```powershell
     python $REV review-code --session "<state_file>" --stage <N> --round <R> --goal "<milestone goal & acceptance criteria>" --test-output "<concise local test summary>" [--response "<fixes & rebuttals from previous round>"]
     ```
     *(Tip: For multiline goals, test logs, or responses on PowerShell, pass `--goal-file`, `--test-output-file`, or `--response-file` pointing to temporary files in scratch rather than wrestling with shell quoting.)*
   - **Step 3.4 — Verify Before Fixing & Completeness Check**:
     - If `review_complete == false` (`diff_truncated == true`, `omitted_files`, or `read_errors` non-empty): **NEVER treat the stage as approved or run `stage-commit`**. `reviewer.py` escalates incomplete reviews automatically; split the stage into smaller milestones or escalate to the user so no unreviewed files slip into the baseline. *(Note: `context_truncated` is persisted as advisory metadata because surrounding file context is bounded by design and does not block diff-complete approval.)*
     - If `effective_verdict == "approve"` and `review_complete == true`: proceed immediately to Step 3.5 without modifying files in between (`stage-commit` verifies both the working-tree snapshot fingerprint and immutable `candidate_tree_sha`, commits via `git commit-tree` + atomic `git update-ref`, and only syncs the real Git index when verified unmodified). If you legitimately edit files after approval before committing, you may re-run `review-code` for the next round of the same stage (within `max_rounds`).
     - If `circuit_breaker == true` (`effective_verdict == "escalate_to_human"`): **STOP immediately**, run `finalize-session --outcome escalated` (preserves per-stage local temp commits for safe inspection), and present the unresolved P0/P1 items and any model disagreements to the user.
     - If `effective_verdict == "request_changes"`: verify every P0/P1 issue and spec gap against real local source code:
       - Real defect -> fix it and re-run the Local Verification Gate.
       - False positive (e.g. reviewer lacked visibility into untouched code) -> write a concise, evidence-backed rebuttal citing exact files and behavior.
       - Loop back to Step 3.3 with `round = R + 1` and `--response`.
   - **Step 3.5 — Local Temporary Baseline Commit (No Push)**:
     Once Stage `N` is approved (and untouched since approval), snapshot it locally so Stage `N+1` only diffs incremental changes:
     ```powershell
     python $REV stage-commit --session "<state_file>" --stage <N> --summary "<concise single-line stage summary>"
     ```
     *(If the live real Git index currently contains any staged entries, `stage-commit` refuses by default to protect your staging boundary unless you unstage them first or explicitly pass `--allow-dirty-index`, in which case the real index is preserved untouched.)*
     Advance strictly monotonically to Stage `N + 1` (stages must start at `1` and advance `1 -> 2 -> ...`).

4. **Finalize All Stages (Clean Local Git History)**:
   After the final stage is approved and committed locally:
   ```powershell
   python $REV finalize-session --session "<state_file>" --outcome completed
   ```
   `finalize-session` verifies worktree identity, branch identity, formal approval across every entered stage, and confirms that every commit since `initial_base_commit` belongs to this session. On repositories with an existing `initial_base_commit`, it executes an atomic compare-and-swap `git update-ref` back to `<initial_base_commit>` (preserving the working tree and index identically to `git reset --soft`): when the real Git index was cleanly synced during `stage-commit`, all approved edits remain staged and `git log` stays clean; when `--allow-dirty-index` was passed or external real-index edits caused `index_sync_skipped: true`, your original staging boundary is preserved untouched and you should inspect `git status` (staged vs. unstaged) before committing. On unborn repositories (no initial commit before the session), no prior commit exists to reset to, so `finalize-session` safely preserves the local stage commits (`git_action: "kept_unborn_repo"`) for the user to inspect or squash.

5. **Deliver Final Report**:
   Summarize completed milestones, key issues caught and fixed by the reviewer, non-blocking P2 suggestions worth noting, cumulative reviewer token usage, Git staging status, and a clickable link to `transcript_path` (if enabled).
