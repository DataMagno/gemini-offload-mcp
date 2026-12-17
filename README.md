# gemini-offload-mcp

**Offload token-heavy research, parallel batch generation, cross-model QA, and Playwright visual web auditing from your primary coding agent to parallel Gemini Free Tier workers — over MCP.**

[🇧🇷 Ler em Português](README.pt-BR.md)

[![License: MIT](https://img.shields.io/badge/License-MIT-blue.svg)](LICENSE)
[![Python 3.11+](https://img.shields.io/badge/Python-3.11%2B-3776AB.svg)](pyproject.toml)
[![MCP Server](https://img.shields.io/badge/MCP-Stdio%20Server-10B981.svg)](src/gemini_offload/mcp_server.py)

---

## Why gemini-offload-mcp?

Primary coding agents (Antigravity, Claude Code, Cursor, Codex) excel at architecture, code navigation, tool execution, and precise refactoring — but their frontier context and rate limits are expensive. Using your primary agent to read huge PDFs, draft 20 curriculum modules, look directly at dozens of screenshots, or run multi-lens reviews burns quota fast.

**gemini-offload-mcp** wraps the `google-genai` SDK behind a lightweight **MCP server** (plus a matching CLI and companion Agent Skill) that:

- **Distributes parallel workers across unlimited API keys** (`GEMINI_API_KEY_1..N`, `GEMINI_API_KEY_<NAME>`, or `GEMINI_API_KEYS` from separate Google AI Studio projects) with live zero-restart `.env` hot-reload, newest-first key prioritization (`GEMINI_OFFLOAD_KEY_ORDER=newest_first`), per-key dedicated routers, thread locks, and advisory file locks (`quota_state.json`).
- **Uses file-based handoff by default:** workers save drafts, datasets, screenshots, and full audit JSONs directly to disk (`out_path` / `out_json`) and return only compact summaries + `critico`/`alto` findings to the primary agent.
- **Prevents Free Tier breakage automatically:** sanitizes unsupported JSON Schema constraints that cause `HTTP 400`, isolates per-key Gemini Files API uploads (`46h` TTL cache), guards `quota_state.json` against native `google_search` `429` exhaustion, and protects credentials & cloud metadata targets.
- **Audits frontend apps without bloating vision tokens:** runs headless Playwright (`desktop` + `mobile`) locally for `0` LLM tokens, detects real mobile horizontal overflow using `documentElement.clientWidth`, captures console/HTTP/image failures, and optionally lets Gemini `lite` vision analyze the screenshots into a compact JSON verdict.

---

## Architecture

```mermaid
flowchart LR
    Agent["Primary Coding Agent (Antigravity / Claude / Codex)"]
    MCP["gemini-offload-mcp MCP Server (stdio) + CLI"]
    Quota["QuotaManager & FilesCache (file lock + Pacific midnight reset)"]
    K1["Worker Lane Key 1 (Project A Free Tier)"]
    K2["Worker Lane Key 2 (Project B Free Tier)"]
    Web["Local Tools: Public Search APIs + Headless Playwright"]
    Disk["File Handoff (out_path / audit.json / screenshots)"]

    Agent -->|"Compact tool calls"| MCP
    MCP --> Quota
    Quota --> K1
    Quota --> K2
    MCP --> Web
    K1 --> Disk
    K2 --> Disk
    Web --> Disk
    Disk -->|"Small summary + critical/high findings"| Agent
```

---

## Quickstart (MCP-First)

### 1. Clone and install

```bash
git clone https://github.com/DataMagno/gemini-offload-mcp.git
cd gemini-offload-mcp
python3 -m venv .venv
.venv/bin/pip install -e .
```

To also enable headless Playwright frontend auditing (`gemini_offload_inspect_web` / `gemini-offload web-audit`):

```bash
.venv/bin/pip install -e ".[web]"
.venv/bin/playwright install chromium-headless-shell
```

### 2. Configure as many Gemini project keys as you want

> [!IMPORTANT]
> To **scale** your daily Gemini Free Tier quota linearly, create keys (`GEMINI_API_KEY_1`, `GEMINI_API_KEY_2`, `GEMINI_API_KEY_3`, ..., `GEMINI_API_KEY_<NAME>`, or comma-separated `GEMINI_API_KEYS`) in **separate Google Cloud / Google AI Studio projects** (quota is enforced per project). Newly added keys are automatically hot-reloaded without restarting MCP and prioritized **newest-first** in rotation (`GEMINI_OFFLOAD_KEY_ORDER=newest_first` by default, or `oldest_first` if preferred).

Save your keys to `~/.config/gemini-offload/.env` (recommended with `chmod 600` so they stay outside project folders) or `./.env`:

```bash
mkdir -p ~/.config/gemini-offload
cp .env.example ~/.config/gemini-offload/.env
chmod 600 ~/.config/gemini-offload/.env
# Edit ~/.config/gemini-offload/.env and add GEMINI_API_KEY_1, GEMINI_API_KEY_2, GEMINI_API_KEY_3, ...
```

Verify active keys and parallel distribution immediately:

```bash
.venv/bin/gemini-offload quota
.venv/bin/gemini-offload list-models
.venv/bin/gemini-offload smoke-test --tier lite --parallel
```

### 3. Register the MCP server (and optional Skill)

Add `"gemini-offload"` to your MCP host config (for example `~/.gemini/config/mcp_config.json`, Claude Code, or Cursor — see [examples/mcp_config.example.json](examples/mcp_config.example.json)):

```json
{
  "mcpServers": {
    "gemini-offload": {
      "command": "/ABSOLUTE/PATH/TO/gemini-offload-mcp/.venv/bin/python",
      "args": ["-m", "gemini_offload.mcp_server"],
      "env": {
        "GEMINI_OFFLOAD_ENV_FILE": "/home/YOUR_USER/.config/gemini-offload/.env"
      }
    }
  }
}
```

Reload/restart your MCP host so it runs `list_tools()`. Whenever you add, replace, or remove keys in `.env`, gemini-offload-mcp detects changes (`mtime_ns` + file size), reconciles `os.environ` and `quota_state.json` (by `key_hash`), and rotates across your newest keys automatically without restarting the MCP server.

To teach your agent *when* and *how* to orchestrate gemini-offload-mcp cleanly, install the companion skill:

```bash
# Global skill for Antigravity-compatible agents:
mkdir -p ~/.gemini/config/skills/gemini-offload
cp -r skills/gemini-offload/* ~/.gemini/config/skills/gemini-offload/
```

---

## MCP Tools Reference

| MCP Tool | Purpose | Token-Saving Behavior |
| --- | --- | --- |
| `gemini_offload_quota_status` | Daily quota balance (`America/Los_Angeles`) & tier guidance | Hides verbose `slots` array by default (`include_slots=False`, returning `slots_count` instead — ~90% smaller payload) |
| `gemini_offload_list_models` | Checks active `strong` and `lite` models on Gemini API | Returns pool availability matrix |
| `gemini_offload_list_roles` | Lists the 9 built-in specialized roles + aliases | Useful once per session if role names aren't cached |
| `gemini_offload_run` | Single subagent with role, files, `urls`, `web_search`, and sanitized JSON schema | When `out_path` is set, writes file atomically and omits full text from return (`preview` + token counts only) |
| `gemini_offload_batch` | Concurrent fan-out across all N configured keys (ranked newest/freshest first) with `common_files`, `urls`, `web_search`, and per-task specs | Skips valid existing `out_path` targets when `resume=True`; returns compact per-task status summary |
| `gemini_offload_review` | Cross-model `adversarial`, `blind`, `editorial`, or `security` review | Enforces `exclude_model`, writes full JSON to `out_json`, returns only severity counts and `critico`/`alto` findings |
| `gemini_offload_web_search` | Concurrent public JSON search (MDN, Wikipedia EN/PT, DuckDuckGo, StackOverflow, GitHub, optional Brave) | Uses **0 Gemini tokens**; deduplicates and interleaves results across sources |
| `gemini_offload_inspect_web` | Headless Playwright screenshots (`desktop` + `mobile`) + DOM/console/network telemetry + optional Gemini vision report | Collects DOM telemetry at **0 LLM tokens**; analyzes on `lite` by default and writes full `audit.json` + PNGs to `out_dir` |
| `gemini_offload_image_draft` | Plans the brief with Gemini `lite` and generates cheap FLUX-1-schnell drafts plus a self-contained `gallery.html` | **0 Antigravity quota**: drafting runs on Cloudflare Workers AI; a vague brief returns `ready=false` with questions and generates nothing |
| `gemini_offload_image_render` | Applies the gallery decision: `keep` copies a draft for free, `agy` renders the pick with the Antigravity CLI | Measures the real `agy` bucket before/after and pauses when the accumulated block crosses 5% |
| `gemini_offload_image_quota` | Image budget: bucket remaining, block used, paused state, next checkpoint, daily counters | Read-only for the gate: it only runs `agy usage --json`, never a paid render |
| `gemini_offload_image_resume` | Releases the next 5% block after an explicit `confirm=true` | Re-reads the bucket and refuses when it is below the safety floor |

---

## Image Generation (`draft → pick → render`)

Two cost tiers keep expensive generation for the image a person actually picked:

1. **`gemini_offload_image_draft`** — a `lite` Gemini planner turns the brief into a structured plan with N genuinely distinct prompt variations (composition, palette, lighting, angle, lens). Each one becomes a cheap FLUX-1-schnell draft on Cloudflare Workers AI, saved under `<cache_dir>/images/<batch>/drafts/`, together with a single self-contained `gallery.html` (images inlined as base64).
2. **Pick in the gallery** — the buttons copy a JSON decision to the clipboard: `{"keep":7}`, `{"agy":12}`, or `{"agy":12,"correction":"..."}`. No server, no port, no auth.
3. **`gemini_offload_image_render`** — `keep` copies that draft to `final/` (zero cost); `agy` calls the Antigravity CLI on the chosen draft, measures the real account bucket drop via `agy usage --json`, and reviews the result with Gemini vision (deformed hands, invented text, watermark, border, crop, fidelity to the brief). A rejection gets at most one retry, which also pays quota.

**The 5% rule.** Every paid render is bracketed by two reads of the `gemini-weekly` bucket. The accumulated drop is a block; when it reaches `GEMINI_OFFLOAD_IMAGE_BLOCK_FRACTION` (5% by default) the pipeline returns `gerado_e_pausado`, fires the optional `GEMINI_OFFLOAD_IMAGE_NOTIFY_CMD` hook, and refuses further paid renders until `gemini_offload_image_resume(confirm=true)` releases the next block. The whole paid render (gate → spawn → measure → commit) holds an exclusive file lock, so two MCP sessions or a concurrent CLI can never spend the same block twice.

> FLUX-1-schnell accepts only `prompt` and `steps` — no width/height. Drafts are square and exist to choose composition; the requested aspect ratio is applied in the `agy` render. `keep` therefore returns the square draft.

Configuration (all optional):

| Env | Default | Purpose |
| --- | --- | --- |
| `CLOUDFLARE_ACCOUNT_ID`, `CLOUDFLARE_API_TOKEN` | — | Enable cheap drafts (without them, only `agy` renders work) |
| `GEMINI_OFFLOAD_AGY_BIN` | `agy` (from `PATH`) | Antigravity CLI binary |
| `GEMINI_OFFLOAD_IMAGE_DIR` | `<cache_dir>/images` | Where batches, drafts, finals, and the ledger live |
| `GEMINI_OFFLOAD_IMAGE_DRAFT_COUNT` | `20` (clamped 6–24) | Drafts per batch |
| `GEMINI_OFFLOAD_IMAGE_BLOCK_FRACTION` | `0.05` | Block size before pausing |
| `GEMINI_OFFLOAD_IMAGE_MIN_REMAINING` | `0.02` | Safety floor: refuse to start below it |
| `GEMINI_OFFLOAD_IMAGE_BUCKET` | `gemini-weekly` | Which `agy usage` bucket counts |
| `GEMINI_OFFLOAD_IMAGE_TIMEOUT_SEC` | `300` | Hard timeout for one `agy` render |
| `GEMINI_OFFLOAD_IMAGE_REVIEW` | `true` | Gemini vision review after each paid render |
| `GEMINI_OFFLOAD_IMAGE_MAX_RETRIES` | `1` | Extra paid attempts after a rejected review |
| `GEMINI_OFFLOAD_IMAGE_NOTIFY_CMD` | — | Hook run when the pipeline pauses (payload on stdin) |
| `GEMINI_OFFLOAD_FLUX_MODEL` | `@cf/black-forest-labs/flux-1-schnell` | Draft model |
| `GEMINI_OFFLOAD_FLUX_STEPS` | `4` (max 8) | Diffusion steps |

---

## Built-in Roles (Canonical + Portuguese Aliases)

Pass either English names or Portuguese aliases to `role`:

| Canonical | Alias | Default Temp | Best Suited For |
| --- | --- | --- | --- |
| `researcher` | `pesquisador` | `0.25` | Technical/methodology research separating facts from inferences |
| `architect` | `arquiteto` | `0.25` | System design, schemas, interfaces, batch task decomposition |
| `writer` | `escritor` | `0.35` | Long-form docs, curriculum, exercises, structured datasets |
| `reviewer` | `revisor` | `0.15` | Adversarial auditing with evidence and severity ratings |
| `validator` | `validador` | `0.10` | Blind solving and strict consistency checks |
| `refiner` | `refinador` | `0.20` | Surgical fixes and minimal patches for flagged defects |
| `coder` | `codigo` | `0.20` | Code generation/analysis, edge cases, unit tests |
| `extractor` | `extrator` | `0.10` | Faithful extraction from PDFs, images, logs, and URLs |
| `free` | `livre` | `0.30` | Neutral agent controlled by your custom `system_instruction` |

---

## Frontend Auditing with Playwright (`gemini_offload_inspect_web`)

Frontend bugs often cost primary agents huge amounts of vision tokens when loading multiple large screenshots directly into context. `gemini_offload_inspect_web` shifts that work to a hybrid flow:

1. **Zero-token Playwright capture:** renders the target URL (including local dev servers like `http://localhost:5173`) in `desktop` (`1440×900`) and `mobile` (`390×844`) contexts, runs optional scripted actions (clicking tabs, filling QA login forms with `"secret": true`), and captures:
   - True mobile horizontal overflow via `document.documentElement.clientWidth` vs `scrollWidth` (avoiding headless Chromium's zoomed `window.innerWidth` blind spot),
   - Broken images (`complete && naturalWidth === 0`) and missing `alt` counts,
   - Unlabeled interactive controls (`button`, `a[href]`, `input`, `select`, `textarea`),
   - Browser `console` errors, uncaught `pageerror` exceptions, failed requests, and HTTP `>= 400` responses,
   - Viewport and clipped full-page PNG screenshots + `telemetry.json`.
2. **Low-cost multimodal vision verdict:** passes the PNGs + compact telemetry to Gemini (`tier="lite"` by default) structured against `WebAuditReport`, saving `audit.json` and returning only `veredito`, `telemetry_summary`, and `achados_criticos_altos`.

Pass `analyze_with_gemini=False` (or `--no-gemini`) when you only want deterministic Playwright telemetry and screenshots at **0** Gemini API calls.

---

## CLI Usage

Every MCP capability also has an equivalent terminal command (`gemini-offload --help`):

```bash
# Compact daily quota check (add --slots for full per-model breakdown)
gemini-offload quota

# Zero-token public web documentation search
gemini-offload web-search --query "CSS flexbox gap" --max-results 6

# Single agent using remote url_context + file handoff
gemini-offload run --tier lite --urls https://www.python.org/ --out summary.md --prompt "Summarize this page."

# Parallel batch across both API keys with automatic resume
gemini-offload batch --manifest examples/batch-manifest.example.json

# Cross-model adversarial audit excluding the writer model
gemini-offload review --artifact out/module-01.json --mode adversarial --exclude-model gemini-4-hydrogen --out scratch/review.json

# Headless Playwright + Gemini vision frontend audit
gemini-offload web-audit --url http://127.0.0.1:5173 --actions-file examples/playwright-actions.example.json --tier lite

# Image pipeline: cheap drafts, pick in the gallery, one paid render
gemini-offload image draft --brief "a hooded traveler on a cliff at dusk, painterly" --aspect 3:4 --count 20
gemini-offload image render --decision '{"agy":12,"correction":"warmer sunset light"}'
gemini-offload image quota
gemini-offload image resume --confirm
```

> [!NOTE]
> Model names shown above (such as `gemini-4-hydrogen`) are illustrative defaults from `GEMINI_OFFLOAD_STRONG_MODELS` / `GEMINI_OFFLOAD_LITE_MODELS` and can be customized via `.env`.

---

## Local OpenCode Gateway (Neon Router)

`gemini-offload gateway` exposes an OpenAI-compatible local endpoint that rotates multiple OpenUI (Thesys) API keys alongside the existing Gemini key pool:

```bash
gemini-offload gateway --host 127.0.0.1 --port 8787
# check configuration without starting the server
gemini-offload gateway --check
```

OpenUI keys use the same `~/.config/gemini-offload/.env` file (`OPENUI_API_KEY_1`, `OPENUI_API_KEY_2`, `OPENUI_API_KEY_<NAME>` or `OPENUI_API_KEYS=...`). Daily usage/cooldown state is stored separately in `~/.cache/gemini-offload/openui_state.json`, and the gateway hot-reloads `.env` changes. Free-quota `429` responses (`promotion_blocked`: daily free-model requests or monthly free-model usage) disable only that key until its reported reset (`00:00 UTC` or the monthly reset date), instead of retrying every 60 s; `/health` exposes each key's `quota_left_sec` and `quota_reset_at`.

The router exposes **free OpenUI models only**: paid models are rejected with HTTP 400. Endpoints: `GET /health`, `GET /v1/models`, `POST /v1/chat/completions` (streaming and non-streaming).

Register it in OpenCode using the provider id **`neon-router`** (do not use `neon`: that id collides with a `models.dev` catalog provider and leaks unrelated paid models into the picker). See [examples/opencode/opencode.provider.example.json](examples/opencode/opencode.provider.example.json):

| Model ID | Backend |
| --- | --- |
| `neon-router/neon-orchestrator` | Neon free (`OPENUI_ROUTER_NEON_MODEL`) + internal `delegate_to_gemini` tool |
| `neon-router/carbon-orchestrator` | Carbon free (`OPENUI_ROUTER_CARBON_MODEL`) + internal `delegate_to_gemini` tool |
| `neon-router/hydrogen` | Gemini offload pool (strong) |
| `neon-router/flash` | Gemini offload pool (strong) |
| `neon-router/flash-lite` | Gemini offload pool (lite) |

The orchestrator models expose an internal `delegate_to_gemini` tool that runs parallel subtasks on the Gemini key pool (`strong` or `lite` tiers) while preserving native OpenCode tool calls. An optional OpenCode plugin that keeps the gateway running is in [examples/opencode/plugins/neon-router-autostart/index.ts](examples/opencode/plugins/neon-router-autostart/index.ts).

---

## Real-World Free Tier Findings Built Into gemini-offload-mcp

- **Nominal vs empirical `strong` budgets:** `GEMINI_OFFLOAD_STRONG_RPD=20` and `GEMINI_OFFLOAD_LITE_RPD=500` in [config.py](src/gemini_offload/config.py) are configurable nominal per-`(key, model)` slot caps tailored to Google AI Studio Free Tier projects. Empirically, Free Tier `strong` pools often hit daily `429` caps earlier — around **~90 combined calls/day** across 2 keys (~8–12/model/key) — whereas `lite` provides **~2,000 calls/day**. gemini-offload-mcp tracks real `429` cooldowns/exhaustion automatically and supports `allow_lite_fallback`.
- **JSON Schema `400 INVALID_ARGUMENT` prevention:** Gemini Developer API rejects JSON Schemas containing constraints such as `minItems`, `maxItems`, `minimum`, `maximum`, `minLength`, `maxLength`, `minProperties`, `maxProperties`, or `additionalProperties` when state complexity overflows. `sanitize_json_schema()` strips unsupported keywords while carefully preserving user field names inside `properties` and `$defs` (even if your schema defines fields named `default`, `pattern`, or `minimum`).
- **Web grounding realities:** Native `google_search` tool grounding currently returns `429 RESOURCE_EXHAUSTED` (quota `0`) on Free Tier keys, so gemini-offload-mcp intercepts `429` when `enable_google_search=True` without polluting normal slot quotas, while supporting native `url_context` for public URLs and local HTTP text fetch for loopback dev URLs.

---

## Security & Privacy

gemini-offload-mcp includes defensive guardrails documented in [SECURITY.md](SECURITY.md):

- **Credential attachment blocking:** refuses `.env`, `.env.*` (excluding templates), private keys (`.pem`, `.key`, `.p12`, `.pfx`, `id_rsa`, `id_ed25519`, etc.), `.git-credentials`, `.netrc`, `.npmrc`, `credentials.json`, `secrets.*`, `service-account*.json`, `.aws/credentials`, and `.kube/config` (checking both symlink names and resolved targets) *before* touching API clients or quota state.
- **SSRF & metadata blocking:** blocks non-HTTP(S) schemes and cloud metadata endpoints (`169.254.0.0/16`, `fe80::/10`, `fd00:ec2::254`, `metadata.google.internal`, decimal/octal/hex/IPv4-mapped encodings) with single-lookup pinned-IP HTTP/HTTPS connections and Playwright DNS-checked route guards across redirects and sub-requests, while intentionally permitting loopback dev servers (`localhost`, `127.0.0.1`, `::1`).
- **Secret masking in Playwright logs:** masks values in `telemetry.json` when `"secret": true` or when targeting password/token/secret selectors.

---

## Development & Tests

```bash
.venv/bin/pip install -e ".[dev,web]"
.venv/bin/playwright install chromium-headless-shell
.venv/bin/pytest -v tests
```

## Contributing

Contributions are welcome! Please review [CONTRIBUTING.md](CONTRIBUTING.md), [CODE_OF_CONDUCT.md](CODE_OF_CONDUCT.md), [SECURITY.md](SECURITY.md), and [CHANGELOG.md](CHANGELOG.md) before opening a pull request.

## License

[MIT](LICENSE)
