---
name: gemini-offload
description: >-
  Orchestrates parallel Gemini subagents across multiple Free Tier API keys via the gemini-offload-mcp MCP server (or CLI) for deep research, parallel batch generation, PDF/image/log extraction, cross-model adversarial review, public web search, and headless Playwright frontend auditing while saving primary-agent tokens. Use proactively whenever a task needs heavy generation, bulk processing, independent review, or UI inspection.
user-invocable: true
---

# `gemini-offload` — Multi-Key Gemini Delegation Workflow

Offload token-heavy reading, batch drafting, cross-model QA, and frontend UI auditing to the **`gemini-offload` MCP server** (`gemini-offload-mcp` / `gemini-offload`), keeping the primary coding agent focused on architecture, local deterministic verification, and surgical edits.

## 1. When to Delegate (and When Not To)

- **Delegate via `gemini-offload` MCP when:**
  - Researching documentation/APIs (`gemini_offload_web_search` at 0 Gemini tokens, or `gemini_offload_run` with `urls` / `web_search=true`).
  - Producing structured JSON, curriculum/lessons, datasets, docs, or multi-module drafts concurrently across N configured API keys (`gemini_offload_batch` with `out_path` + `resume=true`, prioritized newest-first).
  - Reading PDFs, screenshots, diagrams, audio, or huge logs (`files` via Gemini Files API / inline parts).
  - Running skeptical cross-model audits (`gemini_offload_review` with `exclude_model` != author model).
  - Inspecting frontend layout, mobile overflow, console errors, network `4xx`/`5xx`, or broken images (`gemini_offload_inspect_web`).
  - Producing an image: cheap FLUX drafts plus a gallery first, then a single paid `agy` render of the chosen one (`gemini_offload_image_draft` / `image_render`).
- **Do NOT delegate when:**
  - Performing a trivial single-file edit or small targeted code lookup (< ~3,000 tokens).
  - Input contains confidential third-party PII or credentials (secret attachments are blocked automatically; Free Tier keys send data to Google APIs).
  - Work directly requires local shell/DB/git operations.

## 2. Step 0: Check Quota and Pick the Right Tier

Call `gemini_offload_quota_status` (`include_slots=false` by default to keep payloads tiny):

- **`strong` (~45 real calls/day per Free Tier project key):** reserve for deep architecture, hard reasoning, and critical adversarial reviews. Set `allow_lite_fallback: true` unless strict `strong` quality is required.
- **`lite` (~1,000 calls/day per Free Tier key across 2 models):** default choice for large parallel batches, PDF/log extraction, surgical `refiner` patches, `url_context`, and Playwright `gemini_offload_inspect_web` vision audits.
- **Hot-reloaded N-key rotation:** keys added to `.env` (`GEMINI_API_KEY_1..N`, `GEMINI_API_KEY_<NAME>`, or `GEMINI_API_KEYS`) are picked up automatically without restarting MCP and prioritized **newest-first**.
- **Local deterministic layer (`0` tokens):** run regex/lint/invariant checks, deduplication, and option shuffling locally instead of spending model calls.

## 3. Core MCP Workflow (Maximum Token Savings)

1. **Research & Architect (`researcher` -> `architect`):**
   - Run 1–2 parallel `researcher` calls writing to disk (`out_path`) and pass concise specs downstream.
2. **Parallel Batch Production (`gemini_offload_batch`):**
   - Provide per-task `out_path` and `resume: true` so interrupted runs resume cleanly and the primary agent only receives compact metadata + previews (file handoff).
3. **Cross-Model Review (`gemini_offload_review`):**
   - Pass `exclude_model` matching the writer model and always provide `out_json` to keep `relatorio` off the prompt while reading only `contagem_severidade` and `achados_criticos_altos`.
4. **Frontend Visual & Runtime Audit (`gemini_offload_inspect_web`):**
   - Uses headless Chromium (Desktop `1440x900` + Mobile `390x844`) locally (`0` tokens) and sends screenshots + DOM/console/network telemetry to Gemini `lite` (`tier: "lite"`).
   - Inspect only `veredito`, `telemetry_summary`, and `achados_criticos_altos`, then fix code directly.
5. **Image Generation (`gemini_offload_image_*`):**
   - `gemini_offload_image_draft` first: it plans the brief and (only if the brief is specific enough) spends cheap FLUX drafts on Cloudflare, not Antigravity quota. This costs nothing on the paid side: use it liberally instead of guessing prompts.
   - Show `gallery_path` to the human. They choose and copy a decision JSON (`{"keep":7}` / `{"agy":12,"correction":"..."}`).
   - `gemini_offload_image_render` with that decision. `keep` is free; `agy` is paid and can return `gerado_e_pausado` — when it does, **stop and report** the pause, then only call `gemini_offload_image_resume(confirm=true)` after the human explicitly approves more quota. Never auto-resume.
   - Check `gemini_offload_image_quota` before promising many paid images; when `bucket.ok` is false the pipeline fails closed and refuses to spend unmeasured quota.

For the built-in roles table, manifest examples, and Free Tier pitfalls, see [patterns-and-pitfalls.md](./references/patterns-and-pitfalls.md).
