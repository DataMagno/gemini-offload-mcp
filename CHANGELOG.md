# Changelog

All notable changes to **gemini-offload-mcp** will be documented in this file.

The format is based on [Keep a Changelog](https://keepachangelog.com/en/1.1.0/),
and this project adheres to [Semantic Versioning](https://semver.org/spec/v2.0.0.html).

## [Unreleased]

### Added

- **Gemini Helium in the strong pool**: `gemini-helium` is now a default strong model, exposed through the Neon Router `helium` alias and the OpenCode provider example.
- **Image pipeline (draft → pick → render)**: `gemini_offload_image_draft`, `gemini_offload_image_render`, `gemini_offload_image_quota`, and `gemini_offload_image_resume` (plus `gemini-offload image draft|render|quota|resume`). A `lite` Gemini planner turns the brief into distinct variations, FLUX-1-schnell produces cheap square drafts with a self-contained `gallery.html`, and the picked draft is rendered with the Antigravity CLI (`agy`). Paid renders are bracketed by `agy usage --json` reads and pause every 5% of the account bucket, with a vision review, at most one paid retry, an exclusive render lock, orphan-render reconciliation, and a JSONL audit ledger. Drafts never consume the paid bucket.
- Unlimited `.env` key discovery (`GEMINI_API_KEY`, `GEMINI_API_KEY_1..N`, `GEMINI_API_KEY_<NAME>`, and `GEMINI_API_KEYS` / `GEMINI_OFFLOAD_API_KEYS`) preserving `.env` declaration order.
- Live zero-restart `.env` hot-reload reconciliation for key additions, secret replacements, and removals, plus hash-based quota migration (`key_hash` and persistent `key_registry`).
- Newest-first rotation priority (`GEMINI_OFFLOAD_KEY_ORDER=newest_first` by default, or `oldest_first`), RPM burst spill-over protection, dynamic newest-first batch worker ranking, and N-key scaled `free_tier_guidance`.
- **OpenUI quota-aware cooldowns**: free-quota exhaustion (`promotion_blocked`) on OpenUI keys is tracked per key until the provider's reported reset (daily `00:00 UTC` or monthly date) instead of the 60-second rate-limit cooldown, surviving Pacific day rollovers and surfacing `quota_left_sec`/`quota_reset_at` in gateway status.
- Community standards documentation (`CONTRIBUTING.md`, `CODE_OF_CONDUCT.md`, `CHANGELOG.md`, GitHub issue templates, and pull request template).

## [0.1.0] - 2026-12-07

### Added

- **MCP Server (`gemini-offload-mcp`)**: FastMCP server exposing 8 `gemini_offload_*` tools (`quota_status`, `list_models`, `list_roles`, `run_agent`, `parallel_batch`, `review_artifact`, `web_search`, and `inspect_web`).
- **CLI (`gemini-offload`)**: command-line interface supporting `quota`, `models`, `roles`, `run`, `batch`, `review`, `web-search`, `web-audit`, and `smoke-test`.
- **Multi-key Router & Schema Sanitizer**: `(key, model)` rotation across `strong` and `lite` pools with automatic `429` cooldown/exhaustion tracking, `allow_lite_fallback`, cross-model `exclude_models`, and Gemini-safe JSON Schema sanitization (`sanitize_json_schema`).
- **Web Access & Playwright Frontend Auditing**: zero-token public web search (`mdn`, `wikipedia`, `ddg`, `stackoverflow`, `github`, optional `brave`), `url_context` grounding, and headless Playwright desktop/mobile capture + DOM telemetry + Gemini vision analysis (`inspect_web` / `web-audit`).
- **Portable Companion Skill & Bilingual Roles**: companion agent skill in `skills/gemini-offload/` and built-in Portuguese/English role catalog.
- **Security & Privacy Guardrails**: sensitive attachment blocking (`is_blocked_secret_path`), SSRF/cloud-metadata protection with single-lookup pinned-IP HTTP/HTTPS connections and Playwright DNS-checked route guards, and secret masking (`***`) in Playwright telemetry.
- **Documentation & Examples**: English (`README.md`) and Brazilian Portuguese (`README.pt-BR.md`) guides, `SECURITY.md`, MIT `LICENSE`, `.env.example`, and runnable examples in `examples/`.

[Unreleased]: https://github.com/DataMagno/gemini-offload-mcp/compare/31cc329...HEAD
[0.1.0]: https://github.com/DataMagno/gemini-offload-mcp/commit/31cc329
