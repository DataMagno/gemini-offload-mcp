# Patterns, Recipes, and Free-Tier Pitfalls — gemini-offload-mcp

## 1. Built-in Roles (Canonical + Portuguese Aliases)

| Role | Alias (PT-BR) | Default Temp | Best Use |
| --- | --- | --- | --- |
| `researcher` | `pesquisador` | `0.25` | Technical/pedagogical research, trade-offs, fact vs inference separation |
| `architect` | `arquiteto` | `0.25` | Modular specs, contracts, schemas, batch task breakdown |
| `writer` | `escritor` | `0.35` | Production-ready prose, docs, curriculum, exercises |
| `reviewer` | `revisor` | `0.15` | Skeptical adversarial audit hunting real flaws and omissions |
| `validator` | `validador` | `0.10` | Blind/independent solving and consistency verification |
| `refiner` | `refinador` | `0.20` | Minimal surgical fixes / patches for flagged items |
| `coder` | `codigo` | `0.20` | Idiomatic code generation, edge-case analysis, tests |
| `extractor` | `extrator` | `0.10` | Faithful extraction from PDFs, screenshots, tables, and logs |
| `free` | `livre` | `0.30` | Neutral general agent driven by custom `system_instruction` |

## 2. MCP Tool Recipes

### Single Subagent with File Handoff (`gemini_offload_run`)

```json
{
  "role": "researcher",
  "prompt": "Compare the attached architecture docs and propose a minimal test plan.",
  "files": ["docs/architecture.md", "specs/slides.pdf"],
  "out_path": "scratch/research-plan.md",
  "tier": "strong",
  "allow_lite_fallback": true
}
```

### Parallel Multi-Key Batch (`gemini_offload_batch`)

```json
{
  "role": "writer",
  "tier": "lite",
  "resume": true,
  "common_files": ["docs/style-guide.md"],
  "tasks": [
    {
      "id": "unit-01",
      "prompt": "Generate Unit 1 JSON following the guide.",
      "out_path": "out/unit-01.json"
    },
    {
      "id": "unit-02",
      "prompt": "Generate Unit 2 JSON following the guide.",
      "out_path": "out/unit-02.json"
    }
  ]
}
```

### Cross-Model Adversarial Review (`gemini_offload_review`)

```json
{
  "artifact_path": "out/unit-01.json",
  "mode": "adversarial",
  "exclude_model": "gemini-4-hydrogen",
  "out_json": "scratch/review-unit-01.json",
  "tier": "strong"
}
```

### Playwright + Gemini Frontend Audit (`gemini_offload_inspect_web`)

```json
{
  "url": "http://localhost:5173",
  "criteria": "Check card alignment, mobile horizontal overflow, and console errors.",
  "tier": "lite"
}
```

Or via CLI:

```bash
gemini-offload web-audit --url http://localhost:5173 --viewports desktop,mobile --tier lite
```

## 3. Real-World Free Tier & Browser Pitfalls

1. **`400 INVALID_ARGUMENT: constraint has too many states for serving`:**
   - Triggered when JSON Schemas include `minItems`, `maxItems`, `minimum`, `maximum`, `minLength`, `maxLength`.
   - gemini-offload-mcp's `sanitize_json_schema()` strips these unsupported schema keywords automatically (while preserving user fields inside `properties`/`$defs` even if named `default`, `pattern`, or `minimum`). Always enforce numeric/length bounds in prompt text + local Python/Node validators.
2. **Empirical vs Nominal `strong` Quota:**
   - Free Tier `strong` models typically hit daily `429` limits around **~90 combined requests/day** across 2 keys, rather than theoretical `20 * models * keys`. Keep `strong` for critical judgment calls and push batches/Playwright audits to `lite`.
3. **Web Access (`url_context` vs Native `google_search`):**
   - Native Gemini `google_search` grounding frequently returns `429 RESOURCE_EXHAUSTED` (0 Free Tier quota). gemini-offload-mcp guards against this so it never pollutes normal slot quota, while `gemini_offload_web_search` queries official public JSON APIs (MDN, Wikipedia, DuckDuckGo, StackOverflow, GitHub) at 0 Gemini cost and `url_context` reads public URLs natively in Gemini calls (`localhost`/`127.*` automatically switch to local HTTP text fetch).
4. **Mobile Horizontal Overflow Detection (`clientWidth` vs `window.innerWidth`):**
   - When an element overflows a `390px` mobile screen, headless Chromium zooms out `window.innerWidth` (for example to `~959px`), hiding overflow if compared naively. gemini-offload-mcp compares `document.documentElement.clientWidth` against `Math.max(documentElement.scrollWidth, body.scrollWidth)` to catch real horizontal overflow accurately.
5. **Multiple-Choice Position-0 Bias:**
   - LLMs frequently place the right answer at index `0`. Always apply a deterministic local shuffle script before shipping generated quizzes.
6. **Secret & SSRF Protections:**
   - Credentials/key files (`.env`, `.pem`, `.key`, `.git-credentials`, `credentials.json`, etc.) are blocked both by original symlink name and resolved path.
   - Cloud metadata endpoints (`169.254.0.0/16`, `metadata.google.internal`, octal/hex/IPv4-mapped encodings) are blocked across initial requests, HTTP redirects, and Playwright sub-requests. Always set `"secret": true` in scripted Playwright login `actions` to mask values in `telemetry.json`.
