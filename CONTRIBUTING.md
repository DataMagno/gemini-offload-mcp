# Contributing to gemini-offload-mcp

Thank you for your interest in contributing to **gemini-offload-mcp**!

## Code of Conduct

This project follows the [Contributor Covenant Code of Conduct](CODE_OF_CONDUCT.md). By participating, you are expected to uphold these standards.

## Local Development Setup

```bash
git clone https://github.com/DataMagno/gemini-offload-mcp.git
cd gemini-offload-mcp

python3 -m venv .venv
.venv/bin/pip install -e ".[dev,web]"
.venv/bin/playwright install chromium-headless-shell
```

If you want to run live smoke tests against Google AI Studio keys locally:

```bash
cp .env.example .env
# Edit .env with your local GEMINI_OFFLOAD_API_KEYS
```

## Running Tests

All unit tests run offline without real Gemini API keys:

```bash
.venv/bin/pytest -v tests
```

Please make sure the full test suite passes before opening a pull request.

## Security & Privacy Rules

- **Never commit secrets or local state**: never commit `.env`, real Gemini API keys, `quota_state.json`, personal home paths, or live PII / customer data in code, fixtures, or test snapshots.
- **Keep guardrails intact**: changes touching file attachments, HTTP fetching, or Playwright navigation must preserve secret-path blocking (`is_blocked_secret_path`), SSRF/metadata protection, and telemetry masking.
- **Private vulnerability reports**: please do not open public issues for security vulnerabilities. Follow [SECURITY.md](SECURITY.md) instead.

## Pull Request Expectations

1. Keep PRs focused and small (one feature, bug fix, or docs update per PR).
2. Add or update unit tests in `tests/` for any new behavior, bug fix, or security guardrail.
3. Update `README.md`, `README.pt-BR.md`, and `CHANGELOG.md` whenever you add or change MCP tools, CLI flags, environment variables, or behavior.
4. Explain *why* the change is needed in the PR description and complete the PR checklist.
