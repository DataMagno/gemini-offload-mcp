# Security Policy

## Reporting a Vulnerability

If you discover a security issue in **gemini-offload-mcp**, please avoid opening a public issue containing exploit details or credentials. Contact the maintainer privately via GitHub security advisories or the repository profile (`@DataMagno`).

## Built-in Guardrails & Operational Boundaries

1. **Free Tier Data Privacy**
   - When using Gemini Developer API Free Tier keys, prompts and attached files are processed by Google's external API. Never send third-party PII, proprietary customer records, or production credentials through Free Tier keys.
2. **Attachment Secret Guard (`is_blocked_secret_path`)**
   - File attachment helpers validate both the symlink name and its resolved path before contacting any API or touching quota slots. Files matching `.env`, `.env.*` (except template files `.env.example`, `.env.sample`, `.env.template`, `.env.dist`), private keys/certificates (`.pem`, `.key`, `.p12`, `.pfx`, `.jks`, `.keystore`, `id_rsa`, `id_ed25519`, `id_ecdsa`, `id_dsa`), `.netrc`, `.npmrc`, `.pypirc`, `.git-credentials`, `credentials.json`, `secrets.json`/`.yaml`/`.yml`/`.toml`, `service-account*.json`, `*/.aws/credentials`, and `*/.kube/config` are blocked automatically.
3. **SSRF & Metadata Protections (`web_tools`)**
   - Only `http://` and `https://` URLs are accepted; `file://`, `javascript:`, `data:`, and `ftp://` schemes are rejected.
   - Cloud metadata hosts and link-local ranges (`169.254.0.0/16`, `169.254.169.254`, `169.254.170.2`, `fe80::/10`, `fd00:ec2::254`, `metadata.google.internal`, `metadata.goog`, plus hex/octal/integer and IPv4-mapped IPv6 encodings) are blocked across initial requests, HTTP redirects, and Playwright sub-requests.
   - Loopback/local dev targets (`localhost`, `127.0.0.1`, `::1`, `*.local`) are intentionally permitted so `gemini-offload web-audit` can inspect local development servers.
4. **Playwright Action Secret Masking**
   - Actions flagged with `"secret": true` (or targeting selectors containing `password`, `passwd`, `secret`, `token`, `apikey`, or Portuguese `senha`) have their values masked (`***`) inside persisted `telemetry.json` and audit outputs.
