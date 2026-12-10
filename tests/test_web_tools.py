"""Web tools tests: SSRF metadata guards, gzip/HTML fetch, public search, and Playwright audit."""
from __future__ import annotations

import email.message
import gzip
import http.server
import io
import json
import socket
import threading
import urllib.request
from pathlib import Path
from types import SimpleNamespace

import pytest

from gemini_offload.agents import GeminiAgentPool
from gemini_offload.web_tools import (
    ViewportSpec,
    WebActionSpec,
    _PinnedHTTPSConnection,
    _PinnedHTTPSHandler,
    _SafeRedirectHandler,
    _create_validated_connection,
    _playwright_route_guard,
    fetch_url_text,
    inspect_webpage,
    is_local_url,
    search_web_public,
    validate_http_url,
)


class _QaHandler(http.server.BaseHTTPRequestHandler):
    def log_message(self, format: str, *args) -> None:  # noqa: A002
        return

    def do_GET(self) -> None:  # noqa: N802
        if self.path == "/":
            body = (
                "<!doctype html><html lang='en'><head>"
                "<meta name='viewport' content='width=device-width, initial-scale=1'>"
                "<title>QA Page</title>"
                "<style>body{margin:0}.wide{width:950px;background:#eee}</style>"
                "</head><body>"
                "<h1>QA Dashboard</h1>"
                "<div class='wide'>Wide overflow block</div>"
                "<img src='/missing.png' alt='Broken'>"
                "<img src='http://169.254.169.254/latest/meta-data/' alt='Blocked SSRF'>"
                "<input id='pwd' type='password'>"
                "<button id='btn' onclick=\"document.getElementById('status').textContent='CLICKED'\">Send</button>"
                "<span id='status'>INIT</span>"
                "<script>console.error('Simulated JS Error');</script>"
                "</body></html>"
            ).encode("utf-8")
            self.send_response(200)
            self.send_header("Content-Type", "text/html; charset=utf-8")
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)
        elif self.path == "/gzip":
            raw = "<html><head><title>Gzip OK</title></head><body><script>nope()</script><p>Gzip text</p></body></html>".encode(
                "utf-8"
            )
            gz = gzip.compress(raw)
            self.send_response(200)
            self.send_header("Content-Type", "text/html; charset=utf-8")
            self.send_header("Content-Encoding", "gzip")
            self.send_header("Content-Length", str(len(gz)))
            self.end_headers()
            self.wfile.write(gz)
        elif self.path == "/bin":
            raw = b"\x00\x01\x02\x03"
            self.send_response(200)
            self.send_header("Content-Type", "application/octet-stream")
            self.send_header("Content-Length", str(len(raw)))
            self.end_headers()
            self.wfile.write(raw)
        elif self.path == "/redirect-ssrf":
            self.send_response(302)
            self.send_header("Location", "http://169.254.169.254/latest/meta-data/")
            self.end_headers()
        else:
            self.send_response(404)
            self.end_headers()


def _start_local_server():
    server = http.server.ThreadingHTTPServer(("127.0.0.1", 0), _QaHandler)
    port = server.server_address[1]
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    return server, f"http://127.0.0.1:{port}"


def test_validate_http_url_blocks_schemes_and_cloud_metadata() -> None:
    assert validate_http_url("https://example.com/a?b=1") == "https://example.com/a?b=1"
    for bad in (
        "",
        "file:///etc/passwd",
        "javascript:alert(1)",
        "data:text/html,hi",
        "ftp://host/x",
        "http://169.254.169.254/latest/meta-data/",
        "http://169.254.170.2/v2/credentials",
        "http://[::ffff:169.254.169.254]/",
        "http://[fd00:ec2::254]/latest/meta-data/",
        "http://0251.0376.0251.0376/",
        "http://2852039166/",
        "http://metadata.google.internal/computeMetadata/v1/",
    ):
        with pytest.raises(ValueError):
            validate_http_url(bad)

    assert is_local_url("http://localhost:5173") is True
    assert is_local_url("http://127.0.0.1:8080/api") is True
    assert is_local_url("http://[::1]:3000/") is True
    assert is_local_url("https://www.python.org/") is False

    # Redirect handler must reject redirects targeting metadata URLs
    handler = _SafeRedirectHandler()
    req = urllib.request.Request("http://127.0.0.1/redirect-ssrf")
    with pytest.raises(ValueError, match="Blocked cloud metadata"):
        handler.redirect_request(req, None, 302, "Found", {}, "http://169.254.169.254/latest/meta-data/")


def test_dns_rebinding_blocked_in_pinned_connection_and_playwright_guard(monkeypatch: pytest.MonkeyPatch) -> None:
    def fake_getaddrinfo(host, port, *_args, **_kwargs):
        if host == "rebind.attacker.example":
            return [(socket.AF_INET, socket.SOCK_STREAM, 6, "", ("169.254.169.254", port or 80))]
        raise OSError("unexpected lookup")

    monkeypatch.setattr(socket, "getaddrinfo", fake_getaddrinfo)

    with pytest.raises(ValueError, match="Blocked metadata resolution"):
        _create_validated_connection(("rebind.attacker.example", 80))

    aborted: list[str] = []
    continued: list[bool] = []
    fake_route = SimpleNamespace(
        request=SimpleNamespace(url="https://rebind.attacker.example/latest/meta-data/"),
        abort=lambda reason="": aborted.append(reason),
        continue_=lambda: continued.append(True),
    )
    _playwright_route_guard(fake_route)
    assert aborted == ["blockedbyclient"]
    assert continued == []


def test_pinned_https_handler_forwards_only_supported_check_hostname(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Regression: Python 3.12 dropped HTTPSHandler._check_hostname and the connection kwarg."""
    captured: dict[str, object] = {}

    def fake_do_open(_self, http_class, req, **kwargs):
        captured["class"] = http_class
        captured["kwargs"] = kwargs
        return SimpleNamespace()

    monkeypatch.setattr(urllib.request.HTTPSHandler, "do_open", fake_do_open)
    handler = _PinnedHTTPSHandler()

    handler.https_open(urllib.request.Request("https://example.com/"))

    assert captured["class"] is _PinnedHTTPSConnection
    kwargs = captured["kwargs"]
    assert kwargs["context"] is handler._context
    if _PinnedHTTPSHandler._FORWARDS_CHECK_HOSTNAME:
        assert "check_hostname" in kwargs
    else:
        assert "check_hostname" not in kwargs


def test_fetch_url_text_html_gzip_binary_and_redirect_ssrf() -> None:
    server, base = _start_local_server()
    try:
        res_html = fetch_url_text(f"{base}/")
        assert res_html["ok"] is True
        assert res_html["title"] == "QA Page"
        assert "QA Dashboard" in res_html["text"]
        assert "console.error" not in res_html["text"]

        res_gz = fetch_url_text(f"{base}/gzip")
        assert res_gz["ok"] is True
        assert res_gz["title"] == "Gzip OK"
        assert "Gzip text" in res_gz["text"]

        res_bin = fetch_url_text(f"{base}/bin")
        assert res_bin["ok"] is False

        with pytest.raises(ValueError, match="Blocked cloud metadata"):
            fetch_url_text(f"{base}/redirect-ssrf")
    finally:
        server.shutdown()
        server.server_close()


def test_search_web_public_dedups_decompresses_and_isolates_errors(monkeypatch: pytest.MonkeyPatch) -> None:
    class _FakeResp:
        def __init__(self, url: str, payload: bytes, headers: dict[str, str] | None = None) -> None:
            self._url = url
            self._buf = io.BytesIO(payload)
            self.status = 200
            hdr = email.message.Message()
            for k, v in (headers or {"Content-Type": "application/json; charset=utf-8"}).items():
                hdr[k] = v
            self.headers = hdr

        def geturl(self) -> str:
            return self._url

        def read(self, n: int = -1) -> bytes:
            return self._buf.read(n)

        def __enter__(self):
            return self

        def __exit__(self, *_args) -> None:
            return None

    def fake_urlopen(req, timeout=10):
        del timeout
        u = req.full_url if hasattr(req, "full_url") else str(req)
        if "developer.mozilla.org" in u:
            return _FakeResp(
                u,
                json.dumps(
                    {
                        "documents": [
                            {"title": "Flexbox", "mdn_url": "/en-US/docs/Web/CSS/CSS_flexible_box_layout", "summary": "1D layout"},
                        ]
                    }
                ).encode("utf-8"),
            )
        if "api.stackexchange.com" in u:
            so_json = json.dumps(
                {
                    "items": [
                        {
                            "title": "Dup MDN link",
                            "link": "https://developer.mozilla.org/en-US/docs/Web/CSS/CSS_flexible_box_layout/",
                            "score": 42,
                            "answer_count": 3,
                            "is_answered": True,
                            "tags": ["css"],
                        },
                        {
                            "title": "Real SO Question",
                            "link": "https://stackoverflow.com/questions/123",
                            "score": 10,
                            "answer_count": 1,
                            "is_answered": True,
                            "tags": ["css"],
                        },
                    ]
                }
            ).encode("utf-8")
            return _FakeResp(u, gzip.compress(so_json), {"Content-Type": "application/json", "Content-Encoding": "gzip"})
        if "api.github.com" in u:
            raise urllib.error.URLError("simulated outage")
        return _FakeResp(u, b"{}")

    monkeypatch.setattr(urllib.request, "urlopen", fake_urlopen)

    res = search_web_public("flexbox", sources=["mdn", "stackoverflow", "github"], max_results=5)
    assert res["ok"] is True
    urls = [item["url"].rstrip("/") for item in res["results"]]
    assert len(urls) == len(set(urls))
    assert any(item["title"] == "Real SO Question" for item in res["results"])
    assert len(res["errors"]) == 1 and res["errors"][0]["source"] == "github"


def test_run_agent_with_urls_and_web_search(test_settings, monkeypatch: pytest.MonkeyPatch) -> None:
    server, base = _start_local_server()
    captured: list[dict] = []

    def handler(model: str, contents, config):
        del model
        captured.append({"contents": contents, "config": config})
        cand = SimpleNamespace(
            grounding_metadata=None,
            url_context_metadata=SimpleNamespace(
                url_metadata=[
                    SimpleNamespace(
                        retrieved_url="https://example.org/doc",
                        url_retrieval_status="URL_RETRIEVAL_STATUS_SUCCESS",
                    )
                ]
            ),
        )
        return SimpleNamespace(
            text="Combined summary OK",
            parsed=None,
            candidates=[cand],
            usage_metadata=SimpleNamespace(prompt_token_count=20, candidates_token_count=10),
        )

    class _FakeClient:
        def __init__(self) -> None:
            self.files = SimpleNamespace()
            self.models = SimpleNamespace(generate_content=handler)

    monkeypatch.setattr(
        "gemini_offload.agents.search_web_public",
        lambda q: {
            "ok": True,
            "query": q,
            "results": [
                {"source": "mdn", "title": "MDN Doc", "url": "https://developer.mozilla.org/x", "snippet": "Detail"}
            ],
        },
    )

    pool = GeminiAgentPool(
        settings=test_settings,
        client_factory=lambda _k: _FakeClient(),
        sleep_fn=lambda _: None,
    )
    try:
        res = pool.run_agent(
            prompt="Summarize references.",
            urls=[f"{base}/", "https://example.org/doc"],
            web_search=True,
            search_query="flexbox mdn",
            tier="lite",
        )
        assert res["ok"] is True
        assert res["web_sources"][0]["source"] == "mdn"
        assert res["grounding"]["urls"][0]["status"] == "URL_RETRIEVAL_STATUS_SUCCESS"
        assert "QA Dashboard" in captured[0]["contents"]
        assert "MDN Doc" in captured[0]["contents"]
        tools = getattr(captured[0]["config"], "tools", None) or []
        assert any(getattr(t, "url_context", None) is not None for t in tools)
    finally:
        server.shutdown()
        server.server_close()


def test_playwright_inspect_webpage_and_pool_inspect_web(test_settings, tmp_path: Path) -> None:
    server, base = _start_local_server()
    try:
        capture = inspect_webpage(
            f"{base}/",
            out_dir=tmp_path / "capture",
            viewports=[
                ViewportSpec(name="desktop", width=1280, height=720, is_mobile=False),
                ViewportSpec(name="mobile", width=390, height=844, is_mobile=True),
            ],
            actions=[
                WebActionSpec(type="fill", selector="#pwd", value="SuperSecretPassword123", secret=True),
                WebActionSpec(type="click", selector="#btn"),
                WebActionSpec(type="scroll", value="120"),
            ],
            wait_after_ms=100,
        )

        assert capture["ok"] is True
        assert len(capture["screenshots"]) >= 2
        for shot in capture["screenshots"]:
            assert Path(shot).is_file() and Path(shot).stat().st_size > 1000

        by_vp = {v["viewport"]: v for v in capture["telemetry"]["viewports"]}
        assert by_vp["desktop"]["horizontal_overflow_px"] == 0
        assert by_vp["mobile"]["horizontal_overflow_px"] > 0
        assert any("/missing.png" in img["src"] for img in by_vp["desktop"]["broken_images"])
        assert any("169.254.169.254" in r["url"] for r in by_vp["desktop"]["failed_requests"])
        assert any("Simulated JS Error" in err for err in by_vp["desktop"]["console_errors"])
        assert any(he["status"] == 404 for he in by_vp["desktop"]["http_errors"])
        assert "CLICKED" in by_vp["desktop"]["visible_text_excerpt"]
        assert by_vp["desktop"]["actions"][0]["value"] == "***"
        assert "SuperSecretPassword123" not in Path(capture["telemetry_json"]).read_text(encoding="utf-8")

        captured_parts: list = []

        def handler(model: str, contents, config):
            del model, config
            captured_parts.append(contents)
            payload = {
                "veredito": "APROVADO_COM_RESSALVAS",
                "resumo": "Mobile overflow, broken image, and JS error.",
                "achados": [
                    {
                        "id": "W1",
                        "severidade": "critico",
                        "categoria": "responsividade",
                        "viewport": "mobile",
                        "elemento": ".wide",
                        "problema": "950px block causes mobile overflow",
                        "evidencia": "horizontal_overflow_px=560",
                        "sugestao": "Set max-width: 100%",
                    }
                ],
                "pontos_fortes": ["Interactive button works"],
            }
            return SimpleNamespace(
                text=json.dumps(payload),
                parsed=None,
                usage_metadata=SimpleNamespace(prompt_token_count=40, candidates_token_count=25),
            )

        pool = GeminiAgentPool(
            settings=test_settings,
            client_factory=lambda _k: SimpleNamespace(files=SimpleNamespace(), models=SimpleNamespace(generate_content=handler)),
            sleep_fn=lambda _: None,
        )
        audit_json = tmp_path / "capture2" / "audit.json"
        audit_res = pool.inspect_web(
            url=f"{base}/",
            out_dir=str(tmp_path / "capture2"),
            out_json=str(audit_json),
            tier="lite",
            exclude_model="gemini-3.5-flash-lite",
        )
        assert audit_res["ok"] is True
        assert audit_res["veredito"] == "APROVADO_COM_RESSALVAS"
        assert audit_res["contagem_severidade"]["critico"] == 1
        assert audit_json.is_file()
        assert len(captured_parts[0]) >= 3
    finally:
        server.shutdown()
        server.server_close()
