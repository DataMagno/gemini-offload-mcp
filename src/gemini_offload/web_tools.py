"""Local web tools, public documentation search, SSRF guards, and Playwright page auditing."""
from __future__ import annotations

import concurrent.futures
import gzip
import html
import http.client
import inspect
import ipaddress
import json
import logging
import os
import re
import socket
import tempfile
import time
import urllib.parse
import urllib.request
from html.parser import HTMLParser
from pathlib import Path
from typing import Any, Literal, Sequence

from pydantic import BaseModel

from ._fs import atomic_write_json

logger = logging.getLogger("gemini_offload.web_tools")

_USER_AGENT = "gemini-offload-mcp/0.1 (+https://github.com/DataMagno/gemini-offload-mcp)"
_MAX_FETCH_BYTES = 2 * 1024 * 1024
_SECRET_ACTION_RE = re.compile(r"(password|passwd|senha|secret|token|apikey|api_key)", re.I)

_BLOCKED_METADATA_HOSTS = frozenset(
    {
        "metadata.google.internal",
        "metadata.goog",
        "metadata",
        "instance-data",
    }
)
_IPV4_LINK_LOCAL = ipaddress.IPv4Network("169.254.0.0/16")
_IPV6_LINK_LOCAL = ipaddress.IPv6Network("fe80::/10")
_AWS_IPV6_METADATA = ipaddress.IPv6Address("fd00:ec2::254")

SUPPORTED_SEARCH_SOURCES = ("mdn", "wikipedia", "ddg", "stackoverflow", "github", "brave")
DEFAULT_SEARCH_SOURCES = ("mdn", "wikipedia", "ddg", "stackoverflow", "github")


class ViewportSpec(BaseModel):
    """Viewport specification for headless Chromium auditing."""

    name: str
    width: int
    height: int
    is_mobile: bool = False


class WebActionSpec(BaseModel):
    """Optional scripted Playwright action executed before capture/telemetry."""

    type: Literal["click", "fill", "press", "wait_for", "wait_ms", "goto", "select_option", "scroll"]
    selector: str | None = None
    value: str | None = None
    timeout_ms: int = 10000
    secret: bool = False


class WebAuditFinding(BaseModel):
    """Single UI/functional defect reported by web audit."""

    id: str
    severidade: Literal["critico", "alto", "medio", "baixo"]
    categoria: Literal[
        "layout",
        "responsividade",
        "console",
        "rede",
        "acessibilidade",
        "ux",
        "conteudo",
        "funcionalidade",
    ]
    viewport: str
    elemento: str
    problema: str
    evidencia: str
    sugestao: str


class WebAuditReport(BaseModel):
    """Structured multimodal web inspection report."""

    veredito: Literal["APROVADO", "APROVADO_COM_RESSALVAS", "REPROVADO"]
    resumo: str
    achados: list[WebAuditFinding]
    pontos_fortes: list[str]


DEFAULT_VIEWPORTS: tuple[ViewportSpec, ...] = (
    ViewportSpec(name="desktop", width=1440, height=900, is_mobile=False),
    ViewportSpec(name="mobile", width=390, height=844, is_mobile=True),
)


class _TextExtractorParser(HTMLParser):
    """Extract <title> and visible text while discarding <script>/<style>/<noscript>/<svg>."""

    _IGNORED_TAGS = frozenset({"script", "style", "noscript", "svg"})
    _BLOCK_TAGS = frozenset(
        {"p", "div", "section", "article", "header", "footer", "li", "tr", "h1", "h2", "h3", "h4", "h5", "h6", "br"}
    )

    def __init__(self) -> None:
        super().__init__(convert_charrefs=True)
        self._ignore_depth = 0
        self._in_title = False
        self.title_parts: list[str] = []
        self.text_parts: list[str] = []

    def handle_starttag(self, tag: str, attrs: list[tuple[str, str | None]]) -> None:
        del attrs
        low = tag.lower()
        if low in self._IGNORED_TAGS:
            self._ignore_depth += 1
        elif low == "title" and self._ignore_depth == 0:
            self._in_title = True
        elif low in self._BLOCK_TAGS and self._ignore_depth == 0:
            self.text_parts.append("\n")

    def handle_endtag(self, tag: str) -> None:
        low = tag.lower()
        if low in self._IGNORED_TAGS and self._ignore_depth > 0:
            self._ignore_depth -= 1
        elif low == "title":
            self._in_title = False
        elif low in self._BLOCK_TAGS and self._ignore_depth == 0:
            self.text_parts.append("\n")

    def handle_data(self, data: str) -> None:
        if self._ignore_depth > 0:
            return
        if self._in_title:
            self.title_parts.append(data)
        self.text_parts.append(data)

    def extract(self) -> tuple[str, str]:
        title = " ".join("".join(self.title_parts).split())
        raw = "".join(self.text_parts)
        lines = [" ".join(line.split()) for line in raw.splitlines()]
        clean = "\n".join(line for line in lines if line)
        return title, clean


def _parse_ip_literal(host: str) -> ipaddress.IPv4Address | ipaddress.IPv6Address | None:
    clean = host.strip("[]")
    try:
        return ipaddress.ip_address(clean)
    except ValueError:
        pass
    try:
        packed = socket.inet_aton(clean)
        return ipaddress.IPv4Address(packed)
    except OSError:
        return None


def _is_blocked_metadata_ip(ip: ipaddress.IPv4Address | ipaddress.IPv6Address) -> bool:
    mapped = getattr(ip, "ipv4_mapped", None)
    effective = mapped if mapped is not None else ip
    if isinstance(effective, ipaddress.IPv4Address):
        return effective in _IPV4_LINK_LOCAL
    return effective in _IPV6_LINK_LOCAL or effective == _AWS_IPV6_METADATA


def _is_blocked_metadata_host(host: str) -> bool:
    clean = host.strip().lower().rstrip(".")
    if not clean:
        return False
    if clean in _BLOCKED_METADATA_HOSTS or clean.endswith(".metadata.google.internal"):
        return True
    ip = _parse_ip_literal(clean)
    if ip is not None and _is_blocked_metadata_ip(ip):
        return True
    return False


def _check_resolved_host_dns(host: str) -> None:
    """Best-effort DNS check guarding against hostnames resolving to link-local metadata IPs."""
    clean = host.strip("[]").strip().lower().rstrip(".")
    if not clean or _parse_ip_literal(clean) is not None:
        return
    try:
        infos = socket.getaddrinfo(clean, None)
    except OSError:
        return
    for info in infos:
        addr = info[4][0]
        ip = _parse_ip_literal(addr.split("%", 1)[0])
        if ip is not None and _is_blocked_metadata_ip(ip):
            raise ValueError(f"Blocked metadata resolution for host: {host!r} -> {ip}")


def validate_http_url(url: str) -> str:
    """Ensure URL is http(s) with a valid host and not targeting cloud metadata services."""
    cleaned = (url or "").strip()
    if not cleaned:
        raise ValueError("URL cannot be empty.")
    parsed = urllib.parse.urlsplit(cleaned)
    scheme = parsed.scheme.lower()
    host = parsed.hostname or ""
    if scheme not in {"http", "https"} or not parsed.netloc or not host:
        raise ValueError(f"Invalid URL (only http:// and https:// are allowed): {url!r}")
    if _is_blocked_metadata_host(host):
        raise ValueError(f"Blocked cloud metadata / link-local URL: {url!r}")
    return cleaned


def is_local_url(url: str) -> bool:
    """Return True for loopback/local dev hostnames unusable by remote Gemini url_context."""
    parsed = urllib.parse.urlsplit(url.strip())
    host = (parsed.hostname or "").strip().lower().rstrip(".")
    if not host:
        return False
    if host in {"localhost", "0.0.0.0", "::1"} or host.endswith(".local"):
        return True
    ip = _parse_ip_literal(host)
    if ip is not None:
        mapped = getattr(ip, "ipv4_mapped", None)
        eff = mapped if mapped is not None else ip
        return bool(eff.is_loopback or eff.is_private or eff.is_link_local)
    return False


class _SafeRedirectHandler(urllib.request.HTTPRedirectHandler):
    """Re-validate redirect targets against SSRF and cloud metadata rules."""

    def redirect_request(self, req, fp, code, msg, headers, newurl):
        resolved_new = urllib.parse.urljoin(req.full_url, str(newurl))
        validated = validate_http_url(resolved_new)
        host = urllib.parse.urlsplit(validated).hostname or ""
        _check_resolved_host_dns(host)
        return super().redirect_request(req, fp, code, msg, headers, validated)


def _create_validated_connection(
    address: tuple[str, int],
    timeout: float | None = socket._GLOBAL_DEFAULT_TIMEOUT,  # type: ignore[attr-defined]
    source_address: tuple[str, int] | None = None,
) -> socket.socket:
    """Resolve DNS once, reject metadata/link-local IPs, and connect directly to the validated sockaddr (no TOCTOU)."""
    host, port = address
    if _is_blocked_metadata_host(host):
        raise ValueError(f"Blocked cloud metadata target: {host!r}")

    infos = socket.getaddrinfo(host, port, 0, socket.SOCK_STREAM)
    validated_infos = []
    for af, socktype, proto, canonname, sa in infos:
        ip = _parse_ip_literal(sa[0].split("%", 1)[0])
        if ip is not None and _is_blocked_metadata_ip(ip):
            raise ValueError(f"Blocked metadata resolution for host: {host!r} -> {ip}")
        validated_infos.append((af, socktype, proto, canonname, sa))

    last_err: OSError | None = None
    for af, socktype, proto, _canonname, sa in validated_infos:
        sock = None
        try:
            sock = socket.socket(af, socktype, proto)
            if timeout is not socket._GLOBAL_DEFAULT_TIMEOUT:  # type: ignore[attr-defined]
                sock.settimeout(timeout)
            if source_address:
                sock.bind(source_address)
            sock.connect(sa)
            return sock
        except OSError as exc:
            last_err = exc
            if sock is not None:
                sock.close()
    if last_err is not None:
        raise last_err
    raise OSError(f"getaddrinfo returned empty list for {host!r}:{port}")


class _PinnedHTTPConnection(http.client.HTTPConnection):
    _create_connection = staticmethod(_create_validated_connection)


class _PinnedHTTPSConnection(http.client.HTTPSConnection):
    _create_connection = staticmethod(_create_validated_connection)


class _PinnedHTTPHandler(urllib.request.HTTPHandler):
    def http_open(self, req):
        return self.do_open(_PinnedHTTPConnection, req)


class _PinnedHTTPSHandler(urllib.request.HTTPSHandler):
    """HTTPS handler that keeps the validated-DNS connection class.

    Python 3.12 dropped ``check_hostname`` from ``http.client.HTTPSConnection``
    (``urllib.request.HTTPSHandler`` no longer keeps ``_check_hostname`` and the
    setting lives only on the SSL context), so the keyword is forwarded only on
    interpreters that still accept it. The context already carries the policy.
    """

    _FORWARDS_CHECK_HOSTNAME = "check_hostname" in inspect.signature(
        http.client.HTTPSConnection.__init__
    ).parameters

    def https_open(self, req):
        kwargs: dict[str, Any] = {"context": self._context}
        if self._FORWARDS_CHECK_HOSTNAME:
            kwargs["check_hostname"] = getattr(self, "_check_hostname", None)
        return self.do_open(_PinnedHTTPSConnection, req, **kwargs)


_SAFE_OPENER = urllib.request.build_opener(
    _SafeRedirectHandler(),
    _PinnedHTTPHandler(),
    _PinnedHTTPSHandler(),
)


def _read_http_bytes(
    url: str,
    *,
    timeout_sec: float,
    extra_headers: dict[str, str] | None = None,
    max_bytes: int = _MAX_FETCH_BYTES,
) -> tuple[str, int, str, str, bytes]:
    validated = validate_http_url(url)
    host = urllib.parse.urlsplit(validated).hostname or ""
    _check_resolved_host_dns(host)

    headers = {
        "User-Agent": _USER_AGENT,
        "Accept-Encoding": "gzip",
        **(extra_headers or {}),
    }
    req = urllib.request.Request(validated, headers=headers)
    # Note: unit tests frequently monkeypatch urllib.request.urlopen directly.
    opener = (
        urllib.request.urlopen
        if urllib.request.urlopen.__module__ != "urllib.request"
        else _SAFE_OPENER.open
    )
    with opener(req, timeout=timeout_sec) as resp:
        final_url = resp.geturl() or validated
        validate_http_url(final_url)
        status = int(getattr(resp, "status", 200) or 200)
        msg_headers = resp.headers
        content_type = (msg_headers.get_content_type() or "application/octet-stream").lower()
        charset = msg_headers.get_content_charset() or "utf-8"
        encoding = (msg_headers.get("Content-Encoding") or "").lower()
        raw = resp.read(max_bytes + 1)

    if len(raw) > max_bytes:
        raw = raw[:max_bytes]

    if "gzip" in encoding or raw.startswith(b"\x1f\x8b"):
        raw = gzip.decompress(raw)
    return final_url, status, content_type, charset, raw


def _is_textual_mime(content_type: str) -> bool:
    low = content_type.lower()
    if low.startswith("text/"):
        return True
    if low in {"application/json", "application/xml", "application/xhtml+xml", "application/javascript"}:
        return True
    return low.endswith(("+json", "+xml"))


def fetch_url_text(
    url: str,
    *,
    max_chars: int = 20000,
    timeout_sec: float = 12.0,
) -> dict[str, Any]:
    """Fetch clean text/title from an http(s) URL locally (0 Gemini tokens)."""
    validated = validate_http_url(url)
    final_url, status, content_type, charset, raw = _read_http_bytes(
        validated,
        timeout_sec=timeout_sec,
        extra_headers={"Accept": "text/html,application/xhtml+xml,application/json,text/plain;q=0.9,*/*;q=0.5"},
    )
    if not _is_textual_mime(content_type):
        return {
            "ok": False,
            "url": final_url,
            "status": status,
            "content_type": content_type,
            "error": f"Binary content type rejected by text fetch: {content_type}",
        }

    decoded = raw.decode(charset, errors="replace")
    title = ""
    if "html" in content_type:
        parser = _TextExtractorParser()
        parser.feed(decoded)
        parser.close()
        title, text = parser.extract()
    else:
        text = decoded.strip()

    truncated = len(text) > max_chars
    if truncated:
        text = text[:max_chars]

    return {
        "ok": True,
        "url": final_url,
        "status": status,
        "content_type": content_type,
        "title": title,
        "text": text,
        "truncated": truncated,
    }


def _http_get_json(
    url: str,
    *,
    timeout_sec: float,
    extra_headers: dict[str, str] | None = None,
) -> Any:
    headers = {"Accept": "application/json", **(extra_headers or {})}
    _, _, _, charset, raw = _read_http_bytes(url, timeout_sec=timeout_sec, extra_headers=headers)
    return json.loads(raw.decode(charset, errors="replace"))


def _clean_snippet(raw: str, limit: int = 260) -> str:
    txt = " ".join(html.unescape(re.sub(r"<[^>]+>", " ", str(raw or ""))).split())
    if len(txt) <= limit:
        return txt
    return txt[: limit - 3] + "..."


def _search_mdn(query: str, limit: int, timeout_sec: float) -> list[dict[str, str]]:
    url = f"https://developer.mozilla.org/api/v1/search?q={urllib.parse.quote_plus(query)}&size={limit}"
    data = _http_get_json(url, timeout_sec=timeout_sec)
    out: list[dict[str, str]] = []
    for doc in data.get("documents", [])[:limit]:
        mdn_path = str(doc.get("mdn_url") or "")
        full_url = (
            mdn_path
            if mdn_path.startswith("http")
            else f"https://developer.mozilla.org{mdn_path}"
        )
        if not full_url or not doc.get("title"):
            continue
        out.append(
            {
                "source": "mdn",
                "title": str(doc["title"]),
                "url": full_url,
                "snippet": _clean_snippet(doc.get("summary", "")),
            }
        )
    return out


def _search_wikipedia(query: str, limit: int, timeout_sec: float) -> list[dict[str, str]]:
    out: list[dict[str, str]] = []
    per_lang = max(2, (limit + 1) // 2)
    q = urllib.parse.quote_plus(query)
    for lang in ("en", "pt"):
        url = (
            f"https://{lang}.wikipedia.org/w/api.php"
            f"?action=opensearch&search={q}&limit={per_lang}&format=json"
        )
        data = _http_get_json(url, timeout_sec=timeout_sec)
        if not isinstance(data, list) or len(data) < 4:
            continue
        titles, descriptions, links = data[1], data[2], data[3]
        for idx, title in enumerate(titles):
            link = links[idx] if idx < len(links) else ""
            desc = descriptions[idx] if idx < len(descriptions) else ""
            if link and title:
                out.append(
                    {
                        "source": f"wikipedia-{lang}",
                        "title": str(title),
                        "url": str(link),
                        "snippet": _clean_snippet(desc or f"Wikipedia ({lang.upper()})"),
                    }
                )
    return out[:limit]


def _search_ddg(query: str, limit: int, timeout_sec: float) -> list[dict[str, str]]:
    url = (
        "https://api.duckduckgo.com/"
        f"?q={urllib.parse.quote_plus(query)}&format=json&no_html=1&skip_disambig=1"
    )
    data = _http_get_json(url, timeout_sec=timeout_sec)
    out: list[dict[str, str]] = []

    abstract_url = str(data.get("AbstractURL") or "").strip()
    abstract_text = str(data.get("AbstractText") or "").strip()
    heading = str(data.get("Heading") or "").strip()
    if abstract_url and (abstract_text or heading):
        out.append(
            {
                "source": "ddg",
                "title": heading or abstract_url,
                "url": abstract_url,
                "snippet": _clean_snippet(abstract_text),
            }
        )

    def _collect_topics(items: Sequence[Any]) -> None:
        for item in items:
            if len(out) >= limit:
                return
            if not isinstance(item, dict):
                continue
            if "Topics" in item and isinstance(item["Topics"], list):
                _collect_topics(item["Topics"])
                continue
            first_url = str(item.get("FirstURL") or "").strip()
            text = _clean_snippet(item.get("Text", ""))
            if first_url and text:
                title = text.split(" - ", 1)[0][:100]
                out.append({"source": "ddg", "title": title, "url": first_url, "snippet": text})

    _collect_topics(data.get("RelatedTopics") or [])
    return out[:limit]


def _search_stackoverflow(query: str, limit: int, timeout_sec: float) -> list[dict[str, str]]:
    url = (
        "https://api.stackexchange.com/2.3/search/advanced"
        f"?order=desc&sort=relevance&q={urllib.parse.quote_plus(query)}&site=stackoverflow&pagesize={limit}"
    )
    data = _http_get_json(url, timeout_sec=timeout_sec)
    out: list[dict[str, str]] = []
    for item in data.get("items", [])[:limit]:
        link = str(item.get("link") or "").strip()
        title = html.unescape(str(item.get("title") or "").strip())
        if not link or not title:
            continue
        tags = ", ".join(item.get("tags") or [])
        snippet = (
            f"score={item.get('score', 0)}, answers={item.get('answer_count', 0)}, "
            f"answered={bool(item.get('is_answered'))}, tags=[{tags}]"
        )
        out.append({"source": "stackoverflow", "title": title, "url": link, "snippet": snippet})
    return out


def _search_github(query: str, limit: int, timeout_sec: float) -> list[dict[str, str]]:
    url = (
        "https://api.github.com/search/repositories"
        f"?q={urllib.parse.quote_plus(query)}&per_page={limit}"
    )
    data = _http_get_json(
        url,
        timeout_sec=timeout_sec,
        extra_headers={"Accept": "application/vnd.github+json"},
    )
    out: list[dict[str, str]] = []
    for item in data.get("items", [])[:limit]:
        html_url = str(item.get("html_url") or "").strip()
        full_name = str(item.get("full_name") or "").strip()
        if not html_url or not full_name:
            continue
        stars = item.get("stargazers_count", 0)
        desc = _clean_snippet(item.get("description") or "")
        snippet = f"stars={stars}" + (f" — {desc}" if desc else "")
        out.append({"source": "github", "title": full_name, "url": html_url, "snippet": snippet})
    return out


def _search_brave(query: str, limit: int, timeout_sec: float) -> list[dict[str, str]]:
    api_key = os.environ.get("BRAVE_API_KEY", "").strip()
    if not api_key:
        return []
    url = f"https://api.search.brave.com/res/v1/web/search?q={urllib.parse.quote_plus(query)}&count={limit}"
    data = _http_get_json(
        url,
        timeout_sec=timeout_sec,
        extra_headers={"X-Subscription-Token": api_key},
    )
    out: list[dict[str, str]] = []
    for item in (data.get("web") or {}).get("results", [])[:limit]:
        res_url = str(item.get("url") or "").strip()
        title = str(item.get("title") or "").strip()
        if res_url and title:
            out.append(
                {
                    "source": "brave",
                    "title": title,
                    "url": res_url,
                    "snippet": _clean_snippet(item.get("description") or ""),
                }
            )
    return out


_SEARCH_HANDLERS = {
    "mdn": _search_mdn,
    "wikipedia": _search_wikipedia,
    "ddg": _search_ddg,
    "stackoverflow": _search_stackoverflow,
    "github": _search_github,
    "brave": _search_brave,
}


def search_web_public(
    query: str,
    *,
    sources: Sequence[str] | None = None,
    max_results: int = 8,
    timeout_sec: float = 10.0,
) -> dict[str, Any]:
    """Query public JSON documentation and search APIs concurrently (0 Gemini tokens)."""
    cleaned_query = (query or "").strip()
    if not cleaned_query:
        raise ValueError("query cannot be empty.")

    if sources:
        selected = [s.strip().lower() for s in sources if s and s.strip()]
    else:
        selected = list(DEFAULT_SEARCH_SOURCES)
        if os.environ.get("BRAVE_API_KEY", "").strip():
            selected.append("brave")

    unknown = [s for s in selected if s not in _SEARCH_HANDLERS]
    if unknown:
        raise ValueError(
            f"Unknown search source(s): {', '.join(unknown)}. "
            f"Supported: {', '.join(SUPPORTED_SEARCH_SOURCES)}"
        )

    cap = max(1, int(max_results))
    per_source = max(2, min(cap, 5))
    per_source_results: dict[str, list[dict[str, str]]] = {}
    errors_list: list[dict[str, str]] = []

    def _run_one(src: str) -> tuple[str, list[dict[str, str]]]:
        return src, _SEARCH_HANDLERS[src](cleaned_query, per_source, timeout_sec)

    with concurrent.futures.ThreadPoolExecutor(max_workers=max(1, len(selected))) as ex:
        futures = {ex.submit(_run_one, src): src for src in selected}
        for fut in concurrent.futures.as_completed(futures):
            src = futures[fut]
            try:
                _, items = fut.result()
                per_source_results[src] = items
            except Exception as exc:
                logger.warning("Search source %s failed: %s", src, exc)
                errors_list.append({"source": src, "error": str(exc)})
                per_source_results[src] = []

    merged: list[dict[str, str]] = []
    seen_urls: set[str] = set()
    max_depth = max((len(v) for v in per_source_results.values()), default=0)
    for depth in range(max_depth):
        for src in selected:
            items = per_source_results.get(src, [])
            if depth >= len(items):
                continue
            item = items[depth]
            norm_url = item["url"].rstrip("/")
            if norm_url in seen_urls:
                continue
            seen_urls.add(norm_url)
            merged.append(item)
            if len(merged) >= cap:
                break
        if len(merged) >= cap:
            break

    return {
        "ok": True,
        "query": cleaned_query,
        "sources_queried": selected,
        "results": merged,
        "errors": errors_list,
    }


def find_chromium_executable() -> Path | None:
    """Return PLAYWRIGHT_CHROMIUM_EXECUTABLE_PATH if set and valid, else let Playwright manage Chromium."""
    explicit = os.environ.get("PLAYWRIGHT_CHROMIUM_EXECUTABLE_PATH", "").strip()
    if explicit:
        candidate = Path(explicit).expanduser().resolve()
        if candidate.is_file():
            return candidate
    return None


_DOM_TELEMETRY_JS = """() => {
    const isVisible = (el) => {
        if (!el) return false;
        const style = window.getComputedStyle(el);
        if (style.display === 'none' || style.visibility === 'hidden' || style.opacity === '0') return false;
        const rect = el.getBoundingClientRect();
        return rect.width > 0 && rect.height > 0;
    };

    const innerW = (document.documentElement && document.documentElement.clientWidth) || window.innerWidth || 0;
    const innerH = (document.documentElement && document.documentElement.clientHeight) || window.innerHeight || 0;
    const visualInnerW = window.innerWidth || innerW;
    const scrollW = Math.max(
        document.documentElement ? document.documentElement.scrollWidth : 0,
        document.body ? document.body.scrollWidth : 0,
        innerW
    );
    const scrollH = Math.max(
        document.documentElement ? document.documentElement.scrollHeight : 0,
        document.body ? document.body.scrollHeight : 0,
        innerH
    );

    const brokenImages = [];
    let missingAltCount = 0;
    for (const img of Array.from(document.querySelectorAll('img'))) {
        const altAttr = img.getAttribute('alt');
        const decorative = img.getAttribute('aria-hidden') === 'true' || img.getAttribute('role') === 'presentation';
        if (altAttr === null && !decorative) {
            missingAltCount += 1;
        }
        if (img.complete && img.naturalWidth === 0 && brokenImages.length < 20) {
            brokenImages.push({
                src: img.currentSrc || img.getAttribute('src') || '',
                alt: altAttr || ''
            });
        }
    }

    const unlabeledInteractive = [];
    for (const el of Array.from(document.querySelectorAll('button, a[href], input, select, textarea'))) {
        if (!isVisible(el)) continue;
        const tag = el.tagName.toLowerCase();
        const type = (el.getAttribute('type') || '').toLowerCase();
        if (tag === 'input' && type === 'hidden') continue;
        const ariaLabel = (el.getAttribute('aria-label') || '').trim();
        const labelledBy = (el.getAttribute('aria-labelledby') || '').trim();
        const titleAttr = (el.getAttribute('title') || '').trim();
        const placeholder = (el.getAttribute('placeholder') || '').trim();
        const text = (el.innerText || el.value || '').trim();
        const hasAssociatedLabel = Boolean(el.labels && el.labels.length > 0);
        if (!ariaLabel && !labelledBy && !titleAttr && !placeholder && !text && !hasAssociatedLabel) {
            if (unlabeledInteractive.length < 20) {
                unlabeledInteractive.push({
                    tag,
                    id: el.id || '',
                    name: el.getAttribute('name') || '',
                    className: String(el.className || '').slice(0, 60)
                });
            }
        }
    }

    const headings = [];
    for (const h of Array.from(document.querySelectorAll('h1, h2, h3, h4'))) {
        if (!isVisible(h)) continue;
        const txt = (h.innerText || '').replace(/\\s+/g, ' ').trim();
        if (txt && headings.length < 25) {
            headings.push({ tag: h.tagName.toLowerCase(), text: txt.slice(0, 140) });
        }
    }

    const bodyText = (document.body && document.body.innerText ? document.body.innerText : '')
        .replace(/\\s+/g, ' ')
        .trim()
        .slice(0, 2500);

    return {
        title: document.title || '',
        final_url: window.location.href,
        lang: (document.documentElement && document.documentElement.lang) || '',
        viewport_width: innerW,
        viewport_height: innerH,
        visual_inner_width: visualInnerW,
        scroll_width: scrollW,
        scroll_height: scrollH,
        horizontal_overflow_px: Math.max(0, scrollW - innerW),
        broken_images: brokenImages,
        missing_alt_images_count: missingAltCount,
        unlabeled_interactive: unlabeledInteractive,
        headings,
        visible_text_excerpt: bodyText
    };
}"""


def _execute_web_actions(page: Any, actions: Sequence[WebActionSpec]) -> list[dict[str, Any]]:
    """Run scripted Playwright actions while masking sensitive values in logs."""
    logs: list[dict[str, Any]] = []
    for idx, act in enumerate(actions):
        is_secret = bool(act.secret or (act.selector and _SECRET_ACTION_RE.search(act.selector)))
        entry: dict[str, Any] = {
            "step": idx + 1,
            "type": act.type,
            "selector": act.selector,
            "value": "***" if is_secret else act.value,
        }
        try:
            if act.type == "click":
                if not act.selector:
                    raise ValueError("Action 'click' requires selector.")
                page.click(act.selector, timeout=act.timeout_ms)
            elif act.type == "fill":
                if not act.selector:
                    raise ValueError("Action 'fill' requires selector.")
                page.fill(act.selector, act.value or "", timeout=act.timeout_ms)
            elif act.type == "press":
                key = act.value or "Enter"
                if act.selector:
                    page.press(act.selector, key, timeout=act.timeout_ms)
                else:
                    page.keyboard.press(key)
            elif act.type == "wait_for":
                if not act.selector:
                    raise ValueError("Action 'wait_for' requires selector.")
                page.wait_for_selector(act.selector, timeout=act.timeout_ms)
            elif act.type == "wait_ms":
                ms = int(act.value) if act.value is not None else 500
                page.wait_for_timeout(max(0, ms))
            elif act.type == "goto":
                target = validate_http_url(act.value or "")
                page.goto(target, wait_until="load", timeout=act.timeout_ms)
            elif act.type == "select_option":
                if not act.selector or act.value is None:
                    raise ValueError("Action 'select_option' requires selector and value.")
                page.select_option(act.selector, act.value, timeout=act.timeout_ms)
            elif act.type == "scroll":
                if act.value and act.value.strip().lower() == "bottom":
                    page.evaluate("() => window.scrollTo(0, document.body.scrollHeight)")
                else:
                    px = int(act.value) if act.value is not None else 600
                    page.evaluate("(y) => window.scrollBy(0, y)", px)
            entry["ok"] = True
        except Exception as exc:
            entry["ok"] = False
            entry["error"] = str(exc)
        logs.append(entry)
    return logs


def _playwright_route_guard(route: Any) -> None:
    """Block file:// and cloud metadata sub-requests (including DNS-resolved metadata IPs) inside Playwright."""
    req_url = str(getattr(route.request, "url", "") or "")
    parsed = urllib.parse.urlsplit(req_url)
    scheme = parsed.scheme.lower()
    if scheme in {"data", "blob", "about"}:
        route.continue_()
        return
    if scheme not in {"http", "https"}:
        route.abort("blockedbyclient")
        return
    host = parsed.hostname or ""
    if _is_blocked_metadata_host(host):
        route.abort("blockedbyclient")
        return
    try:
        _check_resolved_host_dns(host)
    except ValueError:
        route.abort("blockedbyclient")
        return
    route.continue_()


def inspect_webpage(
    url: str,
    *,
    out_dir: str | Path | None = None,
    viewports: Sequence[ViewportSpec | dict[str, Any]] | None = None,
    actions: Sequence[WebActionSpec | dict[str, Any]] | None = None,
    wait_until: Literal["load", "domcontentloaded", "networkidle"] = "networkidle",
    wait_after_ms: int = 500,
    full_page: bool = True,
    timeout_ms: int = 25000,
    ignore_https_errors: bool = False,
) -> dict[str, Any]:
    """Launch headless Chromium via Playwright, capture desktop/mobile screenshots and DOM/console/network telemetry."""
    validated_url = validate_http_url(url)
    vp_list = (
        [v if isinstance(v, ViewportSpec) else ViewportSpec.model_validate(v) for v in viewports]
        if viewports
        else list(DEFAULT_VIEWPORTS)
    )
    act_list = [
        a if isinstance(a, WebActionSpec) else WebActionSpec.model_validate(a) for a in (actions or [])
    ]

    out_path = (
        Path(out_dir).expanduser().resolve()
        if out_dir
        else Path(tempfile.mkdtemp(prefix="gemini-offload-web-audit-")).resolve()
    )
    out_path.mkdir(parents=True, exist_ok=True)

    try:
        from playwright.sync_api import TimeoutError as PlaywrightTimeoutError
        from playwright.sync_api import sync_playwright
    except ImportError as exc:
        raise RuntimeError(
            "Playwright is not installed. Run `pip install \"gemini-offload-mcp[web]\" && playwright install chromium-headless-shell`."
        ) from exc

    exe = find_chromium_executable()
    launch_kwargs: dict[str, Any] = {
        "headless": True,
        "args": ["--no-sandbox", "--disable-dev-shm-usage"],
    }
    if exe is not None:
        launch_kwargs["executable_path"] = str(exe)

    screenshots: list[str] = []
    per_viewport: list[dict[str, Any]] = []

    with sync_playwright() as pw:
        browser = pw.chromium.launch(**launch_kwargs)
        try:
            for vp in vp_list:
                context = browser.new_context(
                    viewport={"width": vp.width, "height": vp.height},
                    is_mobile=vp.is_mobile,
                    ignore_https_errors=ignore_https_errors,
                )
                try:
                    context.route("**/*", _playwright_route_guard)
                    page = context.new_page()
                    console_errors: list[str] = []
                    console_warnings: list[str] = []
                    page_errors: list[str] = []
                    failed_requests: list[dict[str, str]] = []
                    http_errors: list[dict[str, Any]] = []
                    nav_notes: list[str] = []

                    def _on_console(msg: Any) -> None:
                        mtype = str(getattr(msg, "type", "") or "").lower()
                        txt = str(getattr(msg, "text", "") or "")
                        if mtype == "error" and len(console_errors) < 30:
                            console_errors.append(txt[:400])
                        elif mtype == "warning" and len(console_warnings) < 20:
                            console_warnings.append(txt[:300])

                    page.on("console", _on_console)
                    page.on(
                        "pageerror",
                        lambda err: page_errors.append(str(err)[:400]) if len(page_errors) < 30 else None,
                    )
                    page.on(
                        "requestfailed",
                        lambda req: (
                            failed_requests.append(
                                {
                                    "url": str(req.url)[:240],
                                    "method": str(req.method),
                                    "failure": str(req.failure or ""),
                                }
                            )
                            if len(failed_requests) < 30
                            else None
                        ),
                    )
                    page.on(
                        "response",
                        lambda resp: (
                            http_errors.append(
                                {
                                    "url": str(resp.url)[:240],
                                    "status": int(resp.status),
                                    "status_text": str(resp.status_text or ""),
                                }
                            )
                            if int(resp.status) >= 400 and len(http_errors) < 30
                            else None
                        ),
                    )

                    t0 = time.monotonic()
                    try:
                        page.goto(validated_url, wait_until=wait_until, timeout=timeout_ms)
                    except PlaywrightTimeoutError:
                        if wait_until == "networkidle":
                            nav_notes.append("wait_until='networkidle' timed out; fell back to 'load'.")
                            page.goto(validated_url, wait_until="load", timeout=timeout_ms)
                        else:
                            raise

                    action_logs = _execute_web_actions(page, act_list) if act_list else []
                    if wait_after_ms > 0:
                        page.wait_for_timeout(wait_after_ms)
                    load_time_ms = round((time.monotonic() - t0) * 1000.0, 1)

                    dom_metrics = page.evaluate(_DOM_TELEMETRY_JS)

                    vp_shot = out_path / f"{vp.name}_viewport.png"
                    page.screenshot(path=str(vp_shot), full_page=False)
                    screenshots.append(str(vp_shot))

                    full_shot_str: str | None = None
                    scroll_h = int(dom_metrics.get("scroll_height", 0) or 0)
                    vp_h = int(dom_metrics.get("viewport_height", vp.height) or vp.height)
                    if full_page and scroll_h > vp_h * 1.15 and scroll_h <= 12000:
                        full_shot = out_path / f"{vp.name}_full.png"
                        page.screenshot(path=str(full_shot), full_page=True)
                        full_shot_str = str(full_shot)
                        screenshots.append(full_shot_str)

                    per_viewport.append(
                        {
                            "viewport": vp.name,
                            "configured": vp.model_dump(),
                            "load_time_ms": load_time_ms,
                            "navigation_notes": nav_notes,
                            "actions": action_logs,
                            "console_errors": console_errors,
                            "console_warnings": console_warnings,
                            "page_errors": page_errors,
                            "failed_requests": failed_requests,
                            "http_errors": http_errors,
                            "screenshots": {
                                "viewport": str(vp_shot),
                                "full_page": full_shot_str,
                            },
                            **dom_metrics,
                        }
                    )
                finally:
                    context.close()
        finally:
            browser.close()

    telemetry = {
        "url": validated_url,
        "out_dir": str(out_path),
        "viewports": per_viewport,
    }
    telemetry_path = out_path / "telemetry.json"
    atomic_write_json(telemetry_path, telemetry)

    telemetry_summary = [
        {
            "viewport": item["viewport"],
            "final_url": item.get("final_url"),
            "horizontal_overflow_px": item.get("horizontal_overflow_px", 0),
            "broken_images_count": len(item.get("broken_images", [])),
            "console_errors_count": len(item.get("console_errors", [])),
            "page_errors_count": len(item.get("page_errors", [])),
            "failed_requests_count": len(item.get("failed_requests", [])),
            "http_errors_count": len(item.get("http_errors", [])),
            "missing_alt_images_count": item.get("missing_alt_images_count", 0),
            "unlabeled_interactive_count": len(item.get("unlabeled_interactive", [])),
            "load_time_ms": item.get("load_time_ms"),
        }
        for item in per_viewport
    ]

    return {
        "ok": True,
        "url": validated_url,
        "out_dir": str(out_path),
        "telemetry_json": str(telemetry_path),
        "screenshots": screenshots,
        "telemetry_summary": telemetry_summary,
        "telemetry": telemetry,
    }
