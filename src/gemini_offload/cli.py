"""gemini-offload-mcp CLI for multi-key Gemini subagents, batch pipelines, web search, and Playwright auditing."""
from __future__ import annotations

import argparse
import json
import logging
import sys
from pathlib import Path
from typing import Any, Sequence

from .agents import GeminiAgentPool, list_roles
from .config import Settings
from .web_tools import DEFAULT_VIEWPORTS, ViewportSpec, WebActionSpec, search_web_public


def _setup_cli_logging(settings: Settings) -> None:
    settings.cache_dir.mkdir(parents=True, exist_ok=True)
    logger = logging.getLogger("gemini_offload")
    logger.setLevel(logging.INFO)
    if not logger.handlers:
        handler = logging.StreamHandler(sys.stderr)
        handler.setFormatter(logging.Formatter("[%(levelname)s] %(message)s"))
        logger.addHandler(handler)


def _print_json(data: object) -> None:
    print(json.dumps(data, indent=2, ensure_ascii=False))


def _read_text_arg(inline: str | None, file_path: str | None, label: str) -> str | None:
    if inline is not None and inline.strip():
        return inline
    if file_path:
        p = Path(file_path).expanduser().resolve()
        if not p.is_file():
            raise FileNotFoundError(f"{label} file not found: {p}")
        return p.read_text(encoding="utf-8")
    return None


def _load_schema_arg(raw: str | None) -> dict[str, Any] | None:
    if not raw:
        return None
    stripped = raw.strip()
    if stripped.startswith("{"):
        loaded = json.loads(stripped)
        if not isinstance(loaded, dict):
            raise ValueError("--json-schema must be a JSON object.")
        return loaded
    p = Path(raw).expanduser().resolve()
    if not p.is_file():
        raise FileNotFoundError(f"JSON schema file not found: {p}")
    loaded = json.loads(p.read_text(encoding="utf-8"))
    if not isinstance(loaded, dict):
        raise ValueError(f"Schema in {p} must be a JSON object.")
    return loaded


def _parse_viewports_arg(raw: str | None) -> list[ViewportSpec] | None:
    if not raw or not raw.strip():
        return None
    preset_map = {vp.name: vp for vp in DEFAULT_VIEWPORTS}
    out: list[ViewportSpec] = []
    for token in raw.split(","):
        part = token.strip()
        if not part:
            continue
        low = part.lower()
        if low in preset_map:
            out.append(preset_map[low])
            continue
        if "=" in part and "x" in part.split("=", 1)[1].lower():
            name, dims = part.split("=", 1)
            w_str, h_str = dims.lower().split("x", 1)
            w, h = int(w_str), int(h_str)
            out.append(ViewportSpec(name=name.strip(), width=w, height=h, is_mobile=(w <= 500)))
            continue
        if "x" in low:
            w_str, h_str = low.split("x", 1)
            w, h = int(w_str), int(h_str)
            out.append(ViewportSpec(name=f"vp_{w}x{h}", width=w, height=h, is_mobile=(w <= 500)))
            continue
        raise ValueError(
            f"Invalid viewport: {part!r}. Use 'desktop', 'mobile', 'name=WxH', or 'WxH' comma-separated."
        )
    return out or None


def _load_actions_arg(file_path: str | None) -> list[WebActionSpec] | None:
    if not file_path:
        return None
    p = Path(file_path).expanduser().resolve()
    if not p.is_file():
        raise FileNotFoundError(f"Playwright actions file not found: {p}")
    loaded = json.loads(p.read_text(encoding="utf-8"))
    items = loaded.get("actions", []) if isinstance(loaded, dict) else loaded
    if not isinstance(items, list):
        raise ValueError("Actions file must be a JSON array or object with 'actions' key.")
    return [WebActionSpec.model_validate(item) for item in items]


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="gemini-offload",
        description="Multi-key Gemini subagent orchestrator (MCP + CLI + Playwright QA).",
    )
    parser.add_argument("--env-file", help="Optional path to .env file")
    sub = parser.add_subparsers(dest="command", required=True)

    p_quota = sub.add_parser("quota", help="Show daily quota usage/balance (Pacific time).")
    p_quota.add_argument(
        "--slots",
        action="store_true",
        help="Include full per-(key, model) slot table.",
    )
    sub.add_parser("list-models", help="Verify active Gemini models across configured keys.")
    sub.add_parser("roles", help="List built-in role presets and aliases.")

    p_smoke = sub.add_parser("smoke-test", help="Ping configured keys/models (single or parallel).")
    p_smoke.add_argument("--tier", choices=("lite", "strong"), default="lite")
    p_smoke.add_argument("--parallel", action="store_true")

    p_run = sub.add_parser("run", help="Run a single Gemini subagent.")
    p_run.add_argument("--prompt", help="Inline prompt text.")
    p_run.add_argument("--prompt-file", help="Read prompt from UTF-8 file.")
    p_run.add_argument("--role", help="Role preset (see `gemini-offload roles`).")
    p_run.add_argument("--system", help="Extra system instruction.")
    p_run.add_argument("--system-file", help="Extra system instruction file.")
    p_run.add_argument("--files", nargs="+", help="Local files to attach.")
    p_run.add_argument("--out", help="Output file path for token-saving file handoff.")
    p_run.add_argument("--json-schema", help="Path or inline JSON object for structured output.")
    p_run.add_argument("--json-mode", action="store_true")
    p_run.add_argument("--tier", choices=("strong", "lite"), default="strong")
    p_run.add_argument("--no-lite-fallback", action="store_true")
    p_run.add_argument("--exclude-model")
    p_run.add_argument("--preferred-model")
    p_run.add_argument("--temperature", type=float)
    p_run.add_argument("--max-output-tokens", type=int, default=16384)
    p_run.add_argument("--return-content", action="store_true")
    p_run.add_argument("--urls", nargs="+", help="HTTP(S) URLs (remote UrlContext or local fetch).")
    p_run.add_argument("--web-search", action="store_true")
    p_run.add_argument("--search-query")

    p_batch = sub.add_parser("batch", help="Execute a parallel multi-key batch from JSON manifest.")
    p_batch.add_argument("--manifest", required=True)
    p_batch.add_argument("--role")
    p_batch.add_argument("--system")
    p_batch.add_argument("--system-file")
    p_batch.add_argument("--common-files", nargs="+")
    p_batch.add_argument("--json-schema")
    p_batch.add_argument("--json-mode", action="store_true")
    p_batch.add_argument("--tier", choices=("strong", "lite"))
    p_batch.add_argument("--no-lite-fallback", action="store_true")
    p_batch.add_argument("--exclude-model")
    p_batch.add_argument("--no-resume", action="store_true")
    p_batch.add_argument("--max-workers", type=int)
    p_batch.add_argument("--urls", nargs="+")
    p_batch.add_argument("--web-search", action="store_true")
    p_batch.add_argument("--search-query")

    p_rev = sub.add_parser("review", help="Cross-model structured review over a local artifact.")
    p_rev.add_argument("--artifact", required=True)
    p_rev.add_argument(
        "--mode",
        choices=("adversarial", "blind", "editorial", "security"),
        default="adversarial",
    )
    p_rev.add_argument("--criteria", default="")
    p_rev.add_argument("--refs", nargs="+")
    p_rev.add_argument("--out")
    p_rev.add_argument("--exclude-model")
    p_rev.add_argument("--tier", choices=("strong", "lite"), default="strong")
    p_rev.add_argument("--no-lite-fallback", action="store_true")
    p_rev.add_argument("--max-output-tokens", type=int, default=16384)

    p_ws = sub.add_parser("web-search", help="Zero-quota technical search across public JSON APIs.")
    p_ws.add_argument("--query", required=True)
    p_ws.add_argument("--sources", nargs="+")
    p_ws.add_argument("--max-results", type=int, default=8)

    p_wa = sub.add_parser("web-audit", help="Headless Playwright + Gemini vision frontend audit.")
    p_wa.add_argument("--url", required=True)
    p_wa.add_argument("--criteria", default="")
    p_wa.add_argument("--out-dir")
    p_wa.add_argument("--out-json")
    p_wa.add_argument("--viewports")
    p_wa.add_argument("--actions-file")
    p_wa.add_argument("--no-full-page", action="store_true")
    p_wa.add_argument("--no-gemini", action="store_true")
    p_wa.add_argument("--tier", choices=("lite", "strong"), default="lite")
    p_wa.add_argument("--no-lite-fallback", action="store_true")
    p_wa.add_argument("--exclude-model")
    p_wa.add_argument("--ignore-https-errors", action="store_true")

    p_img = sub.add_parser("image", help="Draft with FLUX, pick in a gallery, render with agy under a 5%% budget block.")
    img_sub = p_img.add_subparsers(dest="image_command", required=True)

    p_img_draft = img_sub.add_parser("draft", help="Plan the brief and generate cheap drafts + gallery.html.")
    p_img_draft.add_argument("--brief", help="Inline brief text.")
    p_img_draft.add_argument("--brief-file", help="Read the brief from a UTF-8 file.")
    p_img_draft.add_argument("--aspect", default="3:4")
    p_img_draft.add_argument("--count", type=int)
    p_img_draft.add_argument("--notes", default="")

    p_img_render = img_sub.add_parser("render", help="Apply a gallery decision: keep a draft or render it with agy.")
    p_img_render.add_argument("--decision", help="Inline JSON decision copied from the gallery.")
    p_img_render.add_argument("--decision-file", help="Read the decision JSON from a file.")
    p_img_render.add_argument("--batch-id")
    p_img_render.add_argument("--aspect")
    p_img_render.add_argument("--max-retries", type=int)

    img_sub.add_parser("quota", help="Show the image budget, bucket remaining, and pause state.")

    p_img_resume = img_sub.add_parser("resume", help="Release the next 5%% block after explicit approval.")
    p_img_resume.add_argument("--confirm", action="store_true")

    p_gw = sub.add_parser(
        "gateway",
        help="Run the local OpenAI-compatible gateway for OpenCode (OpenUI Neon rotation + Gemini offload).",
    )
    p_gw.add_argument("--host", default="127.0.0.1")
    p_gw.add_argument("--port", type=int, default=8787)
    p_gw.add_argument("--check", action="store_true", help="Print OpenUI/Gemini configuration summary and exit.")
    p_gw.add_argument("--env-file", default=argparse.SUPPRESS, help="Optional path to .env file")

    return parser


def _run_image_command(args: argparse.Namespace, pool: GeminiAgentPool) -> int:
    """Dispatch the `image` subcommands against a short-lived service bound to the CLI pool."""
    from .image import ImageService

    service = ImageService(settings=pool.settings, run_agent=pool.run_agent)
    command = args.image_command
    if command == "draft":
        brief = _read_text_arg(args.brief, args.brief_file, "Brief")
        if not brief:
            raise ValueError("Provide --brief or --brief-file.")
        _print_json(service.draft(brief=brief, aspect=args.aspect, count=args.count, notes=args.notes))
        return 0
    if command == "render":
        raw = _read_text_arg(args.decision, args.decision_file, "Decision")
        if not raw:
            raise ValueError("Provide --decision or --decision-file.")
        decision = json.loads(raw)
        result = service.render(
            decision=decision,
            batch_id=args.batch_id,
            aspect=args.aspect,
            max_retries=args.max_retries,
        )
        _print_json(result)
        return 0 if result.get("ok") else 1
    if command == "quota":
        _print_json(service.quota())
        return 0
    if command == "resume":
        _print_json(service.resume(confirm=args.confirm))
        return 0
    raise ValueError(f"Unknown image command: {command}")


def main(argv: Sequence[str] | None = None, pool: GeminiAgentPool | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)

    if args.command == "gateway":
        from .gateway import main as gateway_main

        gw_argv = ["--host", args.host, "--port", str(args.port)]
        if getattr(args, "env_file", None):
            gw_argv += ["--env-file", args.env_file]
        if args.check:
            gw_argv.append("--check")
        return gateway_main(gw_argv)

    if pool is None:
        settings = Settings.from_env(env_file=args.env_file)
        _setup_cli_logging(settings)
        pool = GeminiAgentPool(settings=settings)
    else:
        _setup_cli_logging(pool.settings)

    try:
        if args.command == "quota":
            status = pool.fallback_router.quota.get_status()
            if not args.slots:
                slots = status.pop("slots", [])
                status["slots_count"] = len(slots)
            _print_json(status)
            return 0
        if args.command == "list-models":
            _print_json(pool.fallback_router.list_models())
            return 0
        if args.command == "roles":
            _print_json(list_roles())
            return 0
        if args.command == "smoke-test":
            if args.parallel:
                n = max(1, len(pool.settings.keys))
                tasks = [
                    {"id": f"ping-{idx + 1}", "prompt": "Reply with exactly: OK"}
                    for idx in range(n)
                ]
                res = pool.run_parallel_batch(
                    tasks=tasks,
                    tier=args.tier,
                    allow_lite_fallback=False,
                    temperature=0.0,
                    max_output_tokens=16,
                    resume=False,
                    max_workers=n,
                    return_content=True,
                )
                _print_json(res)
                return 0 if res.get("ok") else 1
            res = pool.run_agent(
                prompt="Reply with exactly: OK",
                tier=args.tier,
                allow_lite_fallback=False,
                temperature=0.0,
                max_output_tokens=16,
                return_content=True,
            )
            _print_json(res)
            return 0
        if args.command == "run":
            prompt_text = _read_text_arg(args.prompt, args.prompt_file, "Prompt")
            if not prompt_text:
                raise ValueError("Provide --prompt or --prompt-file.")
            sys_text = _read_text_arg(args.system, args.system_file, "System")
            schema_dict = _load_schema_arg(args.json_schema)
            return_content = True if args.return_content else None
            res = pool.run_agent(
                prompt=prompt_text,
                role=args.role,
                system_instruction=sys_text,
                files=args.files,
                out_path=args.out,
                json_schema=schema_dict,
                json_mode=args.json_mode,
                tier=args.tier,
                allow_lite_fallback=not args.no_lite_fallback,
                exclude_model=args.exclude_model,
                preferred_model=args.preferred_model,
                temperature=args.temperature,
                max_output_tokens=args.max_output_tokens,
                return_content=return_content,
                urls=args.urls,
                web_search=args.web_search,
                search_query=args.search_query,
            )
            _print_json(res)
            return 0
        if args.command == "batch":
            manifest_path = Path(args.manifest).expanduser().resolve()
            if not manifest_path.is_file():
                raise FileNotFoundError(f"Manifest not found: {manifest_path}")
            raw_manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
            if isinstance(raw_manifest, list):
                cfg: dict[str, Any] = {}
                tasks = raw_manifest
            elif isinstance(raw_manifest, dict):
                cfg = raw_manifest
                tasks = cfg.get("tasks", [])
            else:
                raise ValueError("Manifest must be a list of tasks or JSON object with a 'tasks' key.")

            cli_sys = _read_text_arg(args.system, args.system_file, "System")
            cli_schema = _load_schema_arg(args.json_schema)
            manifest_schema = cfg.get("json_schema")
            if isinstance(manifest_schema, str):
                manifest_schema = _load_schema_arg(manifest_schema)

            res = pool.run_parallel_batch(
                tasks=tasks,
                role=args.role if args.role is not None else cfg.get("role"),
                system_instruction=cli_sys if cli_sys is not None else cfg.get("system_instruction"),
                common_files=args.common_files if args.common_files is not None else cfg.get("common_files"),
                json_schema=cli_schema if cli_schema is not None else manifest_schema,
                json_mode=bool(args.json_mode or cfg.get("json_mode", False)),
                tier=args.tier or cfg.get("tier", "strong"),
                allow_lite_fallback=(
                    False if args.no_lite_fallback else bool(cfg.get("allow_lite_fallback", True))
                ),
                exclude_model=args.exclude_model if args.exclude_model is not None else cfg.get("exclude_model"),
                temperature=cfg.get("temperature"),
                max_output_tokens=int(cfg.get("max_output_tokens", 16384)),
                resume=False if args.no_resume else bool(cfg.get("resume", True)),
                max_workers=args.max_workers if args.max_workers is not None else cfg.get("max_workers"),
                return_content=cfg.get("return_content"),
                urls=args.urls if args.urls is not None else cfg.get("urls"),
                web_search=bool(args.web_search or cfg.get("web_search", False)),
                search_query=args.search_query if args.search_query is not None else cfg.get("search_query"),
            )
            _print_json(res)
            return 0 if res.get("ok") else 1
        if args.command == "review":
            res = pool.review_artifact(
                artifact_path=args.artifact,
                mode=args.mode,
                criteria=args.criteria,
                reference_files=args.refs,
                out_json=args.out,
                exclude_model=args.exclude_model,
                tier=args.tier,
                allow_lite_fallback=not args.no_lite_fallback,
                max_output_tokens=args.max_output_tokens,
            )
            _print_json(res)
            return 0
        if args.command == "web-search":
            _print_json(
                search_web_public(
                    args.query,
                    sources=args.sources,
                    max_results=args.max_results,
                )
            )
            return 0
        if args.command == "web-audit":
            _print_json(
                pool.inspect_web(
                    url=args.url,
                    criteria=args.criteria,
                    out_dir=args.out_dir,
                    out_json=args.out_json,
                    viewports=_parse_viewports_arg(args.viewports),
                    actions=_load_actions_arg(args.actions_file),
                    full_page=not args.no_full_page,
                    analyze_with_gemini=not args.no_gemini,
                    tier=args.tier,
                    allow_lite_fallback=not args.no_lite_fallback,
                    exclude_model=args.exclude_model,
                    ignore_https_errors=args.ignore_https_errors,
                )
            )
            return 0
        if args.command == "image":
            return _run_image_command(args, pool)
    except Exception as exc:
        print(json.dumps({"ok": False, "error": str(exc)}, ensure_ascii=False), file=sys.stderr)
        return 1

    return 2


if __name__ == "__main__":
    raise SystemExit(main())
