"""`python -m pg_diag_mcp.web` / `pg-diag-ui`: start the local web console."""

from __future__ import annotations

import argparse
import os
from pathlib import Path

from pg_diag_mcp.bench.agent_runner import DEFAULT_MAX_STEPS

DEFAULT_MODEL = "deepseek-flash-think"


def build_parser() -> argparse.ArgumentParser:
    ap = argparse.ArgumentParser(
        prog="pg-diag-ui",
        description="Local web console: live AI diagnosis over the pg-diag-mcp tools, and replay "
        "of recorded trajectories. Binds to 127.0.0.1; there is no authentication.",
    )
    ap.add_argument("--dsn", default=None,
                    help="Read-only PostgreSQL URI (default: $PG_DIAG_DSN). Without one, only replay works.")
    ap.add_argument("--model", default=DEFAULT_MODEL,
                    help=f"Model registry name (default: {DEFAULT_MODEL}).")
    ap.add_argument("--registry", default=None,
                    help="Model registry TOML (default: the bundled pg_diag_mcp/bench/model_registry.toml); "
                    "copy it to add your own models.")
    ap.add_argument("--env-file", default=None,
                    help="KEY=VALUE file with API keys (default: ./.env if it exists). Values are never printed.")
    ap.add_argument("--results-dir", action="append", default=None,
                    help="Benchmark results to offer for replay (repeatable; default: ./results if it exists).")
    ap.add_argument("--runs-dir", default="runs/web",
                    help="Where live runs are saved for replay (default: runs/web). Empty to disable.")
    ap.add_argument("--max-steps", type=int, default=DEFAULT_MAX_STEPS)
    ap.add_argument("--host", default="127.0.0.1")
    ap.add_argument("--port", type=int, default=8765)
    return ap


def main(argv: list[str] | None = None) -> None:
    args = build_parser().parse_args(argv)

    from pg_diag_mcp.bench.matrix import load_env_file
    from pg_diag_mcp.bench.model_registry import DEFAULT_REGISTRY, get_model

    env_file = args.env_file or (".env" if Path(".env").is_file() else None)
    if env_file:
        names = load_env_file(env_file)
        print(f"[web] loaded {len(names)} variable(s) from {env_file}: {', '.join(names) or '-'}")

    dsn = args.dsn or os.environ.get("PG_DIAG_DSN") or None
    results = [Path(p) for p in (args.results_dir or (["results"] if Path("results").is_dir() else []))]
    runs_dir = Path(args.runs_dir) if args.runs_dir else None

    from pg_diag_mcp.web.app import WebConfig, create_app

    app = create_app(WebConfig(dsn=dsn, spec=get_model(args.model, args.registry or DEFAULT_REGISTRY), benchmark_dirs=results,
                               runs_dir=runs_dir, max_steps=args.max_steps))
    if args.host not in {"127.0.0.1", "localhost", "::1"}:
        print("[web] warning: the console has no authentication; do not expose it beyond this machine")
    print(f"[web] database: {'configured' if dsn else 'none (replay only)'} · model: {args.model}")
    print(f"[web] open http://{args.host}:{args.port}")

    import uvicorn

    uvicorn.run(app, host=args.host, port=args.port, log_level="warning")


if __name__ == "__main__":
    main()
