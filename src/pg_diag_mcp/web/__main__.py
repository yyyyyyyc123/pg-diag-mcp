"""`python -m pg_diag_mcp.web` / `pg-diag-ui`: start the local web console."""

from __future__ import annotations

import argparse
import os
import secrets
import sys
from pathlib import Path

from pg_diag_mcp.bench.agent_runner import DEFAULT_MAX_STEPS

DEFAULT_MODEL = "deepseek-flash-think"
DEFAULT_MAX_COST_USD = 0.50  # same as pg_diag_mcp.web.app.DEFAULT_MAX_COST_USD


def build_parser() -> argparse.ArgumentParser:
    ap = argparse.ArgumentParser(
        prog="pg-diag-ui",
        description="Local web console: live AI diagnosis over the pg-diag-mcp tools, and replay "
        "of recorded trajectories. Binds to 127.0.0.1 and accepts only same-origin requests "
        "addressed to a loopback name.",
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
    ap.add_argument("--max-cost-usd", type=float, default=DEFAULT_MAX_COST_USD,
                    help=f"Stop a live diagnosis once its model cost (standard price) reaches this "
                    f"many USD (default: {DEFAULT_MAX_COST_USD:.2f}; 0 = no limit). Models without "
                    "a price in the registry are not limited.")
    ap.add_argument("--host", default="127.0.0.1",
                    help="Address to bind (default: 127.0.0.1). Anything but a loopback address "
                    "needs --insecure-network.")
    ap.add_argument("--insecure-network", action="store_true",
                    help="Allow binding a non-loopback address. The console then requires a random "
                    "access token, printed in the URL at start-up; anyone with that URL can run "
                    "diagnoses with your API key and database role.")
    ap.add_argument("--port", type=int, default=8765)
    return ap


def main(argv: list[str] | None = None) -> None:
    ap = build_parser()
    args = ap.parse_args(argv)
    if args.max_cost_usd < 0 or args.max_cost_usd != args.max_cost_usd:  # negative or NaN
        ap.error("--max-cost-usd must be >= 0")

    from pg_diag_mcp.web.guard import is_loopback

    token: str | None = None
    if not is_loopback(args.host):
        if not args.insecure_network:
            sys.exit(f"[web] refusing to bind {args.host}: the console would be reachable from other "
                     "machines. Use the default 127.0.0.1, or add --insecure-network to require an "
                     "access token instead.")
        token = secrets.token_urlsafe(24)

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
                               runs_dir=runs_dir, max_steps=args.max_steps,
                               max_cost_usd=args.max_cost_usd or None,
                               bind_host=args.host, token=token))
    print(f"[web] database: {'configured' if dsn else 'none (replay only)'} · model: {args.model}")
    shown = f"[{args.host}]" if ":" in args.host else args.host
    if token:
        print("[web] warning: reachable from other machines; anyone with this URL can use your API key")
        print(f"[web] open http://{shown}:{args.port}/?token={token}")
    else:
        print(f"[web] open http://{shown}:{args.port}")

    import uvicorn

    uvicorn.run(app, host=args.host, port=args.port, log_level="warning")


if __name__ == "__main__":
    main()
