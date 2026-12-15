"""CLI entrypoint (`pg-diag-mcp`) for Claude Desktop, Cursor, and benchmark runners."""

from __future__ import annotations

import argparse
import os
import sys
from dataclasses import replace

from pg_diag_mcp.config import ServerConfig
from pg_diag_mcp.server import create_mcp_server

HTTP_TRANSPORT_WARNING = (
    "[pg-diag-mcp] warning: the HTTP transport has no authentication. It listens on "
    "127.0.0.1:8000 (Host / Origin checked against DNS rebinding), and any local process or user "
    "can call the tools with this server's database role. Do not forward or proxy the port "
    "without putting authentication in front of it."
)


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="pg-diag-mcp",
        description="PostgreSQL slow-query diagnostic MCP server.",
    )
    parser.add_argument(
        "--dsn",
        default=None,
        help="PostgreSQL connection URI (defaults to $PG_DIAG_DSN, should use a read-only role).",
    )
    parser.add_argument(
        "--profile",
        choices=["A", "B", "C", "D", "E"],
        default=None,
        help="Ablation tool profile: A=full (default), B=no error hints, C=no truncation, D=fine-grained, E=execute_sql only.",
    )
    parser.add_argument(
        "--statement-timeout-ms",
        type=int,
        default=None,
        help="Per-statement timeout in milliseconds (default: 10000).",
    )
    parser.add_argument(
        "--allow-write-analyze",
        action="store_true",
        default=None,
        help="Allow EXPLAIN ANALYZE on write DML inside rolled-back transactions (disabled by default).",
    )
    parser.add_argument(
        "--transport",
        choices=["stdio", "sse", "streamable-http"],
        default=os.environ.get("PG_DIAG_TRANSPORT", "stdio"),
        help="MCP transport protocol (default: stdio). sse and streamable-http listen on "
        "127.0.0.1:8000 with NO authentication: any process or user on this machine can call the "
        "tools with this server's database role. Local use only; never expose the port.",
    )
    return parser


def main(argv: list[str] | None = None) -> None:
    parser = build_parser()
    args = parser.parse_args(argv)
    # A missing DSN or an invalid value, from PG_DIAG_* or from a flag (replace() re-validates),
    # is a usage error: message on stderr, exit 2; stdout stays the stdio protocol channel.
    try:
        cfg = ServerConfig.from_env(dsn_override=args.dsn)
        if args.profile is not None:
            cfg = replace(cfg, ablation_profile=args.profile)  # type: ignore[arg-type]
        if args.statement_timeout_ms is not None:
            cfg = replace(cfg, statement_timeout_ms=args.statement_timeout_ms)
        if args.allow_write_analyze:
            cfg = replace(cfg, allow_write_analyze=True)
    except ValueError as exc:
        parser.error(str(exc))

    if args.transport != "stdio":
        print(HTTP_TRANSPORT_WARNING, file=sys.stderr, flush=True)
    mcp = create_mcp_server(cfg)
    mcp.run(transport=args.transport)  # type: ignore[arg-type]


if __name__ == "__main__":
    main()
