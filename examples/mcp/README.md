# Connecting pg-diag-mcp to an MCP client

All three clients start the server over stdio with the same command and environment. Replace
`/absolute/path/to/pg-diag-mcp` with your clone (or install the package and use
`"command": "pg-diag-mcp", "args": []`), and point `PG_DIAG_DSN` at a **read-only** role.

The examples connect to the `postgres` database of the bundled Docker PostgreSQL (`docker compose
up -d`): empty, with the extensions installed, so it checks the setup. Replace the DSN with your
own database, or with the `readonly_dsn` that `scripts/scenario_ctl.py trial <scenario> --hold`
prints for a trial database with a real slow query. Never use `bench_template`: it is the
benchmark's template, only cloned, and does not accept connections.
Optional: add `"--profile", "E"` to `args` (or `PG_DIAG_ABLATION_PROFILE`) to get the single
`execute_sql` baseline instead of the 7-tool profile A.

| Client | Where the file goes | Example |
|---|---|---|
| Claude Desktop | `claude_desktop_config.json` (Settings → Developer → Edit Config) | [`claude_desktop_config.json`](claude_desktop_config.json) |
| Claude Code | `.mcp.json` in the project root (shared with the team), or the command below | [`claude-code.mcp.json`](claude-code.mcp.json) |
| Cursor | `.cursor/mcp.json` in the project, or `~/.cursor/mcp.json` globally | [`cursor-mcp.json`](cursor-mcp.json) |

Claude Code from the command line:

```bash
claude mcp add pg-diag -e PG_DIAG_DSN=postgresql://mcp_readonly:mcp_readonly_pass@127.0.0.1:54329/postgres -- uvx --from /absolute/path/to/pg-diag-mcp pg-diag-mcp
```

The server never writes: it connects with the role you give it, rejects anything but a single
read statement, and runs `EXPLAIN ANALYZE` of DML only when started with `--allow-write-analyze`
(inside a rolled-back transaction).
