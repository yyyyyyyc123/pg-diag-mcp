## Run notes and deviations from `prereg-v1`

All 360 planned trials have a graded or unsubmitted final record (262 pass, 91 fail,
4 invalid_submission, 3 unsubmitted; 0 excluded). Plan SHA-256, model registry and the
checkout (`prereg-v1` = `4c751f2`, clean tracked tree, tool code = `m1-freeze`) were unchanged
for every session. Every response was served by the requested model (`deepseek-flash` for both
flash configurations, `deepseek-v4-pro` for v4-pro). Cost: **$9.4022 at standard price**
($4.7011 actually billed; every trial ran in DeepSeek's off-peak window), against a $25 cap.

**Sessions.** The matrix was run with the pre-registered command in four sessions, paused twice
with SIGINT at a trial boundary (2026-12-07 14:42 and 23:56 KST; each time the interrupt landed in
the next trial's `CREATE DATABASE`, before any model request, so it left no record, no tokens and
no clone database).

**Incident: provider outage, 2026-12-07 15:01–15:38 UTC (00:01–00:38 KST).** After trial 211 every
attempt failed on its first model request after LiteLLM's 3 internal retries (0 tool calls,
0 tokens, $0; logged only as `ExceptionGroup: unhandled errors in a TaskGroup`). 447 such attempts
were recorded in 37 minutes, exhausting the pre-registered 2 re-runs of all 149 remaining trials;
the matrix then ended without a model ever having seen those 149 scenarios. The account balance
was positive throughout (checked afterwards) and all three configurations answered a minimal
non-blind request normally on 2026-12-08, so this was a transient provider/network failure. The
wrapped exception hid the HTTP status, so the run could not tell whether it was an
insufficient-balance error (which halts the matrix by design) or an outage.

**Deviation: `--max-retries` raised from 2 to 4 for the remaining 149 trials.** On 2026-12-08
(10:30–14:00 UTC) the same command was re-run with `--max-retries 4` (no other change, no record
deleted or edited) under an external watcher that would have paused the run after 3 consecutive
`harness_error` records; it never fired. All 149 trials completed on their 4th attempt (108 pass,
37 fail, 2 unsubmitted, 2 invalid_submission), none needed a 5th. Rationale: the pre-registered
argument for re-runs holds unchanged — a failed attempt has no grade, so re-running cannot select
outcomes — and a provider-wide outage is the same kind of event as the pre-registered
insufficient-balance halt, which is resumed with the same command. Trials affected per
configuration: flash-nothink A 13, B 12, C 16, D 11, E 12; flash-think A 19, B 15, C 8, D 12,
E 5; v4-pro-think A 14, E 12.

**All re-run attempts (449, no grade, $0):** 447 from the outage above, and 2 earlier attempts of
`deepseek-v4-pro-think__A__blind_005_new_payment_provider_missing_from_stats__r3`
(2026-12-07 13:56 and 13:59 UTC, same error, its 3rd attempt was graded `fail`). Every attempt is
kept in `trials.jsonl` with its trajectory log in `trials/`.

**Harness limitation found (not changed, the checkout is locked):** `harness_error` reasons record
only the outer `ExceptionGroup`, so the HTTP status of provider errors is lost and the 402 halt
cannot trigger; and there is no built-in stop after consecutive provider errors. Fixed after the
run, outside `prereg-v1` (the commit after the M3 results): `harness_error` reasons now carry the
innermost exception and its HTTP status, `run_matrix.py --max-consecutive-errors` (default 3) halts
the matrix, and a failed trial is retried only after every not-yet-attempted trial.

## After the run: security fixes to the tool code (2026-12-09)

An external security review after M3 found that the SQL guard (`src/pg_diag_mcp/safety.py`)
classified `SELECT ... INTO` (which creates a table) as a read, and that its function denylist
missed several server-file, replication, WAL, statistics-reset and statistics-import functions.
In the benchmark setup PostgreSQL itself refused or rolled back all of them (`READ ONLY`
transaction, `mcp_readonly` privileges), with one exception: `pg_logical_emit_message(false, ...)`
writes WAL that `ROLLBACK` does not undo. The guard was fixed on `main` after the results commit:
`SELECT ... INTO` is a forbidden statement, and those function families are blocked by name or
prefix. HypoPG functions stay allowed on purpose (Profile E simulates indexes with them).

**This changes the frozen tool code, after the run; the published results are unaffected.** All
360 trials ran on the tool code of `m1-freeze` (identical at `prereg-v1`); both tags are unchanged
and a re-run must start from a clean `prereg-v1` checkout, which still has the original guard.
Replaying every SQL string the agents sent in M3 (12,163) through the new guard: no `SELECT ...
INTO` anywhere; the only newly refused calls are 10 `pg_restore_attribute_stats(...)` attempts in
2 Profile E trials, which tried to overwrite planner statistics and were refused by PostgreSQL for
lack of privilege at the time.

**Freeze check.** `run_matrix.py` now enforces "tool code equals `m1-freeze`" only for the blind
split (with `--prereg-tag`, where HEAD must also be the tag). Dev-split runs on later tool code are
allowed, print a note that they are not comparable with M3, and record
`tool_code_matches_m1_freeze` in their git state. Files added beside the frozen code later (the
web console) no longer count as a change.

