| config | n | pass@1 [95% CI] | root cause | unsubmitted | invalid calls | error recovery | median steps | median reduction (pass) | median added index MB (index passes) | tokens in (cache hit) / out (reasoning) | USD (std) | USD actual | USD / pass |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| deepseek-flash-nothink:A | 30 | 53.3% [23.3%, 80.0%] | 50.0% | 0.0% | 24.1% | 91.6% | 9 | 99.8% | 16.9 (n=9) | 2,749,127 (2,453,956) / 71,567 (0) | 0.1892 | 0.0946 | 0.0118 |
| deepseek-flash-nothink:B | 30 | 50.0% [20.0%, 80.0%] | 46.7% | 0.0% | 23.1% | 94.5% | 9 | 99.8% | 16.9 (n=11) | 2,648,861 (2,358,212) / 70,307 (0) | 0.1857 | 0.0929 | 0.0124 |
| deepseek-flash-nothink:C | 30 | 73.3% [46.7%, 96.7%] | 66.7% | 0.0% | 19.6% | 87.0% | 7 | 98.8% | 16.9 (n=10) | 2,244,814 (1,953,988) / 65,681 (0) | 0.1778 | 0.0889 | 0.0081 |
| deepseek-flash-nothink:D | 30 | 56.7% [30.0%, 83.3%] | 46.7% | 0.0% | 17.2% | 86.3% | 11 | 99.8% | 16.9 (n=11) | 2,880,372 (2,619,776) / 73,581 (0) | 0.1822 | 0.0911 | 0.0107 |
| deepseek-flash-nothink:E | 30 | 76.7% [50.0%, 100.0%] | 80.0% | 0.0% | 13.5% | 100.0% | 13.5 | 98.8% | 16.9 (n=8) | 3,834,870 (3,532,672) / 102,999 (0) | 0.2355 | 0.1177 | 0.0102 |
| deepseek-flash-think:A | 30 | 76.7% [50.0%, 100.0%] | 73.3% | 0.0% | 20.3% | 82.5% | 8 | 98.8% | 16.9 (n=10) | 2,940,493 (2,645,504) / 293,358 (224,129) | 0.4564 | 0.2282 | 0.0198 |
| deepseek-flash-think:B | 30 | 80.0% [50.0%, 100.0%] | 73.3% | 0.0% | 21.1% | 80.7% | 9 | 98.8% | 29.7 (n=6) | 2,680,056 (2,385,920) / 300,883 (231,213) | 0.4636 | 0.2318 | 0.0193 |
| deepseek-flash-think:C | 30 | 80.0% [50.0%, 100.0%] | 76.7% | 0.0% | 19.7% | 71.2% | 8 | 98.8% | 16.9 (n=9) | 2,666,798 (2,372,608) / 282,863 (214,410) | 0.4419 | 0.2210 | 0.0184 |
| deepseek-flash-think:D | 30 | 80.0% [50.0%, 100.0%] | 70.0% | 0.0% | 17.8% | 77.0% | 11 | 99.3% | 16.9 (n=9) | 3,453,704 (3,174,144) / 291,011 (211,930) | 0.4521 | 0.2261 | 0.0188 |
| deepseek-flash-think:E | 30 | 90.0% [70.0%, 100.0%] | 90.0% | 0.0% | 14.7% | 98.5% | 15.5 | 98.8% | 16.9 (n=10) | 7,375,138 (6,926,848) / 442,449 (341,063) | 0.7070 | 0.3535 | 0.0262 |
| deepseek-v4-pro-think:A | 30 | 80.0% [50.0%, 100.0%] | 80.0% | 0.0% | 14.6% | 89.9% | 10.5 | 98.8% | 16.9 (n=9) | 5,989,294 (5,604,480) / 410,233 (349,797) | 2.3791 | 1.1895 | 0.0991 |
| deepseek-v4-pro-think:E | 30 | 76.7% [53.3%, 96.7%] | 76.7% | 10.0% | 15.6% | 84.6% | 25 | 98.8% | 37.9 (n=6) | 13,649,262 (12,956,928) / 517,117 (410,637) | 3.5318 | 1.7659 | 0.1536 |

| family | comparison | a − b pass@1 [CI] | p (sign-flip) | p (Holm) | margin | non-inferior | sequence: confirmed |
|---|---|---|---|---|---|---|---|
| H1 | H1-flash-nothink: deepseek-flash-nothink:A vs deepseek-flash-nothink:E | -23.3% 95.00% [-56.7%, 10.0%] | 0.2500 | 0.7500 | — | — | — |
| H1 | H1-flash-think: deepseek-flash-think:A vs deepseek-flash-think:E | -13.3% 95.00% [-36.7%, 0.0%] | 0.5000 | 1.0000 | — | — | — |
| H1 | H1-v4-pro-think: deepseek-v4-pro-think:A vs deepseek-v4-pro-think:E | 3.3% 95.00% [-10.0%, 20.0%] | 1.0000 | 1.0000 | — | — | — |
| H2 | H2a: deepseek-flash-nothink:A vs deepseek-flash-think:E | -36.7% 95.00% [-66.7%, -10.0%] | 0.0625 | 0.1875 | -25.0% | False | 1: False |
| H2 | H2b-think: deepseek-flash-think:A vs deepseek-v4-pro-think:E | 0.0% 95.00% [-13.3%, 13.3%] | 1.0000 | 1.0000 | -25.0% | True | 2: False |
| H2 | H2b-nothink: deepseek-flash-nothink:A vs deepseek-v4-pro-think:E | -23.3% 95.00% [-53.3%, 6.7%] | 0.2500 | 0.5000 | -25.0% | False | 3: False |
| H2-sensitivity | H2a-bonferroni: deepseek-flash-nothink:A vs deepseek-flash-think:E | -36.7% 98.33% [-73.3%, -6.7%] | 0.0625 | 0.1875 | -25.0% | False | — |
| H2-sensitivity | H2b-think-bonferroni: deepseek-flash-think:A vs deepseek-v4-pro-think:E | 0.0% 98.33% [-16.7%, 16.7%] | 1.0000 | 1.0000 | -25.0% | True | — |
| H2-sensitivity | H2b-nothink-bonferroni: deepseek-flash-nothink:A vs deepseek-v4-pro-think:E | -23.3% 98.33% [-63.3%, 13.3%] | 0.2500 | 0.5000 | -25.0% | False | — |
| ablation | H3-hints-flash-nothink: deepseek-flash-nothink:A vs deepseek-flash-nothink:B | 3.3% 95.00% [-10.0%, 20.0%] | 1.0000 | 1.0000 | — | — | — |
| ablation | H3-hints-flash-think: deepseek-flash-think:A vs deepseek-flash-think:B | -3.3% 95.00% [-13.3%, 0.0%] | 1.0000 | 1.0000 | — | — | — |
| ablation | H4-budget-flash-nothink: deepseek-flash-nothink:A vs deepseek-flash-nothink:C | -20.0% 95.00% [-43.3%, -3.3%] | 0.1250 | 0.7500 | — | — | — |
| ablation | H4-budget-flash-think: deepseek-flash-think:A vs deepseek-flash-think:C | -3.3% 95.00% [-13.3%, 0.0%] | 1.0000 | 1.0000 | — | — | — |
| ablation | H5-coarse-flash-nothink: deepseek-flash-nothink:A vs deepseek-flash-nothink:D | -3.3% 95.00% [-20.0%, 13.3%] | 1.0000 | 1.0000 | — | — | — |
| ablation | H5-coarse-flash-think: deepseek-flash-think:A vs deepseek-flash-think:D | -3.3% 95.00% [-13.3%, 0.0%] | 1.0000 | 1.0000 | — | — | — |

Re-run attempts (harness or provider error, no grade): 449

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
