# M3 Pre-Registration (DRAFT — not yet locked)

> **Status: draft.** This file becomes binding when it is committed and tagged `prereg-v1`.
> The dev-set connectivity smoke test (2026-12-07, `results/smoke-20261207`, `dev_001`, Profile A,
> one run per model) is reflected below. No model has been run on the blind set.

## 1. Frozen inputs

| Item | Value |
|---|---|
| Tool code, tool descriptions, error texts | git tag `m1-freeze` = `feee5c1` (everything under `src/pg_diag_mcp` except `bench/`; `run_matrix.py` refuses to run if it differs) |
| System prompt SHA-256 | `6037d59edd9ceaa191d2dc88cb2a0b11cfa4d54fb22ace29e01ff2a4762a05b7` |
| `submit_diagnosis` schema SHA-256 (sorted JSON) | `c48016ec04b773ae5fa4d0d15ee88514d912a4038aead5fb26b424e1cad55f83` |
| Last-turn notice / text-only nudge SHA-256 | `750d0cd9…8d88` / `87d11ced…f756` (pinned in `tests/test_frozen_contract.py`) |
| Scenarios | blind split `blind_001`–`blind_010` (commit `1390048`), authored in an isolated session after `m1-freeze`; self-validated (reference and alternates pass, every negative fails) |
| Harness, grader, model registry, statistics | the `prereg-v1` commit; a blind run requires HEAD = `prereg-v1` and a clean tree (`check_blind_allowed`) |

## 2. Models

Only DeepSeek's first-party API is used (one key, direct calls, no reseller or membership
channel), so every configuration shares the same system prompt bytes and exact token billing.

| Registry name | Request | Parameters | Role |
|---|---|---|---|
| `deepseek-chat` | `deepseek/deepseek-chat` | `temperature = 0` (non-thinking) | Model 1 |
| `deepseek-reasoner` | `deepseek/deepseek-reasoner` | no sampling parameters (thinking mode ignores them); `reasoning_content` passed back verbatim on every later request of the tool loop | Model 2 |

**Served model (verified 2026-12-07).** `GET /models` lists only `deepseek-flash`
(DeepSeek-V4.1-Flash) and `deepseek-v4-pro`; DeepSeek's changelog (2026-04-24) announced the
retirement of the names `deepseek-chat` / `deepseek-reasoner`. Both names are still accepted:
every response in the smoke test reported `model = deepseek-flash` with the same
`system_fingerprint` (`bc19ba97…`); `deepseek-chat` answers without reasoning, `deepseek-reasoner`
returns `reasoning_content` and `completion_tokens_details.reasoning_tokens` (effort: provider
default `high`, not sent). **Model 1 and Model 2 are therefore the same base model in
non-thinking vs thinking mode**, not a small vs a large model; H2 is worded accordingly.
Every response's served model and fingerprint is logged; if DeepSeek retires the legacy names or
re-maps them mid-run, the matrix stops on the resulting errors and the change is disclosed — the
names are not silently replaced. Thinking is adaptive: in the smoke test 2 of 8 reasoner steps
carried no reasoning (`reasoning_tokens = 0`); those turns are sent back without
`reasoning_content`, which the API accepts, and are counted (`reasoning_missing_steps`).

**Disclosure — tuning bias.** The dev-set dry runs (DESIGN.md 5.4, five runs, Profiles A, D, E)
were made with `deepseek-chat`, and several tool changes before the final `m1-freeze` were
motivated by its behaviour. Model 2 never took part in any dry run. The blind scenarios were
written after the freeze by a session that had no access to the tuning history.

## 3. Design

- Matrix: 2 models × 5 profiles (A–E, DESIGN.md 5.2) × 10 blind scenarios × K = 3 runs = **300
  trials**, order shuffled with seed `20261207` (plan SHA-256 recorded in `plan.json`), executed
  strictly sequentially on one PostgreSQL instance.
- Per trial: fresh clone + workload replay, fresh MCP server process, `max_steps = 25` with the
  fixed last-turn notice, `submit_diagnosis` injected by the harness, grading on a separate clone.
- Retries: a trial that ends without a grade because the harness or the provider failed
  (`harness_error`, e.g. an API error after LiteLLM's 3 retries) is re-run from scratch on a fresh
  clone, at most twice; the failed attempt has no grade, so re-running cannot select outcomes.
  Graded and unsubmitted trials are final. An insufficient-balance error (HTTP 402) halts the
  matrix (resume after top-up). All attempts are logged and disclosed.
- Budget: hard cap **$25** (standard price, section 6) via `--max-cost-usd 25`. If the cap stops the
  matrix, the report covers the completed trials and says so.

## 4. Hypotheses

Scoring: a trial scores 1 if the grader returns `pass`, 0 for `fail`, `invalid_submission` and
`unsubmitted`. `ungradable`, exhausted `harness_error` and `cost_limit` trials are excluded and
listed. **pass@1** of a configuration = mean over scenarios of the per-scenario mean over runs.

- **H1 (primary).** Within each model, Profile A has a higher blind-set pass@1 than Profile E
  (community single-tool baseline). Two tests (chat, reasoner), Holm-corrected within H1.
  Supported for a model when the paired 95% CI of A − E lies above 0 *and* the Holm-adjusted
  sign-flip p < 0.05. Reported alongside: invalid-call rate, steps, USD per pass.
- **H2 (co-primary, non-inferiority).** Model 1 + A is non-inferior to Model 2 + E: lower bound of
  the paired 95% CI of (Model 1·A − Model 2·E) > **−0.25**. Superiority is claimed only if the
  lower bound > 0. Interpretation: whether the tool design compensates for not thinking (same
  base model, see section 2) — not a claim about smaller vs larger models.
- **H3–H5 (secondary, exploratory power).** A vs B (error hints), A vs C (output budget and
  trimming), A vs D (coarse vs 13 fine-grained tools), each per model: six tests, Holm-corrected
  as one family. Reported with CIs; no headline claims.

Comparison definitions: `docs/prereg_hypotheses.toml` (read by `scripts/bench_report.py`).

### Why the H2 margin is 25 points

Simulated with this repository's code (`stats.simulate_half_width` and the same bootstrap), N = 10
scenarios, K = 3 runs, 2,000 bootstrap resamples, 300 simulated experiments per case:

| Per-scenario pass probabilities | Median 95% CI half-width (90th pct.) |
|---|---|
| homogeneous 0.6, no true difference | 0.30 (0.35) |
| homogeneous 0.75, no true difference | 0.27 (0.32) |
| dev-like heterogeneous (DeepSeek A vs E frequencies from dry runs 3–5) | 0.37 (0.40) |
| polarized, 5 easy (0.9) / 5 hard (0.2), no true difference | 0.22 (0.27) |

Probability of declaring non-inferiority:

| True situation | δ = 0.15 | 0.20 | 0.25 | 0.30 |
|---|---|---|---|---|
| equal, homogeneous 0.65 | 0.11 | 0.19 | 0.30 | 0.40 |
| equal, polarized (6 × 0.9 / 4 × 0.2) | 0.27 | 0.39 | 0.67 | 0.74 |
| Model 1·A 10 points worse (polarized) | 0.21 | 0.35 | 0.61 | 0.71 |
| Model 1·A 20 points better | 0.49 | 0.67 | 0.85 | 0.92 |
| Model 1·A 30 points worse | 0.00 | 0.00 | 0.00 | 0.01 |

A 15-point margin would almost never be met even when the two configurations are equal (false
negative ≈ 75–90%). 25 points keeps the error rate at the boundary (30 points worse) near 0 and
gives a reasonable chance to detect true parity on a polarized benchmark. **The design detects
only large effects**: superiority (CI > 0) needs a true difference of roughly 30 points or more.
This limitation is stated in every report.

## 5. Statistics

- 95% CIs: two-stage cluster bootstrap, 10,000 resamples, seed `20261207`. Stage 1 resamples the
  10 scenarios with replacement; stage 2 resamples each drawn scenario's K runs with replacement.
  Paired comparisons use the same scenario draw for both configurations; percentile interval.
- p-values: exact two-sided sign-flip permutation test on the 10 per-scenario differences of mean
  pass rates (all 2¹⁰ = 1,024 sign assignments).
- Multiplicity: Holm–Bonferroni within each family (H1: 2 tests; ablations: 6 tests); H2 is a
  single pre-specified non-inferiority test.
- Secondary metrics (descriptive, with the same bootstrap where a CI is shown): root-cause accuracy,
  `unsubmitted_rate`, median block reduction of passing fixes, added index size, steps, tool calls,
  invalid-call rate, error self-recovery rate (an erroring tool call followed within the next two
  tool calls by an error-free call of the same tool), tokens (input split into cache hit / miss,
  output with reasoning tokens), USD, USD per pass.
- Dev and blind results are always reported in separate tables; headline claims use blind only.

## 6. Cost accounting

- Costs are computed by the harness from the provider's own usage fields
  (`prompt_cache_hit_tokens`, `prompt_cache_miss_tokens`, `completion_tokens`, reasoning tokens as
  part of output) and the locked prices in `src/pg_diag_mcp/bench/model_registry.toml`, never from
  a client library's price table.
- Locked prices (DeepSeek pricing page, retrieved 2026-12-07, USD per 1M tokens, `deepseek-flash`):
  input cache hit 0.006, input cache miss 0.30, output 1.20. Both registry names are served by
  `deepseek-flash` (section 2), so both use this price. The account is billed in CNY; the USD list
  price is the reporting convention, not a reconstruction of the CNY invoice.
- DeepSeek has a time-of-day tariff (off-peak = 50% of peak; peak = 01:00–04:00 and 06:00–10:00 UTC,
  Monday–Friday, excluding Chinese public holidays). **All reported USD figures use the standard
  (peak = full) price**, so costs are reproducible and comparable whatever time a trial ran. Each
  model response additionally logs its UTC start time, `tariff_period` and the tariff-adjusted
  cost (`cost_usd_actual`; public holidays not modelled) for reconciliation with the real bill.
- Smoke test, measured (standard price; cost recomputed from the logged usage matches the
  record exactly): `deepseek-chat` 6 steps, 40,324 input tokens (81% cache hits), 1,204 output,
  **$0.0039**; `deepseek-reasoner` 8 steps, 68,609 input (83% hits), 4,115 output of which 1,998
  reasoning, **$0.0088** (2.25× non-thinking). Both passed (−99.9% / −100.0% blocks).
- Budget estimate: the dry-run average trial is ~2.6–3× `dev_001`'s input (105k–124k tokens), so
  non-thinking ≈ $0.008–0.012 and thinking ≈ $0.02–0.03 per trial → 150 + 150 trials ≈ $4.5–6.5,
  **≈ $5–8 with Profile C's uncapped outputs; hard cap $25.** At off-peak hours the real charge is
  half of that.

## 7. Artefacts

`results/<run>/plan.json` (plan, model specs, git state), `trials.jsonl` (one record per
attempt), `trials/<trial>__a<n>.jsonl` (full trajectory: every request's usage, cost, served model,
reasoning content, tool calls and outputs, grader receipt), `report.md` / `report.json`
(`scripts/bench_report.py results/<run> --hypotheses docs/prereg_hypotheses.toml`).
