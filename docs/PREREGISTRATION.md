# M3 Pre-Registration — `prereg-v1` (LOCKED)

> **Status: locked.** This document, `docs/prereg_hypotheses.toml`, the harness, grader, model
> registry and statistics code are fixed at the commit tagged `prereg-v1`; the blind run refuses
> to start from any other commit or from a dirty tree. Locked on 2026-12-07, before any model was
> run on a blind scenario. Deviations found later are disclosed in the report, never edited here.

## 1. Frozen inputs

| Item | Value |
|---|---|
| Tool code, tool descriptions, error texts | git tag `m1-freeze` = `feee5c1` (everything under `src/pg_diag_mcp` except `bench/`; `run_matrix.py` refuses to run if it differs) |
| System prompt SHA-256 | `6037d59edd9ceaa191d2dc88cb2a0b11cfa4d54fb22ace29e01ff2a4762a05b7` |
| `submit_diagnosis` schema SHA-256 (sorted JSON) | `c48016ec04b773ae5fa4d0d15ee88514d912a4038aead5fb26b424e1cad55f83` |
| Last-turn notice / text-only nudge SHA-256 | `750d0cd9…8d88` / `87d11ced…f756` (all four pinned in `tests/test_frozen_contract.py`) |
| Scenarios | blind split `blind_001`–`blind_010` (added in `1390048`), authored in an isolated session after `m1-freeze`; self-validated (reference and alternates pass, every negative fails) |
| Plan | seed `20261207`, 360 trials, plan SHA-256 `3024db65c879875bf53e163cded805bc203ef5476ac311d7c9052d712f8640db` |

Command (run once, resumable with the same arguments):

```
python scripts/run_matrix.py --models deepseek-flash-nothink deepseek-flash-think \
    deepseek-v4-pro-think --model-profiles deepseek-v4-pro-think=A,E --split blind --k 3 \
    --max-cost-usd 25 --prereg-tag prereg-v1 --env-file .env --out results/m3-blind
python scripts/bench_report.py results/m3-blind --hypotheses docs/prereg_hypotheses.toml
```

## 2. Models

Only DeepSeek's first-party API is used (one key, direct calls, no reseller or membership
channel), so every configuration shares the same system prompt bytes and exact token billing.
Current model IDs only: the legacy names `deepseek-chat` / `deepseek-reasoner` (announced for
retirement; both served by `deepseek-flash`, verified 2026-12-07) are not used.

| Registry name | API model | Request parameters | Profiles | Trials |
|---|---|---|---|---|
| `deepseek-flash-nothink` | `deepseek-flash` (DeepSeek-V4.1-Flash) | `temperature = 0`, `thinking = disabled` | A B C D E | 150 |
| `deepseek-flash-think` | `deepseek-flash` | `thinking = enabled`, `reasoning_effort = high`; no sampling parameters (ignored in thinking mode) | A B C D E | 150 |
| `deepseek-v4-pro-think` | `deepseek-v4-pro` (DeepSeek-V4-Pro) | `thinking = enabled`, `reasoning_effort = high` | A E | 60 |

In thinking mode `reasoning_content` is sent back verbatim on every later request of the tool loop
(the harness refuses to send a turn whose reasoning it lost). Thinking is adaptive: a turn may
carry no reasoning (`reasoning_tokens = 0`); such turns are counted (`reasoning_missing_steps`).
Every response's served model and `system_fingerprint` are logged; if the provider re-maps or
retires a model mid-run, the resulting errors stop the matrix and the change is disclosed.

**Smoke test** (2026-12-07, dev split, `dev_001`, Profile A, one run each;
`results/smoke2-20261207`): all three passed. `flash-nothink`: served `deepseek-flash`, 0 reasoning
steps, 6 steps, $0.0040. `flash-think`: served `deepseek-flash` (same fingerprint `bc19ba97…`),
5 of 7 steps with reasoning (1,424 reasoning tokens), $0.0069. `v4-pro-think`: served
`deepseek-v4-pro` (fingerprint `d400d062…`), 5 of 5 steps with reasoning, $0.0186. For every
step, cache hit + miss = prompt tokens and the cost recomputed from the logged usage equals the
recorded cost.

**Disclosure — tuning bias.** The dev-set dry runs (DESIGN.md 5.4, five runs, Profiles A, D, E)
used `deepseek-chat`, which DeepSeek now serves as `deepseek-flash` in non-thinking mode; the
dry-run logs did not record the served model, so the exact model behind them is not known.
Several tool changes before the final `m1-freeze` were motivated by those runs, which favours
`deepseek-flash-nothink` if anything. `deepseek-flash-think` and `deepseek-v4-pro-think` never
took part in a dry run. The blind scenarios were written after the freeze by a session without
access to the tuning history.

## 3. Design

- Matrix: 3 model configurations; `flash-nothink` and `flash-think` × 5 profiles (A–E, DESIGN.md
  5.2), `v4-pro-think` × {A, E}; × 10 blind scenarios × K = 3 runs = **360 trials**, shuffled
  once with seed `20261207` (models, profiles and scenarios interleaved), executed strictly
  sequentially on one PostgreSQL instance.
- Per trial: fresh clone + workload replay, fresh MCP server process, `max_steps = 25` with the
  fixed last-turn notice, `submit_diagnosis` injected by the harness, grading on a separate clone.
- Re-runs: a trial that ends without a grade because the harness or the provider failed
  (`harness_error`, e.g. an API error after LiteLLM's 3 retries) is re-run from scratch on a fresh
  clone, at most twice; the failed attempt has no grade, so re-running cannot select outcomes.
  Graded and unsubmitted trials are final. An insufficient-balance error (HTTP 402) halts the
  matrix; it is resumed with the same command. All attempts are logged and disclosed.
- Budget: hard cap **$25** at standard price (section 6). A trial starts only if the remaining
  budget covers the most expensive trial seen so far for its model; a trial stops before a
  request that would cross the cap (`cost_limit`, excluded) and the matrix halts. If the cap
  stops the run, the report covers the completed trials and says so.

## 4. Hypotheses

Scoring: a trial scores 1 if the grader returns `pass`, 0 for `fail`, `invalid_submission` and
`unsubmitted`. `ungradable`, exhausted `harness_error` and `cost_limit` trials are excluded and
listed. **pass@1** of a configuration = mean over scenarios of the per-scenario mean over runs.
All comparisons are paired over the same 10 scenarios (`docs/prereg_hypotheses.toml`).

- **H1 (primary, 3 tests).** Within each model configuration, Profile A has a higher pass@1 than
  Profile E (community single-tool baseline): `flash-nothink`, `flash-think`, `v4-pro-think`.
  Supported for a configuration when the Holm-adjusted (3 tests) sign-flip p < 0.05 *and* the
  paired 95% CI of A − E lies above 0. Reported alongside: invalid-call rate, steps, USD per pass.
- **H2 (co-primary, non-inferiority, margin −0.25).** Fixed-sequence testing, each step at the
  full 95% level; a step is confirmatory only if it and every earlier step hold (familywise error
  ≤ 5% without splitting α):
  1. **H2a** — `flash-nothink:A` vs `flash-think:E` (same base model): do the tools compensate
     for not thinking?
  2. **H2b-think** — `flash-think:A` vs `v4-pro-think:E`: does the lighter model with good tools
     reach the flagship model given only raw SQL?
  3. **H2b-nothink** — `flash-nothink:A` vs `v4-pro-think:E`: the same without thinking.

  Non-inferior when the lower bound of the paired 95% CI of a − b exceeds −0.25. Superiority is
  claimed only if the lower bound exceeds 0. Sensitivity analysis (not confirmatory): the same
  three with Bonferroni 98.33% intervals.
- **H3–H5 (secondary).** A vs B (error hints), A vs C (output budget and trimming), A vs D (7
  coarse vs 13 fine-grained tools), on the two configurations that run all five profiles
  (`flash-nothink`, `flash-think`): six tests, Holm-corrected as one family. Reported with CIs;
  no headline claims.

### Why the H2 margin is 25 points

Simulated with this repository's code (`stats.simulate_half_width`, the same bootstrap), N = 10
scenarios, K = 3 runs, 2,000 bootstrap resamples, 300 simulated experiments per case:

| Per-scenario pass probabilities | Median 95% CI half-width (90th pct.) |
|---|---|
| homogeneous 0.6, no true difference | 0.30 (0.35) |
| homogeneous 0.75, no true difference | 0.27 (0.32) |
| dev-like heterogeneous (DeepSeek A vs E frequencies from dry runs 3–5) | 0.37 (0.40) |
| polarized, 5 easy (0.9) / 5 hard (0.2), no true difference | 0.22 (0.27) |

Probability of declaring non-inferiority (95% CI):

| True situation | δ = 0.15 | 0.20 | 0.25 | 0.30 |
|---|---|---|---|---|
| equal, homogeneous 0.65 | 0.11 | 0.19 | 0.30 | 0.40 |
| equal, polarized (6 × 0.9 / 4 × 0.2) | 0.27 | 0.39 | 0.67 | 0.74 |
| a 10 points worse (polarized) | 0.21 | 0.35 | 0.61 | 0.71 |
| a 20 points better | 0.49 | 0.67 | 0.85 | 0.92 |
| a 30 points worse | 0.00 | 0.00 | 0.00 | 0.01 |

At δ = 0.25, Bonferroni 98.33% intervals for the three H2 tests would lower these to 0.19
(equal, homogeneous), 0.46 (equal, polarized) and 0.69 (20 points better), with 0.00 at 30 points
worse — which is why H2 uses a fixed sequence instead. A 15-point margin would almost never be met even when the two
configurations are equal. **The design detects only large effects**: superiority (CI > 0) needs a
true difference of roughly 30 points or more. This limitation is stated in every report.

## 5. Statistics

- CIs: two-stage cluster bootstrap, 10,000 resamples, seed `20261207`. Stage 1 resamples the 10
  scenarios with replacement; stage 2 resamples each drawn scenario's K runs with replacement.
  Paired comparisons use the same scenario draw for both configurations; percentile interval.
- p-values: exact two-sided sign-flip permutation test on the 10 per-scenario differences of mean
  pass rates (all 2¹⁰ = 1,024 sign assignments).
- Multiplicity: Holm–Bonferroni within H1 (3 tests) and within the ablation family (6 tests);
  fixed sequence within H2.
- Secondary metrics (descriptive): root-cause accuracy, `unsubmitted_rate`, median block reduction
  of passing fixes, **median added index size (MB) of passing index fixes** (`added_index_bytes`),
  steps, tool calls, invalid-call rate, error self-recovery rate (an erroring tool call followed
  within the next two tool calls by an error-free call of the same tool), tokens (input split into
  cache hit / miss, output with reasoning tokens), USD, USD per pass.
- Dev and blind results are always reported in separate tables; headline claims use blind only.

## 6. Cost accounting

- Costs are computed by the harness from the provider's own usage fields
  (`prompt_cache_hit_tokens`, `prompt_cache_miss_tokens`, `completion_tokens`; reasoning tokens
  are part of output) and the locked prices in `src/pg_diag_mcp/bench/model_registry.toml`
  (DeepSeek pricing page, retrieved 2026-12-07, USD per 1M tokens, peak column):

  | Model | input cache hit | input cache miss | output |
  |---|---|---|---|
  | `deepseek-flash` | 0.006 | 0.30 | 1.20 |
  | `deepseek-v4-pro` | 0.044 | 1.32 | 3.96 |

- DeepSeek's time-of-day tariff (off-peak = 50% of peak; peak = 01:00–04:00 and 06:00–10:00 UTC,
  Monday–Friday, excluding Chinese public holidays) does not enter the reported figures: **all
  reported USD use the standard (peak = full) price**, so costs are reproducible and comparable
  whatever time a trial ran. Each response additionally logs its UTC start time, `tariff_period`
  and the tariff-adjusted cost (`cost_usd_actual`; public holidays not modelled). The account is
  billed in CNY; the USD list price is the reporting convention, not a reconstruction of the
  invoice.
- Budget estimate: the smoke-test trial (`dev_001`, an easy scenario) used ~30k–55k input tokens;
  the dev dry runs averaged ~2.6–3× that. Per trial ≈ $0.012 (flash-nothink), $0.021
  (flash-think), $0.056 (v4-pro-think) → 150 + 150 + 60 trials ≈ $8.5, **≈ $8–12 allowing for
  Profile C's uncapped outputs; hard cap $25.**

## 7. Artefacts

`results/m3-blind/plan.json` (plan, model specs, git state), `trials.jsonl` (one record per
attempt), `trials/<trial>__a<n>.jsonl` (full trajectory: every request's usage, cost, served model,
reasoning content, tool calls and outputs, grader receipt), `report.md` / `report.json`.
