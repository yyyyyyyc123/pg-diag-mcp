# M3 blind run (`prereg-v1`)

Pre-registered run of 3 DeepSeek configurations × profiles × 10 blind scenarios × K = 3
(360 trials), produced by the command in `docs/PREREGISTRATION.md` from the commit tagged
`prereg-v1` (`4c751f2`). Run 2026-12-07 – 2026-12-08, $9.4022 at standard price.

| File | Content |
|---|---|
| `plan.json` | the shuffled plan (plan SHA-256 `3024db65…40db`), model specs, prices, system prompt SHA, git state at start |
| `trials.jsonl` | one line per attempt (809: 360 final + 449 ungraded re-run attempts), in run order |
| `report.md` / `report.json` | `scripts/bench_report.py results/m3-blind --hypotheses docs/prereg_hypotheses.toml`; `report.md` ends with the run notes |
| `DEVIATIONS.md` | pauses, the 2026-12-07 provider outage and the `--max-retries` deviation |
| `sensitivity-any-fix-type.json` | exploratory, not pre-registered (2026-12-09): the 46 submissions failed on fix type, re-graded on fresh clones with every fix type allowed (`scripts/regrade_any_fix_type.py`); 8 blind_009 rewrites would pass. `trials.jsonl` and the report are unchanged |
| `trials-and-runlog.tar.xz` | every trajectory log (`trials/<trial_id>__a<attempt>.jsonl`, 809 files, 30 MB unpacked, byte-identical to the run) and `run.log` (local home-directory prefixes in its two `KeyboardInterrupt` tracebacks replaced by `~`; nothing else changed) |

The archive is committed so the run can be audited from a clone alone:

```bash
cd results/m3-blind
shasum -a 256 trials-and-runlog.tar.xz   # 72213b3734913399dbc71079561acc0dffa03cd0e9a8b83a24bff7cfa8ca94ff
tar -xJf trials-and-runlog.tar.xz        # creates trials/ and run.log (both git-ignored)
python ../../scripts/bench_report.py . --hypotheses ../../docs/prereg_hypotheses.toml
```

The error-recovery column of the report reads the trajectory logs, so extract the archive before
regenerating the report. Every trajectory log starts with a `meta` event (model spec, request
parameters, system prompt SHA, plan SHA, attempt) and ends with a `grade` event; model steps carry
the served model, `system_fingerprint`, token usage (cache hit / miss, reasoning) and cost.
