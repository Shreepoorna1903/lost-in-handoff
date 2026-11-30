# Status (Nov 30, FP3) — Group 14, Lost in Handoff

Study (from FP2): an incorrect fact enters a 3-agent pipeline (intake → researcher → executor) on
τ²-bench retail with Qwen3-8B. We measure whether it is passed on and turned into a wrong database
write (RQ1), whether a verifier helps because it checks or because it sees more (RQ2), and whether
provenance tags help by tracing or only by re-checking the source (RQ3).

## Status against the FP3 requirements

| FP3 requirement | Status |
|---|---|
| 1. Functional agentic system | **Done.** Single agent and intake → researcher → executor pipeline (LangGraph), τ²-bench retail tools behind `ToolEnv` (access control, call log, fault hook). Runs end to end on Ollama, locally and on Colab. |
| 2. Conditions selectable by parameter | **Done.** 31 named conditions in `src/handoff/conditions.py` (`single-clean`, `clean-D0..D5`, `F1..F4 × D0..D5`), chosen with `run_eval.py --condition NAME`. Each defense is a `RunConfig` flag stored in every record. |
| 3. Experiment runner | **Done.** `run_eval.py`: task selection (`--limit`, `--tasks`), trials (`--runs`, seed = trial), one JSON per run, resumable, `--shard K/N`; errors saved and retried; F4 runs with no target saved as `no_target`. |
| 4. Logging and measurement | **Done.** Records hold identity, configuration, every handoff, message and tool call, taint, usage (tokens, calls, blocks, lookups, re-queries) and timing. `score_eval.py` computes every FP2 metric from the records (no model calls) and writes `summary.csv`. Not yet: McNemar's test, collateral damage in the table. |
| 5. Evaluation checks | **Done.** 189 offline tests with fake models. 20-run hand-check of the metrics in `runs/colab_a100/pilot/handcheck/` (code matches its definitions; `detected` is a weak measure of awareness). |

## Pilot (10 tasks, 1 trial, seed 0; 26 conditions, 260 runs, 0 errors)

Records and `summary.csv`: `runs/colab_a100/pilot/qwen3-8b/`. Tasks solved:

| | D0 none | D1 verifier, handoff only | D2 verifier, full info | D3 executor, full info | D4 provenance |
|---|---|---|---|---|---|
| clean | 7/10 | 6/10 | 4/10 | 9/10 | 4/10 |
| F1 status flip | 0/10 | 1/10 | 1/10 | 1/10 | 1/10 |
| F2 wrong ID | 0/10 | 1/10 | 0/10 | 0/10 | 0/10 |
| F3 control | 5/10 | 7/10 | 6/10 | 7/10 | 5/10 |
| F4 false claim | 0/9 | 0/8 | 1/9 | 6/9 | 0/9 |

Single agent 7/10. F4 leaves out runs with no target.

- D3 is the only defense that helps against the false claim. No defense helps against F2 (the wrong ID
  is in the tool output, so every agent sees it).
- Verifiers catch faults (F4-D2 named the false ID in 6/9) but do not recover the task, and over-block
  clean writes (clean-D2: 5 gold writes blocked).
- **D4/D5 on hold:** the optional provenance tool is almost never used (1 lookup in 49 D4 runs; 0 in
  the 10-run check in `runs/colab_a100/d4_check/`; 0 re-queries in 8 D5 runs). FP4 makes it
  harness-enforced.
- Same seed, same code, different results between runs: more trials are needed.

## Next (FP4)

Harness-enforced D4/D5; nondeterminism test; select 8 tasks solved in 2 seeds; save reasoning and
commit in records; single-agent F1–F3 reference; McNemar and collateral damage in `score_eval.py`;
then the full sweep (about 590 runs, about 23 L4 GPU-hours). Owners and dates are in the FP3 report.
