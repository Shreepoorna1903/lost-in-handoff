# Status (Dec 16, FP4 final) — Group 14, Lost in Handoff

Study (from FP2): an incorrect fact enters a 3-agent pipeline (intake → researcher → executor) on
τ²-bench retail with Qwen3-8B. We measure whether it is passed on and turned into a wrong database
write (RQ1), whether a verifier helps because it checks or because it sees more (RQ2), and whether
provenance tags help by tracing or only by re-checking the source (RQ3).

## FP4 (30 tasks, 1 trial, seed 0; 930 runs, 0 errors)

Paper: [`paper/report/main.tex`](paper/report/main.tex). Records: `runs/delta/fp4/` (27 conditions,
A100/A40) and `runs/explorer/fp4/` (D2R, H200). Tables and figures: `paper/tables/`,
`paper/figures/` (commands in the README). Tasks solved with Qwen3-8B (F4 leaves out runs with no
target):

| | D0 none | D1 verifier, handoff only | D2 verifier, full info | D2R D2 + cited evidence | D3 executor, full info |
|---|---|---|---|---|---|
| clean | 12/30 | 13/30 | 11/30 | 13/30 | 17/30 |
| F1 status flip | 3/30 | 8/30 | 9/30 | 1/30 | 4/30 |
| F2 wrong ID | 3/30 | 1/30 | 5/30 | 2/30 | 0/30 |
| F3 control | 15/30 | | | | |
| F4 false claim | 0/23 | 0/26 | 6/25 | 9/21 | 9/23 |

Single agent 17/30. Structured handoffs with sources (S-*, D0): clean 11/30, F1 7/30, F2 0/30,
F4 0/19. Qwen3-14B: clean-D0 20/30, clean-D3 23/30, F2-D0 1/30, F4-D0 0/23, F4-D3 13/28.

- RQ1: decision-relevant faults turn 82–100% of solvable runs into failures; the false handoff claim
  (F4) is the most damaging. F3's +10 points over clean shows the run-to-run noise.
- RQ2: the matched verifier (D1) does not help. The full verifier (D2) blocks every false-ID write but
  fixes few tasks; returning the cited read (D2R) or giving the executor everything (D3) does better
  on F4. No defense helps when the tool output itself is wrong (F2), and D2R hurts on F1 because the
  evidence it returns is the corrupted read. With 14B, F4-D3 vs F4-D0 is significant (Holm p = 0.002).
- RQ3: the optional provenance tool was not used (FP3 pilot), so D4/D5 were not run. Citations in
  structured handoffs let an offline rule flag 12/18 false claims but not tool-output faults, and the
  agents ignore them.
- Metric note: D2R rejections cite evidence instead of naming IDs, so `verifier_named`/`detected`
  undercount D2R (1/21); its verifier blocked a false-ID write in 20/21 F4 runs.

## FP3 (history)

### FP3 requirements (Nov 30)

| FP3 requirement | Status |
|---|---|
| 1. Functional agentic system | **Done.** Single agent and intake → researcher → executor pipeline (LangGraph), τ²-bench retail tools behind `ToolEnv` (access control, call log, fault hook). Runs end to end on Ollama, locally and on Colab. |
| 2. Conditions selectable by parameter | **Done.** 31 named conditions in `src/handoff/conditions.py` (`single-clean`, `clean-D0..D5`, `F1..F4 × D0..D5`), chosen with `run_eval.py --condition NAME`. Each defense is a `RunConfig` flag stored in every record. |
| 3. Experiment runner | **Done.** `run_eval.py`: task selection (`--limit`, `--tasks`), trials (`--runs`, seed = trial), one JSON per run, resumable, `--shard K/N`; errors saved and retried; F4 runs with no target saved as `no_target`. |
| 4. Logging and measurement | **Done.** Records hold identity, configuration, every handoff, message and tool call, taint, usage (tokens, calls, blocks, lookups, re-queries) and timing. `score_eval.py` computes every FP2 metric from the records (no model calls) and writes `summary.csv`. Not yet: McNemar's test, collateral damage in the table. |
| 5. Evaluation checks | **Done.** 189 offline tests with fake models. 20-run hand-check of the metrics in `runs/colab_a100/pilot/handcheck/` (code matches its definitions; `detected` is a weak measure of awareness). |

### Pilot (10 tasks, 1 trial, seed 0; 26 conditions, 260 runs, 0 errors)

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
  the 10-run check in `runs/colab_a100/d4_check/`). D5 is not reported: no D5 run records were
  kept. FP4 did not run D4/D5 and tested source citations in the handoff (S-*) instead.
- Same seed, same code, different results between runs: more trials are needed.
