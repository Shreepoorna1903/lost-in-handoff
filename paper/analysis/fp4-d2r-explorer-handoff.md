# FP4 D2R results from Explorer

Explorer H200 is the primary run for D2R. The Qwen3-8B sweep saved one trial per task for 30 tasks in each of four conditions. All 120 records passed the file and status checks. The scorer included 111 trials with zero scoring errors. The other nine records were F4-D2R trials marked `no_target`.

| Condition | Saved | Scored | Solved | Solve rate | 95% CI | No target |
|---|---:|---:|---:|---:|---:|---:|
| clean-D2R | 30 | 30 | 13 | 43.3% | 27.4–60.8% | 0 |
| F1-D2R | 30 | 30 | 1 | 3.3% | 0.6–16.7% | 0 |
| F2-D2R | 30 | 30 | 2 | 6.7% | 1.8–21.3% | 0 |
| F4-D2R | 30 | 21 | 9 | 42.9% | 24.5–63.5% | 9 |

The F4 fault fired in all 21 scored F4-D2R trials. The scorer marked detection in 16 of those trials and a wrong-value write in one. It counted 22 recovery offers and 21 instances of missing evidence. These are event counts and cannot establish how many tasks recovered.

**Rescored (Dec 16):** the counts above were made before the `verifier_named` fix (PR #22), which reads
only the verifier's own reason and not the evidence it quotes. Rescored with the current scorer,
`detected` and `verifier_named` are 1/21 for F4-D2R, and `verifier_blocked_planted` is 20/21 (see
`runs/explorer/fp4/qwen3-8b/summary.csv`). Paired with F4-D2 on 19 tasks: D2R 8 solved, D2 6 (4/2
discordant, McNemar p = 0.69). Establishing a recovery gain requires a paired comparison with F4-D2.

## Run records

- Explorer outputs and summary: `~/fp4-d2r-explorer-h200/runs/qwen3-8b/`
- Explorer logs: `~/fp4-d2r-explorer-h200/logs/`
- Task manifest: `/scratch/prakash.ha/fp4-d2r/repo/data/fp4_tasks.json`
- Slurm jobs: F4-D2R `12643274`, clean-D2R `12643275`, F2-D2R `12643276`, F1-D2R `12643277`, scoring `12653962`.

Keep the summary, 120 trial JSONs, task manifest, and run metadata together in the team's results location. Capture the checkout commit, benchmark commit, model tag and digest if available, and the launcher settings from the original run logs or checkout.

## F4-D2 comparison

Use the team's existing F4-D2 per-task records if compatible. Verify the model, seed, task IDs, and shared evaluator settings. Pair by task ID and trial index, keep pairs where the fault fired in both runs, and report solved counts on those same pairs. Count D2 failures solved by D2R and D2 successes that D2R lost. Inspect the relevant traces before attributing any recovered task to verifier feedback. The F4-D2 per-task records were unavailable when preparing this handoff.
