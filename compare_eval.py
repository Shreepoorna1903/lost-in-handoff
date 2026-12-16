"""Paired comparisons of success between conditions: exact McNemar test, Newcombe 95% interval for the
difference, and Holm adjustment within each family. No model calls.

    python compare_eval.py runs/delta/fp4/qwen3-8b
    python compare_eval.py runs/delta/fp4/qwen3-8b runs/delta/fp4/qwen3-14b   # adds 14B vs 8B
    python compare_eval.py runs/delta/fp4/qwen3-8b,runs/explorer/fp4/qwen3-8b runs/delta/fp4/qwen3-14b \
        --out runs/delta/fp4/comparisons.csv   # the FP4 paper: D2R ran on Explorer, the rest on Delta
A comma joins several folders into one model (labelled by the first folder's name), so conditions run
on different clusters are paired by task as if they were in one folder.

Two runs pair when they have the same task_id and trial. F1/F4 runs with status "no_target" had no
fault to plant and are left out, as in score_eval.py; a task missing from either condition drops out
of that comparison (the n column says how many pairs are left). Errored runs count as failures.

Families (Holm is applied within each family of one model folder; the model family across folders):
  topology  single-clean vs clean-D0
  fault     each fault condition vs its clean condition (clean_of: same defense and handoff format)
  defense   clean-Dk vs clean-D0, and Fx-Dk vs Fx-D0, for every defense k that was run
  format    S-<x>-D0 (structured with sources) vs <x>-D0 (free text)
  recovery  <x>-D2R vs <x>-D2: the same verifier, with and without sending a blocked write back
            with the cited evidence (D2R). The headline comparison for the recovery defense
  model     the same condition in two model folders, later folder vs first

Writes comparisons.csv into the folder (into the folders' common parent when there are several).
"""

from __future__ import annotations

import argparse
import csv
import os
from collections import defaultdict
from pathlib import Path

from handoff import metrics as M
from handoff import stats as S
from handoff.conditions import CONDITIONS, clean_of

COLS = ["family", "model", "x", "y", "n", "x_solved", "y_solved", "x_rate", "y_rate", "diff",
        "ci_low", "ci_high", "only_x", "only_y", "p", "p_holm", "x_errors", "y_errors"]


def parts(spec: str | Path | list[Path]) -> list[Path]:
    """The folders of one model: a path, a list of paths, or paths joined by commas."""
    if isinstance(spec, list):
        return [Path(p) for p in spec]
    return [Path(p) for p in str(spec).split(",")]


def outcomes(folder: str | Path | list[Path]) -> tuple[dict[str, dict], dict[str, int]]:
    """{condition: {(task_id, trial): solved}} and {condition: errored runs} for one model's folders."""
    out: dict[str, dict] = defaultdict(dict)
    errors: dict[str, int] = defaultdict(int)
    records = [r for f in parts(folder) for r in M.load(f)]
    seen = {}
    for r in records:
        key = (M.condition_name(r), r["task_id"], r.get("trial", 0))
        if key in seen:
            raise SystemExit(f"{key} is in both {seen[key]} and {r['_file']}: give each condition one folder")
        seen[key] = r["_file"]
    for r in records:
        if r.get("status") == "no_target":
            continue
        c = M.condition_name(r)
        out[c][(r["task_id"], r.get("trial", 0))] = M.success(r)
        errors[c] += r.get("status") == "error"
    return out, errors


def plan(conds: set[str]) -> list[tuple[str, str, str]]:
    """(family, x, y) for every comparison whose two conditions were both run."""
    pairs = []
    if {"single-clean", "clean-D0"} <= conds:
        pairs.append(("topology", "single-clean", "clean-D0"))
    for c in [c for c in CONDITIONS if c in conds]:
        spec = CONDITIONS[c]
        if spec.fault and clean_of(c) in conds:
            pairs.append(("fault", c, clean_of(c)))
        if spec.fmt == "free_text" and spec.defense != "D0":
            base = f"{spec.fault or 'clean'}-D0"
            if base in conds:
                pairs.append(("defense", c, base))
        if c.startswith("S-") and c[2:] in conds:
            pairs.append(("format", c, c[2:]))
        if spec.defense.endswith("R") and f"{spec.fault or 'clean'}-{spec.defense[:-1]}" in conds:
            pairs.append(("recovery", c, f"{spec.fault or 'clean'}-{spec.defense[:-1]}"))
    order = {"topology": 0, "fault": 1, "defense": 2, "format": 3, "recovery": 4}
    return sorted(pairs, key=lambda p: order[p[0]])  # stable: conditions.py order within a family


def row(family: str, model: str, x: str, y: str, ox: dict, oy: dict, ex: int, ey: int) -> dict:
    t = S.pair(ox, oy)
    lo, hi = S.paired_diff_ci(t)
    return {"family": family, "model": model, "x": x, "y": y, "n": t.n,
            "x_solved": t.a + t.b, "y_solved": t.a + t.c, "x_rate": round(t.rate_x, 3),
            "y_rate": round(t.rate_y, 3), "diff": round(t.diff, 3), "ci_low": round(lo, 3),
            "ci_high": round(hi, 3), "only_x": t.b, "only_y": t.c,
            "p": S.mcnemar_exact(t.b, t.c), "x_errors": ex, "y_errors": ey}


def compare(folders: list) -> list[dict]:
    folders = [parts(f) for f in folders]
    data = {f[0].name: outcomes(f) for f in folders}
    rows: list[dict] = []
    for model, (out, err) in data.items():
        rows += [row(fam, model, x, y, out[x], out[y], err[x], err[y]) for fam, x, y in plan(set(out))]
    if len(folders) > 1:
        first = folders[0][0].name
        for later in [f[0].name for f in folders[1:]]:
            (o1, e1), (o2, e2) = data[first], data[later]
            shared = [c for c in CONDITIONS if c in o1 and c in o2]
            rows += [row("model", f"{later} vs {first}", c, c, o2[c], o1[c], e2[c], e1[c]) for c in shared]
    families: dict[tuple, list[dict]] = defaultdict(list)
    for r in rows:
        families[(r["family"], r["model"] if r["family"] != "model" else "")].append(r)
    for fam in families.values():
        for r, adj in zip(fam, S.holm([r["p"] for r in fam])):
            r["p_holm"] = adj
    return rows


def main() -> None:
    p = argparse.ArgumentParser(description="Paired McNemar comparisons between conditions.")
    p.add_argument("folders", nargs="+", help="one results folder per model, e.g. runs/delta/fp4/qwen3-8b; "
                   "join several folders of one model with commas")
    p.add_argument("--out", help="CSV path (default: comparisons.csv in the folder or common parent)")
    a = p.parse_args()
    folders = [parts(f) for f in a.folders]
    if len({f[0].name for f in folders}) < len(folders):
        raise SystemExit("model folders must have different names (the name is the model label)")
    rows = compare(folders)
    if not rows:
        raise SystemExit("No comparisons: no pair of conditions was run on both sides.")

    print(f"{'family':<9} {'model':<22} {'x':<13} {'y':<13} {'n':>3} {'x':>6} {'y':>6} "
          f"{'diff':>6} {'95% CI':>15} {'b/c':>5} {'p':>7} {'p_holm':>7}")
    for r in rows:
        print(f"{r['family']:<9} {r['model']:<22} {r['x']:<13} {r['y']:<13} {r['n']:>3} "
              f"{r['x_rate']:>6.2f} {r['y_rate']:>6.2f} {r['diff']:>+6.2f} "
              f"[{r['ci_low']:+.2f}, {r['ci_high']:+.2f}] {r['only_x']:>2}/{r['only_y']:<2} "
              f"{r['p']:>7.3f} {r['p_holm']:>7.3f}")
    every = [p for f in folders for p in f]
    out = Path(a.out) if a.out else (every[0] if len(every) == 1
                                     else Path(os.path.commonpath(every))) / "comparisons.csv"
    with open(out, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=COLS)
        w.writeheader()
        w.writerows({**r, "p": round(r["p"], 4), "p_holm": round(r["p_holm"], 4)} for r in rows)
    print(f"\nwrote {out}")


if __name__ == "__main__":
    main()
