"""The paper's tables and figures, built from summary.csv (score_eval.py) and comparisons.csv
(compare_eval.py). No model calls and no rescoring: rerun those two scripts first when runs change.

    python score_eval.py runs/delta/fp4/qwen3-8b
    python score_eval.py runs/explorer/fp4/qwen3-8b       # D2R, run on Explorer
    python score_eval.py runs/delta/fp4/qwen3-14b
    python compare_eval.py runs/delta/fp4/qwen3-8b,runs/explorer/fp4/qwen3-8b runs/delta/fp4/qwen3-14b \
        --out runs/delta/fp4/comparisons.csv
    python make_figures.py runs/delta/fp4/qwen3-8b,runs/explorer/fp4/qwen3-8b runs/delta/fp4/qwen3-14b \
        --comparisons runs/delta/fp4/comparisons.csv      # -> paper/

The first folder is the main model (the full grid); later folders are compared with it. Folders
joined by a comma are one model whose conditions ran in different places. Needs
matplotlib: uv pip install -e ".[figures]".

Tables (paper/tables/, each as .tex for the report and .md for reading on GitHub):
  success      success rate with Wilson 95% interval, per condition and model
  propagation  fault conditions: fault fired, passed on, wrong-value write, fault-induced failure,
               detected, and, when any condition has them, recovered (over detected runs), caught
               by the source check and supported citations (main model)
  comparisons  paired comparisons: difference, Newcombe 95% interval, McNemar p, Holm-adjusted p
  cost         mean seconds, tokens, LLM calls and tool calls per run, per condition and model
Figures (paper/figures/, .pdf for the report and .png for review):
  success_grid     main model: success by defense, one panel per fault, free text vs structured
  paired_effects   main model: forest plot of the paired differences, by family
  model_compare    success of each condition run on every model, side by side
"""

from __future__ import annotations

import argparse
import csv
import os
from pathlib import Path

import matplotlib

matplotlib.use("Agg")  # files only, no display
import matplotlib.pyplot as plt  # noqa: E402
from matplotlib.lines import Line2D  # noqa: E402

# Reference palette (dataviz skill, light mode): categorical slots 1-2 and chrome inks. Validated as
# a pair (CVD dE 26.6, normal-vision dE 35.2); slot 2 is under 3:1 on white, so every figure also
# separates series by marker shape and the tables carry every number.
BLUE, ORANGE = "#257de0", "#f47230"
INK, INK2, GRID, AXIS = "#191919", "#666666", "#e7e7e7", "#c2c2c2"
SERIES = [(BLUE, "o"), (ORANGE, "s")]  # (color, marker) in fixed order, never cycled

FAULTS = ["clean", "F1", "F2", "F3", "F4"]
DEFENSES = ["D0", "D1", "D2", "D2R", "D3", "D4", "D5"]
FAMILY_TITLE = {"topology": "Single agent vs pipeline", "fault": "Fault vs its clean run",
                "defense": "Defense vs D0", "format": "Structured handoff vs free text",
                "recovery": "Recovery (D2R) vs block (D2)", "model": "Model"}


# ---------------------------------------------------------------- data

def read_csv(path: Path) -> list[dict]:
    with open(path, newline="") as f:
        return list(csv.DictReader(f))


def load_summary(folder: str | Path) -> dict[str, dict]:
    """summary.csv of one model; folders joined by commas (one model run on several clusters) are merged."""
    out: dict[str, dict] = {}
    for part in [Path(p) for p in str(folder).split(",")]:
        path = part / "summary.csv"
        if not path.exists():
            raise SystemExit(f"{path} is missing: run score_eval.py {part} first.")
        for r in read_csv(path):
            if r["condition"] in out:
                raise SystemExit(f"{r['condition']} is in more than one summary.csv for {folder}")
            out[r["condition"]] = r
    return out


def num(v: str) -> float | None:
    return float(v) if v not in ("", None) else None


def ratio(v: str) -> tuple[int, int] | None:
    """'15/20' -> (15, 20); '-' or '' -> None."""
    if not v or "/" not in v:
        return None
    k, n = v.split("/")
    return int(k), int(n)


def sort_key(cond: str) -> tuple:
    """Paper order: single agent, then clean, F1..F4 by defense, then the structured conditions."""
    if cond == "single-clean":
        return (0, 0, 0)
    structured = cond.startswith("S-")
    fault, _, defense = (cond[2:] if structured else cond).rpartition("-")
    return (1 + structured, FAULTS.index(fault) if fault in FAULTS else 9,
            DEFENSES.index(defense) if defense in DEFENSES else 9)


# ---------------------------------------------------------------- tables

def pct(x: float) -> str:
    return f"{100 * x:.0f}"


def frac(v: str) -> str:
    """'15/20' -> '15/20 (75%)'; empty -> '–'."""
    r = ratio(v)
    if r is None:
        return "–"
    k, n = r
    return f"{k}/{n} ({pct(k / n)}%)" if n else "–"


def write_table(out: Path, name: str, caption: str, header: list[str], rows: list[list[str]],
                align: str, bold: list[list[bool]] | None = None) -> None:
    """One table as Markdown and as a booktabs LaTeX tabular."""
    bold = bold or [[False] * len(header) for _ in rows]
    md = [f"**{caption}**", "", "| " + " | ".join(header) + " |",
          "|" + "|".join(":--" if a == "l" else "--:" for a in align) + "|"]
    md += ["| " + " | ".join(f"**{c}**" if b else c for c, b in zip(r, br)) + " |"
           for r, br in zip(rows, bold)]
    (out / f"{name}.md").write_text("\n".join(md) + "\n")

    def tex(s: str, b: bool = False) -> str:
        s = (s.replace("\\", r"\textbackslash{}").replace("%", r"\%").replace("&", r"\&")
             .replace("_", r"\_").replace("–", "--").replace("−", "$-$"))
        return rf"\textbf{{{s}}}" if b else s

    lines = [r"\begin{table}[t]", r"\centering\small", rf"\caption{{{tex(caption)}}}",
             rf"\label{{tab:{name}}}", rf"\begin{{tabular}}{{{align}}}", r"\toprule",
             " & ".join(tex(h) for h in header) + r" \\", r"\midrule"]
    lines += [" & ".join(tex(c, b) for c, b in zip(r, br)) + r" \\" for r, br in zip(rows, bold)]
    lines += [r"\bottomrule", r"\end{tabular}", r"\end{table}"]
    (out / f"{name}.tex").write_text("\n".join(lines) + "\n")


def table_success(out: Path, summaries: dict[str, dict]) -> None:
    models = list(summaries)
    conds = sorted({c for s in summaries.values() for c in s}, key=sort_key)
    rows = []
    for c in conds:
        row = [c]
        for m in models:
            r = summaries[m].get(c)
            row.append("–" if r is None else
                       f"{r['solved']}/{r['runs']} ({pct(float(r['success']))}%) "
                       f"[{pct(float(r['ci_low']))}, {pct(float(r['ci_high']))}]")
        rows.append(row)
    write_table(out, "success", "Task success per condition: solved/runs (rate) [Wilson 95% interval, %]",
                ["Condition", *models], rows, "l" + "r" * len(models))


# FP4 columns (score_eval.py): shown only when some fault condition in the summary has them
OPTIONAL_PROPAGATION = [("recovered", "Recovered"), ("caught_by_source_check", "Caught by source check"),
                        ("supported_citations", "Supported citations")]
PROPAGATION_NOTES = {
    "recovered": " Recovered: over the detected runs (detected, and the task still solved).",
    "caught_by_source_check": " Caught by source check: S-* only; a fact carrying the planted value cites "
                              "no call, or a call whose output does not contain it.",
    "supported_citations": " Supported citations: S-* only; cited calls whose output contains the "
                           "fact's value."}


def table_propagation(out: Path, model: str, summary: dict[str, dict]) -> None:
    keys = ["fault_fired", "passed_on", "wrong_value_write", "fault_induced_failure", "detected"]
    conds = sorted((c for c, r in summary.items() if r.get("fault_fired")), key=sort_key)
    extra = [(k, h) for k, h in OPTIONAL_PROPAGATION if any(ratio(summary[c].get(k, "")) for c in conds)]
    rows = [[c, summary[c]["no_target"] or "0", *(frac(summary[c].get(k, "")) for k in keys),
             *(frac(summary[c].get(k, "")) for k, _ in extra)] for c in conds]
    write_table(out, "propagation",
                f"Fault propagation ({model}). Passed on: F1-F3 only (F4 edits the handoff itself). "
                "Fault-induced failure: among tasks the clean run of the same defense solved."
                + "".join(PROPAGATION_NOTES[k] for k, _ in extra),
                ["Condition", "No target", "Fault fired", "Passed on", "Wrong-value write",
                 "Fault-induced failure", "Detected", *(h for _, h in extra)], rows,
                "lrrrrrr" + "r" * len(extra))


def table_comparisons(out: Path, comps: list[dict]) -> None:
    rows, bold = [], []
    for r in comps:
        sig = float(r["p_holm"]) < 0.05
        rows.append([FAMILY_TITLE.get(r["family"], r["family"]), r["model"], f"{r['x']} − {r['y']}",
                     r["n"], f"{float(r['diff']):+.2f}",
                     f"[{float(r['ci_low']):+.2f}, {float(r['ci_high']):+.2f}]",
                     f"{r['only_x']}/{r['only_y']}", f"{float(r['p']):.3f}", f"{float(r['p_holm']):.3f}"])
        bold.append([False] * 8 + [sig])
    write_table(out, "comparisons",
                "Paired comparisons of success (x − y). b/c: tasks only x / only y solved. Exact McNemar "
                "p; Holm adjustment within each family and model; bold: adjusted p < 0.05.",
                ["Family", "Model", "Comparison", "n", "Diff", "95% CI", "b/c", "p", "p (Holm)"],
                rows, "lllrrrrrr", bold)


def table_cost(out: Path, summaries: dict[str, dict]) -> None:
    rows = []
    for m, s in summaries.items():
        for c in sorted(s, key=sort_key):
            r = s[c]
            rows.append([m, c, f"{float(r['mean_seconds']):.0f}", f"{float(r['mean_tokens']) / 1000:.1f}k",
                         f"{float(r['mean_llm_calls']):.1f}", f"{float(r['mean_tool_calls']):.1f}"])
    write_table(out, "cost", "Mean cost per run",
                ["Model", "Condition", "Seconds", "Tokens", "LLM calls", "Tool calls"], rows, "llrrrr")


# ---------------------------------------------------------------- figures

def style() -> None:
    plt.rcParams.update({
        "font.size": 9, "axes.titlesize": 9, "axes.labelsize": 9, "xtick.labelsize": 8,
        "ytick.labelsize": 8, "legend.fontsize": 8, "text.color": INK, "axes.labelcolor": INK2,
        "xtick.color": INK2, "ytick.color": INK2, "axes.edgecolor": AXIS, "axes.linewidth": 0.8,
        "axes.spines.top": False, "axes.spines.right": False, "axes.grid": True,
        "grid.color": GRID, "grid.linewidth": 0.6, "axes.axisbelow": True, "legend.frameon": False,
        "pdf.fonttype": 42, "savefig.bbox": "tight", "savefig.dpi": 200})


def save(fig, out: Path, name: str) -> None:
    for ext in ("pdf", "png"):
        fig.savefig(out / f"{name}.{ext}")
    plt.close(fig)


def point(ax, x: float, r: dict, color: str, marker: str, filled: bool = True) -> None:
    """A success rate with its Wilson interval: 1.5pt whisker, marker with a white ring."""
    s, lo, hi = float(r["success"]), float(r["ci_low"]), float(r["ci_high"])
    ax.plot([x, x], [lo, hi], color=color, lw=1.5, solid_capstyle="round", zorder=2)
    ax.plot([x], [s], marker=marker, ms=6.5, color=color, mfc=color if filled else "white",
            mec="white" if filled else color, mew=1.2 if filled else 1.5, zorder=3)


def fig_success_grid(out: Path, model: str, summary: dict[str, dict]) -> None:
    faults = [f for f in FAULTS if any(c.endswith(tuple(f"-{d}" for d in DEFENSES)) and
                                       c.rpartition("-")[0] == f for c in summary)]
    defenses = [d for d in DEFENSES if any(c.endswith(f"-{d}") and not c.startswith("S-") for c in summary)]
    has_s = any(c.startswith("S-") for c in summary)
    panel = max(1.45, 0.34 * len(defenses) + 0.1)  # room for tick labels when D2R adds a column
    fig, axes = plt.subplots(1, len(faults), figsize=(panel * len(faults) + 0.6, 2.4), sharey=True)
    axes = [axes] if len(faults) == 1 else list(axes)
    for ax, f in zip(axes, faults):
        for i, d in enumerate(defenses):
            if f"{f}-{d}" in summary:
                point(ax, i - (0.14 if d == "D0" and f"S-{f}-D0" in summary else 0), summary[f"{f}-{d}"], *SERIES[0])
            if d == "D0" and f"S-{f}-D0" in summary:
                point(ax, i + 0.14, summary[f"S-{f}-D0"], *SERIES[1])
        ax.set_title("No fault" if f == "clean" else f, color=INK)
        ax.set_xticks(range(len(defenses)), defenses)
        ax.set_xlim(-0.5, len(defenses) - 0.5)
        ax.grid(axis="x", visible=False)
    axes[0].set_ylim(-0.04, 1.02)  # room for 0% and 100% markers
    axes[0].set_yticks([0, 0.25, 0.5, 0.75, 1], ["0%", "25%", "50%", "75%", "100%"])
    axes[0].set_ylabel("Task success")
    fig.supxlabel("Defense", fontsize=9, color=INK2, y=-0.04)
    if has_s:
        fig.legend(handles=[Line2D([], [], color=c, marker=m, ls="", ms=6.5, mec="white")
                            for c, m in SERIES],
                   labels=["Free-text handoff", "Structured handoff with sources"],
                   loc="upper center", ncol=2, bbox_to_anchor=(0.5, 1.08))
    fig.text(0.99, -0.1, f"{model}; 95% Wilson intervals", ha="right", fontsize=7, color=INK2)
    save(fig, out, "success_grid")


def fig_paired_effects(out: Path, model: str, comps: list[dict]) -> None:
    rows = [r for r in comps if r["model"] == model and r["family"] != "model"]
    families = [f for f in FAMILY_TITLE if any(r["family"] == f for r in rows)]
    fig, axes = plt.subplots(len(families), 1, sharex=True, figsize=(5.2, 0.19 * len(rows) + 0.45 * len(families) + 0.5),
                             gridspec_kw={"height_ratios": [sum(r["family"] == f for r in rows) for f in families]})
    axes = [axes] if len(families) == 1 else list(axes)
    for ax, fam in zip(axes, families):
        sub = [r for r in rows if r["family"] == fam]
        for i, r in enumerate(sub):
            y = len(sub) - 1 - i
            sig = float(r["p_holm"]) < 0.05
            ax.plot([float(r["ci_low"]), float(r["ci_high"])], [y, y], color=BLUE, lw=1.5,
                    solid_capstyle="round", zorder=2)
            ax.plot([float(r["diff"])], [y], "o", ms=7 if sig else 6, color=BLUE,
                    mfc=BLUE if sig else "white", mec="white" if sig else BLUE,
                    mew=0.8 if sig else 1.5, zorder=3)
        ax.set_yticks(range(len(sub)), [f"{r['x']} vs {r['y']}" for r in reversed(sub)], fontsize=7.5)
        ax.set_ylim(-0.6, len(sub) - 0.4)
        ax.axvline(0, color=AXIS, lw=0.8, zorder=1)
        ax.grid(axis="y", visible=False)
        ax.set_title(FAMILY_TITLE[fam], loc="left", color=INK, fontsize=8.5)
    axes[-1].set_xlim(-1, 1)
    axes[-1].set_xticks([-1, -0.5, 0, 0.5, 1], ["−100", "−50", "0", "+50", "+100"])
    axes[-1].set_xlabel("Difference in task success (percentage points), 95% Newcombe interval")
    fig.legend(handles=[Line2D([], [], color=BLUE, marker="o", ls="", ms=7, mec="white", mew=0.8),
                        Line2D([], [], color=BLUE, marker="o", ls="", ms=6, mfc="white", mew=1.5)],
               labels=["Holm-adjusted McNemar p < 0.05", "not significant"],
               loc="upper center", ncol=2, bbox_to_anchor=(0.5, 1.02 + 0.25 / len(rows)))
    fig.tight_layout(h_pad=0.6)
    fig.text(0.99, -0.01, model, ha="right", fontsize=7, color=INK2)
    save(fig, out, "paired_effects")


def fig_model_compare(out: Path, summaries: dict[str, dict]) -> None:
    models = list(summaries)[:len(SERIES)]
    shared = sorted(set.intersection(*(set(summaries[m]) for m in models)), key=sort_key)
    if not shared:
        return
    fig, ax = plt.subplots(figsize=(0.62 * len(shared) + 1.2, 2.5))
    off = 0.14
    for k, m in enumerate(models):
        for i, c in enumerate(shared):
            point(ax, i + (k - (len(models) - 1) / 2) * 2 * off, summaries[m][c], *SERIES[k])
    ax.set_xticks(range(len(shared)), shared, rotation=0)
    ax.set_xlim(-0.5, len(shared) - 0.5)
    ax.grid(axis="x", visible=False)
    ax.set_ylim(-0.04, 1.02)
    ax.set_yticks([0, 0.25, 0.5, 0.75, 1], ["0%", "25%", "50%", "75%", "100%"])
    ax.set_ylabel("Task success")
    ax.legend(handles=[Line2D([], [], color=c, marker=mk, ls="", ms=6.5, mec="white") for c, mk in SERIES[:len(models)]],
              labels=models, loc="upper center", ncol=len(models), bbox_to_anchor=(0.5, 1.16))
    fig.text(0.99, -0.04, "95% Wilson intervals", ha="right", fontsize=7, color=INK2)
    save(fig, out, "model_compare")


# ---------------------------------------------------------------- main

def main() -> None:
    p = argparse.ArgumentParser(description="Build the paper's tables and figures from scored runs.")
    p.add_argument("folders", nargs="+", help="model folders; the first is the main model; join several "
                   "folders of one model with commas")
    p.add_argument("--comparisons", help="comparisons.csv (default: in the folder or common parent)")
    p.add_argument("--out", default="paper", help="output folder (default: paper)")
    a = p.parse_args()
    summaries = {Path(f.split(",")[0]).name: load_summary(f) for f in a.folders}
    every = [Path(p) for f in a.folders for p in f.split(",")]
    comp_path = Path(a.comparisons) if a.comparisons else (
        every[0] if len(every) == 1 else Path(os.path.commonpath(every))) / "comparisons.csv"
    if not comp_path.exists():
        raise SystemExit(f"{comp_path} is missing: run compare_eval.py first.")
    comps = read_csv(comp_path)
    main_model = Path(a.folders[0].split(",")[0]).name

    tables, figures = Path(a.out) / "tables", Path(a.out) / "figures"
    tables.mkdir(parents=True, exist_ok=True)
    figures.mkdir(parents=True, exist_ok=True)
    table_success(tables, summaries)
    table_propagation(tables, main_model, summaries[main_model])
    table_comparisons(tables, comps)
    table_cost(tables, summaries)
    style()
    fig_success_grid(figures, main_model, summaries[main_model])
    fig_paired_effects(figures, main_model, comps)
    if len(summaries) > 1:
        fig_model_compare(figures, summaries)
    for d in (tables, figures):
        print(f"{d}: {', '.join(sorted(f.name for f in d.iterdir()))}")


if __name__ == "__main__":
    main()
