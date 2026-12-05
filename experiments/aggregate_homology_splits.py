#!/usr/bin/env python3
"""Aggregate the cluster-based homology re-splits (spec 29, phase B) over split seeds.

Reads ``<root>/phaseB`` (split_seed 0) and ``<root>/phaseB_split<N>`` (extra split seeds), one JSON per
(dataset, identity) with per-seed runs.  For each (dataset, identity, method) it takes the mean over
seeds inside each split, then reports the mean and sample sd (ddof = 1) of those per-split means across
the splits that exist for that (dataset, identity).  Writes ``<root>/phaseB_splits.md`` and, with
``--paper_dir``, ``tables/esm2_homology_split.tex`` (a full tabular).

Usage: PYTHONPATH=src uv run python experiments/aggregate_homology_splits.py [--paper_dir docs/hmc-paper]
"""

from __future__ import annotations

import argparse
import glob
import json
import os

import numpy as np

METHODS = [("tab", "Tabular"), ("ours", "Ours"), ("chmcnn", "C-HMCNN"), ("hmcnf", "HMCN-F")]
DATASETS = ["seq_FUN", "seq_GO"]
IDS = [("id30", "30"), ("id50", "50")]


def load(root: str) -> dict:
    """Per (dataset, id) list of splits; each split maps method -> list of seed AUPRCs (rec.)."""
    dirs = [os.path.join(root, "phaseB")] + sorted(glob.glob(os.path.join(root, "phaseB_split*")))
    out: dict = {}
    for d in dirs:
        for path in sorted(glob.glob(os.path.join(d, "*.json"))):
            name = os.path.basename(path)[:-5]
            ds, ident = name.rsplit("_", 1)
            with open(path, encoding="utf-8") as f:
                data = json.load(f)
            per: dict = {}
            for r in data["runs"]:
                per.setdefault(r["method"], []).append(r["eval"]["rec"]["auprc"])
            res = data["split"]["test_residual_identity"]
            out.setdefault((ds, ident), []).append({"dir": os.path.basename(d), "auprc": per, "residual": res})
    return out


def stat(vals: list[float]) -> tuple[float, float]:
    """Mean and sample sd (ddof = 1; 0 with a single value)."""
    a = np.asarray(vals, dtype=float)
    return float(a.mean()), (float(a.std(ddof=1)) if len(a) > 1 else float("nan"))


def fmt_md(v: tuple[float, float]) -> str:
    """Mean ± sd, or the mean alone when there is a single split."""
    return f"{v[0]:.4f}" if np.isnan(v[1]) else f"{v[0]:.4f} ± {v[1]:.4f}"


def fmt_tex(v: tuple[float, float]) -> str:
    """LaTeX version of :func:`fmt_md` with three decimals."""
    return f"{v[0]:.3f}" if np.isnan(v[1]) else f"{v[0]:.3f} $\\pm$ {v[1]:.3f}"


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", default="output/homology")
    ap.add_argument("--paper_dir")
    args = ap.parse_args()
    data = load(args.root)
    lines = ["# Homology check, phase B: mean ± sd of the per-split mean (rec. AUPRC) over split seeds", ""]
    rows = []
    for ds in DATASETS:
        for ident, label in IDS:
            splits = data.get((ds, ident), [])
            if not splits:
                continue
            row = {"ds": ds, "id": label, "n": len(splits),
                   "resid": float(np.mean([s["residual"]["share_ge_30"] for s in splits]))}
            for m, _ in METHODS:
                per_split = [float(np.mean(s["auprc"][m])) for s in splits if m in s["auprc"]]
                row[m] = stat(per_split)
                row[m + "_splits"] = per_split
            rows.append(row)
    lines += ["| dataset | link | splits | " + " | ".join(n for _, n in METHODS) + " |", "|---|---|---|" + "---|" * len(METHODS)]
    for r in rows:
        lines.append(f"| {r['ds']} | {r['id']}% | {r['n']} | " +
                     " | ".join(fmt_md(r[m]) for m, _ in METHODS) + " |")
    lines += ["", "Per-split means:", ""]
    for r in rows:
        for m, n in METHODS:
            lines.append(f"- {r['ds']} {r['id']}% {n}: " + ", ".join(f"{v:.4f}" for v in r[m + "_splits"]))
    md = os.path.join(args.root, "phaseB_splits.md")
    with open(md, "w", encoding="utf-8") as f:
        f.write("\n".join(lines) + "\n")
    print("\n".join(lines))
    if args.paper_dir:
        tex = ["\\begin{tabular}{llcccccc}", "\\toprule",
               "\\textbf{Dataset} & \\textbf{Link} & \\textbf{Splits} & \\textbf{Residual} & \\textbf{Tabular} & \\textbf{Ours} & "
               "\\textbf{C-HMCNN} & \\textbf{HMCN-F} \\\\", "\\midrule"]
        for r in rows:
            cells = " & ".join(fmt_tex(r[m]) for m, _ in METHODS)
            tex.append(f"{r['ds'].replace('_', chr(92) + '_')} & {r['id']}\\% & {r['n']} & {100 * r['resid']:.1f}\\% & {cells} \\\\")
        tex += ["\\bottomrule", "\\end{tabular}"]
        os.makedirs(os.path.join(args.paper_dir, "tables"), exist_ok=True)
        with open(os.path.join(args.paper_dir, "tables", "esm2_homology_split.tex"), "w", encoding="utf-8") as f:
            f.write("\n".join(tex) + "\n")


if __name__ == "__main__":
    main()
