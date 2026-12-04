"""Build ``tables/esm2_all_methods.tex`` from the ESM-2 result JSONs (spec 30).

Every number comes from ``output/protein_lm*``; nothing is typed by hand.  Cells are the test AUPRC
(micro) as mean +- sample std (ddof = 1) over the seeds that exist (``n`` is printed to stdout).
Rows are grouped by role (baselines, our methods, null/negative results) and are not sorted by value.

Usage: ``PYTHONPATH=src python experiments/make_esm2_table.py --paper_dir docs/hmc-paper``
"""

import argparse
import json
import statistics as st
from pathlib import Path

DS = ["seq_FUN", "seq_GO"]
OUT = Path("output")
ESM = "esm2_t33_650M_UR50D"


def load(path):
    p = OUT / path
    return json.loads(p.read_text()) if p.exists() else None


def cell(vals):
    """``0.528 $\\pm$ 0.004`` (or the value alone when n = 1, ``--`` when empty)."""
    if not vals:
        return "--", 0
    if len(vals) == 1:
        return f"{vals[0]:.3f}", 1
    return f"{st.mean(vals):.3f} $\\pm$ {st.stdev(vals):.3f}", len(vals)


def from_runs(doc, mode, keep=lambda r: True):
    if doc is None:
        return []
    return [r["eval"][mode]["auprc"] for r in doc["runs"] if keep(r)]


def gbdt(ds, mode):
    doc = load(f"protein_lm_baselines/{ds}_gbdt.json")
    return [r[mode]["auprc"] for r in doc["runs"]] if doc else []


def paired(obj, ds, key):
    doc = load(f"protein_lm_methods/sr_gae_paired_{obj}/{ds}.json")
    return [r[key][sub]["auprc"] for r in doc["runs"] for sub in ["rec"]] if doc else []


def paired_depth(obj, ds):
    doc = load(f"protein_lm_methods/sr_gae_paired_{obj}/{ds}.json")
    return [r["sr_gae_mlcl"]["depth_rec"]["auprc"] for r in doc["runs"]] if doc else []


def hmcnf_arm(ds, key, sub="rec"):
    """Per-seed AUPRC of one arm of the HMCN-F trunk run (``run_hmcnf_sr_gae.py``)."""
    doc = load(f"protein_lm_methods/hmcnf_sr_gae/{ds}.json")
    return [r[key][sub]["auprc"] for r in doc["runs"]] if doc else []


def rows():
    """(section, label, {ds: (raw_values, rec_values)})"""
    out = []

    def add(sec, label, fn):
        out.append((sec, label, {ds: fn(ds) for ds in DS}))

    mlp = lambda o: (lambda ds: tuple(from_runs(load(f"protein_lm/{ESM}/{ds}.json"), m, lambda r, o=o: r["objective"] == o and r.get("features") == "esm") for m in ("raw", "rec")))
    add("Baselines (same ESM-2 features)", "GBDT, one-vs-rest (1 seed)", lambda ds: (gbdt(ds, "raw"), gbdt(ds, "rec")))
    add("Baselines (same ESM-2 features)", "C-HMCNN (MCLoss)", lambda ds: tuple(from_runs(load(f"protein_lm_baselines/{ds}.json"), m) for m in ("raw", "rec")))
    add("Baselines (same ESM-2 features)", "HMCN-F (our reimplementation, BCE)", lambda ds: tuple(from_runs(load(f"protein_lm_baselines/{ds}_hmcnf.json"), m) for m in ("raw", "rec")))
    add("Our global MLP", "MLP, BCE", mlp("bce"))
    add("Our global MLP", "MLP, MCLoss", mlp("mc"))
    add("Our global MLP", "MLP, hinge", lambda ds: tuple(from_runs(load(f"protein_lm_methods/hinge/{ESM}/{ds}.json"), m) for m in ("raw", "rec")))
    for obj, name in (("bce", "BCE"), ("mc", "MCLoss")):
        add("Our global MLP", f"H-MLCL+H-KNN, SR-GAE prototypes ({name})", lambda ds, o=obj: ([], paired(o, ds, "sr_gae_mlcl")))
        add("Our global MLP", f"H-MLCL+H-KNN, random prototypes ({name})", lambda ds, o=obj: ([], paired(o, ds, "random_proto_mlcl")))
    for obj, name in (("bce", "BCE"), ("mc", "MCLoss")):
        add("Our global MLP", f"H-MLCL+H-KNN + DepthCal ({name})", lambda ds, o=obj: ([], paired_depth(o, ds)))
    for lab, key, sub in (("H-MLCL+H-KNN, SR-GAE prototypes", "sr_gae_mlcl", "rec"),
                          ("H-MLCL+H-KNN, random prototypes", "random_proto_mlcl", "rec"),
                          ("H-MLCL+H-KNN + DepthCal", "sr_gae_mlcl", "depth_rec")):
        add("Null or negative results", f"HMCN-F trunk: {lab}",
            lambda ds, k=key, u=sub: ([], hmcnf_arm(ds, k, u)))
    heads = {"free": "free label embeddings", "graph": "GCN label embeddings", "gae": "GAE label embeddings",
             "gae+free": "GAE + free", "text": "go.obo text", "text+graph": "go.obo text + GCN"}
    for obj, name in (("bce", "BCE"), ("mc", "MCLoss")):
        for h, lab in heads.items():
            add("Null or negative results", f"Head: {lab} ({name})",
                lambda ds, o=obj, h=h: tuple(from_runs(load(f"protein_lm_methods/label_embeddings/{o}/{ds}.json"), m, lambda r, h=h: r["head"] == h) for m in ("raw", "rec")))
    for var, lab in (("gae_hybrid@64", "Hybrid GAE autoencoder"), ("feat_dae", "Feature denoising autoencoder"), ("label_ae@1", "Label autoencoder (C2AE)")):
        add("Null or negative results", f"{lab} (MCLoss)", lambda ds, v=var: tuple(from_runs(load(f"protein_lm_methods/autoencoder/final/{v}/{ds}.json"), m) for m in ("raw", "rec")))
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--paper_dir", default="docs/hmc-paper")
    args = ap.parse_args()
    lines = []
    sec = None
    for s, label, per in rows():
        if s != sec:
            lines.append(f"\\midrule\\multicolumn{{5}}{{l}}{{\\textit{{{s}}}}} \\\\")
            sec = s
        cells, ns = [], []
        for ds in DS:
            for vals in per[ds]:
                c, n = cell(vals)
                cells.append(c)
                ns.append(n)
        lines.append(f"{label.replace('&', chr(92) + '&')} & " + " & ".join(cells) + " \\\\")
        print(f"{label:55s} n={ns}  " + " | ".join(cells).replace("$\\pm$", "+-"))
    body = "\n".join(lines).replace("\\midrule", "\\midrule", 1)
    body = body[len("\\midrule"):] if body.startswith("\\midrule") else body
    tex = (
        "\\begin{tabular}{lcccc}\n\\toprule\n"
        " & \\multicolumn{2}{c}{\\textbf{seq\\_FUN}} & \\multicolumn{2}{c}{\\textbf{seq\\_GO}} \\\\\n"
        "\\cmidrule(lr){2-3}\\cmidrule(lr){4-5}\n"
        "\\textbf{Method} & raw & reconciled & raw & reconciled \\\\\n"
        + body + "\n\\bottomrule\n\\end{tabular}\n"
    )
    path = Path(args.paper_dir) / "tables" / "esm2_all_methods.tex"
    path.write_text(tex)
    print("wrote", path)


if __name__ == "__main__":
    main()
