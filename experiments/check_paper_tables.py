#!/usr/bin/env python3
"""Recompute paper tables from ``output/`` and compare them with a manuscript.

Read-only: reports every cell of the checked tables whose value in ``body.tex``
differs from the value recomputed from the JSON records (mean over seeds,
sample std, ddof=1). Published baselines are not recomputed.

Usage:
    PYTHONPATH=src python experiments/check_paper_tables.py \
        --body docs/hmc-paper-access/body.tex [--tol 0.0006]
"""

from __future__ import annotations

import argparse
import json
import os
import re
import statistics as st

OUT = "output"
FUN = ["cellcycle", "church", "derisi", "eisen", "expr", "gasch1", "gasch2", "pheno", "seq", "spo"]
GO = ["cellcycle", "derisi", "eisen", "expr", "gasch1", "gasch2", "pheno", "seq", "spo"]
OTH = ["enron", "imclef07a", "imclef07d", "diatoms"]
TXT = ["arxiv", "wos", "aapd", "eurlex"]


def jload(path):
    with open(path) as f:
        return json.load(f)


def arm(rec, obj, mode, metric):
    xs = [r["eval"][mode][metric] for r in rec["runs"] if r["objective"] == obj]
    return st.mean(xs), (st.stdev(xs) if len(xs) > 1 else 0.0)


def table_block(tex, label):
    i = tex.index("\\label{%s}" % label)
    a = max(tex.rfind("\\begin{table*}", 0, i), tex.rfind("\\begin{table}", 0, i))
    b = min(x for x in (tex.find("\\end{table*}", i), tex.find("\\end{table}", i)) if x != -1)
    return tex[a:b]


def num(cell):
    cell = re.sub(r"\\(textbf|underline|textit|textsuperscript)\{([^{}]*)\}", r"\2", cell)
    cell = re.sub(r"\\(textbf|underline|textit)\{([^{}]*)\}", r"\2", cell)
    m = re.search(r"-?\d+\.\d+", cell.replace("$-$", "-").replace("$+$", "+").replace("{,}", ""))
    return float(m.group()) if m else None


def rows(block):
    out = {}
    for line in block.splitlines():
        if "&" not in line or line.lstrip().startswith("%"):
            continue
        cells = [c.strip().rstrip("\\").strip() for c in line.rstrip().rstrip("\\").split("&")]
        key = re.sub(r"\\_", "_", cells[0]).strip()
        out[key] = cells
    return out


class Report:
    def __init__(self, tol):
        self.tol, self.n, self.bad = tol, 0, []

    def cmp(self, table, row, col, paper, calc):
        if paper is None or calc is None:
            return
        self.n += 1
        if abs(paper - calc) > self.tol:
            self.bad.append((table, row, col, paper, round(calc, 4)))


def check_funcat(tex, rep):
    r = rows(table_block(tex, "tab:funcat"))
    for n in FUN:
        c = r.get(n)
        if not c:
            continue
        p = jload(f"{OUT}/protocol/{n}_FUN.json")
        pr = jload(f"{OUT}/sr_gae_paired/{n}_FUN.json")["summary"]
        g = jload(f"{OUT}/autoencoder/final/gae_hybrid@64/{n}_FUN.json")
        gae = st.mean(x["eval"]["rec"]["auprc"] for x in g["runs"] if x["objective"] == "mc")
        rep.cmp("funcat", n, "GBDT", num(c[3]), p["gbdt"]["rec"]["auprc"] if "rec" in p["gbdt"] else None)
        rep.cmp("funcat", n, "Hinge", num(c[4]), arm(p, "hinge", "rec", "auprc")[0])
        rep.cmp("funcat", n, "Global", num(c[5]), arm(p, "mc", "rec", "auprc")[0])
        rep.cmp("funcat", n, "GAE", num(c[6]), gae)
        rep.cmp("funcat", n, "Blend", num(c[7]), pr["mlcl_auprc_mean"])


def check_go(tex, rep):
    r = rows(table_block(tex, "tab:go_sota"))
    for n in GO:
        c = r.get(f"{n}_GO")
        if not c:
            continue
        p = jload(f"{OUT}/protocol/{n}_GO.json")
        pr = jload(f"{OUT}/sr_gae_paired/{n}_GO.json")["summary"]
        for j, o, nm in ((3, "bce", "BCE"), (4, "hinge", "Hinge"), (5, "mc", "MCLoss")):
            rep.cmp("go", n, nm, num(c[j]), arm(p, o, "rec", "auprc")[0])
        rep.cmp("go", n, "Blend", num(c[6]), pr["mlcl_auprc_mean"])


def check_others(tex, rep):
    r = rows(table_block(tex, "tab:others"))
    for n in OTH:
        c = r.get(n)
        if not c:
            continue
        p = jload(f"{OUT}/protocol/{n}_others.json")
        pr = jload(f"{OUT}/sr_gae_paired/{n}_others.json")["summary"]
        for j, o, nm in ((5, "bce", "BCE"), (6, "hinge", "Hinge"), (7, "mc", "MCLoss")):
            rep.cmp("others", n, nm, num(c[j]), arm(p, o, "rec", "auprc")[0])
        rep.cmp("others", n, "Blend", num(c[8]), pr["mlcl_auprc_mean"])


def check_decomp(tex, rep):
    r = rows(table_block(tex, "tab:decomp_family"))
    fam = {"FunCat ($N{=}10$)": [f"{n}_FUN" for n in FUN], "Gene Ontology ($N{=}9$)": [f"{n}_GO" for n in GO],
           "Cross-domain ($N{=}4$)": [f"{n}_others" for n in OTH], "Text ($N{=}4$, frozen)": TXT}
    panels = {}
    cur = None
    for line in table_block(tex, "tab:decomp_family").splitlines():
        if "Panel A" in line:
            cur = "auprc"
        elif "Panel B" in line:
            cur = "f1"
        elif cur and "&" in line:
            cells = [c.strip().rstrip("\\").strip() for c in line.rstrip().rstrip("\\").split("&")]
            panels[(cur, cells[0])] = cells[1:]
    combos = [("bce", "raw"), ("bce", "rec"), ("hinge", "raw"), ("hinge", "rec"), ("mc", "raw"), ("mc", "rec")]
    for (metric, name), cells in panels.items():
        names = fam.get(name)
        if not names:
            continue
        for (o, m), cell in zip(combos, cells):
            vals = [arm(jload(f"{OUT}/protocol/{d}.json"), o, m, metric)[0] for d in names]
            rep.cmp("decomp", f"{metric}/{name}", f"{o}-{m}", num(cell), st.mean(vals))


def check_sparse(tex, rep):
    r = rows(table_block(tex, "tab:sparse"))
    for n in GO:
        c = r.get(f"{n}_GO")
        if not c:
            continue
        p = jload(f"{OUT}/protocol/{n}_GO.json")
        for j, m, k in ((2, "raw", "auprc"), (3, "rec", "auprc"), (5, "raw", "f1"), (6, "rec", "f1")):
            rep.cmp("sparse", n, f"{m}-{k}", num(c[j]), arm(p, "bce", m, k)[0])


def check_sr_gae(tex, rep):
    r = rows(table_block(tex, "tab:sr_gae"))
    for n in FUN + GO + OTH + TXT:
        key = next((k for k in r if k.replace("\\", "") .startswith(n) and not k.startswith("Mean")), None)
        suffix = "FUN" if n in FUN else "GO" if n in GO else None
        cand = [f"{n}_{suffix}"] if suffix else [f"{n}_others", n]
        key = next((k for k in r if k.replace(" ", "") in cand), None)
        if key is None:
            continue
        path = next((f"{OUT}/sr_gae_paired/{c}.json" for c in cand if os.path.exists(f"{OUT}/sr_gae_paired/{c}.json")), None)
        if not path:
            continue
        s = jload(path)["summary"]
        c = r[key]
        rep.cmp("sr_gae", key, "MLP+R", num(c[6]), s["base_auprc_mean"])
        rep.cmp("sr_gae", key, "blend", num(c[7]), s["mlcl_auprc_mean"])
        rep.cmp("sr_gae", key, "random", num(c[8]), s["random_auprc_mean"])
        rep.cmp("sr_gae", key, "F1 base", num(c[9]), s["base_f1_mean"])
        rep.cmp("sr_gae", key, "F1 blend", num(c[10]), s["ours_f1_mean"])


def fam_names(n):
    return f"{n}_FUN" if n in FUN else f"{n}_GO" if n in GO else f"{n}_others" if n in OTH else n


def check_text(tex, rep):
    # Which objective is behind "Ours global" is not stated in the paper; report the one that matches.
    r = rows(table_block(tex, "tab:text"))
    for lab, ds, col in (("ArXiv", "arxiv", 1), ("WOS", "wos", 2)):
        p = jload(f"{OUT}/protocol/{ds}.json")
        for key, mode in (("Ours global (frozen SPECTER2, BCE + R)", "rec"),):
            c = r.get(key)
            if c:
                got = {o: arm(p, o, mode, "f1")[0] for o in ("bce", "hinge", "mc")}
                paper = num(c[col])
                best = min(got, key=lambda o: abs(got[o] - paper))
                print(f"[text] {lab} 'Ours global' paper={paper} matches objective={best} ({got[best]:.4f})")
                rep.cmp("text", ds, "global", paper, got[best])
        pr = jload(f"{OUT}/sr_gae_paired/{ds}.json")["summary"]
        c = r.get("Ours global + H-MLCL+H-KNN (frozen)")
        if c:
            rep.cmp("text", ds, "blend F1", num(c[col]), pr["ours_f1_mean"])
    e = [jload(f"{OUT}/protocol/wos_ep10/wos_e2e_seed{s}.json") for s in (0, 42, 123)]
    c = r.get("Ours globalE2E (fine-tuned + R)")
    if c:
        rep.cmp("text", "wos", "E2E rec F1", num(c[2]), st.mean(x["rec"]["f1"] for x in e))


def check_new_text(tex, rep):
    r = rows(table_block(tex, "tab:new_text"))
    for ds, col in (("aapd", 1), ("eurlex", 2)):
        p = jload(f"{OUT}/protocol/{ds}.json")
        pr = jload(f"{OUT}/sr_gae_paired/{ds}.json")["summary"]
        rep.cmp("new_text", ds, "blend", num(r["Ours global + H-MLCL+H-KNN"][col]), pr["ours_f1_mean"])
        rep.cmp("new_text", ds, "global", num(r["Ours global (frozen SPECTER2, BCE + R)"][col]), arm(p, "bce", "rec", "f1")[0])
        rep.cmp("new_text", ds, "w/o R", num(r["Ours global (w/o R)"][col]), arm(p, "bce", "raw", "f1")[0])


def check_ablation(tex, rep):
    r = rows(table_block(tex, "tab:ablation"))
    for key, c in r.items():
        k = key.replace("$^\\ast$", "").replace("$^\\ast$", "").strip()
        k = re.sub(r"\$.*", "", k).strip()
        ds = {"ArXiv": "arxiv", "WOS": "wos", "AAPD": "aapd", "EUR-Lex 57K": "eurlex"}.get(k)
        if ds is None and k:
            ds = {"enron": "enron_others", "imclef07a": "imclef07a_others", "imclef07d": "imclef07d_others",
                  "diatoms": "diatoms_others"}.get(k, k)
        path = f"{OUT}/protocol/{ds}.json"
        if not ds or not os.path.exists(path):
            continue
        p = jload(path)
        on, off = arm(p, "bce", "rec", "f1")[0], arm(p, "bce", "raw", "f1")[0]
        rep.cmp("ablation", k, "R=on", num(c[1]), on)
        rep.cmp("ablation", k, "R=off", num(c[2]), off)
        rep.cmp("ablation", k, "delta", num(c[3]), on - off)


def check_pr(tex, rep):
    r = rows(table_block(tex, "tab:pr"))
    ps = [jload(f"{OUT}/protocol/{n}_FUN.json") for n in FUN]
    for o in ("bce", "mc"):
        f = st.mean(arm(p, o, "rec", "f1")[0] for p in ps)
        print(f"[pr] FunCat 10-mean rec F1 objective={o}: {f:.4f}  (paper 'global (MLP + R)' = {num(r['global (MLP + R)'][3])})")
    tt = rep.tol
    rep.tol = 0.006  # precision/recall are printed with 2 decimals
    rep.cmp("pr", "gbdt", "F1", num(r["tabular_gbdt"][3]), st.mean(p["gbdt"]["rec"]["f1"] for p in ps))
    rep.cmp("pr", "gbdt", "P", num(r["tabular_gbdt"][1]), st.mean(p["gbdt"]["rec"]["precision"] for p in ps))
    rep.cmp("pr", "gbdt", "R", num(r["tabular_gbdt"][2]), st.mean(p["gbdt"]["rec"]["recall"] for p in ps))
    rep.tol = tt
    pr = [jload(f"{OUT}/sr_gae_paired/{n}_FUN.json")["summary"] for n in FUN]
    rep.cmp("pr", "blend+depth", "F1", num(r["global + H-MLCL+H-KNN + DepthCal"][3]), st.mean(x["mlcl_depth_f1_mean"] for x in pr))


def check_gpu(tex, rep):
    r = rows(table_block(tex, "tab:gpu"))
    fams = {"FunCat (10)": [f"{n}_FUN" for n in FUN], "Gene Ontology (9)": [f"{n}_GO" for n in GO],
            "Cross-domain (4)": [f"{n}_others" for n in OTH], "Text, frozen (4)": TXT}
    for k, names in fams.items():
        for j, o in ((1, "bce"), (2, "hinge"), (3, "mc")):
            vals = []
            for d in names:
                rec = jload(f"{OUT}/protocol/{d}.json")
                vals += [x["train_time_s"] for x in rec["runs"] if x["objective"] == o]
            tt = rep.tol
            rep.tol = 1.0  # seconds, integer rounding in the paper
            rep.cmp("gpu", k, o, num(r[k][j]), st.mean(vals))
            rep.tol = tt


def check_datasets(tex, rep):
    r = rows(table_block(tex, "tab:datasets"))
    for key, c in r.items():
        ds = {"ArXiv": "arxiv", "WOS": "wos", "AAPD": "aapd"}.get(key)
        if ds is None:
            m = re.match(r"([a-z0-9]+)_(FUN|GO|others)", key)
            ds = key if m else None
        if not ds or not os.path.exists(f"{OUT}/protocol/{ds}.json"):
            continue
        p = jload(f"{OUT}/protocol/{ds}.json")
        tol = rep.tol
        rep.tol = 0.5
        rep.cmp("datasets", key, "train+val", num(c[1].replace(",", "")), p["n_train"] + p["n_valid"])
        rep.cmp("datasets", key, "test", num(c[2].replace(",", "")), p["n_test"])
        rep.cmp("datasets", key, "nodes", num(c[4].replace(",", "")), p["n_nodes"])
        rep.cmp("datasets", key, "eval", num(c[5].replace(",", "")), p["n_eval"])
        rep.tol = tol


def std_of(cell):
    m = re.search(r"\\pm\$?\s*(\d+\.\d+)", cell)
    return float(m.group(1)) if m else None


def check_recipe(tex, rep):
    r = rows(table_block(tex, "tab:recipe"))
    for n in ("cellcycle", "derisi", "seq", "spo"):
        c = r.get(n)
        if not c:
            continue
        for j, d in ((1, "base"), (2, "d07"), (3, "d07_b4")):
            rec = jload(f"{OUT}/protocol_ablation/{d}/{n}_FUN.json")
            m, sd = arm(rec, "mc", "rec", "auprc")
            rep.cmp("recipe", n, d, num(c[j]), m)
            rep.cmp("recipe", n, d + " std", std_of(c[j]), sd)


def check_autoenc(tex, rep):
    r = rows(table_block(tex, "tab:autoenc"))
    variants = ["gae_hybrid@16", "gae_hybrid@64", "feat_dae", "feat_dae+aux", "label_ae@0.1", "label_ae@1"]
    diffs = {v: [] for v in variants}
    for n in FUN:
        c = r.get(f"{n}_FUN") or r.get(n)
        if not c:
            continue
        base = jload(f"{OUT}/autoencoder/screen/mlp/{n}_FUN.json")["val_auprc"]
        rep.cmp("autoenc", n, "baseline", num(c[1]), base)
        for j, v in enumerate(variants, start=2):
            d = jload(f"{OUT}/autoencoder/screen/{v}/{n}_FUN.json")["val_auprc"] - base
            diffs[v].append(d)
            rep.cmp("autoenc", n, v, num(c[j]), d)
    mean = r.get("\\textit{Mean}") or next((v for k, v in r.items() if k.endswith("{Mean}")), None)
    wins = next((v for k, v in r.items() if k.endswith("{Wins}")), None)
    if mean:
        for j, v in enumerate(variants, start=2):
            rep.cmp("autoenc", "Mean", v, num(mean[j]), st.mean(diffs[v]))
    if wins:
        for j, v in enumerate(variants, start=2):
            w = sum(1 for d in diffs[v] if d > 0)
            rep.tol, t = 0.5, rep.tol
            rep.cmp("autoenc", "Wins", v, float(re.search(r"(\d+)/", wins[j]).group(1)), float(w))
            rep.tol = t


def check_stds(tex, rep):
    """Sample std (ddof=1) of the per-seed AUPRC for the 'Ours' columns of the main tables."""
    for label, names, suffix, cols in (("tab:funcat", FUN, "_FUN", {4: "hinge", 5: "mc"}),
                                       ("tab:go_sota", GO, "_GO", {3: "bce", 4: "hinge", 5: "mc"}),
                                       ("tab:others", OTH, "_others", {5: "bce", 6: "hinge", 7: "mc"})):
        r = rows(table_block(tex, label))
        for n in names:
            key = n if suffix == "_FUN" else (f"{n}_GO" if suffix == "_GO" else n)
            c = r.get(key)
            if not c:
                continue
            p = jload(f"{OUT}/protocol/{n}{suffix}.json")
            for j, o in cols.items():
                rep.cmp("std:" + label, n, o, std_of(c[j]), arm(p, o, "rec", "auprc")[1])

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--body", required=True)
    ap.add_argument("--tol", type=float, default=0.0006, help="absolute tolerance (3-decimal rounding of means)")
    a = ap.parse_args()
    tex = open(a.body).read()
    rep = Report(a.tol)
    for fn in (check_funcat, check_go, check_others, check_decomp, check_sparse, check_sr_gae,
               check_text, check_new_text, check_ablation, check_pr, check_gpu, check_datasets,
               check_recipe, check_autoenc, check_stds):
        try:
            fn(tex, rep)
        except Exception as e:  # report and continue: one broken table must not hide the rest
            print(f"[{fn.__name__}] ERROR {type(e).__name__}: {e}")
    print(f"cells compared: {rep.n}; mismatches: {len(rep.bad)}")
    for t in rep.bad:
        print("  %s | %s | %s | paper=%s json=%s" % t)


if __name__ == "__main__":
    main()
