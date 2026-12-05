#!/usr/bin/env python3
"""Spec 29, homology test, phase B: re-split ``seq_FUN`` / ``seq_GO`` by sequence clusters.

Phase A only binned the test proteins of the benchmark split by identity.  Here the split
itself changes: the proteins are grouped into connected components of the identity graph (``mmseqs easy-search``, all vs all) at a minimum identity
(30 % and, as sensitivity, 50 %) and whole clusters are assigned to train / valid / test, with
row counts close to the benchmark's, so no test protein has a close homolog in train or valid.
The three methods of the ESM-2 comparison (ours BCE, C-HMCNN, HMCN-F; ``tab`` opt-in) are then
trained with the usual protocol (3 seeds, validation picks epoch and threshold, refit, test once).

Details that matter:
  * the split is built once per (dataset, identity) with ``--split_seed`` (independent of the
    training seeds); rows without a mapped ORF are spread over the splits in the same
    proportions (they carry no sequence, so they cannot leak homology);
  * ESM-2 features are rebuilt for the new split (mean imputation and z-score use the NEW train);
  * after clustering, the identity of each new test protein to the new train + valid is measured
    again (``mmseqs easy-search``, same as phase A) and reported: ``easy-cluster`` is greedy, so
    a few cross-cluster pairs above the threshold can remain, and the table says how many.

Writes ``output/homology/phaseB/<dataset>_id<NN>.json`` (per method and seed, split sizes,
residual identity) and ``phaseB.md``.

Usage:
    PYTHONPATH=src python experiments/run_homology_split.py --datasets seq_FUN,seq_GO --ids 0.3,0.5
    PYTHONPATH=src python experiments/run_homology_split.py --split_only    # no training
"""

import argparse
import json
import os
import subprocess
import sys
import tempfile

import numpy as np

sys.path.insert(0, "src")
sys.path.insert(0, os.path.dirname(__file__))

from hmc.features.yeast_orf import read_orf_ids, read_proteome  # noqa: E402  pylint: disable=wrong-import-position
from run_homology_check import OBJECTIVE, identity_mmseqs  # noqa: E402  pylint: disable=wrong-import-position

OUT_DIR = "output/homology/phaseB"
SPLITS = ("train", "valid", "test")


def cluster_orfs(orfs, seq_of, min_id):
    """``{orf: component id}``: connected components of the "identity >= min_id" graph.

    Edges come from an all-vs-all ``mmseqs easy-search`` with the same identity as the phase-A
    check (``identities / min(len_query, len_target)``, no coverage filter), so no pair of
    proteins found by the search with identity >= ``min_id`` can end up in different splits.
    (``easy-cluster`` cannot do connected components here, and its greedy set cover leaves
    ~10% of the test with a homolog above the threshold.)
    """
    parent = {o: o for o in orfs}

    def find(x):
        while parent[x] != x:
            parent[x] = parent[parent[x]]
            x = parent[x]
        return x

    with tempfile.TemporaryDirectory() as tmp:
        fasta = os.path.join(tmp, "all.fasta")
        with open(fasta, "w", encoding="utf-8") as f:
            for o in orfs:
                f.write(f">{o}\n{seq_of[o]}\n")
        out = os.path.join(tmp, "hits.tsv")
        subprocess.run(["mmseqs", "easy-search", fasta, fasta, out, os.path.join(tmp, "work"),
                        "-s", "7.5", "-e", "1e-3", "--max-seqs", "1000",
                        "--format-output", "query,target,pident,alnlen,qlen,tlen"],
                       check=True, capture_output=True)
        with open(out, encoding="utf-8") as f:
            for line in f:
                q, t, pident, alnlen, qlen, tlen = line.split()
                if q != t and float(pident) / 100.0 * int(alnlen) / min(int(qlen), int(tlen)) >= min_id:
                    parent[find(q)] = find(t)
    return {o: find(o) for o in orfs}


def assign_clusters(cluster_rows, targets, rng):
    """Greedy: biggest clusters first, each to the split furthest below its row target."""
    order = sorted(cluster_rows, key=lambda c: (-len(cluster_rows[c]), rng.random()))
    got = [0, 0, 0]
    where = {}
    for c in order:
        deficit = [(targets[i] - got[i]) / targets[i] for i in range(3)]
        k = int(np.argmax(deficit))
        where[c] = k
        got[k] += len(cluster_rows[c])
    return where


def build_split(name, min_id, args, proteome):
    """New ``ids`` dict, the row permutation into the new splits and bookkeeping."""
    ids = read_orf_ids(os.path.join(args.ids_dir, f"{name}_ids.tsv"))
    sizes = [len(ids[s]) for s in SPLITS]
    pooled = [o for s in SPLITS for o in ids[s]]            # pooled row -> orf or None
    seq_of = {orf: seq for orf, _, seq in proteome}
    orfs = sorted({o for o in pooled if o})
    rep_of = cluster_orfs(orfs, seq_of, min_id)
    cluster_rows = {}
    for r, o in enumerate(pooled):
        if o:
            cluster_rows.setdefault(rep_of[o], []).append(r)
    rng = np.random.default_rng(args.split_seed)
    where = assign_clusters(cluster_rows, sizes, rng)
    new_rows = [[], [], []]
    for c, rows in cluster_rows.items():
        new_rows[where[c]] += rows
    no_orf = rng.permutation([r for r, o in enumerate(pooled) if not o]).tolist()
    for k in range(3):                                      # fill each split up to its size
        need = max(0, sizes[k] - len(new_rows[k]))
        new_rows[k] += no_orf[:need]
        no_orf = no_orf[need:]
    for r in no_orf:                                        # leftovers (splits already full)
        new_rows[int(np.argmin([len(x) / s for x, s in zip(new_rows, sizes)]))].append(r)
    new_rows = [sorted(x) for x in new_rows]
    new_ids = {s: [pooled[r] for r in rows] for s, rows in zip(SPLITS, new_rows)}
    info = {"min_identity": min_id, "n_clusters": len(cluster_rows),
            "largest_cluster_rows": max(len(v) for v in cluster_rows.values()),
            "rows": {s: len(r) for s, r in zip(SPLITS, new_rows)}, "orig_rows": dict(zip(SPLITS, sizes)),
            "no_orf": {s: sum(o is None for o in new_ids[s]) for s in SPLITS}}
    ref = sorted({o for s in ("train", "valid") for o in new_ids[s] if o})
    test = sorted({o for o in new_ids["test"] if o})
    ident = identity_mmseqs([seq_of[o] for o in test], [seq_of[o] for o in ref])
    info["test_residual_identity"] = {
        "n": len(test), "median": float(np.median(ident)),
        **{f"share_ge_{int(t * 100)}": float(np.mean(ident >= t)) for t in (0.3, 0.5, 0.7)}}
    info["same_orf_in_train_valid_and_test"] = int(len(set(test) & set(ref)))
    return new_ids, new_rows, info


def resplit(data, new_rows, new_ids, encoder, proteome, tab_only=False):
    """Data dict with the pooled labels re-split and ESM-2 features rebuilt on the new train."""
    from hmc.features.protein import orf_embedding_features  # pylint: disable=import-outside-toplevel
    from hmc.utils.datasets.scaling import standardize_splits  # pylint: disable=import-outside-toplevel

    y_all = np.concatenate(data["y"])
    x_tab_all = np.concatenate(data["x"])
    y = [y_all[r] for r in new_rows]
    x_tab = standardize_splits(*[x_tab_all[r].copy() for r in new_rows])
    x_esm = orf_embedding_features([np.zeros((len(r), 1)) for r in new_rows], new_ids, encoder, proteome)
    return dict(data, x=x_esm, y=y), dict(data, x=x_tab, y=y)


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--datasets", default="seq_FUN,seq_GO")
    p.add_argument("--ids", default="0.3,0.5", help="minimum identities for the clusters")
    p.add_argument("--methods", default="ours,chmcnn,hmcnf,tab")
    p.add_argument("--seeds", default="0,42,123")
    p.add_argument("--split_seed", type=int, default=0)
    p.add_argument("--split_only", action="store_true", help="build the splits and report them, no training")
    p.add_argument("--out_dir", default=OUT_DIR)
    p.add_argument("--max_epochs", type=int, default=None)
    p.add_argument("--device", default=None)
    p.add_argument("--model", default=None)
    p.add_argument("--proteome", default="data/yeast/raw/orf_trans_all.fasta.gz")
    p.add_argument("--ids_dir", default="data/yeast")
    args = p.parse_args()
    seeds = [int(s) for s in args.seeds.split(",")]
    methods = args.methods.split(",")
    out_dir = args.out_dir
    os.makedirs(out_dir, exist_ok=True)
    proteome = read_proteome(args.proteome)
    encoder = device = None
    if not args.split_only:
        import torch  # pylint: disable=import-outside-toplevel
        from hmc.features.protein import DEFAULT_PROTEIN_MODEL, ProteinFeatureEncoder  # pylint: disable=import-outside-toplevel
        device = torch.device(args.device or ("cuda" if torch.cuda.is_available() else "cpu"))
        encoder = ProteinFeatureEncoder(args.model or DEFAULT_PROTEIN_MODEL)
    from run_protocol import hyperparams, load_dataset, train_mlp  # pylint: disable=import-outside-toplevel

    for name in args.datasets.split(","):
        for min_id in [float(x) for x in args.ids.split(",")]:
            path = os.path.join(out_dir, f"{name}_id{int(min_id * 100)}.json")
            rec = json.load(open(path, encoding="utf-8")) if os.path.exists(path) else {"runs": []}
            new_ids, new_rows, info = build_split(name, min_id, args, proteome)
            rec.update(dataset=name, split=info)
            print(f"[{name} id>={min_id}] {info}", flush=True)
            if args.split_only:
                continue
            from run_esm2_baselines import chmcnn_model_fn, hmcnf_model_fn  # pylint: disable=import-outside-toplevel

            data = load_dataset(name)
            d_esm, d_tab = resplit(data, new_rows, new_ids, encoder, proteome)
            hp = hyperparams(name)
            if args.max_epochs:
                hp["max_epochs"] = args.max_epochs
            done = {(r["method"], r["seed"]) for r in rec["runs"]}
            for m in methods:
                for seed in seeds:
                    if (m, seed) in done:
                        continue
                    d = d_tab if m == "tab" else d_esm
                    fn = {"chmcnn": lambda: chmcnn_model_fn(d, hp, device),
                          "hmcnf": lambda: hmcnf_model_fn(d, hp)}.get(m, lambda: None)()
                    run = train_mlp(d, OBJECTIVE[m], seed, device, hp, model_fn=fn)
                    rec["runs"].append({"method": m, "seed": seed, "best_epoch": run["best_epoch"],
                                        "val_auprc": run["val_auprc"], "eval": run["eval"],
                                        "train_time_s": run["train_time_s"]})
                    print(f"  [{name} id>={min_id}] {m} seed {seed}: rec AUPRC "
                          f"{run['eval']['rec']['auprc']:.4f} ({run['train_time_s']:.0f}s)", flush=True)
                    with open(path, "w", encoding="utf-8") as f:   # resume point after every run
                        json.dump(rec, f, indent=1, default=float)
            with open(path, "w", encoding="utf-8") as f:
                json.dump(rec, f, indent=1, default=float)
    write_markdown(out_dir)


def write_markdown(out_dir):
    """``phaseB.md``: per dataset and identity, AUPRC (rec.) by method, mean ± sd over seeds."""
    lines = ["# Homology check, phase B: test AUPRC (micro, rec.) on cluster-based splits", ""]
    for fn in sorted(os.listdir(out_dir)):
        if not fn.endswith(".json"):
            continue
        with open(os.path.join(out_dir, fn), encoding="utf-8") as f:
            rec = json.load(f)
        s = rec["split"]
        r = s["test_residual_identity"]
        lines += [f"## {rec['dataset']}, clusters at {s['min_identity']:.0%} identity", "",
                  f"rows train/valid/test: {s['rows']['train']}/{s['rows']['valid']}/{s['rows']['test']} "
                  f"(benchmark {s['orig_rows']['train']}/{s['orig_rows']['valid']}/{s['orig_rows']['test']}); "
                  f"{s['n_clusters']} clusters; residual test identity to train+valid: median {r['median']:.2f}, "
                  f">=30%: {r['share_ge_30']:.1%}, >=50%: {r['share_ge_50']:.1%}", "",
                  "| method | n seeds | raw AUPRC | rec. AUPRC |", "|---|---|---|---|"]
        for m in OBJECTIVE:
            runs = [x for x in rec["runs"] if x["method"] == m]
            if runs:
                cells = []
                for mode in ("raw", "rec"):
                    v = [x["eval"][mode]["auprc"] for x in runs]
                    cells.append(f"{np.mean(v):.4f} ± {np.std(v, ddof=1) if len(v) > 1 else 0:.4f}")
                lines.append(f"| {m} | {len(runs)} | " + " | ".join(cells) + " |")
        lines.append("")
    with open(os.path.join(out_dir, "phaseB.md"), "w", encoding="utf-8") as f:
        f.write("\n".join(lines) + "\n")


if __name__ == "__main__":
    main()
