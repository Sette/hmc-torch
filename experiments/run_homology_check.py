#!/usr/bin/env python3
"""Spec 29, homology test, phase A: how much of the ESM-2 result rides on paralogs?

The Vens splits of ``seq_FUN`` / ``seq_GO`` are not homology-aware and yeast has many
paralogs, so a protein-LM encoder may score well on test proteins that have a close relative in
train.  Phase A measures it without changing any split:

  1. maximum sequence identity of every test protein against train + validation (same ORF
     mapping and proteome as the ESM-2 experiments);
  2. test AUPRC (micro, reconciled, validation-selected epoch as always) of our BCE + rec. MLP,
     C-HMCNN and HMCN-F, split by that identity: < 30 %, 30-50 %, 50-70 %, >= 70 %.

Identity is ``identities / min(len_query, len_target)`` of the best local alignment, the usual
convention for clustering (a short high-identity fragment does not count).  Backends:

  * ``mmseqs``: ``mmseqs easy-search`` if installed (sensitive, fast);
  * ``biopython``: k-mer prefilter (top ``--candidates`` references by 3-mer cosine) followed by
    Smith-Waterman (BLOSUM62).  It can miss the true best hit, so the identity it reports is a
    **lower bound**: a protein may land in a lower bin than it deserves.  That makes the low
    bins look easier than they are, i.e. it works *against* the claim "the result survives
    low-identity proteins".  Declare it if this backend is used.

Test scores are cached (``output/homology/scores/``) so re-binning does not retrain, and a run
interrupted by a crash resumes from the cache.  ``--identity_only`` needs no GPU and no
training.  The hyper-parameters are the protocol ones (``run_protocol.hyperparams``), the same
as the Phase 2 table of spec 29.

Writes ``output/homology/<dataset>_identity.json``, ``<dataset>_bins.json``, ``phaseA.md`` and,
when every requested dataset is done, ``phaseA_summary.json`` (the marker the queue waits for).

Usage:
    PYTHONPATH=src python experiments/run_homology_check.py --datasets seq_FUN,seq_GO
    PYTHONPATH=src python experiments/run_homology_check.py --identity_only
    uv run --with biopython python experiments/run_homology_check.py --aligner biopython
"""

import argparse
import json
import os
import shutil
import subprocess
import sys
import tempfile

import numpy as np

sys.path.insert(0, "src")
sys.path.insert(0, os.path.dirname(__file__))

from hmc.features.yeast_orf import (  # noqa: E402  pylint: disable=wrong-import-position
    read_orf_ids,
    read_proteome,
)

OUT_DIR = "output/homology"
BINS = (0.0, 0.30, 0.50, 0.70, 1.0001)
BIN_NAMES = ("<30%", "30-50%", "50-70%", ">=70%")
KMER = 3
METHODS = ("ours", "chmcnn", "hmcnf")
# "tab" is our MLP BCE on the benchmark's original tabular features (no ESM-2), for the per-bin
# comparison with the encoder; it is opt-in (--methods ...,tab).
OBJECTIVE = {"ours": "bce", "chmcnn": "mc", "hmcnf": "bce", "tab": "bce"}


# --------------------------------------------------------------------------- identity


def _kmer_matrix(seqs, index):
    """Sparse row-normalised 3-mer count matrix (rows = sequences)."""
    from scipy import sparse  # pylint: disable=import-outside-toplevel

    rows, cols, vals = [], [], []
    for i, seq in enumerate(seqs):
        counts = {}
        for p in range(len(seq) - KMER + 1):
            k = index.get(seq[p:p + KMER])
            if k is not None:
                counts[k] = counts.get(k, 0) + 1
        rows += [i] * len(counts)
        cols += list(counts)
        vals += list(counts.values())
    m = sparse.csr_matrix((vals, (rows, cols)), shape=(len(seqs), len(index)), dtype=np.float32)
    norm = np.sqrt(m.multiply(m).sum(1)).A1
    norm[norm == 0] = 1.0
    return sparse.diags(1.0 / norm) @ m


def identity_biopython(queries, refs, candidates=25):
    """Max identity of each query against ``refs`` (lower bound, see module docstring)."""
    from Bio import Align  # pylint: disable=import-outside-toplevel
    from Bio.Align import substitution_matrices  # pylint: disable=import-outside-toplevel

    aligner = Align.PairwiseAligner()
    aligner.mode = "local"
    aligner.substitution_matrix = substitution_matrices.load("BLOSUM62")
    aligner.open_gap_score, aligner.extend_gap_score = -11.0, -1.0
    alphabet = "ACDEFGHIKLMNPQRSTVWY"
    index = {a + b + c: i for i, (a, b, c) in enumerate(
        (x, y, z) for x in alphabet for y in alphabet for z in alphabet)}
    q_mat, r_mat = _kmer_matrix(queries, index), _kmer_matrix(refs, index)
    sim = (q_mat @ r_mat.T).toarray()
    best = np.zeros(len(queries))
    top = np.argsort(-sim, axis=1)[:, :candidates]
    for i, q in enumerate(queries):
        for j in top[i]:
            r = refs[j]
            aln = aligner.align(q, r)[0]
            ident = aln.counts().identities / max(1, min(len(q), len(r)))
            best[i] = max(best[i], ident)
        if (i + 1) % 200 == 0:
            print(f"    identity {i + 1}/{len(queries)}", flush=True)
    return best


def identity_mmseqs(queries, refs):
    """Max identity per query with ``mmseqs easy-search`` (best hit by identities / min length)."""
    with tempfile.TemporaryDirectory() as tmp:
        for name, seqs in (("q", queries), ("r", refs)):
            with open(os.path.join(tmp, f"{name}.fasta"), "w", encoding="utf-8") as f:
                for i, s in enumerate(seqs):
                    f.write(f">{i}\n{s}\n")
        out = os.path.join(tmp, "hits.tsv")
        subprocess.run(
            ["mmseqs", "easy-search", os.path.join(tmp, "q.fasta"), os.path.join(tmp, "r.fasta"), out,
             os.path.join(tmp, "work"), "-s", "7.5", "-e", "1e-3", "--max-seqs", "50",
             "--format-output", "query,target,pident,alnlen,qlen,tlen"],
            check=True, capture_output=True)
        best = np.zeros(len(queries))
        with open(out, encoding="utf-8") as f:
            for line in f:
                # ``nident`` is printed as 0 by this mmseqs build: rebuild it from pident * alnlen.
                q, _, pident, alnlen, qlen, tlen = line.split()
                nident = float(pident) / 100.0 * int(alnlen)
                best[int(q)] = max(best[int(q)], nident / min(int(qlen), int(tlen)))
    return best


def max_identity(queries, refs, aligner, candidates):
    """Dispatch to the available backend; returns ``(identities, backend_name)``."""
    if aligner in ("auto", "mmseqs") and shutil.which("mmseqs"):
        return identity_mmseqs(queries, refs), "mmseqs"
    if aligner == "mmseqs":
        raise SystemExit("mmseqs not found (pacman -S mmseqs2), or use --aligner biopython")
    try:
        import Bio  # noqa: F401  pylint: disable=import-outside-toplevel,unused-import
    except ImportError as exc:
        raise SystemExit("no aligner: install mmseqs2 or run with `uv run --with biopython`") from exc
    return identity_biopython(queries, refs, candidates), "biopython (lower bound)"


def dataset_identity(name, args, proteome):
    """Per test row: ORF, max identity vs train + valid (``nan`` when the row has no ORF)."""
    path = os.path.join(OUT_DIR, f"{name}_identity.json")
    if os.path.exists(path):
        with open(path, encoding="utf-8") as f:
            return json.load(f)
    ids = read_orf_ids(os.path.join(args.ids_dir, f"{name}_ids.tsv"))
    seq_of = {orf: seq for orf, _, seq in proteome}
    ref_orfs = sorted({o for s in ("train", "valid") for o in ids[s] if o})
    test_orfs = sorted({o for o in ids["test"] if o})
    print(f"[{name}] identity: {len(test_orfs)} test ORFs vs {len(ref_orfs)} train+valid ORFs", flush=True)
    ident, backend = max_identity([seq_of[o] for o in test_orfs], [seq_of[o] for o in ref_orfs],
                                  args.aligner, args.candidates)
    by_orf = dict(zip(test_orfs, ident.tolist()))
    record = {
        "dataset": name, "backend": backend,
        "test_orf": ids["test"],
        "identity": [by_orf[o] if o else None for o in ids["test"]],
        "in_train": [bool(o and o in set(ref_orfs)) for o in ids["test"]],
    }
    os.makedirs(OUT_DIR, exist_ok=True)
    with open(path, "w", encoding="utf-8") as f:
        json.dump(record, f)
    return record


# --------------------------------------------------------------------------- scores


def test_scores(name, args, encoder, proteome):
    """Reconciled test scores per method and seed (trained here, cached on disk)."""
    import torch  # pylint: disable=import-outside-toplevel
    from hmc.features.protein import orf_embedding_features  # pylint: disable=import-outside-toplevel
    from run_esm2_baselines import chmcnn_model_fn, hmcnf_model_fn  # pylint: disable=import-outside-toplevel
    from run_protocol import hyperparams, load_dataset, train_mlp  # pylint: disable=import-outside-toplevel

    cache = os.path.join(OUT_DIR, "scores")
    os.makedirs(cache, exist_ok=True)
    todo = [(m, s) for m in args.methods for s in args.seeds
            if not os.path.exists(os.path.join(cache, f"{name}_{m}_{s}.npy"))]
    data = load_dataset(name)
    x_tab = data["x"]
    if todo:
        ids = read_orf_ids(os.path.join(args.ids_dir, f"{name}_ids.tsv"))
        data["x"] = orf_embedding_features(data["x"], ids, encoder, proteome)
        hp = hyperparams(name)
        if args.max_epochs:
            hp["max_epochs"] = args.max_epochs
        device = torch.device(args.device)
        for m, seed in todo:
            if m == "chmcnn":
                model_fn = chmcnn_model_fn(data, hp, device)
            elif m == "hmcnf":
                model_fn = hmcnf_model_fn(data, hp)
            else:
                model_fn = None
            run_data = dict(data, x=x_tab) if m == "tab" else data
            run = train_mlp(run_data, OBJECTIVE[m], seed, device, hp, model_fn=model_fn, keep_scores=True)
            scores = np.asarray(run["rec_test_scores"], dtype=np.float32)
            np.save(os.path.join(cache, f"{name}_{m}_{seed}.npy"), scores)
            print(f"  [{name}] {m} seed {seed}: rec AUPRC {run['eval']['rec']['auprc']:.4f} "
                  f"({run['train_time_s']:.0f}s)", flush=True)
    return data, {(m, s): np.load(os.path.join(cache, f"{name}_{m}_{s}.npy"))
                  for m in args.methods for s in args.seeds}


# --------------------------------------------------------------------------- binning


def bin_of(identity):
    """Bin index of an identity in [0, 1]; ``-1`` when the row has no ORF."""
    if identity is None:
        return -1
    return int(np.searchsorted(BINS, identity, side="right") - 1)


def bin_table(name, ident, data, scores, args):
    """AUPRC (micro, eval columns) per method and identity bin, mean ± sd over seeds."""
    from run_protocol import auprc  # pylint: disable=import-outside-toplevel

    m = data["eval_mask"]
    y_test = np.asarray(data["y"][2])[:, m]
    rows_bin = np.array([bin_of(i) for i in ident["identity"]])
    table = {"dataset": name, "backend": ident["backend"], "bins": {}}
    n_orf = int((rows_bin >= 0).sum())
    for b, label in [(-1, "no ORF")] + list(enumerate(BIN_NAMES)):
        rows = np.nonzero(rows_bin == b)[0]
        entry = {"n_rows": int(len(rows)), "frac_of_mapped": (len(rows) / n_orf if b >= 0 and n_orf else None),
                 "n_positives": int(y_test[rows].sum()) if len(rows) else 0, "auprc": {}}
        if len(rows) and entry["n_positives"] > 0:
            for method in args.methods:
                vals = [float(auprc(y_test[rows], scores[(method, s)][rows][:, m])) for s in args.seeds]
                entry["auprc"][method] = {"mean": float(np.mean(vals)),
                                          "sd": float(np.std(vals, ddof=1)) if len(vals) > 1 else 0.0,
                                          "per_seed": vals}
        table["bins"][label] = entry
    all_rows = np.arange(len(y_test))
    table["all"] = {method: float(np.mean([auprc(y_test, scores[(method, s)][:, m]) for s in args.seeds]))
                    for method in args.methods}
    table["in_train_rows"] = int(sum(ident["in_train"]))
    return table


def write_markdown(tables, names):
    """Markdown summary of the identity distribution and the per-bin AUPRC."""
    lines = ["# Homology check, phase A: test AUPRC (micro, rec.) by max identity to train+valid", ""]
    for t in tables:
        lines += [f"## {t['dataset']}  (identity backend: {t['backend']}; "
                  f"{t['in_train_rows']} test rows whose ORF is also in train/valid)", "",
                  "| bin | rows | share | " + " | ".join(names) + " |", "|---|---|---|" + "---|" * len(names)]
        for label, e in t["bins"].items():
            share = f"{e['frac_of_mapped']:.1%}" if e["frac_of_mapped"] is not None else "—"
            cells = []
            for method in names:
                a = e["auprc"].get(method)
                cells.append(f"{a['mean']:.4f} ± {a['sd']:.4f}" if a else "—")
            lines.append(f"| {label} | {e['n_rows']} | {share} | " + " | ".join(cells) + " |")
        if t["all"]:
            lines.append("| all | — | — | " + " | ".join(f"{t['all'][m]:.4f}" for m in names) + " |")
        lines.append("")
    text = "\n".join(lines) + "\n"
    with open(os.path.join(OUT_DIR, "phaseA.md"), "w", encoding="utf-8") as f:
        f.write(text)
    print(text)


def describe_identity(ident):
    """One-line distribution of the identities (printed, and useful with ``--identity_only``)."""
    v = np.array([i for i in ident["identity"] if i is not None])
    shares = [float(np.mean((v >= lo) & (v < hi))) for lo, hi in zip(BINS[:-1], BINS[1:])]
    print(f"[{ident['dataset']}] {len(v)} mapped test rows, backend {ident['backend']}: "
          + ", ".join(f"{n} {s:.1%}" for n, s in zip(BIN_NAMES, shares))
          + f"; median {np.median(v):.2f}", flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--datasets", default="seq_FUN,seq_GO")
    parser.add_argument("--methods", default=",".join(METHODS))
    parser.add_argument("--seeds", default="0,42,123")
    parser.add_argument("--aligner", default="auto", choices=("auto", "mmseqs", "biopython"))
    parser.add_argument("--candidates", type=int, default=25, help="biopython: references aligned per query")
    parser.add_argument("--identity_only", action="store_true", help="only the identity distribution (no GPU)")
    parser.add_argument("--device", default=None)
    parser.add_argument("--model", default=None)
    parser.add_argument("--proteome", default="data/yeast/raw/orf_trans_all.fasta.gz")
    parser.add_argument("--ids_dir", default="data/yeast")
    parser.add_argument("--max_epochs", type=int, default=None, help="Override (smoke tests)")
    args = parser.parse_args()
    args.seeds = [int(s) for s in args.seeds.split(",")]
    args.methods = args.methods.split(",")
    os.makedirs(OUT_DIR, exist_ok=True)
    proteome = read_proteome(args.proteome)

    tables = []
    names = args.datasets.split(",")
    encoder = None
    if not args.identity_only:
        import torch  # pylint: disable=import-outside-toplevel
        from hmc.features.protein import (  # pylint: disable=import-outside-toplevel
            DEFAULT_PROTEIN_MODEL,
            ProteinFeatureEncoder,
        )
        args.device = args.device or ("cuda" if torch.cuda.is_available() else "cpu")
        encoder = ProteinFeatureEncoder(args.model or DEFAULT_PROTEIN_MODEL)
    for name in names:
        ident = dataset_identity(name, args, proteome)
        describe_identity(ident)
        if args.identity_only:
            continue
        data, scores = test_scores(name, args, encoder, proteome)
        table = bin_table(name, ident, data, scores, args)
        with open(os.path.join(OUT_DIR, f"{name}_bins.json"), "w", encoding="utf-8") as f:
            json.dump(table, f, indent=1, default=float)
        tables.append(table)
    if tables:
        write_markdown(tables, args.methods)
        with open(os.path.join(OUT_DIR, "phaseA_summary.json"), "w", encoding="utf-8") as f:
            json.dump({"datasets": names, "methods": args.methods, "seeds": args.seeds,
                       "backends": {t["dataset"]: t["backend"] for t in tables}}, f, indent=1)


if __name__ == "__main__":
    main()
