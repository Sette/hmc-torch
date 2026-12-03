#!/usr/bin/env python3
"""Spec 31: H-MLCL+H-KNN and DepthCal on top of the HMCN-F trunk (ESM-2 features).

``run_sr_gae_sota.py`` blends the trunk's scores with the prototype cosine and the
MLCL-KNN scores of a *separate* contrastive projector (trained on the input features), then
fits DepthCal offsets on validation.  The trunk only supplies score matrices, so swapping the
MLP for HMCN-F needs no change in the method: this script trains HMCN-F instead and reuses
``run_sr_gae_sota._variant`` unchanged (same blend grid, same validation-only choices).

The trunk uses the hyperparameters and per-seed epochs of the HMCN-F grid
(``output/protein_lm_baselines/grid/<dataset>_hmcnf.json``).  Its baseline numbers must equal the
grid's final runs for the same seed (printed as a parity check).  Run through
``run_with_esm2.py`` (ESM-2 features); output goes to ``--out_dir`` under ``output/protein_lm*``.

Usage:
    PYTHONPATH=src python experiments/run_with_esm2.py experiments/run_hmcnf_sr_gae.py \
        --datasets seq_FUN,seq_GO --out_dir output/protein_lm_methods/hmcnf_sr_gae
"""

from __future__ import annotations

import argparse
import json
import os
import sys
import time

import numpy as np
import torch

sys.path.insert(0, "src")
sys.path.insert(0, os.path.dirname(__file__))

from run_esm2_baselines import hmcnf_model_fn  # noqa: E402  pylint: disable=wrong-import-position
from run_protocol import _fit, load_dataset, predict  # noqa: E402  pylint: disable=wrong-import-position
from run_sr_gae_depth import eval_with_depth  # noqa: E402  pylint: disable=wrong-import-position
from run_sr_gae_sota import (  # noqa: E402  pylint: disable=wrong-import-position
    SEEDS,
    _random_prototypes,
    _variant,
)

from hmc.models.hierarchical.graph_autoencoder import pretrain_label_gae  # noqa: E402

GRID_DIR = "output/protein_lm_baselines/grid"


def _grid_final(name: str) -> dict:
    """Hyperparameters, per-seed best epochs and test AUPRC of the HMCN-F grid's final runs."""
    with open(os.path.join(GRID_DIR, f"{name}_hmcnf.json"), encoding="utf-8") as f:
        grid = json.load(f)
    runs = {int(r["seed"]): r for r in grid["runs"]}
    return {"hp": grid["hyperparams"], "runs": runs}


def run_one(name: str, device: str, out_dir: str, dim: int, max_epochs: int | None,
            seeds: tuple[int, ...] = SEEDS) -> dict | None:
    """Paired evaluation of HMCN-F, HMCN-F + SR-GAE H-MLCL+KNN and the random control.

    Each seed is cached in ``<out_dir>/<dataset>_seed<S>.json``; separate processes (one per seed or
    per GPU) can therefore work on the same dataset.  Whichever process finds all of ``SEEDS`` done
    writes the merged ``<dataset>.json`` (3 seeds, summary with ddof = 1); the others return ``None``.
    """
    out_path = os.path.join(out_dir, f"{name}.json")
    if os.path.exists(out_path):
        print(f"[cached] {name} loaded from {out_path}", flush=True)
        with open(out_path, encoding="utf-8") as f:
            return json.load(f)
    os.makedirs(out_dir, exist_ok=True)
    seed_path = lambda sd: os.path.join(out_dir, f"{name}_seed{sd}.json")  # noqa: E731
    todo = [sd for sd in seeds if not os.path.exists(seed_path(sd))]
    if not todo and not all(os.path.exists(seed_path(sd)) for sd in SEEDS):
        return None
    t0 = time.time()
    data = load_dataset(name) if todo else None
    grid = _grid_final(name)
    hp = grid["hp"]
    if todo:
        edges, n = data["edges"], data["y"][0].shape[1]
        x_tr, x_val, _ = data["x"]
        y_tr, y_val = data["y"][0], data["y"][1]
        model_fn = hmcnf_model_fn(data, hp)
        zero = {int(lvl): 0.0 for lvl in set(data["depth"][data["eval_mask"]].tolist())}

    for seed in todo:
        ref = grid["runs"][seed]
        best_ep = int(ref["best_epoch"]) if max_epochs is None else max_epochs
        mod_val, _, _ = _fit(data, "bce", seed, device, hp, x_tr, y_tr, best_ep, model_fn=model_fn)
        sv_raw = predict(mod_val, x_val, device)
        mod_te, _, _ = _fit(
            data, "bce", seed, device, hp,
            np.concatenate([x_tr, x_val]), np.concatenate([y_tr, y_val]), best_ep, model_fn=model_fn,
        )
        st_raw = predict(mod_te, data["x"][2], device)
        base = eval_with_depth(data, sv_raw, st_raw, zero, device)["rec"]

        z_sr = pretrain_label_gae(
            edges, n, dim=dim, hidden_dim=max(2 * dim, 64), epochs=120 if n > 2000 else 200,
            lr=1e-2, loss="sibling_repulsive", seed=seed, device=device,
        )
        args = (data, sv_raw, st_raw, data["x"], y_tr)
        ours = _variant(*args, z_sr, edges, hp["hidden"], seed, device)
        ctrl = _variant(*args, _random_prototypes(n, dim, seed), edges, hp["hidden"], seed, device)
        grid_auprc = float(ref["eval"]["rec"]["auprc"])
        with open(seed_path(seed), "w", encoding="utf-8") as f:
            json.dump({
                "seed": seed, "best_epoch": best_ep, "baseline_rec": base,
                "grid_final_rec_auprc": grid_auprc, "sr_gae_mlcl": ours, "random_proto_mlcl": ctrl,
            }, f, indent=1, default=float)
        print(
            f"  {name:<8} seed {seed:>3} ep {best_ep:>3} | HMCN-F AUPRC {base['auprc']:.4f} "
            f"(grid {grid_auprc:.4f}) | +MLCL {ours['rec']['auprc']:.4f} "
            f"+depth {ours['depth_rec']['auprc']:.4f} | random {ctrl['rec']['auprc']:.4f}",
            flush=True,
        )

    if not all(os.path.exists(seed_path(sd)) for sd in SEEDS):
        return None  # another process still has seeds to finish; it writes the merged file
    seed_runs = []
    for sd in SEEDS:
        with open(seed_path(sd), encoding="utf-8") as f:
            seed_runs.append(json.load(f))

    def col(fn):
        vals = [fn(r) for r in seed_runs]
        return float(np.mean(vals)), float(np.std(vals, ddof=1))

    summary = {}
    for key, fn in {
        "hmcnf_auprc": lambda r: r["baseline_rec"]["auprc"],
        "hmcnf_f1": lambda r: r["baseline_rec"]["f1"],
        "mlcl_auprc": lambda r: r["sr_gae_mlcl"]["rec"]["auprc"],
        "mlcl_depth_auprc": lambda r: r["sr_gae_mlcl"]["depth_rec"]["auprc"],
        "random_auprc": lambda r: r["random_proto_mlcl"]["rec"]["auprc"],
        "grid_final_auprc": lambda r: r["grid_final_rec_auprc"],
    }.items():
        summary[f"{key}_mean"], summary[f"{key}_sd"] = col(fn)
    record = {
        "dataset": name, "trunk": "hmcnf", "objective": "bce", "hyperparams": hp,
        "protocol": "HMCN-F trunk (grid hyperparameters and epochs); blend, offsets and DepthCal chosen on "
                    "validation; test metrics unmodified; sd with ddof=1",
        "summary": summary, "runs": seed_runs, "wall_time_s": time.time() - t0,
    }
    with open(out_path, "w", encoding="utf-8") as f:
        json.dump(record, f, indent=1, default=float)
    return record


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n", 1)[0])
    ap.add_argument("--datasets", default="seq_FUN,seq_GO")
    ap.add_argument("--dim", type=int, default=64)
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--out_dir", required=True)
    ap.add_argument("--seeds", default=",".join(str(x) for x in SEEDS),
                    help="seeds this process runs (subset of 0,42,123); the last process merges")
    ap.add_argument("--max_epochs", type=int, help="Smoke test: train this many epochs instead of the grid's")
    args = ap.parse_args()
    device = args.device if torch.cuda.is_available() or args.device == "cpu" else "cpu"
    for name in args.datasets.split(","):
        rec = run_one(name, device, args.out_dir, args.dim, args.max_epochs,
                      tuple(int(x) for x in args.seeds.split(",")))
        if rec is None:
            print(f"{name}: seeds {args.seeds} done; waiting for the other processes to merge", flush=True)
            continue
        s = rec["summary"]
        print(
            f"{name}: HMCN-F {s['hmcnf_auprc_mean']:.4f}±{s['hmcnf_auprc_sd']:.4f} | "
            f"+MLCL {s['mlcl_auprc_mean']:.4f}±{s['mlcl_auprc_sd']:.4f} | "
            f"+DepthCal {s['mlcl_depth_auprc_mean']:.4f}±{s['mlcl_depth_auprc_sd']:.4f} | "
            f"random {s['random_auprc_mean']:.4f}±{s['random_auprc_sd']:.4f}",
            flush=True,
        )


if __name__ == "__main__":
    main()
