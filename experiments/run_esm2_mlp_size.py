#!/usr/bin/env python3
"""Spec 31: MLP capacity control on ESM-2 features (does the HMCN-F advantage come from size?).

Runs our global MLP + BCE (+ reconciliation) with several hidden sizes, 3 seeds, the same
protocol as ``run_protocol.train_mlp`` (early stopping and threshold on validation, refit on
train + validation, test once), lr and dropout of the best grid configuration.  One entry per
(hidden, seed) is written to ``<out_dir>/<dataset>.json.partial`` as soon as it finishes, so a
crash resumes where it stopped.

Usage:
    PYTHONPATH=src python experiments/run_with_esm2.py experiments/run_esm2_mlp_size.py \
        --datasets seq_GO --hidden 600,1000,2000 --device cpu \
        --out_dir output/protein_lm_methods/mlp_size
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

from run_protocol import MLP, hyperparams, load_dataset, train_mlp  # noqa: E402  pylint: disable=wrong-import-position

SEEDS = (0, 42, 123)
BEST = {"lr": 1e-4, "dropout": 0.7}  # best grid configuration of ``ours`` (spec 29)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n", 1)[0])
    ap.add_argument("--datasets", default="seq_GO")
    ap.add_argument("--hidden", default="600,1000,2000")
    ap.add_argument("--device", default="cpu")
    ap.add_argument("--threads", type=int, default=0, help="torch CPU threads (0 = half of the cores)")
    ap.add_argument("--max_epochs", type=int, help="Smoke test cap")
    ap.add_argument("--seeds", default=",".join(map(str, SEEDS)))
    ap.add_argument("--out_dir", required=True)
    args = ap.parse_args()
    torch.set_num_threads(args.threads or max(1, (os.cpu_count() or 2) // 2))
    seeds = [int(s) for s in args.seeds.split(",")]
    os.makedirs(args.out_dir, exist_ok=True)

    for name in args.datasets.split(","):
        path = os.path.join(args.out_dir, f"{name}.json")
        if os.path.exists(path):
            print(f"[skip] {path} exists", flush=True)
            continue
        partial = path + ".partial"
        runs = json.load(open(partial, encoding="utf-8"))["runs"] if os.path.exists(partial) else []
        done = {(r["hidden"], r["seed"]) for r in runs}
        data = load_dataset(name)
        d_in, d_out = data["x"][0].shape[1], data["y"][0].shape[1]
        for hidden in (int(h) for h in args.hidden.split(",")):
            n_params = sum(p.numel() for p in MLP(d_in, hidden, d_out).parameters())
            for seed in seeds:
                if (hidden, seed) in done:
                    continue
                hp = hyperparams(name) | BEST | {"hidden": hidden}
                if args.max_epochs:
                    hp["max_epochs"] = args.max_epochs
                t0 = time.time()
                run = train_mlp(data, "bce", seed, args.device, hp)
                run |= {"hidden": hidden, "n_params": n_params}
                runs.append(run)
                with open(partial + ".tmp", "w", encoding="utf-8") as f:
                    json.dump({"dataset": name, "runs": runs}, f, default=float)
                os.replace(partial + ".tmp", partial)
                ev = run["eval"]["rec"]
                print(f"  {name} hidden {hidden:>5} ({n_params / 1e6:.1f}M) seed {seed:>3} "
                      f"ep {run['best_epoch']:>3} rec AUPRC {ev['auprc']:.4f} F1 {ev['f1']:.4f} "
                      f"({time.time() - t0:.0f}s)", flush=True)
        by_hidden = {}
        for r in runs:
            by_hidden.setdefault(r["hidden"], []).append(r["eval"]["rec"]["auprc"])
        summary = {str(h): {"n_params": next(r["n_params"] for r in runs if r["hidden"] == h),
                            "auprc_mean": float(np.mean(v)),
                            "auprc_sd": float(np.std(v, ddof=1)) if len(v) > 1 else 0.0, "n": len(v)}
                   for h, v in sorted(by_hidden.items())}
        with open(path, "w", encoding="utf-8") as f:
            json.dump({"dataset": name, "objective": "bce", "hyperparams": BEST, "summary": summary,
                       "runs": runs}, f, indent=1, default=float)
        os.remove(partial)
        for h, s in summary.items():
            print(f"{name} hidden {h:>5} ({s['n_params'] / 1e6:.1f}M): "
                  f"{s['auprc_mean']:.4f} ± {s['auprc_sd']:.4f} (n={s['n']})", flush=True)


if __name__ == "__main__":
    main()
