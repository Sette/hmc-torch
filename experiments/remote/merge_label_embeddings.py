"""Merge label-embeddings result files (or `.partial`s) from several machines.

Runs are keyed by (seed, head). The same key in two inputs must carry the same
test AUPRC (tolerance ``--tol``) or the merge refuses; each merged run records
its source in ``machine``. Usage:

    python experiments/remote/merge_label_embeddings.py out.json a.json:local b.json.partial:kaggle
"""

import argparse
import json
import sys


def load(spec):
    """Return (record, machine label) for ``path[:label]``."""
    path, _, label = spec.partition(":")
    with open(path, encoding="utf-8") as f:
        return json.load(f), (label or path)


def merge(inputs, tol=0.003):
    """Merge records of the same dataset/objective/hyperparams; returns the merged record."""
    first, _ = inputs[0]
    out = {k: v for k, v in first.items() if k != "runs"}
    seen = {}
    for rec, machine in inputs:
        for key in ("dataset", "objective", "n_train"):
            if rec.get(key) != first.get(key):
                raise ValueError(f"{key} differs: {rec.get(key)!r} vs {first.get(key)!r} ({machine})")
        if rec.get("hyperparams") != first.get("hyperparams"):
            raise ValueError(f"hyperparams differ in {machine}")
        for run in rec["runs"]:
            key = (run["seed"], run["head"])
            run = dict(run, machine=run.get("machine", machine))
            if key in seen:
                a = seen[key]["eval"]["rec"]["auprc"]
                b = run["eval"]["rec"]["auprc"]
                if abs(a - b) > tol:
                    raise ValueError(f"duplicate {key} diverges: {a:.4f} vs {b:.4f}")
                continue  # keep the first one
            seen[key] = run
    out["runs"] = [seen[k] for k in sorted(seen, key=lambda k: (k[0], str(k[1])))]
    return out


def main():
    """CLI entry point."""
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("output")
    parser.add_argument("inputs", nargs="+", help="path[:machine label]")
    parser.add_argument("--tol", type=float, default=0.003)
    parser.add_argument("--expect", type=int, default=None, help="expected number of runs")
    args = parser.parse_args()
    merged = merge([load(s) for s in args.inputs], args.tol)
    n = len(merged["runs"])
    if args.expect is not None and n != args.expect:
        print(f"expected {args.expect} runs, got {n}", file=sys.stderr)
        sys.exit(1)
    with open(args.output, "w", encoding="utf-8") as f:
        json.dump(merged, f, indent=1, default=float)
    print(f"{n} runs -> {args.output}")


if __name__ == "__main__":
    main()
