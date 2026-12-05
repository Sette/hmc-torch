#!/usr/bin/env bash
# Empacota o working tree (código + dados mínimos do seq_*) para um host remoto (Kaggle/Colab).
# Uso: experiments/remote/pack.sh [saida.tar.gz]   (default: /tmp/hmc_remote_bundle.tar.gz)
set -euo pipefail
cd "$(dirname "$0")/../.."
OUT="${1:-/tmp/hmc_remote_bundle.tar.gz}"
PATHS=(src experiments pyproject.toml uv.lock README.md
  models/protein_embeddings
  data/HMC_data_arff/datasets_GO/seq_GO data/HMC_data_arff/datasets_FUN/seq_FUN
  data/yeast data/ontologies/go.obo
  output/protein_lm_baselines/grid output/protein_lm)
for p in "${PATHS[@]}"; do [ -e "$p" ] || { echo "faltando: $p" >&2; exit 1; }; done
tar czf "$OUT" --exclude='__pycache__' --exclude='*.pyc' --exclude='experiments/remote/*.tar.gz' "${PATHS[@]}"
echo "$OUT $(du -h "$OUT" | cut -f1)"
