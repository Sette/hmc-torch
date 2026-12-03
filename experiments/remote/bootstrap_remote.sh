#!/usr/bin/env bash
# Roda NO remoto: instala o ambiente e faz um smoke test curto.
# Uso: bash bootstrap_remote.sh [diretorio_do_bundle_extraido]   (default: /kaggle/working/hmc-torch)
set -euo pipefail
DIR="${1:-/kaggle/working/hmc-torch}"
cd "$DIR"
nvidia-smi --query-gpu=name,memory.total --format=csv,noheader || { echo "sem GPU" >&2; exit 1; }
command -v uv >/dev/null || pip install -q uv
uv sync --frozen 2>&1 | tail -3
export PYTHONPATH=src
uv run python experiments/run_with_esm2.py experiments/run_label_embeddings.py \
  --datasets seq_GO --objective bce --seeds 0 --modes free --max_epochs 1 \
  --out_dir output/protein_lm_smoke 2>&1 | tail -5
echo BOOTSTRAP_OK
