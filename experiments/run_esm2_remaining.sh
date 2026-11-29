#!/usr/bin/env bash
# Passos da Fase 3 (spec 30) que falharam ou foram interrompidos no seq_GO.
# Retomável: reexecute o script depois de uma queda; os JSONs prontos são pulados e
# run_label_embeddings.py continua do <dataset>.json.partial.
set -u
cd "$(dirname "$0")/.."
export PYTHONPATH=src
LOG=output/protein_lm_remaining.log
step() {
  echo "=== $(date '+%F %T') $*" >> "$LOG"
  "$@" >> "$LOG" 2>&1 || echo "!!! failed: $*" >> "$LOG"
}
step uv run python experiments/run_with_esm2.py experiments/run_autoencoder.py --stage final \
  --variant label_ae@1 --datasets seq_GO --out_dir output/protein_lm_methods/autoencoder
step uv run python experiments/run_with_esm2.py experiments/run_label_embeddings.py \
  --datasets seq_GO --objective mc --out_dir output/protein_lm_methods/label_embeddings
step uv run python experiments/run_with_esm2.py experiments/run_label_embeddings.py \
  --datasets seq_GO --objective bce --out_dir output/protein_lm_methods/label_embeddings
echo "=== $(date '+%F %T') REMAINING_DONE" >> "$LOG"
