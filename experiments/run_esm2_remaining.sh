#!/usr/bin/env bash
# Passos da Fase 3 (spec 30) que falharam ou foram interrompidos no seq_GO.
# Retomável: reexecute o script depois de uma queda; os JSONs prontos são pulados e
# run_label_embeddings.py continua do <dataset>.json.partial.
# Ordem (2026-11-30): label_ae@1 -> label-embeddings mc -> teste de homologia (spec 29) -> bce.
# O bce só roda com o resultado do teste de homologia ou com FORCE_BCE=1.
set -u
cd "$(dirname "$0")/.."
export PYTHONPATH=src
LOG=output/protein_lm_remaining.log
HOMOLOGY_DONE=output/homology/phaseA_summary.json
step() {
  echo "=== $(date '+%F %T') $*" >> "$LOG"
  "$@" >> "$LOG" 2>&1 || echo "!!! failed: $*" >> "$LOG"
}
step uv run python experiments/run_with_esm2.py experiments/run_autoencoder.py --stage final \
  --variant label_ae@1 --datasets seq_GO --out_dir output/protein_lm_methods/autoencoder
step uv run python experiments/run_with_esm2.py experiments/run_label_embeddings.py \
  --datasets seq_GO --objective mc --out_dir output/protein_lm_methods/label_embeddings
if [ -f experiments/run_homology_check.py ]; then
  step uv run python experiments/run_homology_check.py --datasets seq_FUN,seq_GO
fi
if [ -f "$HOMOLOGY_DONE" ] || [ "${FORCE_BCE:-0}" = 1 ]; then
  BCE_JSON=output/protein_lm_methods/label_embeddings/bce/seq_GO.json
  if [ -f "$BCE_JSON" ] && grep -q '"placeholder": true' "$BCE_JSON"; then rm -f "$BCE_JSON"; fi
  step uv run python experiments/run_with_esm2.py experiments/run_label_embeddings.py \
    --datasets seq_GO --objective bce --out_dir output/protein_lm_methods/label_embeddings
else
  echo "=== $(date '+%F %T') bce adiado: falta $HOMOLOGY_DONE (ou FORCE_BCE=1)" >> "$LOG"
fi
echo "=== $(date '+%F %T') REMAINING_DONE" >> "$LOG"
