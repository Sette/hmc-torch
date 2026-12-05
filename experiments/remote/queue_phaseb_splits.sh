#!/usr/bin/env bash
# Roda NO remoto: espera os jobs do hmcnf_sr_gae terminarem e repete a fase B da homologia (spec 29)
# com outros sorteios de clusters (split_seed 1 e 2), um por GPU, só no seq_FUN. Mede a variância do split.
set -uo pipefail
cd "${HMC_DIR:-/kaggle/working/hmc-torch}"
[ -d /usr/local/nvidia/lib64 ] && export LD_LIBRARY_PATH="/usr/local/nvidia/lib64:${LD_LIBRARY_PATH:-}"
export PATH="/opt/bin:$HOME/.local/bin:$PATH" PYTHONPATH=src
JOBS=(go_s0 go_s42 go_s123 fun_all)
while true; do
  n=0; for j in "${JOBS[@]}"; do grep -q "^REMOTE_DONE" "output/remote_$j.log" 2>/dev/null && n=$((n+1)); done
  [ "$n" -eq "${#JOBS[@]}" ] && break; sleep 60
done
echo "hmcnf_sr_gae terminou; começando os splits extras"
for ss in 1 2; do
  CUDA_VISIBLE_DEVICES=$((ss-1)) uv run python experiments/run_homology_split.py --datasets seq_FUN --ids 0.3,0.5 \
    --split_seed "$ss" --out_dir "output/homology/phaseB_split$ss" > "output/phaseb_split$ss.log" 2>&1 &
done
wait
echo "splits extras prontos"
