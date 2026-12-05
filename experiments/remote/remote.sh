#!/usr/bin/env bash
# Roda NO LOCAL: push / run / status / pull de/para um host SSH (default: Host "kaggle" do ~/.ssh/config).
# Nunca grava token do zrok: abra o túnel antes (zrok access private <token>).
#   REMOTE=kaggle experiments/remote/remote.sh push
#   experiments/remote/remote.sh run bce123 uv run python experiments/run_with_esm2.py ...
set -euo pipefail
cd "$(dirname "$0")/../.."
HOST="${REMOTE:-kaggle}"; RDIR="${HMC_DIR:-/kaggle/working/hmc-torch}"
SSH=(ssh -o ConnectTimeout=20 "$HOST")
case "${1:-}" in
  push)    experiments/remote/pack.sh /tmp/hmc_remote_bundle.tar.gz
           rsync -e "ssh" --partial --progress /tmp/hmc_remote_bundle.tar.gz "$HOST:/tmp/"
           "${SSH[@]}" "mkdir -p $RDIR && tar xzf /tmp/hmc_remote_bundle.tar.gz -C $RDIR && echo extraido" ;;
  bootstrap) "${SSH[@]}" "bash $RDIR/experiments/remote/bootstrap_remote.sh $RDIR" ;;
  run)     shift; N="$1"; shift
           "${SSH[@]}" "HMC_DIR=$RDIR bash $RDIR/experiments/remote/run_remote.sh $N $*" ;;
  status)  "${SSH[@]}" "export PATH=/opt/bin:\$PATH LD_LIBRARY_PATH=/usr/local/nvidia/lib64; cd $RDIR; nvidia-smi --query-gpu=utilization.gpu,memory.used --format=csv,noheader; \
             tail -n ${2:-5} output/remote_*.log | cut -c1-200; ls -la output/protein_lm_methods/*/*/ 2>/dev/null | tail -8" ;;
  pull)    mkdir -p output/remote
           rsync -e "ssh" -av "$HOST:$RDIR/output/protein_lm_methods/" output/remote/protein_lm_methods/
           rsync -e "ssh" -av "$HOST:$RDIR/output/remote_*.log" output/remote/ 2>/dev/null || true ;;
  *) echo "uso: remote.sh {push|bootstrap|run <nome> <cmd...>|status [n]|pull}" >&2; exit 2 ;;
esac
