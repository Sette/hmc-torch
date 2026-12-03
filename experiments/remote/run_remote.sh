#!/usr/bin/env bash
# Roda NO remoto, destacado do SSH (sobrevive a queda): log em output/remote_<nome>.log.
# Uso: bash run_remote.sh <nome> <comando...>   (o marcador REMOTE_DONE <nome> é escrito no fim)
set -uo pipefail
NAME="$1"; shift
cd "${HMC_DIR:-/kaggle/working/hmc-torch}"
export PYTHONPATH=src
LOG="output/remote_${NAME}.log"; mkdir -p output
nohup bash -c "$* >> '$LOG' 2>&1; echo \"REMOTE_DONE $NAME exit=\$?\" >> '$LOG'" >/dev/null 2>&1 &
echo "pid $! log $LOG"
