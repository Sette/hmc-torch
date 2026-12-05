#!/usr/bin/env bash
# Roda NO remoto, destacado do SSH (sobrevive a queda): log em output/remote_<nome>.log.
# Uso: bash run_remote.sh <nome> <comando...>   (o marcador REMOTE_DONE <nome> é escrito no fim)
set -uo pipefail
# Sessões Kaggle/Colab via SSH não herdam o ambiente da GPU: libs em /usr/local/nvidia/lib64, nvidia-smi em /opt/bin.
[ -d /usr/local/nvidia/lib64 ] && export LD_LIBRARY_PATH="/usr/local/nvidia/lib64:${LD_LIBRARY_PATH:-}"
[ -d /opt/bin ] && export PATH="/opt/bin:$PATH"
NAME="$1"; shift
cd "${HMC_DIR:-/kaggle/working/hmc-torch}"
export PYTHONPATH=src
LOG="output/remote_${NAME}.log"; mkdir -p output
nohup bash -c "$* >> '$LOG' 2>&1; echo \"REMOTE_DONE $NAME exit=\$?\" >> '$LOG'" >/dev/null 2>&1 &
echo "pid $! log $LOG"
