#!/usr/bin/env bash
# Espera um serviço systemd --user terminar e avisa no Telegram (texto puro, via /notify).
# Uso: notify_when_done.sh <serviço> <log> <marcador-de-sucesso>
set -u
unit=$1 log=$2 marker=$3
while systemctl --user is-active --quiet "$unit"; do sleep 120; done
fails=$(grep -c "^!!! failed" "$log")
done_=$(grep -c "$marker" "$log")
python3 - "$fails" "$done_" "$unit" "$log" <<'PY'
import json, sys, urllib.request
fails, done, unit, log = sys.argv[1:5]
ok = done != "0" and fails == "0"
head = "✅" if ok else "⚠️"
state = "concluída" if ok else f"terminou com {fails} falha(s) ou foi interrompida"
text = f"{head} ESM-2: fila {unit}\nEstado: {state}\nPassos: ver o log; o bce do seq_GO fica adiado até o teste de homologia\nResultados: output/protein_lm_methods/\nLog: {log}"
req = urllib.request.Request("http://127.0.0.1:8765/notify", data=json.dumps({"text": text}).encode(),
                             headers={"Content-Type": "application/json"})
urllib.request.urlopen(req, timeout=15)
PY
