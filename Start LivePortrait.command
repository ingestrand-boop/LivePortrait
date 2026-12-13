#!/bin/zsh
# Dobbeltklikk for å starte LivePortrait i nettleseren (bare på denne maskinen).
# Lukk Terminal-vinduet (eller trykk Ctrl+C) for å stoppe.

cd "$(dirname "$0")" || exit 1
export PATH="$PWD/tools/ffmpeg:$PATH"
export PYTORCH_ENABLE_MPS_FALLBACK=1

if [ ! -x .venv/bin/python ]; then
  echo "Fant ikke Python-miljøet (.venv). Se OPPSETT_MAC.md."
  read -k 1 "?Trykk en tast for å lukke."
  exit 1
fi

COREML_FLAGS=()
if [ -d pretrained_weights/coreml/warping_module_fp32.mlpackage ]; then
  COREML_FLAGS=(--flag_use_coreml --coreml_warping_precision fp32 --coreml_compute_units CPU_AND_GPU)
fi

PORT=8890
SERVER=127.0.0.1
echo "Starter LivePortrait ... nettleseren åpnes av seg selv når den er klar (tar et halvt minutt)."
if [ "$LIVEPORTRAIT_NETTVERK" = "1" ]; then
  SERVER=0.0.0.0
  echo
  echo "Åpent for Mac mini og hjemmenettet. Åpne en av disse adressene på den andre maskinen:"
  echo "  Via Thunderbolt:  http://10.77.77.1:$PORT"
  echo "  Via nettverket:   http://$(scutil --get LocalHostName).local:$PORT"
fi
echo
echo "Lukk dette vinduet for å stoppe."
echo

# Åpne nettleseren når serveren svarer
( for i in {1..120}; do
    if curl -s -o /dev/null "http://127.0.0.1:$PORT"; then open "http://127.0.0.1:$PORT"; break; fi
    sleep 1
  done ) &

.venv/bin/python app.py --server_port $PORT --server_name $SERVER "${COREML_FLAGS[@]}"
