#!/bin/zsh
# Dobbeltklikk: Jennifer følger ansiktet ditt via webkameraet, live.
# I vinduet: se rett fram med nøytralt ansikt først.  r = kalibrer på nytt,  q = avslutt.
# Første gang spør macOS om Terminal får bruke kameraet: svar «Tillat», og start på nytt.

cd "$(dirname "$0")" || exit 1
export PYTORCH_ENABLE_MPS_FALLBACK=1
BILDE="jennifer/jennifer.jpg"
[ -f "$BILDE" ] || BILDE="assets/examples/source/s9.jpg"

FLAGG=()
[ -d pretrained_weights/coreml/warping_module_fp32.mlpackage ] && FLAGG=(--flag_use_coreml --coreml_warping_precision fp32 --coreml_compute_units CPU_AND_GPU)

echo "Starter Jennifer live ... vinduet kommer om et halvt minutt."
echo "Se rett fram med nøytralt ansikt.  r = kalibrer på nytt,  q = avslutt."
echo
.venv/bin/python live_webcam.py -s "$BILDE" "${FLAGG[@]}"
echo
read -k 1 "?Ferdig. Trykk en tast for å lukke."
