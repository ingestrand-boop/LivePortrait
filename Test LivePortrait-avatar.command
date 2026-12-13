#!/bin/zsh
# Dobbeltklikk: viser LivePortrait-avataren i et vindu og lar Jennifer si en replikk (med Macens stemme),
# på samme måte som Jennifer-appen styrer den. Lukk vinduet eller vent til den er ferdig.
cd "$(dirname "$0")" || exit 1
PY=.venv/bin/python
# The Jennifer app's Python (local path, kept out of git): avatar_modus/app_python.txt
APP_PY=$(cat avatar_modus/app_python.txt 2>/dev/null)
[ -x "$APP_PY" ] && AVATAR_PY="$APP_PY" || AVATAR_PY="$PY"
echo "Starter avataren ... Jennifer snakker om noen sekunder."
"$PY" avatar_modus/test_avatar.py --vindu --python "$AVATAR_PY"
echo
read -k 1 "?Ferdig. Trykk en tast for å lukke."
