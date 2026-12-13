#!/bin/zsh
# Dobbeltklikk: LivePortrait regner Jennifer live mens hun snakker (styrt av stemmen), slik den
# vil fungere som avatarvalg i Jennifer-appen. LivePortrait bruker ca. 15–25 s på å starte.
cd "$(dirname "$0")" || exit 1
PY=.venv/bin/python
# The Jennifer app's Python (local path, kept out of git): avatar_modus/app_python.txt
APP_PY=$(cat avatar_modus/app_python.txt 2>/dev/null)
[ -x "$APP_PY" ] && AVATAR_PY="$APP_PY" || AVATAR_PY="$PY"
echo "Starter live-avataren ... LivePortrait lastes (ca. 20 s), så snakker Jennifer to ganger."
"$PY" avatar_modus/test_avatar.py --vindu --avatar liveportrait-live --python "$AVATAR_PY"
echo
read -k 1 "?Ferdig. Trykk en tast for å lukke."
