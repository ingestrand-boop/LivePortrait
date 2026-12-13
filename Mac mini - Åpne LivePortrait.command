#!/bin/zsh
# Kopier denne filen til Mac mini og dobbeltklikk på den der.
# Den åpner LivePortrait som kjører på MacBooken (start den først med
# «Start LivePortrait for Mac mini og nettverk» på MacBooken).
PORT=8890
for ADR in "http://10.77.77.1:$PORT" "http://FAB-streamingmac-5.local:$PORT"; do
  if curl -s -m 3 -o /dev/null "$ADR"; then
    echo "Åpner $ADR"
    open "$ADR"
    exit 0
  fi
done
echo "Fant ikke LivePortrait på MacBooken."
echo "Start «Start LivePortrait for Mac mini og nettverk» på MacBooken først, vent et halvt minutt og prøv igjen."
read -k 1 "?Trykk en tast for å lukke."
