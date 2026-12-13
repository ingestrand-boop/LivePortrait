#!/bin/zsh
# Dobbeltklikk for å starte LivePortrait slik at Mac mini (via Thunderbolt) og andre maskiner
# på hjemmenettet kan bruke det i nettleseren. Ikke tilgjengelig fra internett.
export LIVEPORTRAIT_NETTVERK=1
exec "$(dirname "$0")/Start LivePortrait.command"
