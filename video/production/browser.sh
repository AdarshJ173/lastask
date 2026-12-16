#!/bin/bash
# usage: browser.sh URL ZOOMSTEPS WHEEL(+down/-up)
export DISPLAY=:99 QTWEBENGINE_DISABLE_SANDBOX=1 QTWEBENGINE_CHROMIUM_FLAGS="--no-sandbox --force-device-scale-factor=1.25 --hide-scrollbars"
pkill -x falkon; sleep 1
falkon --no-extensions -i "$1" >/tmp/falkon.log 2>&1 &
sleep 7
W=$(xdotool search --onlyvisible --class falkon | tail -1)
xdotool windowactivate --sync $W
for i in $(seq 1 ${2:-0}); do xdotool key ctrl+plus; sleep 0.4; done
xdotool key F11; sleep 2
xdotool mousemove 40 700
n=${3:-0}; b=5; if [ $n -lt 0 ]; then n=$((-n)); b=4; fi
for i in $(seq 1 $n); do xdotool click $b; sleep 0.15; done
sleep 1.5
