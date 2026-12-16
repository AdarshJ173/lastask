#!/bin/bash
export DISPLAY=:99 LANG=C.UTF-8
pkill -x xterm; sleep 0.5
xterm -u8 -fullscreen -fa "JetBrains Mono" -fs 26 -bg "#FBF9F5" -fg "#1C1C1C" -cr "#E84C1E" -b 72 -bw 0 +sb \
  -xrm 'XTerm*cursorBlink: false' -xrm 'XTerm*color2: #1E8A4C' -xrm 'XTerm*color1: #C0392B' \
  -T rec -e bash --rcfile /tmp/rec_bashrc -i >/tmp/xterm.log 2>&1 &
sleep 2
W=$(xdotool search --name '^rec$' | head -1); xdotool windowactivate --sync $W; xdotool mousemove 1919 1079
echo $W
