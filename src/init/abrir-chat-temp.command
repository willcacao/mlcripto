#!/bin/bash

osascript <<EOF
tell application "System Events"
    -- Abrir tela rápida do ChatGPT App (Ctrl + Tab)
    key code 48 using {control down}
    delay 0.3

    -- Nova aba (Cmd + N)
    keystroke "n" using {command down}
    delay 0.3

    -- Transformar em chat temporário (Shift + Cmd + N)
    keystroke "n" using {command down, shift down}
end tell
EOF