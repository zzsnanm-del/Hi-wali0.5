#!/bin/bash
set -e
cd "$(dirname "$0")"
systemd-run --user --unit=go2-recognition --working-directory="$PWD" \
    --socket-property=ListenStream=127.0.0.1:8786 "$PWD/run.sh"
