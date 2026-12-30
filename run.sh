#!/usr/bin/env bash
# run.sh — start the SignFuture server (creates the venv on first run)
#
# The venv uses the system Python with --system-site-packages, so the system's CUDA
# PyTorch (python-pytorch-cuda) is used instead of downloading a second copy.
# Optional: pass a public tunnel URL, e.g.  ./run.sh https://xyz.trycloudflare.com
set -e
cd "$(dirname "$0")"
if [ ! -x .venv/bin/python ]; then
    echo "Creating .venv (first run)…"
    python3 -m venv --system-site-packages .venv
    .venv/bin/pip install -r requirements.txt
fi
exec .venv/bin/python web_bridge.py "$@"
