#!/usr/bin/env sh
# Starts AniSub; makes sure the Python packages are there (checked on every start, quick when nothing is missing).
cd "$(dirname "$0")"
[ -d .venv ] || python3 -m venv .venv || exit 1
.venv/bin/pip install -q -r requirements.txt || exit 1
[ -z "$ANISUB_NO_GPU_INSTALL" ] && command -v nvidia-smi >/dev/null 2>&1 && .venv/bin/pip install -r requirements-gpu.txt
exec .venv/bin/python -m anisub.server "$@"
