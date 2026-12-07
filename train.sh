#!/bin/sh
set -eu

cd "$(dirname "$0")"
if command -v uv >/dev/null 2>&1; then
    exec uv run --locked python train.py --prepare-game --pairs 48 "$@"
fi
if [ ! -x .venv/bin/python ]; then
    python3.12 -m venv .venv
fi
if ! .venv/bin/python -m pip --version >/dev/null 2>&1; then
    .venv/bin/python -m ensurepip
fi
.venv/bin/python -m pip install --disable-pip-version-check -r requirements.txt
exec .venv/bin/python train.py --prepare-game --pairs 48 "$@"
