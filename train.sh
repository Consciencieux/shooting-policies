#!/bin/sh
set -eu

cd "$(dirname "$0")"
if [ "$#" -eq 0 ]; then
    set -- --choose
fi
if command -v uv >/dev/null 2>&1; then
    exec uv run --locked python -m tankdriver.tasks.train "$@"
fi
if [ ! -x .venv/bin/python ]; then
    python3.12 -m venv .venv
fi
if ! .venv/bin/python -m pip --version >/dev/null 2>&1; then
    .venv/bin/python -m ensurepip
fi
.venv/bin/python -m pip install --disable-pip-version-check -r requirements.txt
exec .venv/bin/python -m tankdriver.tasks.train "$@"
