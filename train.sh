#!/bin/sh
set -eu

cd "$(dirname "$0")"
open_panel=1
for arg in "$@"; do
    case $arg in
        --preset|--preset=*|--benchmark|--benchmark=*|--curriculum|--resume|--resume=*|--eval-only|--eval-only=*|--init|--init=*|--demo|--demo=*|--iterations|--iterations=*|--matches|--matches=*|--players|--players=*|--hide-items|--pairs|--pairs=*|--pairs-per-job|--pairs-per-job=*)
            open_panel=0
            break
            ;;
    esac
done
if [ "$open_panel" -eq 1 ]; then
    set -- --choose "$@"
fi
if command -v uv >/dev/null 2>&1; then
    exec uv run --locked python -m tankdriver.tasks.train --prepare-game "$@"
fi
if [ ! -x .venv/bin/python ]; then
    python3.12 -m venv .venv
fi
if ! .venv/bin/python -m pip --version >/dev/null 2>&1; then
    .venv/bin/python -m ensurepip
fi
.venv/bin/python -m pip install --disable-pip-version-check -r requirements.txt
exec .venv/bin/python -m tankdriver.tasks.train --prepare-game "$@"
