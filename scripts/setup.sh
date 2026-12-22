#!/bin/sh
# Workspace setup: link the shared .env and install dependencies.
set -eu
cd "$(dirname "$0")/.."

root="${CONDUCTOR_ROOT_PATH:-}"
if [ -n "$root" ] && [ -f "$root/.env" ] && [ ! -e .env ]; then
    ln -s "$root/.env" .env
fi

# An Intel build of uv on Apple Silicon picks Intel Python, for which no current
# torch wheel exists. Ask for a native interpreter explicitly.
if [ "$(sysctl -n hw.optional.arm64 2>/dev/null || echo 0)" = 1 ]; then
    export UV_PYTHON=cpython-3.12-macos-aarch64-none
fi
uv sync --all-extras
