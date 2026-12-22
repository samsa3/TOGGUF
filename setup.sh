#!/usr/bin/env bash
# Install everything make_gguf.py needs (Debian/Ubuntu; git already installed).
# Usage: bash setup.sh [workdir]     (use the same workdir for make_gguf.py)
set -euo pipefail

mkdir -p "${1:-gguf_work}"
WORKDIR="$(cd "${1:-gguf_work}" && pwd)"
REPO="$WORKDIR/llama.cpp"
VENV="$REPO/.venv"            # the location make_gguf.py looks for
PYTHON="${PYTHON:-python3}"   # override with: PYTHON=python3.12 bash setup.sh

SUDO=""
if [ "$(id -u)" -ne 0 ]; then SUDO="sudo"; fi

echo "== System packages =="
$SUDO apt-get update
$SUDO apt-get install -y build-essential cmake python3 python3-venv python3-dev

echo "== llama.cpp =="
if [ ! -d "$REPO" ]; then
    git clone --depth 1 https://github.com/ggml-org/llama.cpp.git "$REPO"
fi

echo "== Python environment =="
rm -f "$VENV/.ready"
"$PYTHON" -m venv "$VENV"
"$VENV/bin/python" -m pip install --upgrade pip
"$VENV/bin/python" -m pip install -r "$REPO/requirements.txt" huggingface_hub
touch "$VENV/.ready"          # tells make_gguf.py not to reinstall

echo
echo "Setup complete. Now run:"
echo "  export HF_TOKEN=your_new_token"
echo "  \"$VENV/bin/python\" make_gguf.py --workdir \"$WORKDIR\""