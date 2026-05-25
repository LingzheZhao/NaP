#!/usr/bin/env bash
# Download NaP-Control RL checkpoints and UniPhys root_with_dof weights from Hugging Face.
set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
cd "$ROOT"

if ! python -c "import huggingface_hub" 2>/dev/null; then
  echo "Installing huggingface_hub ..."
  pip install -q huggingface_hub
fi

python download_checkpoints.py "$@"
