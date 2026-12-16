#!/usr/bin/env bash
# Python environment for the revision-2 runs on a Linux GPU server (no root needed), with the Kaggle versions.
# Do not call it without versions: run env_info.py on Kaggle and copy the SETUP COMMAND it prints, e.g.
#   PY=3.12 TORCH=<x.y.z+cuNNN> TORCHVISION=<x.y.z> TIMM=<x.y.z> ... bash setup_server.sh
set -euo pipefail
: "${PY:?run env_info.py on Kaggle and use the command it prints}" "${TORCH:?missing}" "${TORCHVISION:?missing}" "${TIMM:?missing}"
ENV_DIR="${ENV_DIR:-$HOME/cect_env}"
nvidia-smi >/dev/null || { echo "nvidia-smi does not work: NVIDIA driver problem"; exit 1; }

if ! command -v uv >/dev/null; then       # uv installs the requested Python version without root
    python3 -m venv "$HOME/.uv_boot" || { echo "python3-venv is missing: ask the server admin, or use conda"; exit 1; }
    "$HOME/.uv_boot/bin/pip" install -q uv
    export PATH="$HOME/.uv_boot/bin:$PATH"
fi
[ -d "$ENV_DIR" ] || uv venv --python "$PY" "$ENV_DIR"
export VIRTUAL_ENV="$ENV_DIR"

CU="${TORCH##*+}"
[ "$CU" != "$TORCH" ] || { echo "TORCH must keep its +cuNNN suffix"; exit 1; }
uv pip install "torch==${TORCH%%+*}" "torchvision==${TORCHVISION%%+*}" --index-url "https://download.pytorch.org/whl/$CU"
pin() { if [ -n "${2:-}" ]; then echo "$1==$2"; else echo "$1"; fi; }
uv pip install "$(pin timm "${TIMM:-}")" "$(pin transformers "${TRANSFORMERS:-}")" "$(pin numpy "${NUMPY:-}")" \
    "$(pin scipy "${SCIPY:-}")" "$(pin pandas "${PANDAS:-}")" "$(pin medpy "${MEDPY:-}")" \
    einops fvcore matplotlib
"$ENV_DIR/bin/python" env_info.py
echo "Done. Activate with: source $ENV_DIR/bin/activate"
