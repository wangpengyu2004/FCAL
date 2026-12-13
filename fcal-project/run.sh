#!/usr/bin/env bash
set -euo pipefail
root="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
workspace="$(cd -- "$root/.." && pwd)"
environment="${FCAL_CONDA_ENV:-fcal}"
backend="${FCAL_TORCH_BACKEND:-cu128}"
case "$backend" in
    cu126|cu128|cu129) ;;
    *) echo "FCAL 的 PyTorch 2.8.0 需要 CUDA wheel：cu126、cu128 或 cu129。" >&2; exit 1 ;;
esac
export CONDA_PKGS_DIRS="$workspace/.conda-pkgs"
export PIP_CACHE_DIR="$workspace/.fcal-cache/pip"
export HF_HOME="$workspace/.fcal-cache/hf"
export TOKENIZERS_PARALLELISM=false
export PYTHONNOUSERSITE=1
export PYTHONPATH="$root"
if ! conda list -n "$environment" --json >/dev/null 2>&1; then
    conda create -y -n "$environment" --override-channels -c conda-forge python=3.11 pip
fi
python_in_env=(conda run --no-capture-output -n "$environment" python)
if [[ "${1:-}" == "--help" || "${1:-}" == "-h" ]]; then
    exec "${python_in_env[@]}" -m fcal "$@"
fi
if ! "${python_in_env[@]}" -c '
import sys
import torch
cuda = torch.version.cuda
requested = sys.argv[1]
sys.exit(not (cuda and (not requested or "cu" + cuda.replace(".", "") == requested)))
' "${FCAL_TORCH_BACKEND:-}" 2>/dev/null; then
    "${python_in_env[@]}" -m fcal.cuda
    "${python_in_env[@]}" -m pip install "torch==2.8.0+$backend" --index-url "https://download.pytorch.org/whl/$backend"
fi
if ! "${python_in_env[@]}" -c 'from transformers import Qwen2ForCausalLM; import safetensors' 2>/dev/null; then
    "${python_in_env[@]}" -m pip install -r "$root/requirements.txt"
fi
exec "${python_in_env[@]}" -u -m fcal "$@"
