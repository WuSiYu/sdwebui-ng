#!/usr/bin/env bash
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
cd "${SCRIPT_DIR}"

# Guard against inherited umask 0000 (containers / WSL2 / non-login services) creating 0777 dirs & 0666 files
if [ "$(umask)" = "0000" ]; then
    umask 0022
fi

# On WSL2, ensure host-bridged /usr/lib/wsl/lib/libcuda.so.1 takes precedence over any Linux stub libraries
if [ -e "/dev/dxg" ] && [ -d "/usr/lib/wsl/lib" ]; then
    case ":${LD_LIBRARY_PATH:-}:" in
        *:/usr/lib/wsl/lib:*) ;;
        *) export LD_LIBRARY_PATH="/usr/lib/wsl/lib${LD_LIBRARY_PATH:+:${LD_LIBRARY_PATH}}" ;;
    esac
fi

detect_cuda_wheel_tag() {
    if [ -n "${SDWEBUI_CUDA_TAG:-}" ]; then
        echo "${SDWEBUI_CUDA_TAG}"
        return
    fi
    if command -v nvidia-smi >/dev/null 2>&1; then
        local drv_cuda
        drv_cuda="$(nvidia-smi 2>/dev/null | sed -n 's/.*CUDA Version: \([0-9]\+\.[0-9]\+\).*/\1/p' | head -n1)"
        if [ -n "${drv_cuda}" ]; then
            local major="${drv_cuda%%.*}"
            local minor="${drv_cuda#*.}"
            if [ "${major}" -ge 13 ] || { [ "${major}" -eq 12 ] && [ "${minor}" -ge 8 ]; }; then
                echo "cu128"
                return
            elif [ "${major}" -eq 12 ] && [ "${minor}" -ge 4 ]; then
                echo "cu124"
                return
            elif [ "${major}" -eq 12 ]; then
                echo "cu121"
                return
            fi
        fi
    fi
    echo "cu128"
}

if [ ! -d ".venv" ]; then
    CUDA_TAG="$(detect_cuda_wheel_tag)"
    echo "[sdwebui-ng] First-time setup (detected PyTorch wheel channel: ${CUDA_TAG})..."
    if command -v uv >/dev/null 2>&1; then
        if [ "${CUDA_TAG}" = "cu128" ]; then
            uv sync
        else
            uv venv --python 3.12 .venv
            uv pip install --python .venv/bin/python \
                --extra-index-url "https://download.pytorch.org/whl/${CUDA_TAG}" \
                -e .
        fi
    else
        echo "[sdwebui-ng] 'uv' not found, falling back to python3 -m venv (install uv for 10x faster setup: curl -LsSf https://astral.sh/uv/install.sh | sh)"
        python3 -m venv .venv
        .venv/bin/pip install --upgrade pip
        .venv/bin/pip install --extra-index-url "https://download.pytorch.org/whl/${CUDA_TAG}" -e .
    fi
fi

exec .venv/bin/python -m sdwebui_ng.cli "$@"
