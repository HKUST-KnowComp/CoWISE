#!/usr/bin/env bash
set -euo pipefail

ROOT_DIR=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)
PYTHON_BIN=${PYTHON:-python}

usage() {
    cat <<'EOF'
Usage: bash install.sh [OPTIONS]

Install CoWISE dependencies into the currently active Python / Conda environment.

Options:
  --benchmark NAME   Benchmark environment to install: alfworld | webshop | scienceworld | hotpotqa | all
  --training         Also install SFT and Joint RL training dependencies (VERL + FlashAttention)
  --download-only    Only install lightweight packages (huggingface-hub, requests) for pre-downloading data/models
  -h, --help         Show this message
EOF
}

benchmark=""
training=false
download_only=false

while [[ $# -gt 0 ]]; do
    case "$1" in
        --benchmark)
            benchmark=${2:?Specify alfworld, webshop, scienceworld, hotpotqa, or all}
            shift 2
            ;;
        --training)
            training=true
            shift
            ;;
        --download-only)
            download_only=true
            shift
            ;;
        -h|--help)
            usage
            exit 0
            ;;
        *)
            echo "Unknown option: $1" >&2
            usage >&2
            exit 2
            ;;
    esac
done

if ! command -v "$PYTHON_BIN" >/dev/null 2>&1; then
    echo "Error: '$PYTHON_BIN' not found. Please create and activate a Conda environment first:" >&2
    echo "  conda create -n cowise python=3.12 -y && conda activate cowise" >&2
    exit 1
fi

# Base container images often set PIP_CONSTRAINT=/etc/pip/constraint.txt
# pinning base-image alpha wheels that conflict with isolated Conda/venv environments.
if [[ -n "${CONDA_PREFIX:-}" || -n "${VIRTUAL_ENV:-}" ]]; then
    if [[ "${PIP_CONSTRAINT:-}" == "/etc/pip/constraint.txt" ]]; then
        unset PIP_CONSTRAINT
    fi
    if [[ "${PIP_CONSTRAINTS:-}" == "/etc/pip/constraint.txt" ]]; then
        unset PIP_CONSTRAINTS
    fi
fi

if [[ "$download_only" == true ]]; then
    "$PYTHON_BIN" -m pip install --disable-pip-version-check "huggingface-hub>=1.5,<2.0" "requests>=2.32"
    echo "Download dependencies installed."
    exit 0
fi

case "$benchmark" in
    ""|alfworld|webshop|scienceworld|hotpotqa|all) ;;
    *)
        echo "Unknown benchmark '$benchmark'. Choose alfworld, webshop, scienceworld, hotpotqa, or all." >&2
        exit 2
        ;;
esac

if [[ "$(uname -s):$(uname -m)" != "Linux:x86_64" ]]; then
    echo "Error: Model serving and training require Linux x86_64 with GPUs." >&2
    echo "To only pre-download checkpoints or datasets on this machine, run: bash install.sh --download-only" >&2
    exit 1
fi

conda_install_if_available() {
    if [[ -n "${CONDA_PREFIX:-}" ]] && command -v conda >/dev/null 2>&1; then
        conda install -y --prefix "$CONDA_PREFIX" -c conda-forge "$@"
        return 0
    fi
    return 1
}

# Check native system libraries needed by the Python sandbox and Java-based simulators
if ! "$PYTHON_BIN" -c "
import ctypes, ctypes.util, pathlib, sys
ok = (pathlib.Path(sys.prefix) / 'lib/libseccomp.so.2').is_file()
if not ok:
    try:
        ctypes.CDLL('libseccomp.so.2')
        ok = True
    except OSError:
        ok = bool(ctypes.util.find_library('seccomp'))
raise SystemExit(0 if ok else 1)
"; then
    echo "Installing libseccomp via conda-forge..."
    conda_install_if_available seccomp || {
        echo "Error: libseccomp.so.2 not found. Install libseccomp2 via apt/yum or run inside Conda." >&2
        exit 1
    }
fi

if [[ "$benchmark" == "alfworld" || "$benchmark" == "all" ]]; then
    if ! command -v make >/dev/null 2>&1 \
        || ! command -v cmake >/dev/null 2>&1 \
        || { ! command -v gcc >/dev/null 2>&1 && ! command -v cc >/dev/null 2>&1; } \
        || { ! command -v g++ >/dev/null 2>&1 && ! command -v c++ >/dev/null 2>&1; }; then
        echo "Installing C/C++ build tools (make, cmake, c-compiler, cxx-compiler) via conda-forge for ALFWorld..."
        conda_install_if_available make cmake c-compiler cxx-compiler || {
            echo "Error: make, cmake, gcc, and g++ (build-essential) are required to build ALFWorld dependencies." >&2
            exit 1
        }
    fi
fi

needs_java=false
if [[ "$benchmark" == "webshop" || "$benchmark" == "scienceworld" || "$benchmark" == "all" ]]; then
    needs_java=true
fi
if [[ "$needs_java" == true ]] && ! command -v java >/dev/null 2>&1; then
    echo "Installing OpenJDK 11 via conda-forge..."
    conda_install_if_available "openjdk=11" || {
        echo "Error: Java 11+ is required for WebShop and ScienceWorld. Install openjdk-11-jdk or run inside Conda." >&2
        exit 1
    }
fi

if [[ "$benchmark" == "webshop" || "$benchmark" == "all" || "$training" == true ]] && ! command -v patch >/dev/null 2>&1; then
    conda_install_if_available patch || {
        echo "Error: 'patch' utility is required. Install patch via apt/yum or Conda." >&2
        exit 1
    }
fi

# 1. Core dependencies
pip_packages=(-r "$ROOT_DIR/requirements.txt")

# 2. Benchmark-specific simulator dependencies
add_benchmark_packages() {
    case "$1" in
        alfworld)
            pip_packages+=("alfworld==0.4.2" "textworld==1.7.0")
            ;;
        webshop)
            pip_packages+=(
                "pyserini==0.17.0"
                "gym==0.24.0"
                "clean-text"
                "rank-bm25"
                "beautifulsoup4"
                "flask"
                "rich"
                "rapidfuzz"
                "thefuzz"
                "spacy>=3.8,<3.9"
            )
            ;;
        scienceworld)
            pip_packages+=("scienceworld==1.1.3")
            ;;
        hotpotqa)
            pip_packages+=("faiss-cpu" "datasets" "fastapi" "uvicorn")
            ;;
    esac
}

if [[ "$benchmark" == "all" ]]; then
    for b in alfworld webshop scienceworld hotpotqa; do
        add_benchmark_packages "$b"
    done
elif [[ -n "$benchmark" ]]; then
    add_benchmark_packages "$benchmark"
fi

# 3. Training dependencies (shared by Stage 1 SFT & Stage 2 Joint RL)
if [[ "$training" == true ]]; then
    py_ver=$("$PYTHON_BIN" -c "import sys; print(f'{sys.version_info.major}.{sys.version_info.minor}')")
    if [[ "$py_ver" != "3.12" ]]; then
        echo "Error: --training uses prebuilt FlashAttention wheels for Python 3.12 (found Python $py_ver)." >&2
        echo "Please create your environment with: conda create -n cowise python=3.12 -y" >&2
        exit 1
    fi
    if ! command -v git >/dev/null 2>&1; then
        conda_install_if_available git || {
            echo "Error: 'git' is required to install VERL dependencies. Install git via apt/yum or Conda." >&2
            exit 1
        }
    fi
    pip_packages+=(
        "flash-attn @ https://github.com/verl-project/verl-wheelhouse/releases/download/flash-attention-v2.8.3-py3.12-torch2.11.0/flash_attn-2.8.3-cp312-cp312-linux_x86_64.whl"
        "verl[fsdp] @ https://github.com/verl-project/verl/archive/23af6a7a2e8d6efeeb2adbe5d1689c7a24f503a3.tar.gz"
    )
fi

"$PYTHON_BIN" -m pip install --disable-pip-version-check --prefer-binary "${pip_packages[@]}"

if [[ "$benchmark" == "webshop" || "$benchmark" == "all" ]]; then
    "$PYTHON_BIN" -m pip install --disable-pip-version-check --no-deps \
        "https://github.com/explosion/spacy-models/releases/download/en_core_web_sm-3.8.0/en_core_web_sm-3.8.0-py3-none-any.whl"
fi

PYTHONPATH="$ROOT_DIR" "$PYTHON_BIN" -B -c "from rollout.sandbox import preflight; preflight()"
if [[ "$training" == true ]]; then
    verl_dir=$("$PYTHON_BIN" -B -c "import importlib.util, pathlib; print(pathlib.Path(importlib.util.find_spec('verl').origin).parent)")
    verl_patch="$ROOT_DIR/joint_rl/verl_23af6a7a.patch"
    if ! patch --dry-run -R -s -f -p1 -d "$verl_dir" -i "$verl_patch" >/dev/null 2>&1; then
        patch --batch -p1 -d "$verl_dir" -i "$verl_patch"
    fi
    if [[ -z "${TRITON_LIBCUDA_PATH:-}" ]]; then
        for driver_dir in /usr/local/nvidia/lib64 /usr/local/cuda/compat/lib; do
            if [[ -e "$driver_dir/libcuda.so.1" ]]; then
                export TRITON_LIBCUDA_PATH="$driver_dir"
                break
            fi
        done
    fi
    PYTHONPATH="$ROOT_DIR" "$PYTHON_BIN" -B -c "from joint_rl.plugin import install; install()"
fi

echo "CoWISE environment setup complete ($("$PYTHON_BIN" -c 'import sys; print(sys.executable)'))."
