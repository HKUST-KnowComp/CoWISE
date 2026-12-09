#!/usr/bin/env bash
set -euo pipefail

ROOT_DIR=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)
PYTHON_BIN=${PYTHON:-python}
cd -- "$ROOT_DIR"

usage() {
    cat <<'EOF'
Usage: bash run.sh COMMAND [ARGS...]

Commands:
  download-model BENCHMARK [BACKBONE]              Download a released CoWISE checkpoint
  download-data benchmark BENCHMARK                Download benchmark simulator assets
  download-data retrieval hotpotqa                 Download local HotpotQA E5 index & Wikipedia corpus
  download-data sft BENCHMARK BACKBONE | sft --all Download cold-start SFT Parquet data
  eval BENCHMARK [BACKBONE] [OPTIONS]              Evaluate a checkpoint (starts vLLM automatically)
  serve BENCHMARK [BACKBONE] [OPTIONS]             Start a persistent local vLLM server
  sft BENCHMARK BACKBONE [OPTIONS]                 Run Stage 1 cold-start SFT
  joint-rl BENCHMARK BACKBONE [OPTIONS]            Run Stage 2 joint reinforcement learning

Benchmarks: alfworld, webshop, scienceworld, hotpotqa
Backbones:  Qwen2.5-7B-Instruct, Qwen3.5-9B (or Qwen/Qwen2.5-7B-Instruct, Qwen/Qwen3.5-9B)

Key eval options (run 'bash run.sh <command> --help' for full command options):
  --mode {joint,agent-only}   Joint rollout with world model (default) or standalone agent-only inference
  --max-revisions K           Max world-model review/revision rounds per step in joint mode
  --model PATH_OR_HF_ID       Custom Hugging Face repo ID or local exported checkpoint directory
  --gpus IDS                  GPU device IDs (e.g., --gpus 0 for eval, --gpus 0,1,2,3 for sft/joint-rl)
EOF
}

case "${1:---help}" in
    -h|--help)
        usage
        exit 0
        ;;
esac

if ! command -v "$PYTHON_BIN" >/dev/null 2>&1; then
    echo "Error: '$PYTHON_BIN' not found. Activate your Conda environment first (conda activate cowise)." >&2
    exit 1
fi

# Configure JAVA_HOME automatically from the active Java runtime when unset
if [[ -z "${JAVA_HOME:-}" ]] && command -v java >/dev/null 2>&1; then
    resolved_java_home=$({ java -XshowSettings:properties -version 2>&1 || true; } | \
        awk -F ' = ' '/^[[:space:]]*java\.home = / {print $2}')
    if [[ -n "$resolved_java_home" ]]; then
        export JAVA_HOME="$resolved_java_home"
    fi
fi

action=$1
shift

case "$action" in
    download-model)
        exec "$PYTHON_BIN" -B -m benchmarks.assets model "$@"
        ;;
    download-data)
        if [[ $# -eq 0 ]]; then set -- --help; fi
        exec "$PYTHON_BIN" -B -m benchmarks.assets "$@"
        ;;
    serve|eval|sft|joint-rl)
        case "$action" in
            serve)    module=evaluation.serving ;;
            eval)     module=evaluation ;;
            sft)      module=sft ;;
            joint-rl) module=joint_rl ;;
        esac
        case "${1:-}" in
            -h|--help)
                exec "$PYTHON_BIN" -B -m "$module" --help
                ;;
            alfworld|webshop|scienceworld|hotpotqa)
                benchmark=$1
                shift
                selection=(--benchmark "$benchmark")
                if [[ -n "${1:-}" && "${1}" != -* ]]; then
                    selection+=(--backbone "$1")
                    shift
                fi
                exec "$PYTHON_BIN" -B -m "$module" "${selection[@]}" "$@"
                ;;
            *)
                echo "Specify a benchmark (alfworld, webshop, scienceworld, hotpotqa) for '$action'." >&2
                echo "Run 'bash run.sh --help' for usage." >&2
                exit 2
                ;;
        esac
        ;;
    *)
        echo "Unknown command '$action'. Run 'bash run.sh --help' for usage." >&2
        exit 2
        ;;
esac
