#!/usr/bin/env bash
# Run a notebook on Kaggle (GPU T4 x2).
#
#   kaggle/push.sh code              upload src/ and the validation ids as a private dataset
#   kaggle/push.sh run <notebook> [kernel ...]
#                                    push notebooks/<notebook>.ipynb and start it;
#                                    outputs of the listed notebooks (e.g. 02_teacher) become inputs
#
# Requires the Kaggle CLI with an API token.
set -euo pipefail

ROOT="$(cd "$(dirname "$0")/.." && pwd)"
USER_NAME="$(kaggle config view | awk '/username/ {print $3}')"
DATASET="$USER_NAME/hw4-src"
COMPETITION="ukrainian-school-math-slm-hw4-ucu-ai-2026"
BUILD="$(mktemp -d)"
trap 'rm -rf "$BUILD"' EXIT

push_code() {
    cp "$ROOT"/src/*.py "$ROOT/splits/val_ids.csv" "$BUILD"/
    # Model outputs of earlier runs (outputs/cache/<notebook>/*.jsonl), so a rerun skips them
    local f
    for f in "$ROOT"/outputs/cache/*/*.jsonl; do
        if [ -e "$f" ]; then cp "$f" "$BUILD/cache__$(basename "$(dirname "$f")")__$(basename "$f")"; fi
    done
    cat > "$BUILD/dataset-metadata.json" <<EOF
{"title": "hw4-src", "id": "$DATASET", "licenses": [{"name": "CC0-1.0"}]}
EOF
    if kaggle datasets status "$DATASET" >/dev/null 2>&1; then
        kaggle datasets version -p "$BUILD" -m "update code $(date +%F_%H%M)"
    else
        kaggle datasets create -p "$BUILD"
    fi
    echo "waiting for the dataset to be ready..."
    until [ "$(kaggle datasets status "$DATASET" 2>/dev/null)" = "ready" ]; do sleep 10; done
    echo "dataset $DATASET ready"
}

push_notebook() {
    local name="$1"; shift
    local sources="" k
    for k in "$@"; do sources="$sources\"$USER_NAME/hw4-${k//_/-}\","; done
    sources="${sources%,}"
    cp "$ROOT/notebooks/$name.ipynb" "$BUILD/"
    cat > "$BUILD/kernel-metadata.json" <<EOF
{
  "id": "$USER_NAME/hw4-${name//_/-}",
  "title": "hw4 ${name//_/ }",
  "code_file": "$name.ipynb",
  "language": "python",
  "kernel_type": "notebook",
  "is_private": "true",
  "enable_gpu": "true",
  "enable_internet": "true",
  "dataset_sources": ["$DATASET"],
  "competition_sources": ["$COMPETITION"],
  "kernel_sources": [$sources],
  "model_sources": []
}
EOF
    kaggle kernels push -p "$BUILD" --accelerator NvidiaTeslaT4
}

case "${1:-}" in
    code) push_code ;;
    run)  shift; push_notebook "${1:?notebook name, e.g. 01_prompting}" "${@:2}" ;;
    *)    echo "usage: $0 code | run <notebook>"; exit 1 ;;
esac
