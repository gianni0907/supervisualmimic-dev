#!/usr/bin/env bash
# Run a command in the SVM container (rootless Docker), repo and uv cache mounted.
#   docker/run.sh build                 build the image
#   docker/run.sh uv run svm train ...  run a command (no args: bash)
set -euo pipefail
repo=$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)
image=svm:latest

if [ "${1:-}" = build ]; then
  exec docker build -t "$image" "$repo/docker"
fi

tty=(); [ -t 0 ] && tty=(-it)
mkdir -p "$HOME/.cache/uv"
exec docker run --rm "${tty[@]}" --gpus all --network host --shm-size 8g \
  -v "$repo":/workspace/SuperVisualMimic \
  -v "$HOME/.cache/uv":/root/.cache/uv \
  -e WANDB_API_KEY \
  "$image" "${@:-bash}"
