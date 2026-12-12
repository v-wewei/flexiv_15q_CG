#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")"
build_dir=$(mktemp -d)
trap 'rm -rf -- "$build_dir"' EXIT
release=cumotion-2.0.0-cuda13.2-x86_64
wheel=cumotion-2.0.0-cp312-cp312-linux_x86_64.whl
archive="${1:-$build_dir/$release.tar.gz}"
if [[ $# -eq 0 ]]; then
    curl --fail --silent --show-error --location --retry 3 \
        "https://github.com/nvidia-isaac/cumotion/releases/download/v2.0.0/$release.tar.gz?download=$(date +%s)" \
        --output "$archive"
fi
tar -xOzf "$archive" "$release/python_wheels/$wheel" > "$build_dir/$wheel"
docker build --network host -f Dockerfile.cumotion -t flexiv-cumotion:2.0.0 "$build_dir"
docker run --rm --gpus all --network none --entrypoint /opt/cumotion/bin/python flexiv-cumotion:2.0.0 \
    -c 'import cumotion; print("cuMotion PathPlanner available:", hasattr(cumotion, "PathPlanner"))'
