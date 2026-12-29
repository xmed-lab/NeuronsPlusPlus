#!/usr/bin/env bash
set -euo pipefail
here="$(cd -- "$(dirname -- "$0")" && pwd)"
if [[ $# -eq 0 || "$1" == -* ]]; then
    exec "$here/scripts/run_video.sh" "$@"
fi
exp="$1"
shift
exec "$here/scripts/run_video.sh" --exp "$exp" "$@"
