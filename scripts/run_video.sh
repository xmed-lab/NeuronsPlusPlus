#!/usr/bin/env bash
set -euo pipefail
here="$(cd -- "$(dirname -- "$0")" && pwd)"
exec "${NPP_PYTHON:-python3}" "$here/launch.py" video "$@"
