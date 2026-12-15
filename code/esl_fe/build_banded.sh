#!/bin/sh
# Reproduce the optional local C-kernel build. No packages are installed.
# Example: PYTHON=python sh build_banded.sh
set -eu
script_dir=$(CDPATH= cd -- "$(dirname -- "$0")" && pwd)
"${PYTHON:-python3}" - "$script_dir" <<'PY'
from pathlib import Path
import sys
sys.path.insert(0, str(Path(sys.argv[1]).resolve().parents[1]))
from code.esl_fe.preconditioners import _load_native_kernel
kernel, library, error = _load_native_kernel()
if kernel is None:
    raise SystemExit('Native banded kernel unavailable: '+error)
print(library)
PY
