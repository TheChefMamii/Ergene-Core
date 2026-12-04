#!/usr/bin/env bash
set -euo pipefail

PYTHON_BIN="${PYTHON_BIN:-python3}"

"$PYTHON_BIN" - <<'PY'
import os, sys
print(f"[ergene-core] Python: {sys.version.split()[0]}")
for mod in ("numpy", "cv2", "tflite_runtime", "pycocotools"):
    try:
        m = __import__(mod)
        print(f"[ergene-core] {mod}: {getattr(m, '__version__', 'hazir')}")
    except ImportError:
        print(f"[ergene-core] UYARI: {mod} yuklu degil")

delegate = "/usr/lib/libtidl_tfl_delegate.so"
print(f"[ergene-core] TIDL delegate: {'MEVCUT' if os.path.exists(delegate) else 'YOK'}")
PY
