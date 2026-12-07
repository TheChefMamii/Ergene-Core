#!/usr/bin/env bash
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
TAKIM_DIZINI="${TAKIM_DIZINI:-$SCRIPT_DIR}"
TEST_SETI="${TEST_SETI:-$TAKIM_DIZINI/test-seti}"
CIKTI_DIZINI="${CIKTI_DIZINI:-/tmp/ergene-core-cikti}"

mkdir -p "$CIKTI_DIZINI"

python3 "$TAKIM_DIZINI/src/infer.py" \
    --model "$TAKIM_DIZINI/model/model.onnx" \
    --artifacts "$TAKIM_DIZINI/model/artifacts" \
    --test-seti "$TEST_SETI" \
    --sonuc "$CIKTI_DIZINI/sonuc.json" \
    --classes "$TAKIM_DIZINI/model/siniflar.txt"
