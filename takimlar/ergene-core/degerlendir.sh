#!/usr/bin/env bash
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
TAKIM_DIZINI="${TAKIM_DIZINI:-$SCRIPT_DIR}"
TEST_SETI="${TEST_SETI:-$TAKIM_DIZINI/test-seti}"
CIKTI_DIZINI="${CIKTI_DIZINI:-$TAKIM_DIZINI/.local-cikti}"
PYTHON_BIN="${PYTHON_BIN:-python3}"

mkdir -p "$CIKTI_DIZINI"

MODEL_PATH="${ERGENE_MODEL_PATH:-$TAKIM_DIZINI/model/yolox_nano_fod.tflite}"
CLASSES_PATH="${ERGENE_CLASSES_PATH:-$TAKIM_DIZINI/model/classes.txt}"
ARTIFACTS_DIR="${ERGENE_ARTIFACTS_DIR:-$TAKIM_DIZINI/model/artifacts}"
CONF_TH="${ERGENE_CONF:-0.25}"

CMD=(
    "$PYTHON_BIN"
    "$TAKIM_DIZINI/src/infer.py"
    --model "$MODEL_PATH"
    --test-seti "$TEST_SETI"
    --sonuc "$CIKTI_DIZINI/sonuc.json"
    --classes "$CLASSES_PATH"
    --conf "$CONF_TH"
)

if [ -d "$ARTIFACTS_DIR" ]; then
    CMD+=(--artifacts "$ARTIFACTS_DIR")
fi

exec "${CMD[@]}"
