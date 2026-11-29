#!/usr/bin/env bash
set -euo pipefail

# TFLite + TIDL delegate ile çıkarım yapar, sonuc.json yazar

python3 src/infer.py \
    --model model/yolox_nano_lite.tflite \
    --test-seti "$TEST_SETI" \
    --sonuc "$CIKTI_DIZINI/sonuc.json" \
    --classes model/siniflar.txt