#!/usr/bin/env bash
set -euo pipefail

TAKIM_DIZINI="$(cd "$(dirname "$0")" && pwd)"
MODEL_DIR="${TAKIM_DIZINI}/model"

echo "[ergene-core] Kurulum ve model butunluk dogrulamasi (cevrimdisi)..."

if [ -f "${MODEL_DIR}/SHA256SUMS" ]; then
    (cd "${MODEL_DIR}" && sha256sum -c SHA256SUMS)
else
    echo "[ergene-core] Uyari: model/SHA256SUMS bulunamadi." >&2
fi

if [ -f /opt/t3-edgeai-env ]; then
    # shellcheck disable=SC1091
    source /opt/t3-edgeai-env >/dev/null 2>&1 || true
fi

python3 - <<'PY'
try:
    import onnxruntime as ort
    provs = ort.get_available_providers()
    print("[ergene-core] onnxruntime providers:", provs)
    if "TIDLExecutionProvider" in provs:
        print("[ergene-core] TIDLExecutionProvider (AM67A C7x+MMA) hazir.")
    else:
        print("[ergene-core] Bilgi: TIDLExecutionProvider yok; CPU modunda calisabilir.")
except Exception as exc:
    print(f"[ergene-core] Uyari: onnxruntime kontrolu yapilamadi: {exc}")
PY

echo "[ergene-core] Kurulum dogrulamasi tamamlandi."
