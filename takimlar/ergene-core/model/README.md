# Model Dosyaları

Bu klasör T3 Gemstone O1 (`TI AM67A`) için derlenmiş `YOLOX-tiny-lite` FOD tespit modelini ve TIDL artifact dosyalarını içerir.

## Dosya Yapısı

- `model.onnx` - Eğitilmiş `YOLOX-tiny-lite` ONNX modeli (`416×416` BGR `uint8`, ~20 MB)
- `model.prototxt` - TIDL Meta-Arch 6 tespit başı tanımı (`confidence_threshold: 0.05`, `nms_threshold: 0.65`)
- `artifacts/` - TI AM67A (`11_00_06_00`, `c7x_firmware_version=11_00_00_00`) için derlenmiş INT8 + 16-bit karma hassasiyet TIDL alt grafik dosyaları (`270/270` düğüm, `1` alt grafik, `0` CPU fallback, ~6.9 MB)
- `siniflar.txt` - 31 FOD sınıf adı (`test-seti/siniflar.txt` ile birebir aynı sıra)

## Teknik Özellikler

- **Giriş formatı:** `416×416` BGR (`uint8 [0, 255]`, sol-üst köşe hizalı letterbox, dolgu `114`)
- **Çıkarım motoru:** `onnxruntime` + `TIDLExecutionProvider` (C7x DSP / MMA hızlandırıcı, `3.21 GMAC`)
- **Sınıf sayısı:** 31 (FOD-A v2.1)
- **Niceleme:** INT8 per-channel PTQ (`quantization_scale_type=4`) + tespit başı çıkışlarında 16-bit karma hassasiyet
- **Doğruluk (300 test görüntüsü):** TIDL INT8 `mAP@0.5 = 0.6229` (`mAP@0.5:0.95 = 0.5176`) | CPU FP32 `degerlendir.sh`: `mAP@0.5 = 0.6242` (`AR@100 = 0.601`)
