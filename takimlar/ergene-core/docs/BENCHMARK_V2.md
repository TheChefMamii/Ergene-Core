# Ergene-Core — Faz 2 (`exp/model-v2`) Deney 1 Raporu

> **Dal:** `exp/model-v2` (izole deney dalı; `dev-opt` ve `main` korunmuştur)  
> **Derleyici / Hedef:** `edgeai-tidl-tools 11_00_06_00`, `AM67A` (`c7x_firmware_version=11_00_00_00`), ağ ikili başlığı `0x20250429`  
> **Veri Hijyeni:** Kalibrasyon yalnızca `training/leakfree_split.json -> calib_ids` (64 görüntü) üzerinden yapılmıştır; `test-seti/` (300 görüntü) eğitim ve kalibrasyonda hiç kullanılmamıştır (`disjoint = True`).

---

## 1. Deney 1: `model.prototxt` `confidence_threshold` Taraması (Sıfır Ağırlık Değişimi)

`degerlendir.sh` ve `infer.py` benchmark akışı COCO PR eğrisi için `--conf 0.01` çalıştırırken mevcut `model.prototxt` başlığındaki `confidence_threshold: 0.05` ayarı `0.01–0.05` aralığındaki kutuları C7x `TIDL_DetectionOutputLayer` içinde erken kesmekteydi. Aynı `model.onnx` ağırlıkları, aynı 64 kalibrasyon görüntüsü ve aynı `edgeai-tidl-tools 11_00_06_00` AM67A emülatörü üzerinde üç eşik yan yana test edildi:

| Aday | `prototxt conf` | `mAP@0.5` | `mAP@0.5:0.95` | `AR@100` | Toplam Kutu (`300` gör.) | Canlı `conf>=0.30` (`P / R / FP·img`) | Canlı `conf>=0.40` (`P / R / FP·img`) |
|---|---|---|---|---|---|---|---|
| **`base_0.05`** (temel) | `0.05` | `0.6163` | `0.5119` | `0.5762` | `453` | `0.5773 / 0.6100 / 0.4467` | `0.5934 / 0.6033 / 0.4133` |
| **`cand_0.02`** | `0.02` | `0.6194` (`+0.0031`) | `0.5143` (`+0.0024`) | `0.5853` (`+0.0091`) | `568` | `0.5773 / 0.6100 / 0.4467` | `0.5934 / 0.6033 / 0.4133` |
| **`cand_0.01`** (**Kazanan**) | **`0.01`** | **`0.6223` (`+0.0060`)** | **`0.5156` (`+0.0037`)** | **`0.5919` (`+0.0157`)** | `706` | **`0.5773 / 0.6100 / 0.4467`** | **`0.5934 / 0.6033 / 0.4133`** |

> **Önemli Not:** Tablodaki değerler `ubuntu:22.04` x86-64 TIDL C7x emülatör + `cv2 4.8.1` ölçümüdür; aynı ağırlıklara sahip gerçek **T3 Gemstone O1 (`ARM64` + silikon C7x)** donanımında `base_0.05` `0.6229 mAP@0.5` / `0.5798 AR@100` vermiştir. Canlı masaüstü eşiklerinde (`conf >= 0.30` ve `0.40`) yanlış alarm sayısı (`FP/img`) **birebir aynı** kalırken `mAP@0.5` **`+0.0060`**, `AR@100` ise **`+0.0157`** arttığı için `cand_0.01` seçilmiştir.

---

## 2. Kalite Kapıları (`cand_0.01`)

- **Firmware İkili Başlığı (`subgraph_0_tidl_net.bin`):** **`0x20250429`** (T3 Gemstone O1 `RTOS 11_00_00_06` tam uyumlu).
- **Graf Bölünmesi (`onnxrtMetaData.txt`):** `1` alt-graf (`subgraph_0`), **`270 / 270`** düğüm C7x+MMA üzerinde (`0` CPU fallback).
- **Dosya Boyutları:** `subgraph_0_tidl_net.bin` `6.7 MB`, `subgraph_0_tidl_io_1.bin` `185 KB` (GitHub `50 MB` sınırının altında).

---

## 3. T3 Gemstone O1 Kart Doğrulama Komutu

Kart üzerinde `exp/model-v2` dalıyla resmi hız ve doğruluk karşılaştırması için:

```bash
git fetch origin
git checkout exp/model-v2
sudo python3 olcum/calistir.py --takim ergene-core
python3 takimlar/ergene-core/src/self_test.py --with-eval
```
