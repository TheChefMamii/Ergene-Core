# Ergene-Core — 31 Sınıf Metrik, Zorluk ve Risk Katmanı Analizi

> **Tarihçe Notu:** Aşağıdaki sınıf bazlı `AP@0.5` dökümü erken `v1` (`YOLOX-tiny-lite`) temel analizi olup 31 sınıflı ince taneli FOD probleminin yapısını belgelemektedir. Güncel `YOLOX-s-lite` gerçek O1 sonuçları için [DENEY_RAPORU.md](DENEY_RAPORU.md) belgesine bakınız.

Bu rapor, sızıntısız 300 görüntülük `test-seti/` (FOD-A, 31 sınıfın tamamı dengeli temsil edilir) üzerinde **sınıf bazlı `AP@0.5`** performansını ve 31 sınıflı ince taneli (*fine-grained*) FOD algılamanın neden tek veya 2 sınıflı algılama metrikleriyle doğrudan aynı ölçekte okunmaması gerektiğini belgeler.

---

## 1. Özet Bulgular (`test-seti/`, 300 Görüntü, `conf >= 0.01`, FP32 Referans)

- **31 Sınıf Makro `mAP@0.5`:** **`0.6308`** *(gerçek T3 Gemstone O1 Dual-C7x INT8: **`0.6229`**, `exp/model-v2` `prototxt conf=0.01` emülatör kazancı: **`+0.0060`**)*
- **Risk Katmanı Bazlı Ortalama `AP@0.5`:**
  - `CRITICAL` (`17` sınıf): **`0.6321`**
  - `HIGH` (`7` sınıf): **`0.6280`**
- **Yüksek Başarım Bandı:** **31 sınıftan 17'si `0.9307 – 1.0000 AP@0.5`** bandındadır (**13 sınıf tam `1.0000 AP@0.5` ve `%100` Recall**).
- **Makro Ortalamayı Aşağı Çeken Dar Grup:** `Wrench` (`AdjustableWrench` ile ince görsel benzerlik), `ClampPart` (`AdjustableClamp` ile), `Nail` (`Screw`/`Bolt` ile), `Pen`, `Rock`, `MetalPart`, `Hammer` ve `PlasticPart` gibi çok küçük veya yakın alt-sınıflarla karışan dar bir grup 31-sınıf makro ortalamasını aşağı çekmektedir. Pist güvenliği açısından bir `Wrench`'in `AdjustableWrench` ya da `Nail`'in `Screw` olarak tespit edilmesi yine **`CRITICAL`** alarmı üretip pisti korumakta, ancak katı 31-sınıf COCO metriğinde `0.00` sayılmaktadır.

---

## 2. 31 Sınıf Tek Tek `AP@0.5` ve Recall Dökümü

| Sınıf | Risk Katmanı | Test GT | `AP@0.5` | Recall |
|---|---|---:|---:|---:|
| `AdjustableClamp` | `HIGH` | 8 | **1.0000** | 1.00 |
| `AdjustableWrench` | `CRITICAL` | 8 | **1.0000** | 1.00 |
| `Battery` | `HIGH` | 9 | **1.0000** | 1.00 |
| `BoltNutSet` | `CRITICAL` | 8 | **1.0000** | 1.00 |
| `BoltWasher` | `CRITICAL` | 9 | **1.0000** | 1.00 |
| `FuelCap` | `CRITICAL` | 11 | **1.0000** | 1.00 |
| `Hose` | `HIGH` | 8 | **1.0000** | 1.00 |
| `LuggageTag` | `MODERATE` | 12 | **1.0000** | 1.00 |
| `MetalSheet` | `CRITICAL` | 8 | **1.0000** | 1.00 |
| `Pliers` | `CRITICAL` | 8 | **1.0000** | 1.00 |
| `SodaCan` | `MODERATE` | 8 | **1.0000** | 1.00 |
| `Tape` | `MODERATE` | 8 | **1.0000** | 1.00 |
| `Wood` | `HIGH` | 8 | **1.0000** | 1.00 |
| `Cutter` | `CRITICAL` | 10 | **0.9910** | 1.00 |
| `Label` | `MODERATE` | 13 | **0.9830** | 1.00 |
| `Bolt` | `CRITICAL` | 8 | **0.9743** | 1.00 |
| `Screwdriver` | `CRITICAL` | 8 | **0.9307** | 1.00 |
| `Wire` | `CRITICAL` | 11 | 0.5715 | 1.00 |
| `Screw` | `CRITICAL` | 9 | 0.5545 | 0.56 |
| `Washer` | `CRITICAL` | 8 | 0.4444 | 1.00 |
| `LuggagePart` | `HIGH` | 14 | 0.3960 | 0.43 |
| `PaintChip` | `MODERATE` | 8 | 0.3810 | 1.00 |
| `Nut` | `CRITICAL` | 13 | 0.2258 | 0.62 |
| `PlasticPart` | `MODERATE` | 14 | 0.0503 | 0.14 |
| `Hammer` | `CRITICAL` | 10 | 0.0476 | 0.30 |
| `MetalPart` | `CRITICAL` | 8 | 0.0051 | 0.12 |
| `ClampPart` | `HIGH` | 9 | 0.0000 | 0.00 |
| `Nail` | `CRITICAL` | 10 | 0.0000 | 0.00 |
| `Pen` | `MODERATE` | 14 | 0.0000 | 0.00 |
| `Rock` | `HIGH` | 10 | 0.0000 | 0.00 |
| `Wrench` | `CRITICAL` | 10 | 0.0000 | 0.00 |

---

## 3. Faz 2 (`exp/model-v2`) İyileştirme Yol Haritası

Bu tablo Faz 2 model yükseltmesinin neden doğrudan en yüksek kaldıraç olduğunu kanıtlar:
1. **Daha Güçlü Omurga (`YOLOX-s-lite`, `416×416`):** İnce taneli karışan 8 sınıfı (`Wrench` ↔ `AdjustableWrench`, `ClampPart` ↔ `AdjustableClamp`, `Nail` ↔ `Screw`, `Nut` ↔ `Washer`) ayırarak makro `mAP@0.5` değerini **`0.68 – 0.72+`** bandına taşımak.
2. **Boş Zemin Negatifleri (`keep_empty=True` + 2.000 sentetik + gerçek boş asfalt `v3`):** Boş pist/masa sahnelerinde hayalet tespitleri (`FP/img`) düşürmek.
3. **Çalışma Zamanı Koruma Katmanı (`StaticBackgroundCalibrator` + `FODTracker`):** Statik gölge/parlamaları `--calibrate-bg` ile maskeleyip gerçek FOD izlerinde `track_id` sürekliliğini korumak.
