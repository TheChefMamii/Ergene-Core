# Model Dosyaları

Bu klasör T3 Gemstone O1 (`TI AM67A`) için derlenmiş **`YOLOX-s-lite v10` (`24` fiziksel FOD sınıfı + sürekli `0–360°` açı döndürmeli çoklu-nesne Copy-Paste + `Hammer`/`Screw`/`Bolt` ayrımı + 5 renk jumper `Wire` + `c7x_2` zoom veri seti)** FOD tespit modelini ve TIDL artifact dosyalarını içerir.

## Dosya Yapısı

- `model.onnx` — Eğitilmiş `YOLOX-s-lite v10` ONNX modeli (`416×416` BGR `uint8` giriş → dahili `Cast` ile tam-graf C7x aktarımı, ~34 MB)
- `model.prototxt` — TIDL Meta-Arch 6 tespit başı tanımı (`confidence_threshold: 0.01`, `nms_threshold: 0.65`, `top_k: 500`, `keep_top_k: 200`)
- `artifacts/` — TI AM67A (`11_00_06_00`, `c7x_firmware_version=11_00_00_00`, başlık imzası `0x20250429`) için derlenmiş INT8 + 16-bit karma hassasiyet TIDL alt grafik dosyaları (`270/270` düğüm, `1` alt grafik, `0` CPU fallback, ~11 MB)
- `siniflar.txt` — 31 FOD sınıf adı (`test-seti/siniflar.txt` ile birebir aynı sıra)
- `SHA256SUMS` — Tüm model ve artifact dosyalarının bütünlük özetleri (`kurulum.sh` ile çevrimdışı doğrulanır)

## Teknik Özellikler

- **Giriş formatı:** `416×416` BGR (`uint8 [0, 255]`, sol-üst köşe hizalı letterbox, dolgu `114`)
- **Çıkarım motoru:** `onnxruntime` + `TIDLExecutionProvider` (Çift C7x DSP / MMA hızlandırıcı, 4 TOPS)
- **Sınıf sayısı:** 31 (FOD-A v2.1 + 2.000 sızıntısız boş zemin negatifi + 68 temiz tekil 1080p fiziksel pist karesi + 450 dönüşümlü çoklu-FOD sahnesi + 144 yakınlaştırılmış `c7x_2` kırpması, toplam 24/24 fiziksel sınıf)
- **Niceleme:** INT8 per-channel PTQ (`quantization_scale_type=4`) + ilk konvolüsyon ve 9 tespit başı katmanında (`1, 165, 166, 164, 179, 180, 178, 192, 193, 191`) 16-bit karma hassasiyet (35 sızıntısız kalibrasyon örneği)
- **Gerçek T3 Gemstone O1 Silikon Sonucu (`olcum/calistir.py` / `degerlendir.sh`, 300 test görüntüsü, internetsiz; ham çıktı `docs/sonuc.json` & `docs/ozet.json`):**
  - **31-Sınıf:** `mAP@0.5 = 0.6465` (`mAP@0.5:0.95 = 0.5340`, `AR@100 = 0.6109`)
  - **1-Sınıf FOD Konumlandırma:** **`fod_ap_50 = 0.9672` (`%96.72`)** (`fod_ap_50_95 = 0.7815`, `fod_ar_100 = 0.8380`)
  - **Bağımsız Fiziksel Pist Testi (`27` taze 1080p kare, 0 eğitim sızıntısı, MD5/SHA256 = 0):** **`23/23` (`%100`)** FOD yakalama, **`21/23` (`%91.3`)** tam sınıf (`v4: %26.1`, `v5: %82.6`, `v7: %87.0`), **`0/4` (`%0`)** boş pist yanlış alarmı; 5 renk jumper kablo testinde tüm renkler `Wire` (`0.807–0.947`).
  - **Hız & Bellek:** **`104.1 FPS`** (`calistirma_sn: 11.89 sn`, `kurulum_sn: 2.3 sn`), ortalama **`17.5 ms`** (`p95: 18.4 ms`), saf C7x **`15.54 ms`**, `270/270` C7x, `0` CPU fallback, `0` DMA sızıntısı.
- **FP32 Referans (`test-seti/`):** `31-sınıf mAP@0.5 = 0.6580` (`1-sınıf FOD AP@0.5 = 0.9697`).
