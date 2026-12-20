# Ergene-Core — Bilimsel Deney, Ablasyon ve Donanım Doğrulama Raporu

Bu belge, **T3 Gemstone Challenge — Edge AI (`challenge-01`)** kapsamında **T3 Gemstone O1 (`TI AM67A / J722S`, 4 TOPS C7x/MMA)** kartı üzerinde yürütülen çift seviyeli FOD değerlendirmesini, sınıf-etiket eşleşme ve karışıklık matrisi denetimini, mimari ablasyon çalışmasını, kontrollü yanlış alarm test protokolünü ve 1080p fiziksel pist veri seti toplama sürecini belgeler.

---

## 1. Çift Seviyeli FOD Değerlendirmesi (Gerçek T3 Gemstone O1 Donanımı)

Havacılık pist güvenliğinde iki ayrı başarı düzeyi kritik önem taşır:
1. **31 Sınıflı İnce Taneli Tespit (`mAP@0.5`):** Yabancı maddenin hem konumunu hem de kesin türünü (vida, somun, rondela, tel, çekiç vb.) belirleme.
2. **Tek FOD Sınıflı Konumlandırma (`fod_ap_50`):** Yabancı maddenin türünden bağımsız olarak *"pistte yabancı madde var mı ve tam olarak nerede?"* sorusunu yanıtlama.

Aşağıdaki sonuçlar **gerçek T3 Gemstone O1 donanımında** (`t3-gem-o1-edgeai 11.0`, `SDK 11_00_00`, internetsiz, `olcum/calistir.py --takim ergene-core`, **`YOLOX-s-lite v10`**, ham çıktılar [sonuc.json](sonuc.json) ve [ozet.json](ozet.json)) `test-seti/` (300 sızıntısız görsel) üzerinde ölçülmüştür *(tarihçe: `v3` `0.6714 / 0.9727`, `v5` `0.6689 / 0.9533`, `v7` `0.6618 / 0.9676`, `v9` `0.6504 / 0.9744`)*:

| Değerlendirme Seviyesi | `AP@0.50` | `AP@0.50:0.95` | `AR@100` | Donanım / Mod |
|---|---|---|---|---|
| **31 Sınıflı Standart FOD Tespiti (Ana Metrik)** | **`0.6465` (`%64.65`)** | **`0.5340`** | **`0.6109`** | Gerçek T3 Gemstone O1 (`Çift C7x+MMA`) |
| **Tek FOD Sınıflı Konumlandırma (`ek_metrikler.fod_*`)** | **`0.9672` (`%96.72`)** | **`0.7815`** | **`0.8380`** | Gerçek T3 Gemstone O1 (`Çift C7x+MMA`) |

### Donanım, Sızıntısızlık & Aşırı Öğrenme (Overfitting) Doğrulaması (O1 Silikonu — `v10`)
- **Hızlandırıcı Aktarımı:** `270 / 270` graf düğümü C7x+MMA üzerinde (`1` alt grafik, `0` CPU fallback).
- **Toplu İş Hacmi (`FPS = N / wall_sec`):** **`104.1 FPS`** (`calistirma_sn: 11.89 sn`, kurulum: `2.3 sn`, disk okuma + ön işleme + C7x çıkarım + kutu çözme dahil).
- **Çıkarım Gecikmesi:** Ortalama **`17.5 ms`**, `p95: 18.4 ms`, saf C7x silikon süresi **`15.54 ms`** (`cikarim_fps: 57.0 FPS`).
- **Sıfır Veri Sızıntısı Kanıtı (`MD5` + `SHA-256`):** `train_coco_v10.json` içindeki `23.141` benzersiz eğitim görseli ile `test-seti/` (`300` görsel) ve `saha_test_v5/` (`27` görsel) arasında **dosya adı, MD5 ve SHA-256 kesişimi kesin olarak `0`** doğrulanmıştır (ayrıntılar [training_config_v10.json](../training/training_config_v10.json)).
- **Aşırı Öğrenme / Alan Uyarlaması Analizi (`v3` → `v10`):** `v10` eğitim kümesinin yalnızca **`%6.6`**'sı fiziksel pist örneklerinden oluşur (`epoch_3` `ExpMomentumEMA`, `val mAP@0.5:0.95 = 0.509`, `AR_s = 0.260`). Fiziksel holdout (`saha_test_v5/`, `27` görülmemiş kare) doğruluğu `%26.1` (`v4`) → **`%91.3` (`21/23`)** ve `0/4` boş pist FP düzeyine çıkarken, FOD-A `test-seti/` üzerindeki `fod_ap_50_95` (`0.7552` → **`0.7815`**) ve `fod_ar_100` (`0.8093` → **`0.8380`**) artmıştır; 31-sınıf `mAP@0.5` farkı (`0.6714` → `0.6465`) kontrollü alan uyarlaması kaynaklıdır (sınıf bazlı döküm: [per_class_ap50_v10.csv](per_class_ap50_v10.csv), [confusion_matrix_v10.png](confusion_matrix_v10.png)).
- **DMA Bellek Güvenliği:** `0` bellek sızıntısı (`alloc == free`, `0 open`).

> **Temel Bulgu:** Model gerçek O1 silikonunda yabancı cismin yerini **`%96.72` (`AP@0.50`)** ve **`%78.15` (`AP@0.50:0.95`)** doğrulukla tespit etmektedir. 31 sınıflı metrik (`%64.65`) ile tek sınıflı FOD metriği (`%96.72`) arasındaki fark, modelin konum bulma probleminden değil görsel olarak benzer alt sınıflar arasındaki sınıflandırma karışıklığından kaynaklanmaktadır.

---

## 2. Sınıf-Etiket Eşleşmesi ve Karışıklık Matrisi Denetimi

Sistematik sınıf kayması (label-index mismatch) olasılığını elemek için `model/siniflar.txt` ile `test-seti/siniflar.txt` dosyaları satır satır doğrulanmış ve `300` test görüntüsü üzerinde (`conf >= 0.30`, `IoU >= 0.50`) sınıf bazlı karışıklık matrisi çıkarılmıştır:

- **Sınıf Dizini Doğrulaması:** `model/siniflar.txt == test-seti/siniflar.txt` (**31/31 birebir eşleşme — indeks kayması yok**; `AdjustableClamp 8/8`, `AdjustableWrench 8/8`, `Label 12/13`).
- **Genel Konumlandırma vs. Tür Eşleşmesi (`conf >= 0.30, IoU >= 0.50`):**
  - Konumu doğru bulunan nesne oranı: **`281 / 300` (`%93.7`)**
  - Konum + tür doğru bulunan oran: **`181 / 300` (`%60.3`)**

### En Yüksek Görsel Karışıklık Gösteren Alt Sınıflar

| Gerçek Sınıf (`GT`) | Doğru Konum | Doğru Tür | Başlıca Karıştığı Sınıflar |
|---|---|---|---|
| `ClampPart` | `9 / 9` | `0 / 9` | `Wire` (`9/9`) |
| `LuggagePart` | `14 / 14` | `0 / 14` | `Pen` (`12/14`), `Hammer` (`2/14`) |
| `PlasticPart` | `14 / 14` | `1 / 14` | `PaintChip` (`13/14`) |
| `Nut` | `9 / 13` | `0 / 13` | `Washer` (`8/9`), `Nail` (`1/9`) |
| `Pen` | `14 / 14` | `0 / 14` | `Wire` (`10/14`), `Screwdriver` (`2/14`) |
| `Wrench` | `9 / 10` | `0 / 10` | `Battery` (`4/9`), `Pen` (`4/9`), `ClampPart` (`1/9`) |
| `Rock` | `9 / 10` | `2 / 10` | `MetalPart` (`7/9`) |
| `Screw` | `9 / 9` | `5 / 9` | `ClampPart` (`4/9`) |
| `Nail` | `5 / 10` | `0 / 10` | `ClampPart` (`3/5`), `Screw` (`2/5`) |
| `Hammer` | `3 / 10` | `0 / 10` | `Pliers` (`3/3`) |
| `MetalPart` | `7 / 8` | `1 / 8` | `Rock` (`3/7`), `BoltWasher` (`2/7`) |
| `Cutter` | `10 / 10` | `4 / 10` | `Pliers` (`3/10`), `ClampPart` (`2/10`) |

**Mühendislik Çıkarımı:** Sınıflandırma hataları sistematik görsel benzerlik çiftlerinde (`Nut↔Washer`, `PlasticPart↔PaintChip`, `Screw/Nail↔ClampPart`, `Rock↔MetalPart`) yoğunlaşmaktadır. Canlı sistemde bu etki, **iki aşamalı yakınlaştırmalı analiz (`--dual-zoom` + koyu yüzey CLAHE kırpma + `1.18×` yakınlaştırma oyu)** ve zamansal sınıf oylaması (`FODTracker`) ile hafifletilmiş; uzun vadeli çözüm için fiziksel pist görüntülerinden elde edilen `saha_dataset_v3` ek eğitim seti hazırlanmıştır.

---

## 3. Mimari ve Algoritmik Ablasyon Çalışması

Her bileşenin sisteme kattığı ölçülebilir etki aşağıdaki ablasyon tablosunda özetlenmiştir (aynı `test-seti/` 300 görsel ve T3 Gemstone O1 donanımı referans alınmıştır):

| Aşama / Bileşen | 31-Sınıf `mAP@0.5` | 1-Sınıf `fod_ap_50` | Toplu İş Hacmi (`FPS`) | Saf C7x (`ms`) | Ölçülen Katkı / Not |
|---|---|---|---|---|---|
| 1. `YOLOX-tiny-lite` (Baseline, Çift C7x) | `0.6229` | — | `111.7 FPS` | `12.42 ms` | Referans 8-bit+16-bit TIDL baseline |
| 2. `YOLOX-s-lite` + 2K Boş Zemin Negatifi (CPU ONNX FP32) | `0.6541` | `0.9545` | `~1.2 FPS` | — | `widen_factor=0.5`, boş zemin sahte tespiti `-%15.3` |
| 3. + TIDL `11_00_06_00` (`v2`: `uint8` giriş + 16-bit baş + `prototxt 0.01`, Çift C7x) | `0.6661` | `0.9665` | `103.3 FPS` | `15.92 ms` | `270/270` C7x düğümü, `0` CPU fallback, `0` DMA sızıntısı |
| **4. + `YOLOX-s-lite v3` (`loss_cls=1.5` + `saha_dataset_v3` + koyu asfalt artırma, Çift C7x)** | **`0.6714`** | **`0.9727`** | **`102.3 FPS`** | **`16.03 ms`** | **31-sınıf `+0.0053`, `AR@100 +0.0144`, FOD `AP@0.5 %97.27`, küçük nesne FP32 AP `+49%`** |
| 5. + Dinamik Hedef Yakınlaştırma (`Dual Zoom` + Koyu Kırpma CLAHE) | `3/3` fiziksel FOD (`0` kaçırma) | `0.00 FP/saat` | `6.4–10.3 FPS` (`1080p`) | `14.9–30.0 ms` | Koşullu 1080p yakınlaştırma: boş pistte uyur (`14.9 ms`), FOD gelince uyanır |
| 6. + `StaticBackgroundCalibrator` (3-kanal BGR `BG-REF`) | `0` şerit sahte alarmı | `0.00 FP/saat` (15 dk) | `10.3–12.6 FPS` (`1080p`) | `14.9–16.4 ms` | `22.923` sabit zemin/şerit tespiti bastırıldı; koyu mor kablo 3-kanal BGR farkıyla yakalandı |
| 7. + `FODTracker` (ByteTrack histerezis + sınıf oylaması) | `3/3` iz, `0` tekrarlı alarm | `100.0%` iz kararlılığı | `6.4–10.3 FPS` (`1080p`) | `15–30 ms` | 60 sn çoklu FOD testinde `0` ID sıçraması, `0.015 sn` ilk tespit |
| 8. + `ICM-20948` SPI IMU Sarsıntı Koruması (`/dev/spidev0.3`) | `%48.33` aktif titreşim | **`0.00 FP/saat`** | `8.93 FPS` (`1080p`) | `15.08 ms` | 2 dk fiziksel titreşimde sıfır yanlış alarm, sıfır sahte `MOVING` sıçraması |
| 9. Ablasyon: `UnknownFOD` Piksel-Farkı (`hybrid=on` vs `off`) | Işık değişimi (2 dk) | `20` vs **`0` YOLOX FP** | `8.63 → 9.99 FPS` | `21.7 → 16.3 ms` | Değişken ışık/gölgede `hybrid=off` (saf AI + `BG-REF` bastırma) **`0.00 FP/saat`** verir |

---

## 4. 1080p Fiziksel Pist Veri Seti ve Otomatik Etiketleme Stüdyosu

Gerçek kamera optiği (`OV5647` CSI0 `1920×1080 RAW10` + yazılımsal Bayer Gamma / AE / AWB ISP) ve gerçek siyah pist maketi üzerindeki alan farkını (domain gap) ölçmek ve kapatmak amacıyla Web FOD Radar'a `/calibrate` **Otomatik Etiketleme ve Hizalama Stüdyosu** eklenmiştir.

- **Genişletilmiş 24-Sınıflı Fiziksel Pist Veri Seti (`saha_dataset_v5` → `v7` & Bağımsız Holdout `saha_test_v5`):**
  - Çözünürlük: `1920×1080` gerçek O1 CSI0 `OV5647` kamera kareleri; `v5` eğitimindeki beyaz orta şeridi etiketleyen 27 hatalı kare tamamen temizlenmiş ve eksik 10 sınıf (`Battery`, `Pen`, `Rock`, `Tape`, `Washer`, `PlasticPart`, `BoltNutSet`, `BoltWasher`, `ClampPart`, `LuggagePart`) görsel doğrulamalı 29 taze kareyle kurtarılarak **`68` tamamen temiz kare (24/24 fiziksel sınıf)** elde edilmiştir.
  - Çoklu-Nesne ve Zoom Artırma (`v7`): `0°/90°/180°/270°` döndürmeli **450 gerçekçi çoklu-nesne (3–8 FOD) sahnesi** + **144 `c7x_2` dinamik yakınlaştırma kırpması** (`%6.6` fiziksel karışım, FOD-A `test-seti/` ile 0 sızıntı).
  - Sızıntısız Bağımsız Holdout Testi (`saha_test_v5`, `27` kare: `23` farklı sınıf + `4` boş pist): `v4` (`%26.1`) → `v5` (`%82.6`, `19/23`) → **`v7` (`23/23 = %100` FOD yakalama, `20/23 = %87.0` tam sınıf, `0/4` boş pist yanlış alarmı)**.
  - **Canlı 8-Cisim Çoklu Benchmark (`/tmp/live_raw.jpg`, eğitimde hiç görülmedi):** Tek tam karede **`8/8` (`%100`)** FOD (`Rock 0.96`, dikey `Battery 0.95`, `Pliers 0.91`, `Cutter 0.84`, `Bolt 0.74`, `Screwdriver 0.47`, `BoltWasher 0.46`, `Pen 0.30` / zoom `0.45`).
  - **Gerçek O1 Silikon Doğrulaması (`v7`, Çift C7x+MMA, çevrimdışı `olcum/calistir.py`):** `31-sınıf mAP@0.5 = 0.6618`, **`1-sınıf FOD AP@0.5 = 0.9676` (`%96.76`)**, `fod_ap_50_95 = 0.7628`, `fod_ar_100 = 0.8153`, **`103.2 FPS`**, ortalama `17.7 ms` (`p95: 19.7 ms`), saf C7x **`15.65 ms`**, `270/270` C7x, `0` CPU fallback, `0` DMA bellek sızıntısı.

---

## 5. Kontrollü 60 Dakikalık Yanlış Alarm ve Dayanıklılık Protokolü

Sistemin boş pist, değişken aydınlatma, gölge ve titreşim altındaki gerçek dünya kararlılığını ölçmek amacıyla bağımsız test aracı [run_false_alarm_test.py](../training/run_false_alarm_test.py) geliştirilmiştir.

### 5 Aşamalı Standart Protokol (`--protocol full60`)

| Aşama | Süre | Beklenen FOD | Ölçülen Ana Metrikler |
|---|---|---|---|
| `bos_zemin` | `15 dk` | `0` | Saat başına yanlış alarm (`FP/saat`), bastırılan arka plan tespiti |
| `degisken_aydinlatma` | `10 dk` | `0` | Işık değişimi altında `FP/saat`, AE/Gamma kararlılığı |
| `golgeler` | `10 dk` | `0` | Hareketli/sabit gölge altında `FP/saat` |
| `kamera_titresimi` | `10 dk` | `0` | `ICM-20948` IMU sarsıntı algılama oranı (`%`), titreşim anında `FP/saat` |
| `farkli_zeminler` | `15 dk` | `0` | Farklı zemin dokularında genelleme, ortalama FPS / C7x / `p95` gecikme |

### Çalıştırma Komutu
```bash
python3 takimlar/ergene-core/training/run_false_alarm_test.py \
    --url http://127.0.0.1:8080 --protocol full60 --out-dir false_alarm_reports
```
Araç, test sonunda hem makine okunur `false_alarm_<tarih>.json` hem de doğrudan rapora eklenebilir `false_alarm_<tarih>.md` özetini üretir.

### Gerçek T3 Gemstone O1 Canlı Kontrollü Deney Sonuçları (`1920×1080 OV5647`, `YOLOX-s-lite v3`)

| Aşama | Tarih / Mod | Süre | Beklenen FOD | Yanlış Alarm | **FP/saat** | Kaçırılan / Tekrarlı | Takip Kararlılığı | IMU Sarsıntı (%) | Ort. FPS | Ort. C7x | Not |
|---|---|---|---|---|---|---|---|---|---|---|---|
| `bos_zemin` (Uzun) | 15.12 (`v2`) | `15.00 dk` | `0` | **`0`** | **`0.00`** | `0 / 0` | `100.0%` | `0.0%` | `12.61` | `16.39 ms` | `22.923` bastırılan arka plan tespiti |
| `bos_zemin` (`v3` + BGR) | 16.12 (`hybrid=on`) | `3.00 dk` | `0` | **`0`** | **`0.00`** | `0 / 0` | `100.0%` | `0.0%` | `10.27` | `14.86 ms` | 3-kanal BGR `BG-REF` + vibrance CCM |
| `degisken_aydinlatma` | 16.12 (`hybrid=on`) | `2.00 dk` | `0` | `20` (`UnknownFOD`) / **`0` YOLOX** | `0.00` (AI) | `0 / 0` | `62.5%` | `0.0%` | `8.63` | `21.70 ms` | Ablasyon: tüm 20 alarm piksel-farkı `UnknownFOD`, **0 AI FP** |
| `golgeler` | 16.12 (`hybrid=off`) | `2.00 dk` | `0` | **`0`** | **`0.00`** | `0 / 0` | `100.0%` | `0.0%` | `9.99` | `16.33 ms` | Hareketli/sabit gölgelerde saf AI + `BG-REF` bastırma |
| `kamera_titresimi` | 16.12 (`hybrid=off`) | `2.00 dk` | `0` | **`0`** | **`0.00`** | `0 / 0` | `100.0%` | **`48.33%`** | `8.93` | `15.08 ms` | `ICM-20948` aktif titreşimde sıfır yanlış alarm |
| `coklu_fod_3_nesne` | 16.12 (`hybrid=off`) | `1.00 dk` | `3` | **`0`** | **`0.00`** | **`0 / 0`** | **`100.0%`** | `0.0%` | `6.43` | `29.98 ms` | `3/3` eşzamanlı tespit, ilk tespit `0.015 sn`, `0` ID sıçraması |


