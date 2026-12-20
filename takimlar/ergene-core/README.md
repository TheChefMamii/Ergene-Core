# ErgeneCore: FOD Detection on T3 Gemstone O1

Havacılık güvenliğini artırmak amacıyla T3 Gemstone O1 kartı üzerinde pist ve taksi yollarındaki yabancı maddeleri (FOD) gerçek zamanlı tespit eden yerel Edge AI sistemi.

## Problem ve kullanım senaryosu

Havalimanı pist ve taksi yollarındaki vida, somun, rondela, tel, el aleti ve plastik kalıntı gibi yabancı maddeler (FOD) uçak motorlarına emilerek veya lastiklere zarar vererek ciddi uçuş güvenliği riskleri oluşturur. Geleneksel denetim yöntemleri manuel kontrole veya yüksek bant genişliği gerektiren merkezi sunuculara dayanır.

Bu proje, Texas Instruments AM67A işlemcili T3 Gemstone O1 kartının 4 TOPS gücündeki C7x DSP / MMA derin öğrenme hızlandırıcısını kullanarak FOD tespitini tamamen kart üzerinde, bulut bağlantısı olmadan ve düşük gecikmeyle gerçekleştirir. İki aşamalı hibrit çıkarım mimarisi:

1. Donanım hızlandırıcılı tam-graf evrişimsel algılama (`YOLOX-s-lite` + `uint8` giriş dönüşümü + TIDL INT8 / 16-bit karma hassasiyet; canlı kamerada çift C7x mevcutsa `c7x_1` tam kare + `c7x_2` dinamik hedef yakınlaştırma `--dual-zoom`).
2. FOD problemine özgü CPU üzerinde çalışan sınıf oylamalı iki aşamalı ByteTrack tarzı zamansal kalıcılık takibi (`FODTracker`), piksel+kutu tabanlı boş pist arka plan kalibrasyonu (`StaticBackgroundCalibrator`), opsiyonel hibrit değişim tespiti (`UnknownFOD`), kart üstü `ICM-20948` SPI IMU sarsıntı koruması, 3×3 pist sektör haritası, MP4/fotoğraf/CSV/JSON kanıt kayıtlı canlı Web FOD Radar arayüzü.

## Donanım düzeneği

- **Geliştirme kartı:** T3 Gemstone O1 (TI AM67A, 4 TOPS C7x/MMA hızlandırıcı)
- **Kamera:** Logitech C310 HD 720p USB UVC Kamera (`1280×720 MJPG @ 30 FPS`) veya Raspberry Pi Camera v1.3 (`OV5647`, 22→15 pin CSI0, `1920×1080 RAW10` + yazılımsal Bayer Gamma / AE / AWB ISP)
- **Yardımcı Sensör:** T3 Gemstone O1 dahili 9 eksen `ICM-20948` SPI IMU (`/dev/spidev0.3` üzerinden sarsıntı algılama, sensör yoksa otomatik devre dışı)
- **Güç:** USB-C PD (5-9V / 3A)
- **Demo ortamı:** Pist şeridi maketi, gerçek FOD nesneleri (vida, somun, rondela, tel, el aletleri, plastik parçalar) ve Minimal OS üzerinden tarayıcıyla izlenen yerel ATC Mission Control Web FOD Radar paneli (`http://<o1-ip>:8080`)

| T3 Gemstone O1 + CSI0 OV5647 + Pist Maketi | Genel Atölye Kurulumu ve Canlı Web FOD Radar |
|---|---|
| ![Düzenek](docs/duzenek.jpg) | ![Genel Düzenek](docs/duzenek_genel.jpg) |

## Kurulum ve çalıştırma

Referans ortam: T3 Gemstone OS Minimal v2026.1 (Ubuntu 22.04) + t3-gem-o1-edgeai 11.0.

Kurulum tamamlandıktan sonra uygulama internet bağlantısı olmadan çalışmalıdır.

```bash
git clone https://github.com/TheChefMamii/Ergene-Core.git
cd Ergene-Core
bash takimlar/ergene-core/kurulum.sh
sudo python3 takimlar/ergene-core/src/infer.py --camera auto --cam-width 1920 --cam-height 1080 --cores 2 --web-port 8080 --model takimlar/ergene-core/model/model.onnx --artifacts takimlar/ergene-core/model/artifacts --classes takimlar/ergene-core/model/siniflar.txt
sudo python3 olcum/calistir.py --takim ergene-core
```

## Model

- **Mimari:** YOLOX-s-lite (`CSPDarknet` + `YOLOXPAFPN` + `YOLOXHead`, `ReLU` aktivasyonu, `widen_factor=0.5`), giriş boyutu `416×416` BGR (`uint8`, `[0, 255]`, sol-üst köşe hizalı letterbox, dolgu değeri `114`).
- **Model biçimi:** ONNX (`model.onnx`, graf girişi `uint8` → dahili `Cast` ile tam-graf C7x aktarımı) + `model.prototxt` (`confidence_threshold: 0.01`) + TI TIDL AM67A derlenmiş artifact klasörü (`model/artifacts/`, `0x20250429` O1 firmware uyumlu).
- **Model dosyaları:** `takimlar/ergene-core/model/` altında (`model.onnx`, `model.prototxt`, `artifacts/`, `siniflar.txt`, `SHA256SUMS`).
- **Görev türü:** Nesne tespiti (31 sınıf).
- **Başarım metriği ve gerekçesi:** Ana metrik `mAP@0.5`; pist üzerindeki vida, somun, çivi ve tel gibi milimetrik nesnelerde kaçırılan her cisim motor hasarı riski taşıdığı için 0.5 IoU eşiğinde yüksek geri çağırma (recall) ve sınıf dengeli doğruluk en uygun ölçüttür. İkincil metrikler olarak `mAP@0.5:0.95`, `AR@100`, uçtan uca toplu iş hacmi (`FPS = N / wall_sec`), ortalama / p95 çıkarım gecikmesi (ms) ve saf C7x silikon süresi (`c7x_ort_ms`) raporlanır.
- **Eğitim verisi:** FOD-A v2.1 veri seti (arXiv:2110.03072, Academic/Research lisansı, 400×400, 31 sınıf: `AdjustableClamp`, `AdjustableWrench`, `Battery`, `Bolt`, `BoltNutSet`, `BoltWasher`, `ClampPart`, `Cutter`, `FuelCap`, `Hammer`, `Hose`, `Label`, `LuggagePart`, `LuggageTag`, `MetalPart`, `MetalSheet`, `Nail`, `Nut`, `PaintChip`, `Pen`, `PlasticPart`, `Pliers`, `Rock`, `Screw`, `Screwdriver`, `SodaCan`, `Tape`, `Washer`, `Wire`, `Wood`, `Wrench`) + sızıntısız 2.000 boş zemin negatif kırpması.
- **Test verisi ve veri sızıntısı önleme:** `test-seti/` klasöründe YOLO normalize biçiminde 300 görüntü ve etiket bulunur (`siniflar.txt`, `goruntuler/`, `etiketler/`). FOD-A 151 video sekansının 15 FPS ardışık karelerinden oluştuğu için rastgele kare bölmesi zamansal veri sızıntısına (data leakage) yol açmaktadır. Bu projede 28 çoklu-sekans sınıfı tamamen ayrık video sekanslarıyla (~%80 eğitim / ~%20 doğrulama) bölünmüş, tek sekanslı 3 sınıfta (`AdjustableWrench`, `Tape`, `Wood`) ise ilk %72 eğitim ve son %18 doğrulama arasına %10'luk zamansal karantina tamponu bırakılmıştır. `test-seti/` yalnızca sızıntısız doğrulama kümesinden, 31 sınıfı ve 6 çevre koşulunu (`Dry/Wet × Bright/Dim/Dark`) kapsayacak şekilde üretilmiştir; eğitim ve TIDL kalibrasyonunda kesinlikle kullanılmamıştır.
- **Eğitim süreci:** `edgeai-tensorlab` (`edgeai-mmdetection`) altyapısıyla `YOLOX-s-lite` üzerinde aşamalı alan uyarlaması (`v1` → `v3` → `v7` → `v9` → `v10`, son aşama `epoch_3` `ExpMomentumEMA`, ayrıntılar [training/training_config_v10.json](training/training_config_v10.json)). Küçük FOD nesnelerinin yok olmasını önlemek için `RandomAffine (0.5, 1.5)`, boş zemin sahte tespitlerini önlemek için `2.000` sızıntısız negatif kırpma, çok açılı (`0–360°`) Copy-Paste, 5 renk jumper kablo (`Wire`) ve `c7x_2` zoom kırpmaları uygulanmıştır. `23.141` benzersiz eğitim dosyası ile `test-seti/` (300 görsel) ve `saha_test_v5/` (27 görsel) arasında **dosya adı, MD5 ve SHA-256 kesişimi kesin olarak `0`** doğrulanmıştır.
- **Hızlandırıcıya derleme:** TI `tidl-tools` (`11_00_06_00`, hedef `AM67A`, `platform=J7`, `version=11.1`, `c7x_firmware_version=11_00_00_00`) ile `TIDLCompilationProvider` kullanılarak 8-bit per-channel PTQ (`quantization_scale_type=4`) + ilk konvolüsyon ve 9 tespit başı katmanında 16-bit karma hassasiyet (`output_feature_16bit_names_list`) uygulanmıştır. Kalibrasyon kümesi tüm 31 sınıfı ve 6 hava/ışık koşulunu kapsayan sızıntısız örneklerden oluşur.
- **Hızlandırıcıda / CPU'da çalışan kısım:** `uint8 → float` giriş dönüşümü (`Cast`), `CSPDarknet` omurgası, `YOLOXPAFPN` boyun katmanları, `YOLOXHead` konvolüsyonları ve kutu çözme/NMS (`TIDL_DetectionOutputLayer`) düğümlerinin tamamı ONNX Runtime `TIDLExecutionProvider` ile AM67A C7x/MMA hızlandırıcısında çalışır (`270/270` düğüm, `0` CPU fallback). Yeniden boyutlandırma (`preprocess_corner`), çıktı koordinat ölçekleme (`decode_outputs`), arka plan kalibrasyonu (`StaticBackgroundCalibrator`), `FODTracker`, `ICM-20948` SPI IMU ve gömülü Web FOD Radar sunucusu ARM CPU üzerinde çalışır.
- **Hazır model kullanıldıysa:** TI `edgeai-modelzoo` `yolox_s_lite` (Megvii YOLOX tabanlı, Apache-2.0 / BSD-3-Clause lisansı) FOD-A veri seti üzerinde yeniden eğitilmiştir.

## Sonuçlar

Ölçüm şeffaflığı adına **çevrimdışı toplu değerlendirme iş hacmi (`olcum/calistir.py`)** ile **gerçek zamanlı canlı kamera uçtan uca akış hızı (`infer.py --camera`)** ayrı ayrı raporlanmıştır. `engine.py` içindeki `fps` metriği tüm çalışma modlarında (Çift C7x, Tek C7x ve ARM CPU) aynı **duvar saati uçtan uca toplu iş hacmi (`N / wall_sec`: disk okuma + ön işleme + çıkarım + kutu çözme dahil)** formülüyle hesaplanır; saf `sess.run()` hızı ise ayrıca `ek_metrikler.cikarim_fps` alanında verilir.

### 1. Çevrimdışı Toplu Değerlendirme (`olcum/calistir.py` — 300 görsel, `test-seti/`, internetsiz)

Gerçek **T3 Gemstone O1 (`TI AM67A / J722S`, `t3-gem-o1-edgeai 11.0`, `SDK 11_00_00`)** donanım ölçümleri (`1` alt grafik, `270/270` düğüm C7x+MMA üzerinde, `0` CPU fallback, `0` DMA sızıntısı; ham jüri çıktıları: [docs/sonuc.json](docs/sonuc.json), [docs/ozet.json](docs/ozet.json)):

| Model / Donanım Modu (T3 Gemstone O1) | 31-Sınıf `mAP@0.5` | 1-Sınıf FOD `AP@0.5` | `mAP@0.5:0.95` | `AR@100` | Toplu İş Hacmi (`N / wall_sec`) | Tek Kare Çıkarım ort / p95 (ms) | Saf C7x (`c7x_ort_ms`) | Toplam `calistir.py` Süresi |
|---|---|---|---|---|---|---|---|---|
| **Mevcut `YOLOX-s-lite v10` (`24` fiziksel sınıf + çok açılı `Hammer`/`Screw` + 5 renk jumper `Wire`) — Çift C7x+MMA** | **`0.6465`** | **`0.9672` (`%96.72`)** | **`0.5340`** | **`0.6109`** | **`104.1 FPS`** | **`17.5 / 18.4 ms`** | **`15.54 ms`** | **`11.89 sn`** |
| Önceki `YOLOX-s-lite v9` (çok açılı `Hammer`/`Screw`) — Çift C7x+MMA | `0.6504` | `0.9744` (`%97.44`) | `0.5273` | `0.6073` | `105.2 FPS` | `17.4 / 18.2 ms` | `15.53 ms` | `11.74 sn` |
| Önceki `YOLOX-s-lite v7` (`24` fiziksel sınıf, çoklu-FOD & zoom) — Çift C7x+MMA | `0.6618` | `0.9676` (`%96.76`) | `0.5372` | `0.6150` | `103.2 FPS` | `17.7 / 19.7 ms` | `15.65 ms` | `11.84 sn` |
| Önceki `YOLOX-s-lite v5` (`24` fiziksel saha sınıfı, `106` kare) — Çift C7x+MMA | `0.6689` | `0.9533` (`%95.33`) | `0.5341` | `0.6221` | `102.5 FPS` | `17.8 / 19.7 ms` | `15.67 ms` | `8.8 sn` |
| Önceki `YOLOX-s-lite v3` (`saha_v3`: 15 kare) — Çift C7x+MMA | `0.6714` | `0.9727` (`%97.27`) | `0.5375` | `0.6225` | `102.3 FPS` | `18.0 / 20.0 ms` | `16.03 ms` | `8.83 sn` |
| İlk `YOLOX-tiny-lite v1` — Çift C7x+MMA (Referans Baseline) | `0.6229` | — | `0.5176` | `0.5798` | `111.7 FPS` | `14.7 / 16.5 ms` | `12.42 ms` | `7.41 sn` |

- **31-Sınıf (`0.6465`) vs. 1-Sınıf FOD (`0.9672`) Farkının Dürüst Teknik Açıklaması:** Gerçek O1 silikonunda `v10` modeli yabancı cismin konumunu **`fod_ap_50 = 0.9672` (`%96.72`)**, **`fod_ap_50_95 = 0.7815`** ve **`fod_ar_100 = 0.8380`** ile yakalamaktadır. 31-sınıf makro `mAP@0.5` ile tek-sınıf FOD metriği arasındaki fark, cismin kaçırılmasından değil; FOD-A içindeki görsel olarak birbirine çok benzeyen ince alt sınıfların (`PlasticPart↔PaintChip`, `ClampPart↔Wire`, `LuggagePart↔Pen`, `Nail↔Screw`, `Nut↔Washer`) karışmasından kaynaklanır. Ayrıntılı 31-sınıf dökümü [docs/per_class_ap50_v10.csv](docs/per_class_ap50_v10.csv) ve [docs/confusion_matrix_v10.png](docs/confusion_matrix_v10.png) dosyalarındadır.
- **Bağımsız Fiziksel Pist Doğrulaması (`saha_test_v5`, 27 taze 1080p kare — eğitimde HİÇ kullanılmamış, MD5/SHA256 = 0 kesişim):** `v4`'te `%26.1` (`6/23`) olan gerçek pist doğru sınıf isabeti **`v10` ile `%91.3` (`21/23`, `3.5×` artış)** ve genel FOD yakalama oranı **`23/23` (`%100`)** seviyesine ulaşmış, `4/4` boş pist karesinde **`0` yanlış alarm (`%0`)** korunmuştur. 5 farklı renk jumper kablo (turuncu, beyaz, yeşil, siyah, mavi) testinde tüm renkler `Wire` (`0.807–0.947`) olarak yakalanmıştır.
- **Hız, Bellek ve Çevrimdışı Kurulum:** `edgeai-tidl-tools 11_00_06_00` (`0x20250429`) ile `270/270` düğüm C7x+MMA'ya aktarılmış (`0` CPU fallback, `0` DMA sızıntısı), çevrimdışı `olcum/calistir.py` kurulumu ek PyPI indirmesi olmadan **`2.3 sn`** içinde tamamlanmıştır. Canlı Web FOD Radar'da **CS2 Chams siluet görselleştirme (`Chams / Kutu`)**, yakın-cisim koruması (`HATA-22`), dönüşümlü `c7x_2` dinamik hedef yakınlaştırma ve kalıcı `bg_ref.npz` arka plan referansı sunulur.
- **Ayrıntılı Bilimsel Deney, Karışıklık Matrisi, Ablasyon ve Demo Senaryosu:** [docs/DENEY_RAPORU.md](docs/DENEY_RAPORU.md), [docs/DEMO_SENARYOSU.md](docs/DEMO_SENARYOSU.md), [docs/per_class_ap50_v10.csv](docs/per_class_ap50_v10.csv), [docs/confusion_matrix_v10.png](docs/confusion_matrix_v10.png), [training/training_config_v10.json](training/training_config_v10.json).

### 2. Gerçek Zamanlı Canlı Kamera Uçtan Uca Akış (`infer.py --camera`, T3 Gemstone O1)

Canlı kamera modunda fiziksel kamera hız sınırı (`25–30 FPS`), kamera çözünürlüğü/ISP, `c7x_2` dinamik hedef yakınlaştırma (`--dual-zoom`), `StaticBackgroundCalibrator`, `FODTracker`, `ICM-20948` IMU, HUD çizimi ve Web Radar MJPEG akışı birlikte çalışır:

| Canlı Kamera Kurulumu (O1, Çift C7x + Zoom + Web Radar) | Çözünürlük / Biçim | Uçtan Uca Canlı Akış (`FPS`) | NPU Kapasitesi | Toplam Kare Gecikmesi |
|---|---|---|---|---|
| **Logitech C310 USB** | `640×480 YUYV` | `~21.0 FPS` | `~36.5 FPS` | `~27.5 ms` |
| **Logitech C310 USB (HD)** | `1280×720 MJPG` | `~13.0 FPS` | `~13.4 FPS` | `~72.1 ms` |
| **RPi Camera v1.3 (`OV5647`, CSI0)** | `1920×1080 RAW10` + yazılımsal ISP | `~12.4–13.5 FPS` | `~13.2–15.0 FPS` | `~75.8 ms` (`C7x: 16.0 ms`) |

## Demo videosu

- **Canlı T3 Gemstone O1 Pist Demosu (87 sn, kesintisiz):** https://youtube.com/shorts/splOO3g4Qqk

Video doğrudan T3 Gemstone O1 kartı üzerinde harici bilgisayar/bulut bağlantısı olmadan çalışan çift C7x + dinamik yakınlaştırma çıkarımını, pist arka plan kalibrasyonunu, çoklu FOD (çekiç, vida, yan keski, maket bıçağı) risk sınıflandırmasını, Chams/kutu görünüm geçişini, dahili ICM-20948 IMU titreşim korumasını ve temizlenen pistte otomatik alarm kapanışını göstermektedir.

## Bu yarışmadaki katkı

Proje bu yarışma için geliştirilmiştir. FOD-A veri setindeki zamansal veri sızıntısı video sekansı ayrıştırmasıyla giderilmiş, `YOLOX-s-lite` modeli küçük FOD nesneleri, sınıf dengesizliği ve siyah pist genellemesi için yeniden yapılandırılmış, `uint8` giriş ve ilk/başlık katmanları 16-bit karma hassasiyetle TI AM67A C7x/MMA hızlandırıcısına derlenmiş; ayrıca iki aşamalı FOD kalıcılık takibi, 3-kanal BGR arka plan kalibrasyonu, 3 katmanlı havacılık tehlike sınıflandırması ve Minimal OS uyumlu gömülü Web FOD Radar arayüzü geliştirilmiştir.

### Geliştirme Kronolojisi (GitHub Zaman Damgalı)

| Tarih (2026) | Referans | Dönüm Noktası |
|---|---|---|
| 26 Kas – 7 Ara | `d50d2d8` | Sızıntısız FOD-A ayrıştırma (`leakfree_split.json`) ve ilk `YOLOX-tiny-lite v1` AM67A TIDL derlemesi (`0.6229 mAP@0.5`, `111.7 FPS`) |
| 8 Ara | `3830c5a` | Sıfır-kopya `PreprocessBuffer`, `UINT8` giriş sarmalayıcı ve Çift C7x+MMA paralel çıkarım |
| 9 Ara | `179ba15` | Modüler `src/` mimarisi (`camera.py`, `engine.py`, `tracker.py`, `web_radar.py`) ve `self_test.py` |
| 12 Ara | `7c49c4c` | `YOLOX-s-lite v2` (`0.6661 mAP@0.5`, `0.9665 fod_ap_50`, 2K boş zemin negatifi) ve `BG-REF` kalibrasyonu |
| 13–14 Ara | `69a9455` / Forum #1068 | Gerçek O1 silikonunda `olcum/calistir.py` tam çevrimdışı doğrulama ve topluluk paylaşımı |
| 15–16 Ara | `012bafb`, `a42631a`, `90eefc7` | Kanıt Müfettişi Web Radar kokpiti, `OV5647` 10-bit RAW CSI ISP ve `v3`–`v5` fiziksel pist uyarlaması |
| 17–20 Ara | `2b1bbb5`, `5d4e24b`, `d7762ad` | `v7` → `v10` (24 fiziksel sınıf, çok açılı `Hammer`/`Screw`, 5 renk jumper `Wire`, `%91.3` holdout), CS2 Chams, `HATA-01..HATA-22` ve `104.1 FPS` final O1 doğrulaması |

## Kullanılan yapay zekâ araçları

Proje geliştirme sürecinde kod denetimi, veri sızıntısı analizi, çıkarım ve takip algoritması tasarımı ile dokümantasyon düzenlemelerinde yapay zekâ kodlama asistanlarından yararlanılmıştır.

## Takım ve lisans

- **Takım:** ergene-core
- **Takım Kaptanı:** TheChefMamii
- **Üyeler:** TheChefMamii, ervinnasiri-99, erenuzn5810, SabriEfeTurhat
- **Danışman:** burakyalim
- **Lisans:** Bu repodaki çalışmalar referans repodaki lisans koşullarına tabidir; [LICENSE](LICENSE) dosyasına bakın.
- **Üçüncü taraf model, veri seti ve kütüphaneler:**
  - YOLOX / edgeai-mmdetection (`yolox_s_lite`, Megvii & Texas Instruments, Apache-2.0 / BSD-3-Clause)
  - FOD-A Dataset (UNO Aviation, Academic Research License, arXiv:2110.03072)
  - ONNX Runtime & TI TIDL (`TIDLExecutionProvider`, MIT / TI BSD)
  - OpenCV (Apache-2.0 / BSD-3-Clause)
  - NumPy (BSD-3-Clause)
