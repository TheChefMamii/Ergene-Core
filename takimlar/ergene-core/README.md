# ErgeneCore: FOD Detection on T3 Gemstone O1

Havacılık güvenliğini artırmak amacıyla T3 Gemstone O1 kartı üzerinde pist ve taksi yollarındaki yabancı maddeleri (FOD) gerçek zamanlı tespit eden yerel Edge AI sistemi.

## Problem ve kullanım senaryosu

Havalimanı pist ve taksi yollarındaki vida, somun, rondela, tel, el aleti ve plastik kalıntı gibi yabancı maddeler (FOD) uçak motorlarına emilerek veya lastiklere zarar vererek ciddi uçuş güvenliği riskleri oluşturur. Geleneksel denetim yöntemleri manuel kontrole veya yüksek bant genişliği gerektiren merkezi sunuculara dayanır.

Bu proje, Texas Instruments AM67A işlemcili T3 Gemstone O1 kartının 4 TOPS gücündeki C7x DSP / MMA derin öğrenme hızlandırıcısını kullanarak FOD tespitini tamamen kart üzerinde, bulut bağlantısı olmadan ve düşük gecikmeyle gerçekleştirir. İki aşamalı hibrit çıkarım mimarisi:

1. Donanım hızlandırıcılı tam-graf evrişimsel algılama (`YOLOX-tiny-lite` + `uint8` giriş dönüşümü + TIDL INT8 / karma hassasiyet; canlı kamerada çift C7x mevcutsa `c7x_1` tam kare + `c7x_2` merkez pist yakınlaştırma `--dual-zoom`).
2. FOD problemine özgü CPU üzerinde çalışan sınıf oylamalı iki aşamalı ByteTrack tarzı zamansal kalıcılık takibi (`FODTracker`), durağan/hareketli ayrımı, kart üstü `ICM-20948` SPI IMU sarsıntı koruması, 3×3 pist sektör haritası, kalıcı olay günlüğü ve kanıt fotoğrafı kayıtlı canlı Web FOD Radar arayüzü.

## Donanım düzeneği

- **Geliştirme kartı:** T3 Gemstone O1 (TI AM67A, 4 TOPS C7x/MMA hızlandırıcı)
- **Kamera:** Logitech HD 720p USB UVC Kamera (USB 2.0, V4L2 MJPG 1280×720 @ 30 FPS, `/dev/video-usb-cam0` / `/dev/v4l/by-id` öncelikli otomatik tarama ve USB yeniden bağlanma koruması)
- **Yardımcı Sensör:** T3 Gemstone O1 dahili 9 eksen `ICM-20948` SPI IMU (`/dev/spidev0.3` üzerinden sarsıntı algılama, sensör yoksa otomatik devre dışı)
- **Güç:** USB-C PD (5-9V / 3A)
- **Demo ortamı:** Pist şeridi maketi, gerçek FOD nesneleri (vida, somun, rondela, tel, el aletleri, plastik parçalar) ve Minimal OS üzerinden tarayıcıyla izlenen yerel Web FOD Radar paneli (`http://<o1-ip>:8080`)

![Düzenek](docs/duzenek.jpg)

## Kurulum ve çalıştırma

Referans ortam: T3 Gemstone OS Minimal v2026.1 (Ubuntu 22.04) + t3-gem-o1-edgeai 11.0.

Kurulum tamamlandıktan sonra uygulama internet bağlantısı olmadan çalışmalıdır.

```bash
git clone https://github.com/TheChefMamii/Ergene-Core.git
cd Ergene-Core
pip3 install -r takimlar/ergene-core/requirements.txt
sudo python3 takimlar/ergene-core/src/infer.py --camera auto --web-port 8080 --model takimlar/ergene-core/model/model.onnx --artifacts takimlar/ergene-core/model/artifacts --classes takimlar/ergene-core/model/siniflar.txt --enhance-lowlight
sudo python3 olcum/calistir.py --takim ergene-core
```

## Model

- **Mimari:** YOLOX-tiny-lite (`CSPDarknet` + `YOLOXPAFPN` + `YOLOXHead`, `ReLU` aktivasyonu, `widen_factor=0.375`), giriş boyutu `416×416` BGR (`uint8`, `[0, 255]`, sol-üst köşe hizalı letterbox, dolgu değeri `114`).
- **Model biçimi:** ONNX (`model.onnx`, graf girişi `uint8` → dahili `Cast` ile tam-graf C7x aktarımı) + `model.prototxt` + TI TIDL AM67A derlenmiş artifact klasörü (`model/artifacts/`).
- **Model dosyaları:** `takimlar/ergene-core/model/` altında (`model.onnx`, `model.prototxt`, `artifacts/`, `siniflar.txt` veya büyük dosyalar için `indir.txt`).
- **Görev türü:** Nesne tespiti (31 sınıf).
- **Başarım metriği ve gerekçesi:** Ana metrik `mAP@0.5`; pist üzerindeki vida, somun, çivi ve tel gibi milimetrik nesnelerde kaçırılan her cisim motor hasarı riski taşıdığı için 0.5 IoU eşiğinde yüksek geri çağırma (recall) ve sınıf dengeli doğruluk en uygun ölçüttür. İkincil metrikler olarak `mAP@0.5:0.95`, `AR@100`, `FPS`, ortalama gecikme (ms) ve p95 gecikme (ms) raporlanır.
- **Eğitim verisi:** FOD-A v2.1 veri seti (arXiv:2110.03072, Academic/Research lisansı, 400×400, 31 sınıf: `AdjustableClamp`, `AdjustableWrench`, `Battery`, `Bolt`, `BoltNutSet`, `BoltWasher`, `ClampPart`, `Cutter`, `FuelCap`, `Hammer`, `Hose`, `Label`, `LuggagePart`, `LuggageTag`, `MetalPart`, `MetalSheet`, `Nail`, `Nut`, `PaintChip`, `Pen`, `PlasticPart`, `Pliers`, `Rock`, `Screw`, `Screwdriver`, `SodaCan`, `Tape`, `Washer`, `Wire`, `Wood`, `Wrench`).
- **Test verisi ve veri sızıntısı önleme:** `test-seti/` klasöründe YOLO normalize biçiminde 300 görüntü ve etiket bulunur (`siniflar.txt`, `goruntuler/`, `etiketler/`). FOD-A 151 video sekansının 15 FPS ardışık karelerinden oluştuğu için rastgele kare bölmesi zamansal veri sızıntısına (data leakage) yol açmaktadır. Bu projede 28 çoklu-sekans sınıfı tamamen ayrık video sekanslarıyla (~%80 eğitim / ~%20 doğrulama) bölünmüş, tek sekanslı 3 sınıfta (`AdjustableWrench`, `Tape`, `Wood`) ise ilk %72 eğitim ve son %18 doğrulama arasına %10'luk zamansal karantina tamponu bırakılmıştır. `test-seti/` yalnızca sızıntısız doğrulama kümesinden, 31 sınıfı ve 6 çevre koşulunu (`Dry/Wet × Bright/Dim/Dark`) kapsayacak şekilde üretilmiştir.
- **Eğitim süreci:** `edgeai-tensorlab` (`edgeai-mmdetection`) altyapısıyla `YOLOX-tiny-lite` üzerinde 45 epoch fine-tuning. Küçük FOD nesnelerinin yok olmasını önlemek için `RandomAffine` ölçek aralığı `(0.5, 1.5)` ile sınırlandırılmış, iç mekân ve masaüstü zemin genellemesi için genişletilmiş `YOLOXHSVRandomAug(hue_delta=10, saturation_delta=45, value_delta=45)` uygulanmış, 31 sınıf arasındaki dengesizliği gidermek için LVIS tekrar katsayılı (repeat-factor) örnekleme kullanılmış ve seyrek sınıflar dışındaki uzun video sekansları 2 adımlı zamansal seyreltmeyle dengelenmiştir. Eğitim betiği `training/train.py` altındadır.
- **Hızlandırıcıya derleme:** TI `tidl-tools` (`11_00_06_00`, hedef `AM67A`, `platform=J7`, `version=11.1`, `c7x_firmware_version=11_00_00_00`) ile `TIDLCompilationProvider` kullanılarak 8-bit per-channel PTQ (`quantization_scale_type=4`) + ilk konvolüsyon ve 9 tespit başı katmanında 16-bit karma hassasiyet (`output_feature_16bit_names_list`) uygulanmıştır. Kalibrasyon kümesi tüm 31 sınıfı ve 6 hava/ışık koşulunu kapsayan 64 katmanlı örnekten oluşur.
- **Hızlandırıcıda / CPU'da çalışan kısım:** `uint8 → float` giriş dönüşümü (`Cast`), `CSPDarknet` omurgası, `YOLOXPAFPN` boyun katmanları, `YOLOXHead` konvolüsyonları ve kutu çözme/NMS (`TIDL_DetectionOutputLayer`) düğümlerinin tamamı ONNX Runtime `TIDLExecutionProvider` ile AM67A C7x/MMA hızlandırıcısında çalışır (benchmark modunda 2× C7x paralel oturum, canlı kamerada isteğe bağlı `c7x_1` tam kare + `c7x_2` merkez yakınlaştırma `--dual-zoom`). Sol-üst köşe hizalı yeniden boyutlandırma (`preprocess_corner`), isteğe bağlı düşük ışık LUT gamma iyileştirmesi (`apply_lowlight_lut`), çıktı koordinat ölçekleme (`decode_outputs`), sınıf oylamalı iki aşamalı FOD kalıcılık takibi (`FODTracker`), `ICM-20948` SPI IMU sarsıntı koruması, 3×3 pist sektör haritası, kalıcı olay günlüğü ve gömülü MJPEG Web FOD Radar sunucusu ARM CPU üzerinde çalışır.
- **Hazır model kullanıldıysa:** TI `edgeai-modelzoo` `yolox_tiny_lite_416x416_20220217_checkpoint.pth` (Megvii YOLOX tabanlı, Apache-2.0 lisansı) FOD-A veri seti üzerinde yeniden eğitilmiştir.

## Sonuçlar

300 görüntülük sızıntısız FOD-A test seti (`test-seti/`) üzerinde gerçek **T3 Gemstone O1 (`TI AM67A / J722S`, `t3-gem-o1-edgeai 11.0`, `SDK 11_00_00`)** donanım ölçümleri ve TI `edgeai-tidl-tools 11_00_06_00` (`1` alt grafik, `270/270` düğüm C7x+MMA üzerinde, `0` CPU fallback, `3.21 GMAC`, ~26.9 MB model + artifact) sonuçları aşağıdadır:

| Çalışma Modu (T3 Gemstone O1 Donanımı) | `mAP@0.5` | `mAP@0.5:0.95` | `AR@100` | `FPS` | Gecikme ort / p95 (ms) | Saf C7x (`c7x_ort_ms`) | Hızlanma |
|---|---|---|---|---|---|---|---|
| **Çift C7x+MMA (`c7x_1 + c7x_2`, 4 TOPS — Resmi `calistir.py`)** | **`0.6229`** | **`0.5176`** | **`0.5798`** | **`111.7 FPS`** | **`14.7 / 16.5 ms`** | **`12.42 ms`** | **`93.1×`** |
| **Tek C7x+MMA (`c7x_1`, 2 TOPS — `--cores 1`)** | `0.6229` | `0.5176` | `0.5798` | `72.7 FPS` | `13.8 / 14.9 ms` | `11.89 ms` | `60.6×` |
| **ARM Cortex-A53 CPU (FP32 — `--cpu-only`)** | `0.6308` | `0.5266` | `0.6046` | `1.2 FPS` | `842.1 / 1792.0 ms` | — | `1.0×` |

- **Niceleme ve hızlanma dengesi (O1 ARM FP32 → AM67A INT8+16-bit):** `mAP@0.5` yalnızca `-0.0079` (`%98.7` doğruluk korunumu) farkla **93.1× daha yüksek iş hacmi** (`1.2 FPS → 111.7 FPS`) ve **57.3× daha düşük ortalama gecikme** (`842.1 ms → 14.7 ms`) elde edilmiştir.
- **Tam-graf C7x aktarımı ve bellek güvenliği:** `uint8` giriş katmanı ve tespit başı 16-bit karma hassasiyeti sayesinde tüm graf (`270/270` düğüm) tek alt-grafta (`subgraph_0`) donanıma derlenmiştir (`0` CPU fallback; resmi jüri koşumunda `DDR_SHARED_MEM: 16 alloc / 16 free`, `0` bellek sızıntısı, toplam `7.41 sn`).
- **Çift C7x çekirdek ölçeklenmesi:** Tek C7x (`72.7 FPS`) yerine çift C7x paralel oturum (`111.7 FPS`) kullanılarak donanım üzerinde **+%53.6** gerçek ek performans kazanımı doğrulanmıştır.

## Demo videosu

YouTube bağlantısı T3 Gemstone O1 kartı üzerinde canlı pist demosu çekildikten sonra eklenecektir (30–90 saniye, kesintisiz ve kurgusuz çekim).

## Bu yarışmadaki katkı

Proje bu yarışma için geliştirilmiştir. FOD-A veri setindeki zamansal veri sızıntısı video sekansı ayrıştırmasıyla giderilmiş, `YOLOX-tiny-lite` modeli küçük FOD nesneleri, sınıf dengesizliği ve iç mekân zemin genellemesi için yeniden yapılandırılmış, `uint8` giriş ve ilk/başlık katmanları 16-bit karma hassasiyetle TI AM67A C7x/MMA hızlandırıcısına derlenmiş; ayrıca iki aşamalı FOD kalıcılık takibi, 3 katmanlı havacılık tehlike sınıflandırması ve Minimal OS uyumlu gömülü Web FOD Radar arayüzü geliştirilmiştir.

## Kullanılan yapay zekâ araçları

Proje geliştirme sürecinde kod denetimi, veri sızıntısı analizi, çıkarım ve takip algoritması tasarımı ile dokümantasyon düzenlemelerinde yapay zekâ kodlama asistanlarından yararlanılmıştır.

## Takım ve lisans

- **Takım:** ergene-core
- **Takım Kaptanı:** TheChefMamii
- **Üyeler:** TheChefMamii, ervinnasiri-99, erenuzn5810
- **Danışman:** var
- **Lisans:** Bu repodaki çalışmalar referans repodaki lisans koşullarına tabidir; [LICENSE](LICENSE) dosyasına bakın.
- **Üçüncü taraf model, veri seti ve kütüphaneler:**
  - YOLOX / edgeai-mmdetection (`yolox_tiny_lite`, Megvii & Texas Instruments, Apache-2.0 / BSD-3-Clause)
  - FOD-A Dataset (UNO Aviation, Academic Research License, arXiv:2110.03072)
  - ONNX Runtime & TI TIDL (`TIDLExecutionProvider`, MIT / TI BSD)
  - OpenCV (Apache-2.0 / BSD-3-Clause)
  - NumPy (BSD-3-Clause)
