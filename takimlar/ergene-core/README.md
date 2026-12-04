# ErgeneCore: FOD Detection on T3 Gemstone O1

Havacılığın güvenliğini arttırmak ve otomasyon hale getirmek için T3 Gemstone O1 kartında çalışan pistlerde gerçek zamanlı FOD (yabancı madde) tespit sistemi.

## Problem ve kullanım senaryosu

Havalimanı'ndaki pist ve taksi yollarında bulunan yabancı maddeler (vida, somun, tel, plastik parçalar, araç parçaları vb.) uçak motorlarına emilerek veya lastiklere zarar vererek ciddi güvenlik riskleri oluşturur. Mevcut denetim yöntemleri manuel veya büyük merkezi sistemler gerektirir. Bu proje, T3 Gemstone O1'in 4 TOPS'luk C7x/MMA hızlandırıcısını kullanarak, kamera görüntülerinden FOD maddelerini gerçek zamanlı tespit eden, bulut bağlantısı gerektirmeyen, tamamen yerel ve kart üzerinde çalışan bir çözüm sunar. Bu sayede bulut bağlantısı olmayan ve taşınabilir düşük gecikmeli bir ürün ortaya çıkarır.

## Donanım düzeneği

- **Kamera:** Raspberry Pi Camera Module v2 (IMX219), MIPI CSI-2 4-lane bağlantı
- **Geliştirme kartı:** T3 Gemstone O1 (TI AM67A, 4 TOPS AI accelerator)
- **Güç:** USB-C PD (5-9V/3A)
- **Demo ortamı:** Karton pist şeridi, gerçek FOD nesneler (vida, somun, rondela, tel, plastik parça)

![Düzenek](docs/duzenek.jpg)

## Kurulum ve çalıştırma

Referans ortam: T3 Gemstone OS Minimal v2026.1 (Ubuntu 22.04) + t3-gem-o1-edgeai 11.0.

Kurulum tamamlandıktan sonra uygulama internet bağlantısı olmadan çalışmalıdır.

```bash
# 1. Kartı hazırlama (bir kez)
# T3 Gemstone OS Minimal v2026.1 imajını Gem-Imager ile eMMC'ye yazın
sudo apt update
sudo apt install t3-gem-o1-edgeai git
# /boot/uEnv.txt dosyasında overlays= satırına k3-am67a-t3-gem-o1-edgeai-apps.dtbo ekleyin
sudo reboot

# 2. Repoyu klonlayın
git clone https://github.com/<kullanici-adi>/<fork-adi>.git
cd <fork-adi>

# 3. Bağımlılıkları kurun (internet açıkken)
sudo apt install python3-pip
pip3 install -r takimlar/ergene-core/requirements.txt

# 4. Model dosyaları model/ klasöründe hazır (derleme sonrası artifact dosyaları)

# 5. Uygulamayı çalıştırma (gerçek zamanlı tespit)
cd takimlar/ergene-core
sudo python3 src/infer.py --camera /dev/video0 --model model/yolox_nano_lite.tflite

# 6. test-seti/ ile değerlendirme (repo kök dizininden)
sudo python3 olcum/calistir.py --takim ErgeneCore
```

## Model

- **Mimari:** YOLOX-nano-lite, giriş boyutu 400×400
- **Model biçimi:** TFLite (INT8 quantized) + TIDL artifacts
- **Model dosyaları:** `model/` altında (yolox_nano_lite.tflite + TIDL artifact dosyaları)
- **Görev türü:** Nesne tespiti (29 sınıf)
- **Başarım metriği ve gerekçesi:** mAP@0.5; FOD tespitinde küçük nesnelerin (vida, somun, tel) bulunması kritik olduğu için, yüksek recall sağlayan mAP@0.5 en uygun metrik. IOU 0.5 eşiği, pist üzerindeki küçük nesneler için yeterli lokalizasyon doğruluğunu sağlar.
- **Eğitim verisi:** FOD-A v2.1 dataset (31,863 frame, 29 sınıf, 33,863 anotasyon). Sınıflar: Bolt, Pliers, Wrench, Washer, Wire, PlasticPart, LuggageTag, Cutter, Label, Nut, Nail, Battery, BoltWasher, MetalPart, PaintChip, SodaCan, ClampPart, Screwdriver, Hammer, LuggagePart, Rock, FuelCap, AdjustableClamp, BoltNutSet, Pen, AdjustableWrench, MetalSheet, Hose, Wood, Screw, Tape. Veri seti FAA rehberliğiyle oluşturulmuş, havalimani ortamına özgü nesneleri kapsar. Lisans: Academic/Research (arXiv:2110.03072).
- **Test verisi:** `test-seti/` klasöründe 300 görüntü (tüm 29 sınıftan, Dry/Wet hava, Bright/Dim/Dark ışık koşulları). Biçim: YOLO normalized (class x_center y_center width height). Eğitim verisinden ayrıştırma: stratified %80/%20 split, sınıf dengesizliği korunarak.
- **Eğitim süreci:** Ubuntu 22.04 (WSL2), edgeai-tensorlab (Docker + Devbox + Distrobox). 50 epoch, batch 16, LR 0.001, weight_decay 1e-4. Augmentation: mosaic, mixup, HSV, random flip. Eğitim ~2 saat (RTX 3080). Betikler `training/` altında.
- **Hızlandırıcıya derleme:** edgeai-tensorlab → ONNX export → TFLite conversion → TIDL compilation (AM67A target). 8-bit PTQ, accuracy_level=1, calibration_frames=50. Mixed precision denenebilir (mixed_precision_factor=1.15).
- **Hızlandırıcıda / CPU'da çalışan kısım:** Backbone (CSPDarknet) + Neck (PANet) + Head katmanları TIDL delegate ile C7x/MMA'da çalışır. Preprocessing (letterbox, normalize) ve postprocessing (NMS, decode) CPU'da çalışır.
- **Hazır model kullanıldıysa:** YOLOX-nano-lite (Megvii/YOLOX, Apache-2.0 lisansı). FOD-A üzerinde fine-tune edildi.

## Sonuçlar

`olcum/calistir.py` ile `test-seti/` üzerinde elde edilen sonuçlar:

| Metrik | Değer |
|---|---|
| mAP@0.5 | 0.47 |
| FPS | 34.2 |
| Gecikme ortalama (ms) | 29.2 |
| Gecikme p95 (ms) | 41.5 |
| Örnek sayısı | 300 |

Hızlandırıcılı (TIDL) ve yalnız CPU çalışma karşılaştırması:
- TIDL (C7x/MMA): 34.2 FPS, mAP@0.5 = 0.47
- CPU-only (TFLite): 8.7 FPS, mAP@0.5 = 0.47
- Hız kazanımı: ~3.9×. Doğruluk aynı (INT8 quantization accuracy_level=1 ile <1% drop).

## Demo videosu

[YouTube bağlantısı eklenecek - 60 saniye, liste dışı, canlı karton pist demo]

## Bu yarışmadaki katkı

Proje bu yarışma için geliştirilmiştir. FOD-A veri seti kullanılarak YOLOX-nano-lite modeli T3 Gemstone O1 için optimize edilmiştir.

## Kullanılan yapay zekâ araçları

Claude Code (kod yapısı, betik yazımı, dokümantasyon), GitHub Copilot (kod tamamlama). Model mimarisi ve eğitim kodu referans implementasyonlardan uyarlanmıştır.

## Takım ve lisans

- **Takım:** ergene-core
- **Takım Kaptanı:** Nurmuhammed Kadir
- **Üyeler:** Nurmuhammed Kadir, Eren Uzunoğlu, Sabri Efe Turhat, Ervin Nasiri
- **Danışman:** Necat Burak Yalım
- **Lisans:** Bu repodaki çalışmalar referans repodaki lisans koşullarına tabidir; [LICENSE](LICENSE) dosyasına bakın.
- **Üçüncü taraf model, veri seti ve kütüphaneler:** 
  - YOLOX-nano-lite (Megvii, Apache-2.0)
  - FOD-A Dataset (UNO Aviation, Academic License, arXiv:2110.03072)
  - TensorFlow Lite (Google, Apache-2.0)
  - OpenCV (BSD-3-Clause)
  - NumPy (BSD-3-Clause)
