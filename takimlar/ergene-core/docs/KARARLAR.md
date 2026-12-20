# Ergene-Core — Mimari Karar Günlüğü (ADR)

Bu belge, T3 Gemstone O1 (`TI AM67A / J722S`) üzerinde çalışan **Ergene-Core FOD Algılama ve Pist Güvenlik Sistemi** tasarımında alınan temel mühendislik kararlarını, değerlendirilen alternatifleri ve ölçülen gerekçeleri özetler.

---

## ADR-01: Model Mimarisi ve Lisans Seçimi (`YOLOX-s-lite`, Apache-2.0 / BSD-3)
- **Karar:** `edgeai-mmdetection` tabanlı **`YOLOX-s-lite` (`416×416`)** (erken Faz 1 prototipi `YOLOX-tiny-lite` yerine).
- **Gerekçe:**
  - `ReLU` aktivasyonları ve TI-dostu katman yapısı sayesinde AM67A `C7x+MMA` hızlandırıcısında **`270/270` düğüm tek alt-graf (`subgraph_0`)** ve **`0` CPU fallback** ile çalışır.
  - `Ultralytics / AGPL-3.0` lisans çakışması riski sıfırdır; tamamen temiz Apache-2.0 / BSD-3 / MIT uyumludur.
  - Resmi T3 Gemstone geliştirici tavsiyesiyle (`community.t3gemstone.org/t/999`) birebir örtüşür.

## ADR-02: TIDL Derleme Sürümü ve Firmware İmzası (`11_00_06_00` → `0x20250429`)
- **Karar:** Yalnızca `edgeai-tidl-tools 11_00_06_00` ve `advanced_options:c7x_firmware_version = 11_00_00_00` kullanılır; `11_00_08_00` yasaktır.
- **Gerekçe:** O1 kartındaki `t3-gem-o1-edgeai 11.0` RTOS C7x firmware'i yalnızca `0x20250429` ikili başlığını kabul eder. Ayrıca ilk `Conv` ve 9 tespit başı katmanı (`output_feature_16bit_names_list`: `1, 165, 166, 164, 179, 180, 178, 192, 193, 191`) 16-bit hassasiyette tutularak INT8 kuantalama kaybı `< %1` düzeyinde sınırlandırılmıştır.

## ADR-03: `UINT8` Giriş Sarmalayıcısı ve Sıfır-Kopya `PreprocessBuffer`
- **Karar:** ONNX grafiğinin girişine `UINT8 → Cast(FLOAT)` düğümü eklenir; çalışma zamanında `engine.py` içindeki `PreprocessBuffer` yeniden tahsis yapmadan bitişik `[1, 3, 416, 416]` `uint8` tensör üretir ve düşük ışık LUT dönüşümü `cv2.resize` **sonrası** küçültülmüş ROI üzerinde yerinde (`dst=roi`) uygulanır.
- **Gerekçe:** ARM Cortex-A53 üzerinde kare başına bellek bant genişliği ve kopyalama yükü 4× azalır; düşük ışık LUT alanı `640×480` → `416×312` (~2.4×) veya `1280×720` → `416×234` (~9.5×) küçülürken `test-seti/` doğruluğu bit-birebir korunur.

## ADR-04: Çift C7x+MMA (`4 TOPS`) Paralel İşleme ve Foveated Zoom
- **Karar:**
  - `degerlendir.sh` benchmark modunda 2× `TIDLExecutionProvider` oturumu paralel kuyrukla çalıştırılır (**`~103 FPS`** `YOLOX-s-lite`, ARM CPU `1.2 FPS`'e göre **`86×`** hızlanma).
  - Canlı kamera modunda `c7x_1` tam kareyi tararken `c7x_2` eşzamanlı olarak pist merkez bölgesine yakınlaştırma (`--dual-zoom`) uygular; `c7x_2` tarafında beklenmedik bir IPC hatası olursa sistem otomatik tek C7x'e düşerek yayını kesmez.
  - `--display` açıkken bir önceki karenin `cv2.imshow` çizimi, yeni karenin C7x çıkarımıyla paralel yürütülür.

## ADR-05: Sızıntısız Veri Bölünmesi (`leakfree_split.json`) ve Boş Zemin Negatifleri
- **Karar:** `test-seti/` (300 FOD-A görüntüsü, 31 sınıfın tamamı temsil edilir) eğitim, doğrulama ve 64 görüntülük INT8 kalibrasyonundan kesin olarak ayrılmıştır (`disjoint = True`).
- **Gerekçe:** Veri sızıntısız gerçek genelleme ölçümü garanti edilir; ayrıca `model.prototxt` eşiğinin `0.05 → 0.01` çekilmesi canlı `conf >= 0.30/0.40` yanlış alarm sayısını (`FP/img`) hiç artırmadan `mAP@0.5` (`+0.0060`) ve `AR@100` (`+0.0157`) kazancı sağlamıştır.

## ADR-06: Saha Kararlılığı (`FODTracker`, `StaticBackgroundCalibrator`, `ICM-20948`, UDP & Web Radar)
- **Karar:**
  - `FODTracker`: Aday izler için sıkı onay, onaylı küçük FOD izleri (`Washer`/`Nut`/`Bolt`) için çapraz-sınıf merkez-mesafe koruması ve IMU sarsıntısında yanlış `MOVING` bastırması.
  - `StaticBackgroundCalibrator` (`--calibrate-bg`): Demo başında statik gölge/parlama kaynaklı tekrarlayan hayalet kutuları öğrenip maskeler.
  - `IncidentManager` + `AsyncJpegEncoder` + `UdpTelemetrySender` (`--udp-json`): Disk yazımı, JPEG kodlama ve UDP telemetri ana çıkarım döngüsünü bloklamadan çalışır.
  - `kurulum.sh` + `model/SHA256SUMS`: İnternetsiz (`unshare --net`) jüri ortamında indirme yapmadan model bütünlüğünü ve `TIDLExecutionProvider` durumunu doğrular.
