# Ergene Core — Mimari ve Mühendislik Karar Kayıtları (ADR)

Bu belge, **Ergene Core** FOD (Foreign Object Debris) tespit sisteminde alınan kritik model, veri, TIDL hızlandırıcı ve canlı çalışma zamanı kararlarını **kanıta dayalı gerekçeleriyle** kayıt altına alır.

---

## ADR-001: Model Mimarisi ve Temiz Lisans Hattı (`YOLOX-lite`, Apache-2.0 / BSD-3)
- **Karar:** `SiLU` yerine `ReLU` kullanan TI `edgeai-mmdetection` **`YOLOX-lite`** ailesi (`YOLOX-tiny-lite` 416×416 temel; `YOLOX-s-lite` 416×416 kapasite adayı) seçilmiştir.
- **Gerekçe:**
  1. `ReLU` + standart `3×3` evrişim yapısı TI AM67A C7x/MMA derleyicisinde **%100 tek alt-graf (`0` CPU fallback)** garantisi verir.
  2. Yarışma referans reposu `MIT` lisanslıdır (`olcum/kontrol.py`). `Ultralytics` tabanlı `AGPL-3.0` ağırlıklarıyla lisans çelişkisine girmemek için tamamen **Apache-2.0 / BSD-3** (`Megvii YOLOX` + `TI edgeai-modelzoo`) hattında kalınmıştır.

## ADR-002: Zamansal Veri Sızıntısı Önleme (`leakfree_split`)
- **Karar:** `FOD-A v2.1` veri seti `15 FPS` video sekanslarından oluştuğu için rastgele kare bölmesi yasaklanmıştır. 28 çoklu-sekans sınıfı **tamamen ayrık video sekanslarıyla** (~%80 eğitim / ~%20 doğrulama), 3 tek-sekanslı sınıf (`AdjustableWrench`, `Tape`, `Wood`) ise ilk %72 eğitim ile son %18 doğrulama arasına **%10 zamansal karantina tamponu** konarak bölünmüştür.
- **Gerekçe:** Rastgele kare bölmesi aynı nesnenin 66 ms sonraki karesini teste koyarak `mAP`'i yapay şişirir. Tüm test seti yalnızca ayrık doğrulama sekanslarından üretilmiş ve eğitim/kalibrasyonda hiç kullanılmamıştır (`disjoint = True`).

## ADR-003: TIDL `11_00_06_00` (`0x20250429`), `uint8` Giriş ve 16-bit Başlık Karma Hassasiyeti
- **Karar:** Model girişi doğrudan `uint8` `[1, 3, 416, 416]` (`Cast` düğümü graf başında) olarak dışa aktarılmış; TI `edgeai-tidl-tools 11_00_06_00` (`c7x_firmware_version=11_00_00_00`) ile 8-bit asimetrik kanal-başına PTQ (`quantization_scale_type=4`) + ilk evrişim ve 9 tespit başı katmanı **16-bit karma hassasiyet** ile derlenmiştir.
- **Gerekçe:**
  1. T3 Gemstone OS Minimal v2026.1 (`t3-gem-o1-edgeai 11.0`) RTOS firmware'i **`0x20250429`** başlığını bekler; daha yeni araç sürümleri kartta uyumsuzluk üretir.
  2. `uint8` giriş ARM Cortex-A53'teki kare-başına `float32` dönüşüm maliyetini ortadan kaldırır.
  3. 16-bit tespit başı sayesinde O1 donanımında FP32 (`0.6308`) → TIDL (`0.6229`) doğruluk kaybı yalnızca **`-0.0079`** (`%98.7` korunum) ile sınırlı kalmıştır.

## ADR-004: `model.prototxt` `confidence_threshold: 0.05 → 0.01` Ayarı
- **Karar:** `model.prototxt` içindeki `TIDL_DetectionOutputLayer` alt güven sınırı `0.05`'ten `0.01`'e çekilmiştir (`exp/model-v2`).
- **Gerekçe:** COCO PR eğrisi değerlendirmesi `--conf 0.01` beklerken `0.05` donanım kesmesi `0.01–0.05` aralığındaki geçerli kutuları erken eliyordu. Ağırlıkları değiştirmeden x86 TIDL emülatöründe `mAP@0.5` **`+0.0060`** (`0.6163 → 0.6223`), `AR@100` **`+0.0157`** (`0.5762 → 0.5919`) artmış; canlı çalışma eşiklerinde (`conf >= 0.30` / `0.40`) yanlış alarm sayısı (`FP/img`) **birebir sabit** kalmıştır.

## ADR-005: Çift C7x (4 TOPS) Paralel Ölçekleme ve Canlı `--dual-zoom`
- **Karar:** AM67A'daki her iki C7x+MMA çekirdeği (`core_number=1` ve `core_number=2`) eşzamanlı oturum havuzuyla kullanılır:
  - **Benchmark (`olcum/calistir.py`):** 2× C7x paralel çıkarım → gerçek O1'de **`72.7 FPS → 111.7 FPS`** (`+%53.6` gerçek çekirdek ölçeklenmesi, ARM CPU'ya göre **`93.1×`**).
  - **Canlı Kamera (`--dual-zoom`):** `c7x_1` tam kare pist tararken `c7x_2` aynı anda merkez pist bölgesini sıfır letterbox kaybıyla yüksek çözünürlüklü tarar (720p yayında `10 px` kalan mikro `Washer`/`Nut`/`Screw` nesneleri için ~2× piksel kazanımı).
- **Güvenlik:** `c7x_2` ardışık hata verirse sistem otomatik tek-C7x (`c7x_1`) moduna düşerek kesintisiz çalışmaya devam eder.

## ADR-006: `FODTracker`, `ICM-20948` SPI IMU Sarsıntı Koruması ve Boş Pist Kalibrasyonu
- **Karar:** Tek karelik anlık gürültüyü bastırmak için 2 aşamalı ByteTrack tarzı `FODTracker` (`min_hits=3`, `%15` sönümlü sınıf oylaması), kart üstü `ICM-20948` (`/dev/spidev0.3`) sarsıntı algılama ve isteğe bağlı **`--calibrate-bg <sn>`** statik arka plan bastırma katmanı eklenmiştir.
- **Gerekçe:** Parlak zemin veya kamera titreşimi kaynaklı geçici sahte alarmlar havalimanı pist operasyonunda kabul edilemez. Boş pist kalibrasyonu yalnızca düşük/benzer güvenle tekrarlayan statik bölgeleri maskeler (`score <= max_bg + 0.15`); aynı noktaya gerçek bir metalik FOD bırakıldığında yüksek güvenle tespit edilmeye devam eder.

## ADR-007: Modüler Çalışma Zamanı, Asenkron Web FOD Radar ve `UDP-JSON` Telemetri
- **Karar:** Çıkarım hattı 5 modüle ayrılmış (`engine.py`, `camera.py`, `tracker.py`, `web_radar.py`, `infer.py`), JPEG kodlama ve kanıt fotoğrafı disk yazımı arka plan iş parçacıklarına alınmış, havalimanı kontrol/otonom süpürücü entegrasyonu için bloklamayan **`--udp-json <host:port>`** telemetri akışı eklenmiştir.
- **Gerekçe:** ARM Cortex-A53 ana döngüsünde senkron disk I/O veya JPEG kodlama gecikmesi oluşmasını engeller; tüm arayüz internetsiz yerel ağda (`:8080`) çalışır.

## ADR-008: Kendi Saha Verisi ve `YOLOX-s-lite` Kabul Kapısı
- **Karar:** `YOLOX-s-lite` ve gerçek ıslak/kuru asfalt + boş pist verileri izole deney dalında (`exp/model-v2`) eğitilip şu 4 kapıyı geçerse `main`'e alınır: (1) `mAP@0.5` anlamlı artış, (2) O1 Dual-C7x `>= 40 FPS`, (3) `0x20250429` + `0` CPU fallback, (4) canlı `FP/img` iyileşmesi. Aksi halde doğrulanmış `YOLOX-tiny-lite` (`cand_0.01`) korunur.
