# `src/` — Çıkarım, Takip, Kamera ISP ve Web FOD Radar Kaynak Kodu

- [infer.py](infer.py): Ana giriş noktası — jüri toplu benchmark (`--test-seti`) ve canlı Dual-C7x kamera/Web Radar döngüsü (`--camera`, `--web-port`), CS2 Chams siluet görselleştirme ve dinamik yakınlaştırma (`c7x_2`).
- [engine.py](engine.py): TI AM67A `TIDLExecutionProvider` (1×/2× C7x+MMA) oturum havuzu, sıfır-kopya `PreprocessBuffer`, YOLOX kutu çözücü ve COCO `mAP@0.5` / tek-sınıf `fod_ap_50` değerlendirici.
- [tracker.py](tracker.py): `FODTracker` (histerezisli çoklu nesne takibi, hızlı silinme), `StaticBackgroundCalibrator` (`BG-REF` piksel referansı + şerit bastırma), `ICM20948Monitor` SPI IMU sarsıntı filtresi ve risk/sektör mantığı.
- [camera.py](camera.py): `OV5647` CSI 10-bit RAW (`BG10`) + UVC/video kaynak yöneticisi, `CameraISPController` (geometri, AWB, gamma, profiller) ve `LatestCameraReader`.
- [web_radar.py](web_radar.py): Canlı MJPEG Web FOD Radar kokpiti, `/calibrate` oto-etiket stüdyosu, asenkron JPEG kodlayıcı, kanıt/video kaydı ve REST/UDP-JSON telemetri.
- [self_test.py](self_test.py): Bağımsız uçtan uca yazılım ve değerlendirme bütünlük doğrulama betiği.
