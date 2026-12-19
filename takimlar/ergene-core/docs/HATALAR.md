# Ergene-Core — Hata Listesi ve Pazar Sabahı Final Teslim Görevleri (`HEAD: 5d4e24b`, YOLOX-s-lite v10)

> **Hedef:** Okuldaki RTX 5060 bilgisayarda çalışan AI ajanının (Antigravity) Pazar sabahı (20 Aralık 2026) bu dalı (`hatalar`) çekip aşağıda açık kalan **Pazar Sabahı 1.'lik ve Final Teslim Paketi (`PAZAR-01` .. `PAZAR-10`)** görevlerini sırayla, eksiksiz uygulaması için hazırlanmıştır.
>
> **GÜNCEL YETKİ VE KISITLAR (19 Aralık 2026 Güncellemesi):**
> - **YETKİLİ:** `takimlar/ergene-core/README.md`, `model/README.md`, `docs/DENEY_RAPORU.md` dosyalarını **final `v10` O1 ölçümüyle birebir senkronize edebilirsin** ve `README.md` altına rakip adı geçmeden nesnel **Geliştirme Kronolojisi** tablosu ekleyebilirsin.
> - **YETKİLİ:** Resmi `t3gemstone/challenge-01` PR'ı için `upstream/main` üzerinden **tek temiz, anonim commit'li `submit/ergene-core` teslim dalı** oluşturabilirsin (`docs/HATALAR.md` bu PR dalından silinecek, `hatalar` dalında kalacak).
> - **KRİTİK:** `origin/main` dalındaki 26 Kas → 20 Ara tarihli commit geçmişini **ASLA silme/rebase/force-push etme** (etik inceleme için zaman damgalı kanıt).
> - **DOKUNMA (Kilit):** `takimlar/ergene-core/test-seti/` ve `takimlar/ergene-core/model/` içindeki `v10` ağırlıklarını **ezme** (`PAZAR-07` opsiyonel `V11` denemesi yalnızca ayrı klasörde yapılır ve tüm testlerde `V10`'u geçmedikçe terfi ettirilmez).
> - **DOKUNMA:** `5d4e24b` ile eklenen gizli çevrimdışı `/anime` UI modunu **KORU** (kaldırma).
> - **ŞARTNAME MD. 8 (PII / ANONİMLİK):** `README.md` içindeki anonimleştirilmiş GitHub kullanıcı adlarını (`TheChefMamii`, `ervinnasiri-99`, `erenuzn5810`) ve `Danışman: var` bilgisini **KORU**; hiçbir dosya veya commit yazarında gerçek ad-soyad / e-posta (PII) bulunmasın.
> - `olcum/kontrol.py --takim ergene-core` **0 hata / 0 uyarı** geçmek zorundadır.

---

## P1 — Yüksek Öncelikli Kod, Çalışma Zamanı ve Tekrarlanabilirlik Hataları

### [x] HATA-01: USB Kamera ve Video Dosyalarında Çift-Gamma (`x^0.52`) + Aşırı Canlılık Bozulması
- **Dosyalar:**
  - `takimlar/ergene-core/src/camera.py` (satır `22–45`, `111–134`, `262–271`, `299–365`)
  - `takimlar/ergene-core/src/infer.py` (satır `428–433`, `813–814`)
- **Kök Neden:**
  - `CAMERA_ISP_DEFAULTS` lineer 10-bit RAW `OV5647` CSI sensörü için ayarlı: `"gamma": 0.52`, `"vibrance": 1.55`.
  - `infer.py:813-814`: `if not is_csi_cam: frame = camera_isp.apply_to_frame(frame, is_raw_csi=False)` çağrısı, zaten sRGB gamma uygulanmış olan Logitech C310 USB kamera, RTSP ve `.mp4` video karelerine **ikinci kez** `cv2.LUT(out, gamma_lut)` (`x^0.52`) ve `vibrance=1.55` CCM matrisi uygular (`camera.py:346-358`).
  - Sonuç: USB kamera veya video dosyasıyla açıldığında tüm görüntüler aşırı parlak/yıkanmış olur ve modelin doğruluğu bozulur.
- **Beklenen Düzeltme:**
  - `CameraISPController` için `is_raw_csi` (veya `source_type="csi"|"uvc"`) farkındalığı ekle:
    - Non-CSI (`is_raw_csi=False`) kaynaklarda varsayılanlar `gamma=1.0`, `vibrance=1.0` olmalı (`CAMERA_ISP_UVC_DEFAULTS` veya `defaults` parametresi).
    - `reset()` ve `siyah_pist` preset'i non-CSI kaynakta çift gamma uygulamamalı (veya `apply_to_frame(is_raw_csi=False)` içinde `gamma` yalnızca kullanıcı `1.0` dışına çektiyse uygulanmalı).
  - Mevcut `OV5647` CSI (`is_raw_csi=True`) davranışı (`gamma=0.52`, `vibrance=1.55`) aynen korunmalı.
  - `tests/test_core_logic.py` içine non-CSI varsayılan karede renk/parlaklık bozulmadığını doğrulayan test ekle.

---

### [x] HATA-02: `StaticBackgroundCalibrator` Lock Dışı Çağrı → Canlı Yayında `TypeError` Çökme Riski
- **Dosyalar:**
  - `takimlar/ergene-core/src/infer.py` (satır `844`, `879`, `990–994`)
  - `takimlar/ergene-core/src/tracker.py` (satır `564–638`)
- **Kök Neden:**
  - Web HTTP iş parçacığı `clear_calibration()` çağırdığında `self._start_ts = None` yapar (`tracker.py:600`).
  - Ana çıkarım döngüsü `bg_calibrator._lock` almadan `bg_calibrator.is_calibrating(now_mono)` (`infer.py:879, 992`) ve `bg_calibrator.remaining_sec(now_mono)` (`infer.py:991`) çağırır.
  - Kalibrasyon sürerken kullanıcı Web arayüzünden "Maskeyi sil" butonuna basarsa `remaining_sec()` içindeki `float(now) - self._start_ts` satırı **`TypeError: unsupported operand type(s) for -: 'float' and 'NoneType'`** fırlatarak canlı yayını çökertir.
- **Beklenen Düzeltme:**
  - `infer.py` ana döngüsünde `bg_snap = bg_calibrator.status_snapshot(now_mono)` (zaten `self._lock` ile korumalı) kullan; `bg_snap["calibrating"]`, `bg_snap["remaining_sec"]`, `bg_snap["has_reference"]`, `bg_snap["mask_count"]`, `bg_snap["enabled"]` alanlarını oku.
  - Ayrıca `tracker.py` içinde `remaining_sec()` içinde `start_ts = self._start_ts` yerel kopyası alıp `None` kontrolü yap, `has_pixel_reference` / `mask_count` özelliklerini de güvenli hale getir.
  - `tests/test_core_logic.py`'ye eşzamanlı `clear_calibration()` + `status_snapshot()` stres testi ekle.

---

### [x] HATA-03: `bg_ref.npz` 2D/3D Şekil Çökmesi ve ISP Geometri Değişiminde Bayat `BG-REF`
- **Dosyalar:**
  - `takimlar/ergene-core/src/tracker.py` (satır `539–562`, `707–726`)
  - `takimlar/ergene-core/src/infer.py` (satır `572–592`)
- **Kök Neden:**
  1. `StaticBackgroundCalibrator._load_persisted()` (`tracker.py:545`) yalnızca `if rg.shape[:2] != (self._REF_H, self._REF_W): return False` kontrol ediyor; **`rg.ndim != 3 or rg.shape[2] != 3`** kontrolü yok! Diskte önceki sürümden kalma 2D gri `(180, 320)` `bg_ref.npz` varsa `_compute_diff_map` satır `714`'te `g - self._ref_max` (`(180,320,3) - (180,320)`) **`ValueError`** ile çöker. Aynı şekilde `_ref_min`, `_ref_max`, `_ref_noise` şekillerinin de `rg.shape` ile eşleştiği doğrulanmalı.
  2. Web Kamera ISP Stüdyosu'ndan `flip_h`, `flip_v`, `rotate_deg`, `digital_zoom` veya `roi_x1/y1/x2/y2` değiştirildiğinde `bg_calibrator` otomatik sıfırlanmıyor; eski açıyla kaydedilmiş `BG-REF` yeni kareyle karşılaştırılıp tüm sahneyi sahte değişim (`change_boxes`, `UnknownFOD`, bozuk Chams) olarak üretiyor.
- **Beklenen Düzeltme:**
  - `tracker.py:_load_persisted()` içinde `rg.shape != (self._REF_H, self._REF_W, 3)` ve `_ref_min/_ref_max/_ref_noise` şekil eşitliğini denetle; uyumsuz eski dosya varsa `False` dön.
  - `infer.py:_handle_web_control()` içinde `set_camera_isp` / `reset_camera_isp` bir geometri alanını (`flip_h`, `flip_v`, `rotate_deg`, `digital_zoom`, `roi_x1`, `roi_y1`, `roi_x2`, `roi_y2`) gerçekten değiştirdiyse `bg_calibrator.clear_calibration()` çağır ve JSON yanıtına `"bg_cleared": True` ekle.
  - `tests/test_core_logic.py`'ye bozuk/2D `bg_ref.npz` dosyasının çökmeden reddedildiğini doğrulayan test ekle.

---

### [x] HATA-04: `engine.py` `ann_id = 0` (`pycocotools` İlk Görüntü False-Positive Bugı)
- **Dosya:** `takimlar/ergene-core/src/engine.py` (satır `1033–1084`)
- **Kök Neden:**
  - `run_benchmark()` içinde COCO GT anotasyon kimlikleri `ann_id = 0` ile başlıyor (`L1033`). (`training/split_foda.py:63` doğru şekilde `ann_id = 1` kullanıyor ama `engine.py` unutulmuş.)
  - Resmi `pycocotools` (`COCOeval`) içinde `dtm` dizisi `0` ile başlatılır ve `0` "eşleşmedi" anlamı taşır (`tps = np.logical_and(dtm, ~dtIg)`).
  - Bu nedenle `HAS_PYCOCO == True` olan ortamda ilk görüntü olan `test_000000.txt` (`Tape`, toplam sadece 8 örneği var) doğru tespit edilse bile **False Positive** sayılır ve `mAP@0.5` ~`0.006` puan düşer!
- **Beklenen Düzeltme:**
  - `ann_id = 1` ve `img_id = len(coco_gt["images"]) + 1` yap.
  - `tests/test_core_logic.py` (veya `self_test.py`) içine `evaluate_coco_map_numpy` ile (varsa `pycocotools`) `evaluate_coco_map` eşitlik testi ekle (`ann_id >= 1` doğrulamasıyla).

---

### [x] HATA-05: Kamera Yeniden Bağlanınca ISP Kopması, `--camera auto` 1080p Yoksayması ve Ölü Kod
- **Dosyalar:**
  - `takimlar/ergene-core/src/camera.py` (satır `684–720`, `790–860`)
  - `takimlar/ergene-core/src/infer.py` (satır `672–678`)
- **Kök Neden:**
  1. `LatestCameraReader.__init__` (`camera.py:801`) `isp=None` parametresi almıyor ve yeniden bağlanma sırasında `open_video_source(...)` çağrısına `isp` geçirmiyor (`L839`). CSI kamerası yeniden bağlanırsa Web ISP kontrolleri kameradan kopar.
  2. `open_video_source("auto", cam_width=1920, cam_height=1080)` OV5647 CSI'a düştüğünde `L706` ve `L793` sabit **`width=1296, height=972`** kullanıyor; `csi_w, csi_h = (1920, 1080) if int(cam_width) >= 1600 else (1296, 972)` mantığını uygulamıyor.
  3. `camera.py:712-720` tamamen erişilemez ölü kopya kod bloğu (`L684-692` zaten aynı koşulu yakalayıp dönüyor).
- **Beklenen Düzeltme:**
  - `LatestCameraReader(..., isp=None)` ekle, `_loop()` içindeki `open_video_source` çağrısına `isp=self._isp` geçir ve `infer.py:672` çağrısında `isp=camera_isp` gönder.
  - `camera.py:706` ve `L793`'te `cam_width >= 1600` ise `(1920, 1080)`, değilse `(1296, 972)` kullan.
  - `camera.py:712-720` ölü kod bloğunu sil.

---

### [x] HATA-06: Web "Oto AWB" Düğmesinin Post-ISP Kareyi Okuyarak Salınım Yapması
- **Dosyalar:**
  - `takimlar/ergene-core/src/infer.py` (satır `584–589`, `905`)
  - `takimlar/ergene-core/src/camera.py` (satır `272–285`)
- **Kök Neden:**
  - `infer.py:905`'te `runtime_cfg["latest_raw_frame"] = frame.copy()` kaydı `camera_isp.apply_to_frame()` uygulandıktan **sonra** yapılıyor.
  - `auto_awb_from_frame(frame_bgr)` ise mevcut `awb_r/g/b` değerlerini çarpmak yerine doğrudan `avg / mb` ile **üzerine yazıyor**. Kullanıcı "Oto AWB" tuşuna iki kez bastığında renk dengesi salınım yapar.
- **Beklenen Düzeltme:**
  - `auto_awb_from_frame` içinde mevcut `awb_r`, `awb_g`, `awb_b` kazançlarını koruyarak orantılı düzeltme uygula (`new_awb_b = cur_b * (avg / mb)` vb., ardından normalize edip `_clamp` uygula) VEYA ham (pre-AWB) kare üzerinden hesapla.

---

### [x] HATA-07: `training/compile_tidl.py` 16-Bit Katman Listesi Hatası (`conv_cls` Eksik!)
- **Dosya:** `takimlar/ergene-core/training/compile_tidl.py` (satır `2`, `22–34`, `84–86`)
- **Kök Neden (ONNX Grafıyla Doğrulandı):**
  - `model/model.onnx` içinde düğüm adları:
    - `164, 178, 191` → `bbox_head.multi_level_conv_cls.{0,1,2}` (sınıflandırma başları)
    - `165, 179, 192` → `bbox_head.multi_level_conv_reg.{0,1,2}` (kutu regresyon başları)
    - `166, 180, 193` → `bbox_head.multi_level_conv_obj.{0,1,2}` (nesnelik başları)
    - `167, 181, 194` → `Concat` düğümleri
  - `model/README.md:18` doğru olan 10 katmanı (`1, 165, 166, 164, 179, 180, 178, 192, 193, 191`) belgelediği halde, `training/compile_tidl.py:23-34` **`164, 178, 191` (`conv_cls`) yerine `167, 181, 194` (`Concat`)** yazmış! Bu betikle yeniden derleme yapıldığında tüm sınıflandırma başları 8-bit INT8'de kalır.
  - Ayrıca docstring satır `2` hâlâ `"YOLOX-tiny-lite"` diyor.
- **Beklenen Düzeltme:**
  - `MIXED_PRECISION_16BIT_LAYERS` listesini `["1", "165", "166", "164", "179", "180", "178", "192", "193", "191"]` yap ve docstring'i `YOLOX-s-lite` olarak güncelle.

---

### [x] HATA-08: `training/train.py` Hâlâ `YOLOX-tiny-lite` (v1) Sabit Kodlu + MMDet 3.x Config Eksikleri
- **Dosya:** `takimlar/ergene-core/training/train.py` (satır `13–59`, `124–165`)
- **Kök Neden:**
  1. Satır `144` `yolox_tiny_lite.py` sabit kodlu (`YOLOX-s-lite` seçeneği yok).
  2. `loss_cls` ağırlığı (`1.5`), `train_pipeline_stage2` (son 10 epoch'ta özel HSV ayarının kaybolmaması için) ve `param_scheduler` / `custom_hooks` (`max_epochs` ile uyumlu) tanımlı değil.
- **Beklenen Düzeltme:**
  - `--arch` (`yolox_s_lite` varsayılan, `yolox_tiny_lite` opsiyonel), `--loss-cls-weight` (varsayılan `1.5`) parametreleri ekle.
  - `MMDET_CONFIG_TEMPLATE` içine `train_pipeline_stage2`, `param_scheduler` ve `custom_hooks` (`YOLOXModeSwitchHook(num_last_epochs=num_last_epochs)` + `EMAHook`) açıkça ekle.

---

## P2 — Orta Öncelikli Performans, Web/UI, Metrik ve Belge Hataları

### [x] HATA-09: Sıcak Kare Döngüsünde Her Karede 2× Disk `glob("*.mp4") + stat()`
- **Dosyalar:**
  - `takimlar/ergene-core/src/web_radar.py` (satır `1575–1606`)
  - `takimlar/ergene-core/src/infer.py` (satır `930`, `1024`)
- **Kök Neden:**
  - `infer.py` her karede `video_recorder.status()` metodunu **2 kez** çağırıyor (`L930` ve `L1024`).
  - `AsyncVideoRecorder.status()` satır `1604`'te her çağrıda `len(self.list_videos())` çağırarak `video_dir.glob("*.mp4")` + tüm dosyalar için `stat()` çalıştırıyor (20 FPS'de saniyede 40 kez disk taraması!).
- **Beklenen Düzeltme:**
  - `AsyncVideoRecorder` içine `self._video_count` önbelleği ekle; sadece `__init__`, `_close_writer()`, `_prune_old()` ve `list_videos()` çağrıldığında güncelle. `status()` disk I/O yapmadan `self._video_count` döndürsün.
  - `infer.py` içinde `video_recorder.status()` kare başına en fazla 1 kez (veya hızlı `is_recording` property'siyle) çağrılsın.

---

### [x] HATA-10: `AsyncJpegEncoder` Kalitesi `infer.py:666` Tarafından `88 → 76` Eziliyor
- **Dosyalar:**
  - `takimlar/ergene-core/src/web_radar.py` (satır `1773`: varsayılan `quality=88`)
  - `takimlar/ergene-core/src/infer.py` (satır `666`: `AsyncJpegEncoder(web_state, quality=76)`)
- **Kök Neden:** `d320bef` commit'i MJPEG kalitesini `88` yaptı, ancak `infer.py:666` açıkça `quality=76` geçirerek bunu ezdi.
- **Beklenen Düzeltme:** `infer.py:666`'da `quality=88` (veya `AsyncJpegEncoder(web_state)` varsayılanı) kullan.

---

### [x] HATA-11: `/videos/` ve `/snapshots/` HTTP Uç Noktalarında OOM / Timeout / TOCTOU
- **Dosya:** `takimlar/ergene-core/src/web_radar.py` (satır `1953–1989`)
- **Kök Neden:**
  1. `if fpath.is_file(): data = fpath.read_bytes()` arasında dosya silinirse (TOCTOU) yakalanmayan `FileNotFoundError`/`OSError` oluşur.
  2. `/videos/<ad>.mp4` tüm videoyu `fpath.read_bytes()` ile tek seferde RAM'e okuyor; büyük MP4 dosyalarında RAM baskısı ve `timeout = 3.0` nedeniyle aktarım kesilmesi yaşanabilir.
- **Beklenen Düzeltme:**
  - `/snapshots/` okumasını `try: data = fpath.read_bytes() except OSError:` ile sarıp hata durumunda `404` dön.
  - `/videos/` uç noktasında dosyayı 64 KB'lık bloklarla (`with fpath.open("rb") as f: ...`) stream et (`Content-Length: fpath.stat().st_size`) ve `OSError` / `_sock_errors` yakala.

---

### [x] HATA-12: `engine.py` `--cpu-only` Modunda Bile `c7x_dugum_sayisi: 270` Raporluyor + `TIDL_TOOLS_PATH` Tuzağı
- **Dosya:** `takimlar/ergene-core/src/engine.py` (satır `672–677`, `1123–1149`)
- **Kök Neden:**
  1. `L1123`: `if artifacts_dir:` kontrolü `active_cores > 0` şartı aramadığı için `--cpu-only` ile çalışırken bile `sonuc.json` içine `"c7x_dugum_sayisi": 270, "cpu_fallback_dugum": 0` yazılıyor (yanıltıcı metrik).
  2. `L675`: `and not os.environ.get("TIDL_TOOLS_PATH")` koşulu nedeniyle jüri ortamında `TIDL_TOOLS_PATH` tanımlıysa çift C7x yerine sessizce tek C7x açılır.
- **Beklenen Düzeltme:**
  - `L1123`'ü `if artifacts_dir and active_cores > 0:` yap.
  - `L675`'teki `not os.environ.get("TIDL_TOOLS_PATH")` kısıtını kaldır (`platform.machine().lower() in ("aarch64", "arm64")` zaten x86 emülatörünü ayırır).

---

### [x] HATA-13: `hybrid_fod=True` Varsayılanı Kendi Ablasyon Sonucuyla Çelişiyor
- **Dosyalar:**
  - `takimlar/ergene-core/src/infer.py` (satır `410`, `1147`, `1178`)
  - `takimlar/ergene-core/src/web_radar.py` (satır `405`)
  - Referans: `takimlar/ergene-core/docs/DENEY_RAPORU.md` (satır `75`, `119`)
- **Kök Neden:** Kendi ablasyon deneyleri değişken ışıkta `hybrid=on` modunun 2 dakikada `20` sahte `UnknownFOD` alarmı ürettiğini (`%62.5` kararlılık), `hybrid=off` modunun ise **`0.00 FP/saat`** (`%100` kararlılık) verdiğini göstermektedir; ancak varsayılan hâlâ `True`.
- **Beklenen Düzeltme:** Varsayılanı `hybrid_fod=False` yapıp `--hybrid-fod` ile isteğe bağlı açılabilir hale getirmek (veya mevcut `--no-hybrid-fod` bayrağını geriye dönük uyumlu tutup Web UI checkbox varsayılanını kapalı başlatmak) demo çekiminde ışık değişiminden kaynaklı sahte `UnknownFOD` riskini sıfırlar.

---

### [x] HATA-14: `docs/` Belgelerindeki Sürüm Dağınıklığı ve Geçici İç Plan Dosyası
> **Hatırlatma:** `takimlar/ergene-core/README.md` dosyasına **DOKUNMA**; sadece aşağıdaki `docs/` ve alt-klasör README'leri kapsamda.
- **Bulgular:**
  1. `takimlar/ergene-core/docs/KOORDINASYON_PLAN.md`: Satır 7'de *"Final tesliminden önce bu dosya `git rm` ile temizlenecek"* yazıyor — geçici çoklu-ajan iç belgesi (`Ajan A / Ajan B / win-opt / ubuntu-opt`), kaldırılmalı.
  2. `takimlar/ergene-core/docs/DENEY_RAPORU.md`: Bölüm 1 tablosu **`v3`** (`0.6714 / 0.9727`) veriyor, hemen satır 27'deki kutu **`v2`** (`%66.61 / %96.65`) diyor, Bölüm 4 **`v7`** (`0.6618 / 0.9676`) veriyor. Tablo ve özet kutusu tutarlı hale getirilip ana sonuç **`YOLOX-s-lite v7`** olarak netleştirilmeli (v1–v5 tarihçe olarak işaretlenmeli).
  3. `takimlar/ergene-core/docs/BENCHMARK_V2.md`, `docs/KARARLAR.md`, `docs/METRIK_VE_ZORLUK_ANALIZI.md`: Eski `v1/v2` sayılarını (`0.6229`, `111.7 FPS`, `git checkout exp/model-v2`) güncel durum gibi sunuyor; başına tarihçe notu eklenip `KARARLAR.md` `v7` ile hizalanmalı.
  4. 4 alt-klasör README'si (`docs/README.md`, `src/README.md`, `test-seti/README.md`, `training/README.md`) hâlâ `sablon/` ile birebir aynı ("bu klasöre koyun..." talimatlarını içeriyor) — proje içeriğini özetleyecek şekilde güncellenmeli.

---

## P3 — Düşük Öncelikli İyileştirmeler

- [x] **HATA-15 (`web_radar.py:357, 490, 1285, 1315` & `infer.py:467`):** Backend'de hiç olmayan `"Konum (VIO / Kamera): Sabit kamera (VIO pasif)"` alanını temizle veya sadeleştir; `/calibrate` sayfasındaki eski `"v3 Oto-Etiket Stüdyosu"` / `"Toplanan v3 Seti"` metinlerini sürüm-bağımsız yap ve `CALIBRATE_HTML:1354`'te `esc()` kullan.
- [x] **HATA-16 (`infer.py:640-660`):** İlk kare gelmeden önce `web_state["status"]` başlangıç sözlüğüne `"overlay_mode": "chams"` ve `"camera_isp": camera_isp.snapshot()` alanlarını ekle.
- [x] **HATA-17 (`infer.py:850-862`):** `display=True` iken `t0 = time.perf_counter()` ölçümüne `cv2.imshow` + `cv2.waitKey(1)` süresi karışmasın (gerçek çıkarım süresini `_infer_frame_package` içinde ölç).
- [x] **HATA-18 (`tracker.py:328-334`):** 3 risk katmanı (`CRITICAL`, `HIGH`, `MODERATE`) tanımlı olmasına rağmen yalnızca `MODERATE` nesne varken bile `CAUTION_HIGH` ("Yüksek Risk") dönüyor; `MODERATE` için uygun etiket/durum netleştirilebilir (mevcut Web UI sözleşmesini bozmadan).
- [x] **HATA-19 (`kurulum.sh`, `training/setup_csi_camera_o1.sh`):** Çalıştırma izni (`chmod +x`) ekle.
- [x] **HATA-20 (`tracker.py:733-735`):** `StaticBackgroundCalibrator._extract_change_boxes` içindeki sabit %10 sol/sağ kenar maskelemesini (`margin_x = int(self._REF_W * 0.10)`) yapılandırılabilir parametreye çevir (varsayılan korunabilir ama farklı kurulumlarda kenar körlüğü yaşanmasın).
- [x] **HATA-21 (`tracker.py:400`):** `ICM20948Monitor.__init__` içindeki `except OSError:` hatayı tamamen sessiz yutuyor; en azından tek satır bilgi/teşhis logu yazdır.

---

## Yeni Eklenen (v9 / `527ab6b` Sonrası Kalan Tek Teknik Madde)

### [ ] HATA-22: Yakın İki Farklı FOD Cisminde (Örn. Çekiç + Kalem) `suppress_live_overlaps` Bastırması & `chams_cache` Bayatlaması
- **Not:** `527ab6b` Chams'ın görsel boyama kısmını (`(rw * rh) >= 120*120` iken tek ana kontur tutma) çözdü; ancak aşağıdaki **tespit silme** ve **cache** kısımları hâlâ açıktır:
- **Dosyalar:**
  - `takimlar/ergene-core/src/engine.py` (satır `510–517`, `522–560`)
  - `takimlar/ergene-core/src/tracker.py` (satır `737–741`)
  - `takimlar/ergene-core/src/infer.py` (satır `296–310`)
- **Kök Neden:**
  1. `engine.py:556` (`suppress_live_overlaps`): Farklı sınıflar arasında bile `iou >= 0.48` veya `(min_ratio >= 0.82 and iou >= 0.25)` koşulu sağlanınca yüksek skorlu büyük kutu (örn. çapraz duran Çekiç) hemen yanındaki/dikdörtgen sınırına giren küçük cismi (örn. Kalem, Vida) **doğrudan siliyor**. Kalem azıcık hareket ettirilse bile Çekiç'in geniş kutusunun içinde kaldığı sürece yeniden bastırılıyor.
  2. `engine.py:514-517` (`merge_foveated_detections`): Çift-C7x zoom birleştirmede de farklı sınıflar için `iou_ij >= 0.55 or min_ratio >= 0.85` agresif silme yapıyor.
  3. `tracker.py:738-740` (`StaticBackgroundCalibrator._extract_change_boxes`): `5×5 MORPH_CLOSE` yakın iki cismi tek değişim bloğunda birleştirebiliyor.
  4. `infer.py:299` (`chams_cache`): `cache_key` içinde zaman/kare periyodu (`frame_idx // 15` gibi) olmadığı için nesne yerinde döndürülürse veya yanından başka cisim ayrılırsa eski kontur kutu `6 px` oynayana kadar bayat kalabiliyor.
- **Beklenen Düzeltme:**
  - `engine.py:suppress_live_overlaps`: Farklı sınıflar için `cross_iou=0.62`, iç-içe bastırma `(min_ratio >= 0.92 and iou >= 0.45)` yap.
  - `engine.py:merge_foveated_detections`: Farklı sınıflar için `iou_ij >= 0.62 or (min_ratio >= 0.92 and iou_ij >= 0.45)` yap.
  - `tracker.py:_extract_change_boxes`: `k_close` çekirdeğini `3×3` yaparak yakın iki cismin tek blokta yapışmasını azalt.
  - `infer.py:299`: `chams_cache` anahtarına hafif bir yenileme penceresi (ör. `frame_idx // 15`) ekle.
  - `tests/test_core_logic.py`'ye çapraz büyük kutu + kenarına yakın küçük farklı-sınıf kutunun (Çekiç + Kalem) ikisinin de korunduğunu doğrulayan test ekle.

---

## [ ] SORU-01 (Diğer AI'a Doğrulama Talebi): Ezbere Eğitim (Overfitting) & Veri Sızıntısı Kontrolü

`YOLOX-s-lite v9` eğitiminin yapıldığı RTX 5060 makinesindeki eğitim logları ve veri seti üzerinden aşağıdaki 4 maddeyi kontrol edip kısa yanıt/kanıt raporu yazar mısın?

1. **Sıfır Sızıntı Kanıtı (`test-seti/` ve `saha_test_v5/`):** `v9` eğitiminde kullanılan `train.json` + 35 TIDL kalibrasyon görüntüsü ile `takimlar/ergene-core/test-seti/` (300 görüntü) ve `saha_test_v5/` (27 görüntü) arasında **dosya adı / MD5 / SHA256 kesişimi kesin olarak `0`** mı?
2. **Aşırı Öğrenme (Overfitting) Kontrolü (`v3 → v9`):** `31-sınıf mAP@0.5` `v3`'te `0.6714` iken `v9`'da `0.6504`'e (`-0.0210`) gerilemiş, buna karşılık `fod_ap_50` `0.9744`'e ve `saha_test_v5` `%91.3`'e çıkmış. Bu fark kontrollü alan uyarlaması (domain adaptation) mı, yoksa 68 fiziksel kareden türetilen `450` Copy-Paste + `144` zoom örneğinin aşırı ağırlıklandırılmasından mı kaynaklandı? `v9` eğitiminde seçilen epoch'un (`ep*_ema`) train loss / val mAP eğrisi aşırı öğrenme gösteriyor mu?
3. **Yeni/Görülmemiş Fiziksel Nesne & Zemin Genellemesi:** Model yalnızca elimizdeki 24 fiziksel nesne + siyah pist maketine mi ezber yaptı, yoksa farklı bir zemin (ör. gri masa/beton) veya eğitimde hiç görmediği farklı bir tornavida/vida/anahtar konduğunda da yüksek güvenle yakalıyor mu?
4. **Hızlı Onay:** `HATA-22` düzeltmesiyle birlikte bu 4 maddenin kısa doğrulama çıktısını (MD5 kesişimi = 0, seçilen epoch, fiziksel karışım oranı %) `HATALAR.md` altına veya commit mesajına ekleyip `hatalar` dalına pushlayabilir misin?

---

## Pazar Sabahı 1.'lik & Final Teslim Görevleri (20 Aralık 2026 — Okul PC Antigravity)

> **Not:** `HATA-01..HATA-21` tamamlandı (`[x]`). Aşağıdaki `PAZAR-01` .. `PAZAR-09` maddelerini sırayla eksiksiz uygula; `PAZAR-10` kullanıcının demo videosu yüklemesi ve final PR onayı içindir.
>
> **KRİTİK KRONOLOJİ KURALI:** `TheChefMamii/Ergene-Core:main` dalındaki 26 Kasım → 20 Aralık tarihli commit geçmişini **ASLA silme / squash / rebase / force-push etme**! Etik inceleme için zaman damgalı geliştirme kanıtıdır. Resmi PR yalnızca `submit/ergene-core` dalından tek temiz anonim commit olarak açılır.

### [ ] PAZAR-01: `HATA-22` (`origin/exp/thechefmami`, commit `f602484`) Birleştirme & Doğrulama
- **Durum:** `HATA-22` düzeltmesi (`f602484`: `engine.py`, `infer.py`, `self_test.py`, `tracker.py`, `tests/test_core_logic.py`) hazır ancak şu an **yalnızca `origin/exp/thechefmami` dalında**; `origin/main` ve `origin/hatalar` dallarında henüz yok!
- **Aksiyon:**
  1. `git fetch origin` çalıştır ve `f602484` commit'ini `main` dalına temizce `cherry-pick` (veya merge) et.
  2. `tests/test_core_logic.py` içindeki yeni yakın-cisim (`Çekiç + Kalem`) testinin ve tüm birim testlerin geçtiğini doğrula.
  3. Tamamlandığında yukarıdaki `HATA-22` maddesini `[x]` yap.

### [ ] PAZAR-02: `SORU-01` & Yeniden Üretilebilirlik Kanıt Dosyaları (`+1–2 puan`)
- **Aksiyon:** Okuldaki RTX 5060 makinesindeki eğitim verisi (`train.json` + TIDL kalibrasyon görselleri) ile `takimlar/ergene-core/test-seti/` (300 görsel) ve `saha_test_v5/` (27 görsel) arasında:
  1. Dosya adı + MD5/SHA256 kesişiminin kesin olarak **`0`** olduğunu doğrula.
  2. `v10` (5-renk jumper `Wire` düzeltmesi, `21/23` holdout, `0.658` FP32) için seçilen epoch (`ep*_ema`), fiziksel veri karışım oranı (`%`) ve aşırı öğrenme (overfitting) analizini `docs/DENEY_RAPORU.md` içine ekle.
  3. Eksik yeniden üretilebilirlik dosyalarını `takimlar/ergene-core/training/` ve `docs/` altına ekle:
     - `training/leakfree_split.json` (veya yeniden üretilebilir hash/split manifesti)
     - `training/training_config_v10.json`
     - `docs/per_class_ap50_v10.csv` (31 sınıf bazlı AP50)
     - `docs/confusion_matrix_v10.png` (veya özet tablo)
  4. Yukarıdaki `SORU-01` maddesini `[x]` yap.

### [ ] PAZAR-03: Gerçek T3 Gemstone O1 Üzerinde `YOLOX-s-lite v10` Final Çevrimdışı Ölçümü (`+2 puan`)
- **Aksiyon:** `PAZAR-01` (`HATA-22`) birleştirildikten sonra gerçek **T3 Gemstone O1 (`t3-gem-o1-edgeai 11.0`, internetsiz)** üzerinde:
  1. `model/SHA256SUMS` dosyasının `v10` ağırlıklarıyla `sha256sum -c SHA256SUMS` doğrulamasından geçtiğini kesinleştir (uyuşmazlık varsa `v10` dosyaları için `SHA256SUMS`'ı yenile).
  2. Repo kökünden `sudo python3 olcum/calistir.py --takim ergene-core` çalıştır.
  3. Üretilen `sonuc.json` ve `ozet.json` dosyalarını `takimlar/ergene-core/docs/` altına kanıt olarak kopyala (`mAP@0.5`, `fod_ap_50`, `mAP@0.5:0.95`, `AR@100`, `fps`, `gecikme_ort_ms`, `gecikme_p95_ms`, `c7x_ort_ms`, `c7x_dugum_sayisi`, `cpu_fallback_dugum`, `kurulum_sn`, `calistirma_sn`, `DDR_SHARED_MEM`).

### [ ] PAZAR-04: Yeni Bilgisayarsız Düzenek Fotoğrafları (`docs/duzenek.jpg` & `docs/duzenek_genel.jpg`)
- **Gerekçe:** Önceki fotoğraflarda yanda bilgisayar göründüğü için dışarıdan bakıldığında harici PC kullanılıyor algısı oluşabiliyor.
- **Aksiyon:**
  1. Masadan tüm PC/laptop'ları kaldır; **yalnızca açık kasa T3 Gemstone O1 (`5V USB-C` + `CSI0 OV5647` [+ HDMI]) + siyah pist maketi + canlı Web FOD Radar gösteren monitör** görünen 2 yeni net fotoğraf çek.
  2. EXIF metadata temizle ve `takimlar/ergene-core/docs/duzenek.jpg` (yakın plan) ile `takimlar/ergene-core/docs/duzenek_genel.jpg` (geniş plan) dosyalarını güncelle.

### [ ] PAZAR-05: `README.md`, `model/README.md` ve `docs/DENEY_RAPORU.md` Tam `v10` Senkronizasyonu + Geliştirme Kronolojisi (`+1 puan`)
- **Kök Sorun:** Şu an `takimlar/ergene-core/README.md` hâlâ **`v7`** rakamlarını (`0.6618`, `0.9676`, `103.2 FPS`, `20/23`), `model/README.md` ve `docs/DENEY_RAPORU.md` ise **`v9`** rakamlarını gösteriyor; aktif model **`YOLOX-s-lite v10`** (`5d4e24b`).
- **Aksiyon:**
  1. Üç belgeyi de `PAZAR-03`'ten çıkan **gerçek `v10` O1 `sonuc.json` değerleriyle** birebir eşitle (5-renk jumper `Wire` düzeltmesi, `21/23` holdout, `HATA-22` yakın-cisim koruması dahil).
  2. `README.md` → `## Bu yarışmadaki katkı` altına **rakip adı geçmeden**, nesnel bir **"Geliştirme Kronolojisi (GitHub Zaman Damgalı)"** tablosu ekle (26 Kas → 7 Ara `d50d2d8` → 8 Ara `3830c5a` → 9 Ara `179ba15` → 12 Ara `7c49c4c` → 13 Ara `69a9455` → 14 Ara Forum #1068 → 15 Ara `012bafb` → 16 Ara `a42631a` & `90eefc7` → 18–20 Ara V10).
  3. `README.md` kurulum/çalıştırma bloklarını doğrula (`kurulum.sh`, `degerlendir.sh`, `requirements.txt` güncel ve tutarlı olsun).
  4. **Şartname md. 8 Kuralı:** `Takım ve lisans` bölümündeki anonim GitHub kullanıcı adlarını (`TheChefMamii`, `ervinnasiri-99`, `erenuzn5810`) ve `Danışman: var` satırını **KORU** (gerçek ad-soyad yazma).
  5. `Demo videosu` başlığını Pazar sabahı çekilecek YouTube bağlantısının hemen yapıştırılabileceği şekilde temiz bırak (kullanıcı linki verince ekle).
  6. Gizli `/anime` UI moduna **DOKUNMA** (kalsın).

### [ ] PAZAR-06: Genişletilmiş Bağımsız Fiziksel Saha Testi (`+1–2 puan`)
- **Gerekçe:** Mevcut bağımsız fiziksel holdout seti küçük (`27` kare: `23` nesneli, `4` boş).
- **Aksiyon:**
  1. Eğitimde **kesinlikle kullanılmamış** en az **60–100+ yeni 1080p O1 kare** topla (boş pist, düşük ışık, gölge değişimi, çoklu nesne, farklı açılar ve mümkünse eğitimde görülmemiş 2–3 yeni metal/plastik cisim).
  2. `v10` üzerinde koşturup precision/recall/FP oranlarını `docs/DENEY_RAPORU.md` ve `README.md`'ye ekle. (Mevcut `saha_test_v5` 27 kare sonucunu koru, yeni geniş testi ayrıca raporla.)

### [ ] PAZAR-07: (Opsiyonel & Korumalı) Track C — Güvenli `V11` Sınıflandırma Teşhisi (`+1–3 puan`)
- **GÜVENLİK KİLİDİ:** **Yalnızca** `PAZAR-01..06` tamamen bitip `V10` yedeği alındıktan sonra vakit kalırsa yap! `model/` altındaki `V10` ağırlıklarını **asla ezme** — ayrı bir deney klasöründe çalış.
- **Odak:** `PlasticPart → PaintChip` (`14/14`), `ClampPart → Wire` (`9/9`), `LuggagePart → Pen` (`9/14`), `Nail → Screw` (`8/10`), `Nut → Washer` (`8/13`) karışıklıkları ve `V3 (199/300) → V10 (189/300)` gerilemesi (catastrophic forgetting / fiziksel karışım ağırlığı / etiket tutarlılığı kontrolü).
- **Terfi Şartı:** `V11` **yalnızca** hem 300 görüntülük `test-seti/`'nde (`mAP@0.5 > 0.658`, `fod_ap_50 >= 0.97`) hem de `PAZAR-06` geniş fiziksel holdout setinde `V10`'u açıkça geçerse ve O1'de yeniden ölçülürse `model/` klasörüne alınır; aksi halde **`V10` ile teslim edilir**.

### [ ] PAZAR-08: Tam Otomatik Doğrulama Paketi (`0 Hata / 0 Uyarı`)
Aşağıdaki 5 komutun tamamı tek bir hata/uyarı olmadan geçmelidir:
```bash
python3 olcum/kontrol.py --takim ergene-core
python3 -m py_compile takimlar/ergene-core/src/*.py takimlar/ergene-core/training/*.py takimlar/ergene-core/tests/*.py
bash -n takimlar/ergene-core/degerlendir.sh takimlar/ergene-core/kurulum.sh takimlar/ergene-core/training/setup_csi_camera_o1.sh
python3 -m unittest discover -s takimlar/ergene-core/tests -v
python3 takimlar/ergene-core/src/self_test.py --with-eval
```

### [ ] PAZAR-09: Resmi `t3gemstone/challenge-01` PR'ı İçin Tek-Commit, Anonim Teslim Dalı (`submit/ergene-core`)
- **Hedef:** PR yalnızca `takimlar/ergene-core/` klasörünü içermeli, kök dizinde hiçbir ekstra dosya değişmemeli, iç not dosyası (`HATALAR.md`) PR'a girmemeli ve PR commit'inde gerçek ad-soyad (PII, Şartname md. 8) bulunmamalıdır. (`origin/main` geçmişi **aynen korunur**.)
- **Aksiyon:**
  1. Upstream remote ekle (yoksa): `git remote add upstream https://github.com/t3gemstone/challenge-01.git && git fetch upstream`
  2. `upstream/main` üzerinden temiz dal aç: `git checkout -B submit/ergene-core upstream/main`
  3. Güncel `main` dalından **yalnızca** `takimlar/ergene-core/` klasörünü al: `git checkout main -- takimlar/ergene-core`
  4. İç görev listesini PR dalından kaldır: `git rm -f takimlar/ergene-core/docs/HATALAR.md` (bu dosya `hatalar` dalında arşivli kalır).
  5. `python3 olcum/kontrol.py --takim ergene-core` komutunu `submit/ergene-core` dalında tekrar çalıştır ve `0 hata / 0 uyarı` doğrula.
  6. `git status` ve `git diff --cached --stat upstream/main` ile **sadece `takimlar/ergene-core/*`** dosyalarının değiştiğini doğrula.
  7. Anonim GitHub yazar bilgisiyle tek temiz commit oluştur:
     ```bash
     GIT_AUTHOR_NAME="TheChefMamii" \
     GIT_AUTHOR_EMAIL="215720871+TheChefMamii@users.noreply.github.com" \
     GIT_COMMITTER_NAME="TheChefMamii" \
     GIT_COMMITTER_EMAIL="215720871+TheChefMamii@users.noreply.github.com" \
     git commit -m "ErgeneCore: T3 Gemstone O1 uzerinde gercek zamanli FOD tespiti (Edge AI teslimi)"
     ```
  8. `submit/ergene-core` dalını fork'a (`origin`) pushla (kullanıcı demo videosunu ekleyince tek küçük amend/commit ile güncellenip PR açılacak).

### [ ] PAZAR-10: Son İnsan Adımı (Kullanıcı Onayı & Teslim — Son Tarih: 20 Ara 2026, 23:59 TSİ)
- `docs/DEMO_SENARYOSU.md` (veya `forum_paylasimlari/demo_video_script.md`) akışıyla **78–82 sn kesintisiz, kurgusuz** canlı O1 demo videosunu çekip YouTube'a (Liste Dışı / Herkese Açık) yükle. **Kadrajda O1'e harici PC bağlı olmadığı net görünsün.**
- YouTube bağlantısını `submit/ergene-core` dalındaki `takimlar/ergene-core/README.md` → `## Demo videosu` bölümüne ekleyip pushla.
- `submit/ergene-core` → `t3gemstone/challenge-01:main` Pull Request'ini aç, GitHub Actions `takim-kontrolu.yml` yeşil tikini doğrula.
