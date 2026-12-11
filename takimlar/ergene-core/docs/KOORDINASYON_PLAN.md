# Ergene-Core — Çift Bilgisayarlı Hız, Stabilite ve Model İyileştirme Koordinasyon Planı

> **Durum:** Geçici geliştirme koordinasyon belgesi (Entegrasyon dalı: `dev-opt`, referans temel: `main` @ `1131604`).  
> **Aktif Çalışma Modu (11 Aralık 2026+):** Çift bilgisayarlı paralel geliştirme tamamlandı; **bundan sonraki tüm Faz 2 model/TIDL ve final optimizasyon adımları diğer Windows PC yerine doğrudan bu Ubuntu 20.04 + RTX 5060 makinesinden tek merkezli olarak yürütülmektedir.**  
> **Faz 1 Durumu:** `win-opt` (`[A1–A3]`, `dc092ce`) ve `ubuntu-opt` (`[B1–B7]`, `6c29387`) sıfır çakışmayla `dev-opt` (`b7a489f`) üzerinde birleştirildi ve `self_test.py --with-eval` tam geçti.  
> **Faz 2 Durumu (`exp/model-v2`):** Deney 1 (`prototxt conf=0.01`, `1312c18`) tamamlandı (`mAP@0.5` `0.6163 → 0.6223`, `AR@100` `0.5762 → 0.5919`, `0x20250429`, `270/270` tek alt-graf). Sırada Deney 2 (RTX 5060 boş zemin negatifleri + küçük FOD fine-tuning).  
> **Yarışma Takvimi:** Son teslim **20 Aralık 2026 23:59 TSİ**. Final tesliminden önce bu dosya `git rm` ile temizlenecek veya `docs/` arşivine alınacaktır.

---

## 1. Mevcut Durum ve Doğrulanmış Donanım Temeli (`main` @ `1131604`)

T3 Gemstone O1 (`TI AM67A / J722S`, `t3-gem-o1-edgeai 11.0`, `SDK 11_00_00`) üzerinde ölçülen mevcut baz performans:

| Çalışma Modu | `mAP@0.5` | `mAP@0.5:0.95` | `AR@100` | `FPS` | Ort / p95 Gecikme | Saf C7x (`c7x_ort_ms`) |
|---|---|---|---|---|---|---|
| **Çift C7x+MMA (`4 TOPS`, resmi `calistir.py`)** | `0.6229` | `0.5176` | `0.5798` | `111.7 FPS` | `14.7 / 16.5 ms` | `12.42 ms` |
| **Tek C7x+MMA (`2 TOPS`, `--cores 1`)** | `0.6229` | `0.5176` | `0.5798` | `72.7 FPS` | `13.8 / 14.9 ms` | `11.89 ms` |
| **ARM Cortex-A53 CPU (`--cpu-only`)** | `0.6308` | `0.5266` | `0.6046` | `1.2 FPS` | `842.1 / 1792.0 ms` | — |

- **Model & Derleme:** `YOLOX-tiny-lite` (`416×416`, `UINT8` giriş, `270/270` düğüm tek alt-graf `subgraph_0`, `0` CPU fallback, `0x20250429` O1 uyumlu firmware başlığı).
- **Bellek Güvenliği:** Resmi jüri koşumunda `DDR_SHARED_MEM: 16 alloc / 16 free`, toplam `7.41 sn`.
- **Hedef:** Bu çalışan çekirdeği **hiç bozmadan** A53 CPU darboğazlarını kaldırmak, çift-C7x + canlı kamera/HDMI/Web Radar eşzamanlılığını kusursuzlaştırmak, saha takipçi kararlılığını yükseltmek ve RTX 5060 üzerinde izole bir deney dalında model/TIDL iyileştirme potansiyelini sınamak.

---

## 2. İki Bilgisayarlı Dal ve Dosya Kilidi Protokolü (Sıfır Merge Conflict)

`takimlar/ergene-core/src/` modüllere ayrılmıştır (`infer.py` CLI giriş noktası ve tüm argümanları birebir korunmuştur). İki ajan **kesinlikle yalnızca kendi sahip olduğu dosyalara** dokunur:

```text
main (1131604 - Korumalı çalışan sürüm; kırıcı değişiklik yasak)
 └── dev-opt (Ortak entegrasyon dalı)
      ├── win-opt     ──> Ajan A (Windows PC)
      ├── ubuntu-opt  ──> Ajan B (Ubuntu 20.04 + RTX 5060 + edgeai-tidl-tools)
      └── exp/model-v2 ─> Ajan B Faz 2 (İzole model/TIDL deney dalı)
```

### Dosya Sahipliği Matrisi

| Dosya / Klasör | Ajan A (Windows — `win-opt`) | Ajan B (Ubuntu 20.04 — `ubuntu-opt` / `exp/model-v2`) | Not |
|---|---|---|---|
| `takimlar/ergene-core/src/tracker.py` | **SAHİP (Yazabilir)** | **DOKUNMA** | `FODTracker`, `ICM20948Monitor`, risk & sektör |
| `takimlar/ergene-core/src/web_radar.py` | **SAHİP (Yazabilir)** | **DOKUNMA** | `IncidentManager`, `AsyncJpegEncoder`, HTTP/MJPEG |
| `takimlar/ergene-core/docs/*` | **SAHİP (Yazabilir)** | Sadece okuma (veya `docs/BENCHMARK_V2.md` ekleyebilir) | Düzenek ve planlama |
| `takimlar/ergene-core/src/engine.py` | **DOKUNMA** | **SAHİP (Yazabilir)** | Ön-işleme, NMS, decode, `run_benchmark`, TIDL oturum |
| `takimlar/ergene-core/src/camera.py` | **DOKUNMA** | **SAHİP (Yazabilir)** | V4L2 UVC ayar, `open_video_source`, `LatestCameraReader` |
| `takimlar/ergene-core/src/infer.py` | **DOKUNMA** | **SAHİP (Yazabilir)** | Env sarmalayıcı, canlı döngü, C7x+display overlap, CLI |
| `takimlar/ergene-core/src/self_test.py` | **DOKUNMA** | **SAHİP (Yazabilir)** | Otomatik regresyon ve entegrasyon test betiği |
| `takimlar/ergene-core/training/*`, `model/*` | **DOKUNMA** | **Sadece `exp/model-v2` dalında** | `dev-opt` Faz 1 içine karıştırma |
| `takimlar/ergene-core/degerlendir.sh`, `test-seti/*` | **DOKUNMA** | **DOKUNMA** | Jüri standardı ve sızıntısız test seti korunur |

---

## 3. Modüller Arası Sabit Arayüz Sözleşmesi (Kırılamaz İmza Kuralları)

İki ajanın paralel çalışmasında entegrasyon hatası olmaması için aşağıdaki imzalar sabit kalır:

1. **`tracker.py` dışa aktarımları:**
   - `CRITICAL_CLASSES`, `HIGH_CLASSES`, `get_risk_tier(class_name)`, `risk_color(tier)`
   - `compute_iou_xyxy(box_a, box_b)`, `box_center(box)`, `compute_sector(box, frame_wh)`, `compute_runway_status(confirmed_tracks, classes)`
   - `FODTracker(high_thresh=0.30, low_thresh=None, alpha=0.65, min_hits=3, max_age=5)` -> `update(boxes, scores, class_ids, now=None, frame_wh=(1280, 720), imu_shaking=False) -> list[dict]`
   - `ICM20948Monitor(dev_path="/dev/spidev0.3")` -> `snapshot() -> dict`, `stop()`
2. **`web_radar.py` dışa aktarımları:**
   - `DASHBOARD_HTML`
   - `IncidentManager(snapshot_dir="/tmp/ergene-fod-snapshots", max_events=50, max_snapshots=20)` -> `update(confirmed_tracks, classes, frame_wh, frame, imu_shaking=False) -> (telemetry_list, active_sectors)`, `snapshot_events() -> list`, `stop()`
   - `AsyncJpegEncoder(web_state, quality=80)` -> `submit(frame, frame_idx)`, `stop()`
   - `ThreadedHTTPServer`, `start_web_server(port, state) -> (server, actual_port)`
3. **`camera.py` dışa aktarımları:**
   - `open_video_source(source, cam_width=640, cam_height=480, cam_fourcc="auto") -> (cap, resolved_cam)`
   - `LatestCameraReader(cap, reopen_source=None, cam_width=640, cam_height=480, cam_fourcc="auto")` -> `read_fresh(last_seq, stop_event, timeout=0.2)`, `stop()`
4. **`engine.py` dışa aktarımları:**
   - `run_benchmark(...)`, `build_session_pool(...)`, `_run_single_infer(...)`, `compute_zoom_crop(...)`, `merge_foveated_detections(...)`, `parse_input_spec(...)`, `load_classes(...)`
   - **Not:** `_run_single_infer` ve `preprocess_corner` için `scratch_canvas` yerine önceden tahsisli çalışma tamponu yapısı eklenirse `scratch_canvas=None` varsayılan parametresi geriye dönük uyumlu bırakılmalıdır.
5. **`infer.py` CLI sözleşmesi:** `degerlendir.sh` ve `README.md` içindeki tüm CLI bayrakları (`--model`, `--classes`, `--artifacts`, `--test-seti`, `--sonuc`, `--camera`, `--web-port`, `--enhance-lowlight`, `--cores`, `--dual-zoom`, `--cam-width`, `--cam-height`, `--cam-fourcc`, `--display`, `--save-video`, `--conf`, `--min-hits`, `--max-frames`, `--snapshot-dir`, `--no-delegate`, `--cpu-only`) korunur.

---

## 4. Ajan B Görevleri (Ubuntu 20.04 + RTX 5060 + `edgeai-tidl-tools`)

### Faz 1 — `ubuntu-opt` Dalı (`engine.py`, `camera.py`, `infer.py`, `self_test.py`)

#### [B1] `infer.py`: `/opt/t3-edgeai-env` Otomatik Ortam Koruyucu (`sudo` Tuzağı Çözümü)
- **Sorun:** Kart üzerinde `sudo python3 takimlar/ergene-core/src/infer.py ...` doğrudan çalıştırıldığında `sudo` güvenlik gereği `LD_LIBRARY_PATH` ve `PYTHONPATH` değişkenlerini siler; `TIDLExecutionProvider` kaybolur ve sistem sessizce `1.2 FPS` ARM CPU'ya düşer.
- **Çözüm:** `infer.py` en üstünde, **`import onnxruntime` / `from engine import ...` öncesinde**, yalnızca `platform.system() == "Linux"` ve `/opt/t3-edgeai-env` dosyası mevcutsa, `--cpu-only` / `--no-delegate` verilmemişse ve `ERG_ENV_BOOTSTRAPPED` sentinel değişkeni ayarlı değilken `LD_LIBRARY_PATH` içinde edgeai/tidl yolu eksikse: `bash -c 'source /opt/t3-edgeai-env >/dev/null 2>&1 && env -0'` ile ortamı okuyup `os.environ` güncelle veya `os.execvpe(sys.executable, ...)` ile tek seferlik temiz yeniden başlat. (Sonsuz döngüyü önlemek için mutlaka `ERG_ENV_BOOTSTRAPPED=1` koy; `olcum/calistir.py` altında zaten yüklenmişse doğrudan geçer.)

#### [B2] `infer.py`: Deterministik TIOVX / C7x Kapanış ve Erken Çıkış Temizliği
- **Sorun:** `run_camera_demo` içinde yerel `sess0` ve `sess1` değişkenleri `finally:` bloğundaki `sessions.clear(); gc.collect()` sırasında hâlâ güçlü referans tutar (aynı durum `cap is None` erken çıkışında da var). TIOVX DMA belleğinin kilitlenmemesi (`DDR_SHARED_MEM` sızıntısı olmaması) için tüm referansların kesin düşürülmesi gerekir.
- **Çözüm:**
  - `cap is None` erken çıkışında `sess1 = None; sess0 = None; sessions.clear(); gc.collect()`.
  - `finally:` bloğunun sonunda önce tüm worker havuzları (`zoom_executor`, `display_infer_exec`) ve thread'ler kapatıldıktan sonra `in0 = None; sess1 = None; sess0 = None; sessions.clear(); gc.collect()`.

#### [B3] `infer.py`: Çift-C7x + `cv2.imshow` Tam Paralel Overlap, `c7x_2` Hata İzolasyonu & Log/HUD Optimizasyonu
- **Sorun 1 (`1131604` eksiklik):** `display_infer_exec` yalnızca `not use_zoom` (tek C7x) iken açılıyor. Çift C7x + `--display` açıldığında `imshow` ana döngüde C7x'i blokluyor.
- **Sorun 2 (`c7x_2` dayanıklılığı):** Canlı modda `zoom_future.result()` beklenmedik bir TIOVX/IPC hatası fırlatırsa tüm canlı akış çöküyor.
- **Sorun 3 (`c7x_ms` metriği):** Tek C7x'te `--dual-zoom on` seçildiğinde iki ardışık C7x geçişi yapılıyor ama `c7x_ms = max(c7x_vals)` sadece tek geçişi raporluyor (gerçek harcanan C7x süresi `sum` olmalı; paralel 2× C7x'te `max` doğrudur).
- **Sorun 4 (A53 CPU & SSH jitter):** Web izleyicisi (`stream_clients == 0`), `--display`, `--save-video` ve bu karede snapshot yazma ihtimali yokken bile her kareye OpenCV HUD/kutu çiziliyor. Ayrıca `len(confirmed) > 0` iken saniyede 30 kez SSH'a `print(...)` basılıyor.
- **Çözüm:**
  - Tek ve çift C7x modlarının **ikisinde de** `--display` açıkken bir önceki karenin `cv2.imshow` + `waitKey(1)` çağrısını, yeni karenin C7x çıkarımı arka planda çalışırken paralel yürüt (tek `infer_exec` ile çift veya tek C7x çıkarım paketini gönder, aynı anda `pending_display_frame` göster).
  - `zoom_future.result()` `try/except` ile sarılsın; ardışık hata verirse `zoom_executor`'ı kapatıp otomatik tek C7x'e (`sess0`) düşerek yayını kesmesin.
  - `c7x_ms`: `zoom_future is not None` (paralel 2× C7x) ise `max(c7x_vals)`, ardışık tek-C7x zoom ise `sum(c7x_vals)` hesapla.
  - Çizim kararını `need_render = display or (writer is not None) or has_viewers or (incidents.snapshot_dir is not None and len(confirmed) > 0)` şeklinde koşullandır (`need_render` False ise `frame` üzerine OpenCV çizimi yapma).
  - Konsol `print(...)` çıktısını: `runway_status` değiştiğinde, aktif track sayısı/kimlikleri değiştiğinde veya son logun üzerinden `>= 1.0 sn` geçtiğinde bas (durum değişimi anında sıfır gecikme, sabit durumda saniyede 1 temiz satır).

#### [B4] `engine.py`: `preprocess_corner` Sıfır-Kopya NCHW & Küçültme Sonrası In-Place LUT (~9.5× Daha Az Piksel)
- **Sorun 1:** `apply_lowlight_lut` şu an `cv2.resize` **öncesinde** `640×480` veya `1280×720` tam kareye uygulanıyor ve yeni matris tahsis ediyor. Küçültülmüş `416×312` veya `416×234` ROI'ye uygulandığında işlem alanı ~2.4×–9.5× küçülür ve `dst` ile ek bellek ayrılmaz.
- **Sorun 2:** `preprocess_corner` her karede `np.ascontiguousarray(np.transpose(canvas, (2, 0, 1))[None])` ile yeni `519 KB` dizi ayırıyor (`--dual-zoom` ile karede 2×) ve sabit çözünürlükte bile `canvas[new_h:target_h, :] = 114` dolgusunu her karede tekrarlıyor.
- **Çözüm:**
  - `PreprocessBuffer` (veya genişletilebilir `scratch_canvas` / `PreallocBuffer`) sınıfı/yapısı ekle: `bgr_canvas` (bir kez `114` doldurulmuş, yalnızca boyut/letterbox bölgesi değiştiğinde kenarları yenilenen) ve önceden tahsisli `nchw_u8` (`[1, 3, H, W]`, `uint8`) tamponu.
  - `cv2.resize` çıktısını `bgr_canvas[0:new_h, 0:new_w]` içine yaz; `enhance_lowlight` açık ise yalnızca `bgr_canvas[0:new_h, 0:new_w]` bölgesinin ortalamasını kontrol edip `cv2.LUT(roi, LOWLIGHT_LUT, dst=roi)` olarak yerinde uygula.
  - `uint8` + `NCHW` yolunda `cv2.split(bgr_canvas, mv=(out[0], out[1], out[2]))` veya dilim kopyasıyla ek bellek tahsisatı olmadan doğrudan bitişik `[1, 3, H, W]` tensör üret (tek-işlemcili/havuzsuz çağrılarda tampon paylaşım yarışına dikkat: `run_benchmark` içinde her üretici thread'e kendi `PreprocessBuffer` örneği ver veya benchmark `ready_q` öğesi için güvenli kopya/çift-tampon kullan!).
  - **Doğruluk Kilidi:** `mAP@0.5` (`test-seti/` üzerinde CPU FP32) eski ve yeni `preprocess_corner` arasında fark üretmemeli (LUT kapalıyken bit-birebir aynı `uint8` tensör çıktısı doğrulanmalı).

#### [B5] `engine.py`: `run_benchmark` (`degerlendir.sh`) Hız Optimizasyonu (`111.7 FPS` Üstüne Çıkış)
- **Sorun 1 (Cold-Start Bubble):** `t_wall0` başladığında `ready_q` boş; ilk kareler JPEG'den çözülüp boyutlandırılana kadar iki C7x çekirdeği boş bekliyor.
- **Sorun 2 (`extract_ti_c7x_ms` GIL maliyeti):** 300 kare boyunca her karede `get_TI_benchmark_data()` C++ → Python `dict` oluşturuyor.
- **Sorun 3 (`decode_outputs` gereksiz kopya):** `dets = dets_raw.reshape(-1, 5).astype(np.float32)` ve `np.isfinite(dets).all(axis=1)` tüm `200` satıra uygulanıyor, sonra `dets[:, 4] >= conf_threshold` ile çoğunlukla 1–3 satır kalıyor. Önce 4. sütunu (`scores >= conf_threshold`) maskeleyip yalnız geçen satırlarda `isfinite` + `float32` + kutu ölçekleme yapmak çok daha hızlı.
- **Sorun 4 (Tek-C7x `wall_sec`):** `else:` kolunda `wall_sec` ölçülmediği için FPS `1000 / avg_latency` ile hesaplanıyor (gerçek duvar saati FPS'i de ölçülebilir).
- **Çözüm:**
  - `ready_q = queue.Queue(maxsize=16)` yap, `producer_loop`'ları başlatıp en az `min(8, len(image_files))` kare kuyruğa dolduktan veya `0.05 sn` ısınma sonrası `cons_threads` ve `t_wall0` başlat (veya `prepare_frame`'i thread-local tamponla çalıştır). *Not: Sadece kurallara %100 dürüst zamanlama: eğer test setini ölçüm öncesi belleğe önceden yüklemek jüri ölçüm niyetine aykırı görünürse ön-yükleme yerine yalnızca `producer` ve `consumer` kuyruk derinliğini (`maxsize=16`) + hızlı `cv2.imread`/`preprocess_corner`/`decode_outputs` optimize et; `t_wall0` gerçek I/O + çıkarımı kapsamaya devam etsin!*
  - `extract_ti_c7x_ms` çift-C7x benchmarkta her 5. karede bir (60 örnek, istatistiksel olarak yeterli) çağrılsın veya sadece mevcutsa hafif okunsun.
  - `decode_outputs` içinde 2-çıktılı (`dets`, `labels`) dalında önce skor maskesi (`scores_raw >= conf_threshold`) uygula, `valid` maskesini sadece geçen adaylar üzerinde hesapla.
  - `evaluate_coco_map` içinde `HAS_PYCOCO` True iken `COCOeval.summarize()` çıktısının `stdout` gürültüsü varsa koru veya davranışı bozma; `mAP@0.5` değerinin `0.6242` (CPU) ile birebir aynı kaldığını doğrula.

#### [B6] `camera.py`: V4L2 Thread-Safe Kapatma ve MJPG/YUYV Format Doğrulaması
- **Sorun 1 (`SIGSEGV` riski):** `LatestCameraReader.stop()` içinde `self._thread.join(timeout=1.0)` zaman aşımına uğrarsa (örn. USB kamera kablosu çıkarıldığında V4L2 `read()` blokluyken), `stop()` hemen ardından `self._cap.release()` çağırıyor ve arka plan thread ile eşzamanlı `VideoCapture` bellek ihlali riski doğuruyor.
- **Sorun 2 (V4L2 Sıralama):** Bazı UVC sürücüleri `CAP_PROP_FRAME_WIDTH/HEIGHT` ayarlandığında `FOURCC`'yi sıfırlar veya YUYV'ye döner. Ayrıca yüksek çözünürlük istendiğinde (`--cam-width 1280 --cam-height 720`) gerçek alınan genişlik/yükseklik/FOURCC/FPS loglanmıyor.
- **Çözüm:**
  - `LatestCameraReader` içine `self._cap_lock = threading.Lock()` veya sahiplik bayrağı ekle; `stop()` çağrısında `join(timeout=2.0)` kullan ve `self._thread.is_alive()` hâlâ True ise `release()` işlemini arka plan thread'in çıkış `finally:` bloğuna bırak (asla paralel `read()` + `release()` yapma).
  - `open_video_source` içinde `FOURCC` + `WIDTH` + `HEIGHT` + `FPS` ayarlandıktan sonra `FOURCC`'yi gerekirse yeniden teyit et ve açılan kameranın gerçek çözünürlük/FOURCC/FPS bilgisini tek satırda logla (`Kamera acildi: ... (640x480 @ 30fps, YUYV)`).

#### [B7] `src/self_test.py`: Tek Komutluk Linux Doğrulama Paketi
- Yeni dosya `takimlar/ergene-core/src/self_test.py` oluştur:
  1. `olcum/kontrol.py --takim ergene-core` çalıştırıp `0` hata/uyarı doğrula.
  2. `FODTracker` senaryolarını test et: (a) boş gürültü (1 yüksek + düşük kareler) yanlış alarm vermemeli, (b) gerçek küçük FOD (`16×16` kutu, sınıf salınımı `Bolt` ↔ `Screw` ve 2 px kayma) `track_id` kaybetmemeli, (c) IMU sarsıntısında `MOVING` yanlışı üretmemeli.
  3. `IncidentManager` + `start_web_server(0, ...)` üzerinde `/`, `/api/status`, `/api/events`, `/snapshots/...` HTTP 200 ve XSS kaçışını doğrula, `stop()` sonrası thread sızıntısı kalmadığını kontrol et.
  4. Opsiyonel `--with-eval` bayrağıyla `degerlendir.sh`'ı CPU modunda çalıştırıp `mAP@0.5` değerinin `>= 0.6240` olduğunu doğrula.

---

### Faz 2 — `exp/model-v2` İzole Model & TIDL Deney Dalı (RTX 5060 + `tidl-tools 11_00_06_00`)

> **Kural:** Bu çalışma **ayrı `exp/model-v2` dalında** yapılır. `main` ve `dev-opt`'taki mevcut `model.onnx` + `artifacts/` (`0.6229 mAP@0.5`, `111.7 FPS`) kesinlikle bozulmaz. Yalnızca O1 üzerinde daha yüksek doğruluk/hız ve sıfır regresyon kanıtlanırsa kabul edilir.

1. **`model.prototxt` Analizi:** Mevcut `confidence_threshold: 0.05` vs `0.01` veya `0.02` ile yeniden TIDL derleme deneyi (`edgeai-tidl-tools 11_00_06_00`, hedef `AM67A`, **`0x20250429` firmware imzası zorunlu — `11_00_08_00` KESİNLİKLE YASAK**): `mAP@0.5` ve `AR@100` (`0.5798` → `0.60+`) artışı hız kaybı olmadan sağlanabiliyor mu?
2. **Saha Genellemesi Fine-Tuning (RTX 5060):**
   - `training/train.py` temel alınarak: (a) **Boş zemin negatif örnekleri** (sızıntısız FOD arka plan kırpımları veya masa/asfalt boş kareleri, `filter_empty_gt=False` korunarak) ile boş pist false-positive oranını düşürme, (b) `Washer`/`Nut`/`Screw`/`Wire` küçük nesneler için ölçek/keskinlik augmentasyonu ayarı.
   - **Veri Sızıntısı Yasağı:** `takimlar/ergene-core/test-seti/` (300 görüntü) eğitim ve kalibrasyonda **KESİNLİKLE KULLANILMAZ**.
   - **Kalite Kapıları:** `270/270` düğüm tek alt-graf (`0` CPU fallback), `0x20250429` ağ başlığı, `test-seti/` üzerinde `mAP@0.5 > 0.6229`, canlı masa boş-zemin testinde daha düşük hayalet tespit.

---

## 5. Ajan A Görevleri (Windows PC — `win-opt` Dalı)

> **Not:** Kullanıcı onayı geldikten sonra Ajan A tarafından `win-opt` dalında uygulanacak ve `dev-opt` ile birleştirilecektir.

#### [A1] `tracker.py`: `FODTracker` Saha Kararlılığı ve Küçük Nesne ID Sürekliliği
- **Bulgu 1 (`1131604` erken silme bug'ı):** `FODTracker.update` satır 790'daki `if trk.get("low_hits", 0) > 8 or trk["score"] < self.high_thresh * 0.80:` koşulu, `trk["score"]` EMA formülünde (`0.7 * yeni + 0.3 * eski`) tek bir `0.15` skorlu eşleşme geldiğinde (`0.7*0.15 + 0.3*0.50 = 0.255`) veya iki düşük skorlu karede `< 0.24` olup **onaylanmış bir FOD izini dahi anında yok ediyor** (ID reset + yeni event kaydı!).
- **Bulgu 2 (Boş masa hayalet alarmı):** Aday iz (`confirmed == False`) henüz onaylanmadan `max_age=5` boyunca yaşıyor ve `low_hits` ile onaylanabiliyor (`hits >= min_hits`). Boş zeminde 1 rastgele `0.31` parlaması + 2 adet `0.14` gürültüsü yanlış alarm üretebiliyor.
- **Bulgu 3 (Küçük nesnede çapraz-sınıf ID kopması):** `12–25 px` `Washer`/`Nut`/`Bolt` nesnelerinde kamera titreşiminden kaynaklı `2–3 px` kayma + sınıf salınımı (`Bolt` ↔ `Screw`) IoU'yu `0.50` civarına çekiyor; `same_class=False` eşiği `0.65` olduğu için eski iz düşüp yeni ID açılıyor.
- **Çözüm:**
  - Aday iz (`not confirmed`) için: yalnız `high` eşleşmelerle (veya en fazla 1 düşük ara kareyle) onaylanabilsin, adayken `max_age` = `2` olsun (boş masa parlaması hemen elensin).
  - Onaylı iz (`confirmed`) için: `trk["score"] < self.high_thresh * 0.80` ile anında silme yerine ardışık düşük skor/kayıp sayacı (`low_hits > 8` veya uzun süre high görmeme) kullanılsın; böylece tek karelik güven düşüşünde ID sıfırlanmaz.
  - Çapraz-sınıf (`same_class=False`) eşleştirmede küçük kutular (`max(w, h) < 40 px`) için IoU yanında normalize merkez mesafesi (`dist <= max(18.0, 0.75 * box_diag)` ve `IoU >= 0.35`) desteği eklenerek aynı nesnenin `Bolt` ↔ `Screw` salınımında ID sabit tutulsun.

#### [A2] `web_radar.py`: `IncidentManager` Sıfır-Bloklama Asenkron Kanıt Yazıcı & Bellek Sızıntısı Koruması
- **Bulgu 1:** `self.by_track` sınırsız büyüyor (uzun demo/çalışmada bellek artışı).
- **Bulgu 2:** `CRITICAL`/`HIGH` sabit FOD gördüğünde ilk karede ana döngü içinde senkron `cv2.imwrite` + `glob("*.jpg")` + `stat` çalışıyor (`~20–45 ms` tek kare takılması / jitter).
- **Çözüm:**
  - `self.by_track` `collections.OrderedDict` yapılıp `max_tracks = max(200, max_events * 4)` ile sınırlandırılacak.
  - `AsyncSnapshotWriter` arka plan iş parçacığı eklenecek: kare kopyası (`frame.copy()`) kuyruğa bırakılıp `cv2.imwrite` ve `max_snapshots` temizliği arka planda yapılacak; kayıt bittiğinde `rec["snapshot_url"]` thread-safe güncellenecek; `IncidentManager.stop()` ile temiz kapatılacak.

#### [A3] `web_radar.py`: MJPEG Soket Timeout, Bağlantı Dayanıklılığı ve XSS-Güvenli Web Radar Cilası
- **Bulgu:** `/stream.mjpg` soketinde `timeout` olmadığı için Wi-Fi istemcisi aniden koptuğunda `self.wfile.write` bloklanabiliyor ve `Ctrl+C` kapanışını geciktiriyor. Ayrıca `DASHBOARD_HTML` içinde `innerHTML` doğrudan string birleştiriyor.
- **Çözüm:**
  - `RadarHandler.setup()` içinde `self.request.settimeout(3.0)` (veya `timeout = 3.0`) tanımla; kopuk sokette temiz exception yakalanıp thread hemen sonlansın.
  - `DASHBOARD_HTML` içinde hafif XSS-kaçış yardımcısı (`esc()`) ve canlı bağlantı durumu göstergesi (`CANLI` / `BAGLANTI KESILDI`) ekle (harici CDN yok, Minimal OS çevrimdışı %100 uyumlu).

---

## 6. Ubuntu 20.04 Ajanı (`ubuntu-opt`) Başlangıç ve Teslim Protokolü

1. Repoyu güncelleyin ve `dev-opt` dalını çekin:
   ```bash
   git fetch origin --prune
   git checkout dev-opt
   git pull --ff-only origin dev-opt
   git checkout -b ubuntu-opt
   ```
2. **Sadece** `takimlar/ergene-core/src/engine.py`, `camera.py`, `infer.py` ve yeni `self_test.py` dosyalarında `[B1]–[B7]` görevlerini uygulayın (`tracker.py`, `web_radar.py` ve `test-seti/`'ne dokunmayın).
3. Her adımdan sonra doğrulayın:
   - `python3 olcum/kontrol.py --takim ergene-core` (**0 hata / 0 uyarı**)
   - `python3 takimlar/ergene-core/src/self_test.py --with-eval` (`mAP@0.5 >= 0.6240` ve `degerlendir.sh` FPS artışı ölçümü)
4. Değişiklikleri `ubuntu-opt` dalına commit edip GitHub'a pushlayın (`git push -u origin ubuntu-opt`), ardından Faz 2 için `dev-opt` / `main` bazından ayrı `exp/model-v2` dalına geçip RTX 5060 + `tidl-tools 11_00_06_00` deneylerini yürütün.
