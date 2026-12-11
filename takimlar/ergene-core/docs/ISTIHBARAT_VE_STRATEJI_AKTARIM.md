# Ergene-Core — 11 Aralık 2026 Rakip İstihbaratı, Jüri Puanlama Tablosu ve 1.'lik İleri Mühendislik Aktarım Dosyası

> **[GEÇİCİ KOORDİNASYON & STRATEJİ DOSYASI — `main` tesliminden önce silinecektir!]**  
> **Hazırlayan:** Windows Ajanı (11 Aralık 2026, TSİ)  
> **Alıcı:** Ubuntu 20.04 + RTX 5060 Ajanı (`exp/model-v2` dalı)  
> **Amaç:** `t3gemstone/challenge-01` ekosistemindeki 40 fork taraması, 8 Tier-1 TIDL (`0x20250429`) rakip analizi, jüri puanlama simülasyonu, rakiplerden temiz-oda uyarlanacak en iyi mühendislik hamleleri, rakiplerin takıldığı darboğazlar ve iki ajan arasındaki güncel görev paylaşımını aktarmak.

---

## 1. Jüri Puanlama Tablosu (100 Puan — Tüm Projeler Tamamlanmış Varsayımıyla)

Resmî `docs.t3gemstone.org` kriterleri (`task.md`, `evaluation.md`, `final.md`, `ethics.md`) ve `community.t3gemstone.org` resmî ekip kararları (`t/1012` açık kaynak ekosistem bonusu, `t/1015`, `t/1049`, `t/1055`) baz alınarak tüm takımların taahhüt ettikleri eksikleri tamamladığı varsayımıyla simüle edilen jüri tablosu:

**Rubrik:** Algoritma/Veri (`30`) + AM67A Donanım/Hızlandırıcı (`25`) + Uçtan Uca/Canlı Demo (`20`) + Tekrarlanabilirlik/Ekosistem (`15`) + Özgünlük/Yarışma Katkısı (`10`).

| Sıra | Takım (Repo / Dal) | Alg. & Veri (30) | AM67A Donanım (25) | Uçtan Uca & Demo (20) | Tekrarl. & Ekos. (15) | Özgünlük (10) | **TOPLAM** | Gerçek Durum (11 Ara 2026) |
|---:|---|---:|---:|---:|---:|---:|---:|---|
| **1** | **`wolves` / KROKİ** (`stkyzn`, `kroki`) | 25 | **24** | **19** | 13 | **10** | **91** | O1 ~30 FPS (`C7x` + `DMPAC-DOF 1.4ms` + `VPU` + `VPAC-MSC` + C `ICM-20948`); **ama `main` boş, `test-seti/` 0 dosya, `kurulum.sh` yok.** |
| **2** | **`ari-kovani`** (`erkambbb` + `YusufMuharremDaskaya`) | **28** | 23 | 17 | 14 | 8 | **90** | 8 Ara dış repolarda (`tidl-am67a-recipes`) **RF-DETR tek alt-graf `~55 ms`, `0.891 mAP`** + SigLIP2 veri hattı; **ama `challenge-01` 25 Kas'tan beri duman testinde.** |
| **3** | **Ergene Core** (`TheChefMamii`) | 24 | **24** | **19** | 13 | 9 | **89** | **Gerçek O1 `111.7 FPS` Dual-C7x (`93.1×`, `0` fallback), `300` sızıntısız 31-sınıf `test-seti/`, Web FOD Radar + IMU + kamera HAZIR!** `exp/model-v2` (`cand_0.01`) `~0.629` O1 projeksiyonunda. |
| **4** | **`0rce` / Tiny-Aero** (`sametyilmaztemel`, `main`) | 27 | 18 | 18 | **15** | 9 | **87** | Sıfırdan `24K` `TinyMotionNet-W`, `0.9500` Macro F1, 12 ADR, 644 dosya; **ama fiziksel O1 kartı yok (`t/1049`), `0.94M MAC` ağda C7x hız farkı belirsiz.** |
| **5** | **`ede-tek`** (`OmerEmre46`, `kart-deneme`) | 25 | 19 | 16 | 13 | 9 | **82** | `EfficientAD-S` PCB `0.9938` AUROC (`4×4→3×3` TIDL fix); **ama 30 Kas'tan beri durgun, `main` boş, O1 + ışık kutusu fikstürü yok.** |
| **6** | **`gemcore-o1`** (`Selim419`, `ozgur79`, `main`) | 22 | 20 | **19** | 13 | 6 | **80** | Gerçek O1 `56.2 FPS` / `0.618 mIoU`, kendi O1+IMX708 verisi, LEGO Build HAT aracı; **ama MEB ortak proje, `test-seti` epoch seçiminde kullanılmış, `src/` canlı kod yok.** |
| **7** | **`gemvision`** (`halegnclr`, `main`) | 19 | 20 | 16 | 12 | 8 | **75** | Gerçek O1 `38.5 FPS` (`26.6` canlı), `Resize` fix; **ama resmî `test-seti/` skoru sadece `%29.4 mIoU` (domain shift), README `TODO` dolu.** |
| **8** | **`gemscout`** (`muskec06`, `main`) | 19 | 18 | 16 | 14 | 7 | **74** | Bizimle aynı `YOLOX-tiny-lite 416`, `70` test + CI; **ama kart yok, `insan AP = 0.128` zayıf, 2×–6× karolama ağır.** |
| **9** | **`sigma-aero-salih`** (`SalihBuluttt`, `main`) | 19 | 17 | 14 | 11 | 8 | **69** | Sıfırdan `51.9 KB` Zero-DCE++ (`19.83 dB PSNR`); **ama TIDL artefaktı yok, 15 test karesi, kart yok.** |
| **10** | **`gozcu`** (`Talhaeser1`, `main`) | 16 | 17 | 14 | 12 | 6 | **65** | `YOLO26n 1280×736` (`360/360` C7x); **ama NOMAD `0.129/0.258 mAP`, kart yok, `AGPL-3.0` lisans krizi.** |

*(İlk 10 Dışı: `gagahertz` `@esat113` — `52/100`: Google Perch v2 `%100` TF CPU, eğitim/TIDL yok, yalnız 2 ses penceresi.)*

> **Stratejik Sonuç:** 20 Aralık 1. turunda fiziksel hazırlıkla zaten 1.–2. sıradayız; ancak **23 Ocak Final Günü'nde** `wolves` (`91`) ve `ari-kovani` (`90`) eksiklerini kapattığında fark sadece **2 puan** olacak. Aşağıdaki hamlelerle **Ergene Core'u `89 → 95–96/100` bandına** çekip 1.'liği tartışmasız kilitliyoruz!

---

## 2. Rakiplerden Temiz-Oda Uyarlanacak En İyi 7 Mühendislik Hamlesi

*(Hiçbir rakipten kod kopyalamadan, %100 kendi MIT/Apache-2.0 uygulamamızla daha iyisini yapma planı)*

| # | İlham Kaynağı | Alınacak Mühendislik Fikri | Ergene Core'da Nasıl Daha İyisini Yapacağız? | Beklenen Jüri Puan Etkisi |
|---|---|---|---|---|
| **1** | **`ari-kovani`** (`aircraft-dataset-pipeline` & `tidl-am67a-recipes`) | **Hard-Negative Mining + Küçük Hedef Sentezi (`<32 px`) + Katman Bazlı TIDL Niceleme Teşhisi** | FOD-A'da hiç boş arka plan karesi yok (`0` negatif) ve `Washer`/`Nut` `8.8–27 px`. Ubuntu RTX 5060 üzerinde yalnız `leakfree_split` train kısmına (1) boş asfalt/masa arka plan negatifleri, (2) küçük metalik FOD crop-paste sentezi, (3) **`YOLOX-s-lite` (`416×416` veya `512×512`) veya QAT** deneyi ile **`mAP@0.5: 0.629 → 0.68–0.72+`** sıçraması! | **Algoritma: +3 / +4 puan** |
| **2** | **`wolves`** (`KROKİ`) | **AM67A Çoklu Donanım Bloğu (`VPAC-MSC` / `VPU H.264`) + `cProfile` A53 Profilleme** | Biz zaten **Dual-C7x (4 TOPS)** çalıştıran tek takımız; buna canlı akışta/kayıtta opsiyonel **GStreamer `v4l2h264enc` (VPU donanım video kanıt kaydı)** veya `VPAC-MSC` ölçekleme desteği + A53 `cProfile` raporu ekleyerek `wolves`'un çoklu-IP avantajını nötrlüyoruz. | **AM67A Donanım: +1 puan (`25/25`)** |
| **3** | **`0rce`** (`Tiny-Aero`) | **ADR Karar Günlüğü + Aşama Bazlı Gecikme Profili + "Boş Pist Öğren & İzle" + Güven Kalibrasyonu** | (a) `docs/KARARLAR.md` ile tüm kritik mimari/TIDL kararlarını gerekçelendiriyoruz. (b) `sonuc.json` / benchmark çıktısına aşama gecikmelerini (`preprocess`, `c7x`, `decode`, `tracker`) ve güven kalibrasyonunu ekliyoruz. (c) Canlı Web FOD Radar'a **10 sn "Boş Pist Kalibrasyonu" (background mask / statik sahte-kutuları bastırma)** ekleyerek her jüri masasında `0` yanlış alarm garantisi veriyoruz! | **Tekrarl. & Demo: +2 puan** |
| **4** | **`gemcore-o1` & `gemvision`** | **Kendi O1 Kameramızla Gerçek Saha Doğrulaması** | `test-seti/` (300 FOD-A karesi) temiz kalırken, O1 + Logitech kamerayla pist maketimiz üzerinde çekilmiş **30–50 gerçek FOD + boş pist karesinde** *zero-shot domain transfer* başarımını ölçüp `docs/gercek_pist_dogrulama.md` olarak sunuyoruz. | **Algoritma & Demo: +1.5 puan** |
| **5** | **`gemscout`** | **`SHA256SUMS` + `kurulum.sh` + `UDP-JSON` Telemetri + Birim Testleri** | `model/SHA256SUMS` bütünlük denetimi, genişletilmiş `self_test.py` ve havalimanı yer kontrol istasyonuna / otonom pist süpürücüsüne anlık alarm basan **`--udp-json` telemetri çıkışı** ekliyoruz. | **Uçtan Uca & Tekrarl.: +1 puan** |
| **6** | **`ede-tek`** | **Katman Bazlı TIDL Teşhis Hikâyesi + "Sıfır Kaçan Kritik FOD" Operasyonel Eşik Analizi** | `model.prototxt` `confidence_threshold: 0.05 → 0.01` teşhisini (`+0.0060 mAP`, `+0.0157 AR@100`, `0` ekstra canlı FP) ve kritik metalik FOD sınıflarında (motor hasarı riski) yüksek duyarlılık (recall) çalışma eşiği analizini belgeliyoruz. | **Algoritma: +1 puan** |
| **7** | **Resmî Forum (`t/1012`)** | **Açık Kaynak Ekosistem Katkısı Bonusu** | `docs/AM67A_DUAL_C7X_TIDL_REHBERI.md` dosyasını hazırlayıp T3 Gemstone Forum'da (`community.t3gemstone.org`) `uint8` giriş + 16-bit tespit başı + Dual-C7x (`core_number=1,2`) derleme/çalıştırma notlarını paylaşıyoruz (`t/1012`: *"ek bir avantaj"*). | **Ekosistem: +1 / +2 puan** |

---

## 3. Rakipler Nerede Takıldı? (Adli Darboğaz Analizi → Bizim Önleme Kuralımız)

| Rakip | Tam Olarak Nerede Takıldılar? (Doğrulanmış Kanıt) | Ergene Core Önleme ve Fark Açma Kuralı |
|---|---|---|
| **`ari-kovani`** | **Aşırı Geniş AR-GE / Entegrasyon Gecikmesi:** Aynı anda `YOLOX`, `YOLO26`, `RF-DETR` ve dev sentetik veri hattı açtıkları için `challenge-01` 25 Kasım'dan beri duman testinde kaldı. | **Çift Hatlı Disiplin:** Çalışan `dev-opt + cand_0.01` derhal `main`'e kilitlenip O1'de `calistir.py` onaylanır. Daha büyük model (`YOLOX-s-lite` / `512` / QAT) yalnızca izole `exp/model-v2` dalında denenir; O1'de kanıtlanmadan `main`'e geçilmez! |
| **`wolves`** | **`test-seti/` (0 dosya) + `main` Boş + `kurulum.sh` Eksik:** Tüm eforu canlı SLAM'e verip yarışma teslim paketini (`test-seti` piksel maskeleme ve `c_derle.sh` kurulum otomasyonu) sona bıraktı. | `300` sızıntısız `test-seti/` zaten hazır; her yeni modelde `olcum/calistir.py` ve `olcum/kontrol.py` anında çalıştırılır, `0` hata/uyarı korunur. |
| **`0rce`** | **Fiziksel O1 Kartı Yok (`t/1049`) + Ultra-Küçük Modelde C7x Gerekçesi Zayıf (`0.94M MAC`):** Gerçek kart ölçümü ve fiziksel titreşim demosu hâlâ belirsiz. | Bizde gerçek O1 + kamera + `ICM-20948` + pist maketi var; `3.21+ GMAC` dedektörde ARM CPU `1.2 FPS` iken Dual-C7x **`111.7–130+ FPS` (`93×+`)** hızlandırma gerekliliğini tartışmasız kanıtlıyor. |
| **`gemcore-o1`** | **Validation Leakage + `src/` Canlı Kod Eksik + MEB Ortak Proje:** `test-seti` genişlik/epoch seçiminde kullanıldığı için iyimserlik yanlılığı doğdu. | **`test-seti/` KIRMIZI ÇİZGİ:** Ubuntu ajanı hiçbir eğitim, hiperparametre veya kalibrasyon seçiminde `test-seti/` kullanmayacak; tüm seçimler yalnızca `leakfree_split` train/val üzerinde yapılacak! |
| **`gemvision`** | **Domain Shift Çöküşü (`%82.9 → %29.4 mIoU`) + `TODO` Kalıntıları:** Eğitim verisi sadece gündüz tepeden iken gerçek testte eğik/gece/karlı görüntülerde model çöktü. | Eğitimde agresif HSV/parlaklık/ölçek artırımı + boş arka plan negatifleri + gerçek pist maketinde `30–50` karelik *zero-shot* doğrulama testi. |
| **`gemscout`** | **`insan AP = 0.128` (416×416 Küçük Nesne Kaybı) + Tek C7x Karolama Maliyeti:** `2×1` veya `3×2` karolama gecikmeyi 2×–6× büyütüyor. | Bizim **`--dual-zoom`** mimarimiz `c7x_1` (tam kare) ve `c7x_2` (merkez pist yakınlaştırma) çekirdeklerini **eşzamanlı paralel** çalıştırarak gecikmeyi ikiye katlamadan küçük `Washer/Nut/Screw` çözünürlüğünü 2× artırıyor! |
| **`gozcu`** | **`Ultralytics AGPL-3.0` Lisans Bombası + `0.129 mAP`:** MIT yarışma reposuyla çelişen AGPL ağırlıklarına sıkıştı. | **Kesin Yasak:** `Ultralytics` / `AGPL-3.0` kod veya ağırlığı asla kullanılmayacak! Yalnızca temiz **Apache-2.0 / BSD-3 (`edgeai-mmdetection` YOLOX-lite)** hattında kalınacak. |
| **`ede-tek`** | **`4×4` Conv TIDL Hatası + Fiziksel Fikstür Yok + 11 Günlük Sessizlik:** Kartta hiç denenmedi, `main` boş. | Her yeni TIDL derlemesinde **3 zorunlu kapı:** (1) `tidl_net.bin` magic = **`0x20250429`** (`11_00_06_00`), (2) **`0` CPU fallback** (tek alt-graf), (3) `DDR_SHARED_MEM` **`0` sızıntı**. |

---

## 4. Ubuntu (RTX 5060) ↔ Windows Güncel Görev Paylaşımı

### Ubuntu Ajanı (`exp/model-v2` — RTX 5060 GPU + TI `tidl-tools 11_00_06_00` Hattı)
*Not: `exp/model-v2` üzerindeki `cand_0.01` (`+0.0060 mAP@0.5`, `+0.0157 AR@100`) zaten başarıyla tamamlandı. Sıradaki yüksek etkili hedefler:*

1. **`[U1]` Deney 2 — `mAP@0.5: 0.629 → 0.68–0.72+` Sıçrama Paketi (İzole `exp/model-v2`):**
   - **Aşama 2A (Hızlı / 20 Ara öncesi yetişebilir):** `YOLOX-s-lite` (`416×416`, `Apache-2.0 / BSD-3`, TI `edgeai-modelzoo`) veya mevcut `YOLOX-tiny-lite` üzerinde:
     - Yalnız `leakfree_split` eğitim kümesine **sentetik boş arka plan (hard-negative)** + **küçük FOD (`Washer`, `Nut`, `Screw`, `Nail`) kopyala-yapıştır/mozaik** artırımı ekleyerek ince ayar.
     - `edgeai-tidl-tools 11_00_06_00` (`0x20250429`) + `quantization_scale_type=4` + ilk conv & 9 tespit başı 16-bit + `prototxt confidence_threshold=0.01` ile derle.
     - **Kabul Kapısı:** x86 TIDL emülatöründe `mAP@0.5 >= 0.65+` (tercihen `0.68+`), `0` CPU fallback, `0x20250429`, canlı `conf>=0.30` `FP/img <= 0.45` (hatta daha düşük!), Dual-C7x tahmini `>= 60+ FPS`.
   - **Aşama 2B (Final Fazı / Opsiyonel QAT):** `torchmodelopt` QAT veya `512×512` `YOLOX-s-lite` kıyaslaması (`BENCHMARK_V2.md` tablosuna ekle).
2. **`[U2]` Zenginleştirilmiş Metrik & Profil Çıktısı (`engine.py` / `infer.py`):**
   - `sonuc.json` → `ek_metrikler` içine (tümü sayı olacak şekilde, `calistir.py:301` şemasına %100 uyumlu): `map_50_95`, `ar_100`, `c7x_ort_ms`, `preprocess_ort_ms`, `postprocess_ort_ms`, `c7x_dugum_sayisi`, `cpu_fallback_dugum` alanlarını ekle/doğrula.
   - Ayrı bir yardımcı betikle (veya benchmark loguyla) **31 sınıf AP dökümü** + **6 çevre koşulu (`Dry/Wet × Bright/Dim/Dark`)** tablosunu `docs/BENCHMARK_V2.md`'ye yaz.
3. **`[U3]` `model/SHA256SUMS` + `kurulum.sh` Bütünlük Doğrulaması:**
   - `model.onnx`, `model.prototxt`, `subgraph_0_tidl_net.bin`, `subgraph_0_tidl_io_1.bin` için SHA256 doğrulama listesi ve `TIDLExecutionProvider` varlık kontrolü (yalnızca uyaran, `unshare --net` internetsiz koşuda asla indirme yapmayan temiz `kurulum.sh`).

### Windows Ajanı (`dev-opt` — Uygulama, UX, Telemetri & Strateji Dokümantasyonu)
1. **`[W1]` `web_radar.py` + `tracker.py` Süper Güçleri:**
   - Opsiyonel **10 sn Boş Pist Kalibrasyonu** (statik masa/gölge sahte bölgelerini öğrenip bastıran sıfır-FP koruma katmanı).
   - Opsiyonel **`--udp-json <ip:port>`** canlı FOD telemetri akışı (havalimanı kontrol / otonom süpürücü entegrasyonu).
2. **`[W2]` Jüri & Ekosistem Belgeleri:**
   - `docs/KARARLAR.md` (kısa ADR günlüğü — `0rce` standardında).
   - `docs/METRIK_VE_ZORLUK_ANALIZI.md` (31 sınıf vs 1–2 sınıf bilimsel savunma + operasyonel eşik).
   - `docs/AM67A_DUAL_C7X_TIDL_REHBERI.md` (`forum/t/1012` topluluk paylaşımı için hazır rehber).
3. **`[W3]` 20 Aralık Teslim Hijyeni (`main` Birleşimi):**
   - `docs/KOORDINASYON_PLAN.md` ve `docs/ISTIHBARAT_VE_STRATEJI_AKTARIM.md` geçici dosyalarının `main`'den silinmesi, `README.md` (`sudo` uyarısı + `indir.txt` satır 42 temizliği + gerçek `docs/duzenek.jpg` + YouTube demo linki) ve `olcum/kontrol.py` `0 hata / 0 uyarı` doğrulaması.

---

## 5. Kırmızı Çizgiler (İki Ajan İçin Ortak Kurallar)
1. `test-seti/` (300 FOD-A karesi) **asla** eğitimde, kalibrasyonda veya hiperparametre seçiminde kullanılmaz.
2. Tüm TIDL ikilileri **`11_00_06_00` (`0x20250429`)** ve **`0` CPU fallback** şartını sağlamak zorundadır.
3. `Ultralytics` / `AGPL-3.0` lisanslı hiçbir model veya ağırlık kullanılmaz.
4. `requirements.txt` içine **asla `onnxruntime` yazılmaz** (karttaki TI `TIDLExecutionProvider`'ı gölgeler).
5. `main` dalına yalnız gerçek T3 Gemstone O1 kartında `sudo python3 olcum/calistir.py --takim ergene-core` → **`basarili`** alınan kararlı sürüm birleştirilir.

---

## 6. 11 Aralık 15:20 Güncellemesi (Kesinleşen Kullanıcı Kararları + Windows `[W1]`–`[W2]` Tamamlandı)

1. **2.000 Gerçek Fotoğraf Operasyonu (11–13 Ara):** Kullanıcı Pazar akşamına kadar ıslak/kuru toplam ~2.000 gerçek fotoğraf (~1.300–1.500 boş asfalt/pist hard-negative + ~600–700 FOD'lu pozitif) çekecek.
2. **`test-seti/` KESİN KARAR — 300 FOD-A Aynen Korunur:** Resmî `test-seti/` **değiştirilmeyecek (300 sızıntısız FOD-A karesi sabit kalacak)**; böylece `tiny-lite` vs `cand_0.01` vs `YOLOX-s-lite` birebir elma-elma kıyaslanacak ve sıfır regresyon riski olacak. Kendi çektiğimiz ayrı oturumdan ~100–150 gerçek O1/asfalt karesi (boş + FOD'lu) ayrıca `docs/gercek_pist_dogrulama.md` saha doğrulama raporu olarak sunulacak.
3. **`YOLOX-s-lite` Eğitimi (Kaggle `2× Tesla T4`, TI COCO Ön-Eğitimli):** Eğitim Kaggle `2× Tesla T4` üzerinde (~5–7 saat, tek Kaggle 12 saatlik oturuma sığacak şekilde DDP + AMP) yapılacak; ardından Ubuntu PC'de `edgeai-tidl-tools 11_00_06_00` (`0x20250429`) ile derlenip kabul kapısı test edilecek. Geçmezse `tiny-lite (cand_0.01)` hazır B planı olarak korunacak.
4. **Windows `[W1]`–`[W2]` `dev-opt` Üzerinde Tamamlandı (`e9e5d09`):**
   - `tracker.py` → `RunwayBackgroundCalibrator` (`--calibrate-bg <sn>`)
   - `web_radar.py` → `UdpTelemetryEmitter` (`--udp-json <host:port>`) + `/api/calibrate_bg` JSON API (`DASHBOARD_HTML` hiç değiştirilmedi!)
   - `docs/KARARLAR.md` (ADR-001..ADR-008) ve `docs/AM67A_DUAL_C7X_TIDL_REHBERI.md` eklendi.
