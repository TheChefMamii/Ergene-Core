# ErgeneCore — Canlı Demo Videosu Çekim Senaryosu (75–85 sn)

## Format ve Şartname Uyumu
- **Süre:** **75–85 saniye** (şartname sınırı: 30–90 saniye).
- **Düzen:** **Kesintisiz tek-plan geniş açı (16:9 yatay)** — açık kasa T3 Gemstone O1 (`CSI0 OV5647`), siyah pist şeridi maketi ve canlı Web FOD Radar monitörü **aynı karede** (bkz. [duzenek_genel.jpg](duzenek_genel.jpg)). Sıfır kesme, sıfır hızlandırma, sıfır kurgu.
- **Bağlantı & Çalışma:** O1 kartı 5V/3A adaptörle, çıkarım tamamen kart üzerindeki **Dual-C7x (4 TOPS)** NPU üzerinde çevrimdışı çalışır.
- **Ses & Altyazı:** Kurgusuz tek çekim görüntü bozulmadan net Türkçe anlatım (çekim esnasında veya sonradan temiz seslendirme + Türkçe altyazı).
- **Yükleme:** YouTube'a **Liste Dışı (Unlisted)** veya **Herkese Açık** yüklenir; bağlantı hem [README.md](../README.md) hem T3KYS başvuru formuna eklenir.

## Çekim Öncesi 10 Saniyelik Hazırlık
1. Tarayıcıda `http://localhost:8080/` açık, **`Görünüm: Chams`** aktif, pist boş.
2. Boş pistte 1 kez **`Pist kalibre (2s)`** bas (`BG-REF` aktif, `FOD:0`, diske otomatik kaydedilir).
3. El altında 5–6 farklı gerçek FOD nesnesi hazır: **Yan keski (`Pliers`)**, **Maket bıçağı (`Cutter`)**, **Çekiç (`Hammer`)**, **Tornavida (`Screwdriver`)**, **Pil (`Battery`)**, **Vida (`Screw`)**.

## Saniye Saniye Çekim Akışı

| Zaman | Fiziksel Aksiyon (O1 + Pist) | Monitörde Görünen (Canlı Web FOD Radar) | Anlatım Özeti |
|---|---|---|---|
| **00–12 sn** | Geniş planda açık kasa T3 Gemstone O1 (`CSI0 OV5647`), boş pist ve monitörü göster. | `Pist Temiz` (`CLEAR \| FOD:0`), `TIDL 2xC7x`, `BG-REF`, `1920x1080`, `C7x: ~15.6 ms`. | *"ErgeneCore, T3 Gemstone O1'in çift C7x hızlandırıcısı üzerinde çevrimdışı çalışan gerçek zamanlı pist FOD tespit sistemidir. Boş pistte sıfır yanlış alarm verir."* |
| **12–40 sn** | Piste 5–6 farklı gerçek FOD cismini (`Pliers`, `Cutter`, `Screwdriver`, `Battery`, `Screw`, `Hammer`) yerleştir. | Anında `PİST KAPALI`, cisimlerin tam siluetinde parlayan risk renkli **CS2 Chams** vurgusu, `A1–C3` sektör haritasında kırmızı/turuncu uyarılar ve `Aktif Tespitler` kartları. | *"Gerçek FOD nesneleri piste bırakıldığında sistem çift C7x (tam kare + dinamik çoklu hedef zoom) ile tüm cisimleri yakalar, risk rengine göre piksel-hassas Chams siluetiyle işaretler ve ilgili sektörleri kapatır."* |
| **40–55 sn** | Monitörde 1 tıkla **`Görünüm: Chams` ↔ `Görünüm: Kutu`** geçişi yap, sonra **`Mühendis`** modunu aç ve kameraya hafifçe dokunup titreşim ver. | Chams ↔ klasik kutu geçişi; Mühendis modunda `2× C7x`, `C7x: ~15.6 ms`, `Zoom: Dinamik Hedef` ve `IMU: Sarsıntı` koruması (sıfır yanlış alarm). | *"Operatör tek tıkla siluet (Chams) veya kutu görünümüne geçebilir. Mühendis görünümünde çift C7x gecikmesi ve ICM-20948 IMU sarsıntı koruması canlı izlenir."* |
| **55–75 sn** | Pistteki tüm FOD cisimlerini kaldır, ardından kamerayı kısa süre açık kasa O1 kartına yaklaştır. | Cisimler kalktığında sistem otomatik **`Pist Temiz` (`CLEAR \| FOD:0`)** durumuna döner; olay geçmişinde kanıt kayıtları saklı kalır. | *"Pist temizlendiğinde alarm otomatik kapanır ve tüm olay geçmişi kanıt fotoğraflarıyla saklanır. 31 sınıflı YOLOX-s-lite modeli 2× C7x üzerinde 102+ FPS kapasite ve %95+ FOD yakalama ile tamamen kart üzerinde çalışmaktadır."* |
