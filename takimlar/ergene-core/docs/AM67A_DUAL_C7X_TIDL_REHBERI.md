# T3 Gemstone O1 (TI AM67A) — Dual-C7x (4 TOPS) ve TIDL 11.0 Uygulama Rehberi

> **Tarihçe Notu:** Bu rehber `dev-opt` dalında Faz 1 (`YOLOX-tiny-lite`, `111.7 FPS`) ölçümleriyle hazırlanmıştır. Güncel aktif model `YOLOX-s-lite` olduğu için en güncel O1 ölçüm değerleri [DENEY_RAPORU.md](DENEY_RAPORU.md) ve üst [README.md](../README.md) dosyalarında yer alır; aşağıdaki TIDL/Dual-C7x mimari prensipleri ise güncel sürüm için de geçerlidir.

> Bu rehber, **T3 Gemstone Challenge · Edge AI** geliştirme sürecinde gerçek **T3 Gemstone O1 (`TI AM67A / J722S`)** donanımında elde edilen ve topluluktaki diğer takımların da doğrudan yararlanabileceği pratik TIDL + Dual-C7x bulgularını açık kaynak olarak özetler.

---

## 1. Referans Ortam ve TIDL Sürüm Uyumu (`0x20250429`)

T3 Gemstone OS Minimal v2026.1 (`Ubuntu 22.04`) + `t3-gem-o1-edgeai 11.0` paketi, C7x DSP tarafında **RTOS `11_00_00_06`** firmware'ini çalıştırır.

- **Doğru Derleyici:** x86-64 Linux PC'de **`edgeai-tidl-tools 11_00_06_00`** kullanın (`advanced_options:c7x_firmware_version = "11_00_00_00"`).
- **İkili Başlık Doğrulaması:** Derlenen `subgraph_0_tidl_net.bin` dosyasının ilk 4 baytı (little-endian `uint32`) **`0x20250429`** olmalıdır. Daha yeni `11_00_08_00` ile üretilen ikililer kartta yüklenmez veya sessizce CPU'ya düşer.

```bash
python3 -c 'import struct; print(hex(struct.unpack("<I", open("model/artifacts/subgraph_0_tidl_net.bin","rb").read(4))[0]))'
# Beklenen çıktı: 0x20250429
```

---

## 2. %100 C7x Aktarımı (`0` CPU Fallback) İçin 3 Kritik Ayar

1. **`uint8` Giriş Tensörü (`Cast` Düğümü Graf İçinde):**  
   ONNX girişini `float32` yerine `uint8` (`[1, 3, H, W]`, `0..255`) olarak dışa aktarıp ilk katmana `Cast(uint8 → float32)` koyun. TIDL bunu `TIDL_DataConvertLayer` olarak C7x'e alır; böylece ARM Cortex-A53 her karede `float32` kopyası üretmekten kurtulur.
2. **16-bit Karma Hassasiyetle Doğruluk Koruması:**  
   Saf 8-bit niceleme tespit başlarında (regression/classification head) `mAP` düşüşüne yol açabilir. `quantization_scale_type = 4` (asimetrik, kanal başına) ile birlikte ilk konvolüsyonu ve tespit başı çıkış katmanlarını `output_feature_16bit_names_list` içine almak doğruluk kaybını `%1` altına indirir (Ergene Core'da `0.6308 → 0.6229`, `%98.7` korunum).
3. **`model.prototxt` Alt Güven Eşiği:**  
   COCO `mAP` değerlendirmesi `--conf 0.01` çalıştırıyorsa `model.prototxt` içindeki `confidence_threshold` değerinin `0.05` kalması düşük güvenli kutuları donanımda erken keser; `0.01` yapmak ağırlıkları değiştirmeden `mAP@0.5` ve `AR@100` skorunu artırırken canlı yüksek eşikli (`>= 0.30`) yanlış alarmları etkilemez.

---

## 3. AM67A'da 2× C7x (4 TOPS) Çekirdeğini Eşzamanlı Çalıştırma

AM67A üzerinde **iki adet C7x+MMA çekirdeği** (`core_number=1` ve `core_number=2`) bulunur. Tek `InferenceSession` yalnızca 1 çekirdek (2 TOPS) kullanır. İki çekirdeği paralel kullanmak için iki ayrı oturum açabilirsiniz:

```python
import onnxruntime as ort

def build_c7x_session(model_path, artifacts_dir, core_number):
    opts = {
        "tidl_tools_path": "null",
        "artifacts_folder": str(artifacts_dir),
        "platform": "J7",
        "version": "11.1",
        "core_number": int(core_number),  # 1 veya 2
        "accuracy_level": 1,
        "debug_level": 0,
    }
    return ort.InferenceSession(
        str(model_path),
        providers=["TIDLExecutionProvider", "CPUExecutionProvider"],
        provider_options=[opts, {}],
    )
```

**Gerçek T3 Gemstone O1 Ölçüm Sonucumuz (`YOLOX-tiny-lite 416×416`, 300 kare):**
- ARM Cortex-A53 CPU (FP32): `1.2 FPS` (`842.1 ms`) — `1.0×`
- Tek C7x (`core_number=1`, 2 TOPS): `72.7 FPS` (`13.8 ms`) — `60.6×`
- **Çift C7x (`core_number=1 + 2`, 4 TOPS):** **`111.7 FPS`** (`14.7 ms` ort, `12.42 ms` saf C7x) — **`93.1×` (+%53.6 gerçek ölçeklenme)**

Canlı kamerada ise `c7x_1` tam kareyi tararken `c7x_2` merkez bölgeyi yakınlaştırma (`foveated zoom`) için paralel kullanılabilir.

---

## 4. Sık Düşülen 4 Saha Tuzağı ve Çözümü

1. **`requirements.txt` İçine `onnxruntime` Yazmayın:** `pip install onnxruntime` referans imajdaki TI `TIDLExecutionProvider` paketini gölgeler ve hızlandırıcıyı sessizce devre dışı bırakır.
2. **`sudo python3 ...` Ortam Sıfırlaması:** `sudo` güvenlik gereği `LD_LIBRARY_PATH`'i temizler. Manuel çalıştırmalarda `sudo su && source /opt/t3-edgeai-env` kullanın veya Python başında `/opt/t3-edgeai-env` dosyasını otomatik yükleyen bir bootstrap ekleyin (`src/infer.py:_bootstrap_edgeai_env`).
3. **TIDL Sürecini `kill -9` ile Öldürmeyin:** Ani `SIGKILL` TIOVX paylaşımlı DMA belleğini kilitleyebilir (`reboot` gerekir). Her zaman `SIGINT`/`SIGTERM` yakalayıp oturumları temiz serbest bırakın (`sessions.clear(); gc.collect()`).
4. **Tek Çekirdek Otomatik Geri Dönüşü (Fallback):** Nadir soğuk açılışlarda `c7x_2` (`virtio2`) başlatılamazsa uygulamanın çökmemesi için `core_number=1` tek çekirdek yedeği bulundurun.
