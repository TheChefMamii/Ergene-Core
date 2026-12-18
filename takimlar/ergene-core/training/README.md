# `training/` — Eğitim, Veri Bölme, TIDL Derleme ve CSI Kurulum Betikleri

- [split_foda.py](split_foda.py): FOD-A veri setini sızıntısız `train / val / calib / test` olarak böler (`leakfree_split.json` üretir).
- [train.py](train.py): `edgeai-mmdetection` üzerinde `YOLOX-s-lite` (veya opsiyonel `YOLOX-tiny-lite`) eğitimi başlatır (`train_pipeline_stage2`, `EMAHook`, `loss_cls` destekli).
- [compile_tidl.py](compile_tidl.py): ONNX modelini `uint8` giriş ve 10 adet 16-bit karma hassasiyetli katmanla TI AM67A (`edgeai-tidl-tools 11_00_06_00`, `0x20250429`) için derler.
- [setup_csi_camera_o1.sh](setup_csi_camera_o1.sh): T3 Gemstone O1 üzerinde `OV5647` CSI0 medya boru hattını yapılandırır.
- [leakfree_split.json](leakfree_split.json): Sızıntısız veri bölünmesi ve 64 kalibrasyon görüntüsü kimlik listesi.
