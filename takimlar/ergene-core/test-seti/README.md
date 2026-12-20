# `test-seti/` — Sızıntısız 300 Görüntülük FOD-A Değerlendirme Seti

- `goruntuler/`: FOD-A veri setinden 31 sınıfın tamamını dengeli temsil eden 300 doğrulama/test görüntüsü (`training/leakfree_split.json` ile eğitim ve INT8 kalibrasyonundan tamamen ayrılmıştır, `disjoint = True`).
- `etiketler/`: Her görüntüye karşılık gelen YOLO formatlı (`class_id x_center y_center w h`) doğruluk etiketleri.
- `siniflar.txt`: `model/siniflar.txt` ile birebir eşleşen 31 FOD sınıf adı.
