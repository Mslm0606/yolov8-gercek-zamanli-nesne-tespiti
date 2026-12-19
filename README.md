# YOLOv8 Gerçek Zamanlı Nesne Tespiti (Masaüstü Uygulaması)

**YOLOv8 (Nano)** derin öğrenme mimarisi, **OpenCV** görüntü işleme kütüphanesi ve **CustomTkinter** arayüzü kullanılarak geliştirilmiş; kamera üzerinden canlı veya yüklenen fotoğraflar üzerinde anlık nesne tespiti yapabilen Python masaüstü uygulamasıdır.

---

## Öne Çıkan Özellikler

* **Gerçek Zamanlı Canlı Tespit:** Web kamerası üzerinden anlık görüntü akışı alır ve nesneleri sınır kutuları (*bounding box*) ile işaretler.
* **Fotoğraf Yükleme & Test:** Bilgisayardan seçilen `.jpg`, `.jpeg`, `.png` ve `.bmp` formatındaki statik görseller üzerinde nesne tespiti yapar.
* **Dinamik Güven Eşiği (Confidence Threshold):** Arayüzdeki kaydırıcı ile eşik değeri (`0.10` – `0.90`) anlık olarak değiştirilerek model hassasiyeti ve NMS filtrelemesi canlı olarak gözlemlenebilir.
* **Anlık Performans Takibi:** İşlenen karenin **FPS** değerini ve o karede tespit edilen toplam nesne sayısını canlı olarak ekranda gösterir.
* **Otomatik Model Algılama:** Uygulama çalıştığı dizinde `yolov8s.pt` veya `yolov8n.pt` ağırlık dosyalarından hangisi bulunuyorsa otomatik olarak onu yükler.

---

## Kullanılan Teknolojiler ve Mimari Kararlar

| Bileşen | Teknoloji / Yöntem | Kullanım Amacı |
| :--- | :--- | :--- |
| **Nesne Tespiti** | Ultralytics YOLOv8 (`yolov8n.pt`) | Tek aşamalı, 80 sınıflı (COCO) hızlı tespit |
| **Görüntü İşleme** | OpenCV (`cv2`) & Pillow (`PIL`) | Kamera okuma, `BGR -> RGB` dönüşümü ve `LANCZOS` ölçeklendirme |
| **Kullanıcı Arayüzü** | CustomTkinter | Modern koyu temalı, olay güdümlü (`after`) masaüstü arayüzü |

### Performans Optimizasyonu
CPU üzerinde gerçek zamanlı ve akıcı bir deneyim elde etmek amacıyla:
* Daha hafif parametre yapısına sahip **`YOLOv8n` (Nano)** mimarisi tercih edilmiştir.
* Canlı kamera akışında giriş çözünürlüğü **`imgsz=320`** olarak optimize edilerek işlem yükü önemli ölçüde azaltılmıştır.
* Arayüzün donmasını önlemek için `while True` yerine Tkinter'ın **`after(10, ...)`** zamanlayıcısı kullanılmıştır.

---

## Kurulum ve Çalıştırma

Projeyi kendi bilgisayarınızda çalıştırmak için Python 3.9+ kurulu olması yeterlidir.

### 1. Repoyu Klonlayın
```bash
git clone [https://github.com/Mslm0606/REPO_ADIN.git](https://github.com/Mslm0606/REPO_ADIN.git)
cd REPO_ADIN
