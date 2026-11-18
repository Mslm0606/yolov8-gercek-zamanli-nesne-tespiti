# Görüntü İşleme: YOLOv8 ile Gerçek Zamanlı Nesne Tespiti

Bu proje, Tekirdağ Namık Kemal Üniversitesi Bilgisayar Mühendisliği Görüntü İşleme dersi kapsamında 3 kişilik bir ekip (Müslüm Öztekin, Emirhan Karakelle, Cem Efe Kaynak) tarafından geliştirilmiştir. Python, OpenCV ve Ultralytics YOLOv8 mimarisi kullanılarak bilgisayar kamerası (webcam) üzerinden gerçek zamanlı (real-time) nesne tespiti yapılmaktadır.

## Kullanılan Teknolojiler ve Kütüphaneler
* **Python 3.x**
* **OpenCV (`cv2`)**: Görüntü matrislerinin okunması, kamera donanım yönetimi ve sonuçların çizdirilmesi.
* **Ultralytics YOLOv8 (`yolov8s`)**: Nesne tespiti (inference) işlemlerini yürüten derin öğrenme modeli.

## Model Seçimi ve Mühendislik Kararları (Trade-off)
Projenin ilk aşamalarında daha büyük modeller denenmiş ancak CPU üzerinde canlı video akışında darboğaz (bottleneck) ve FPS düşüşü yaşanmıştır. Gerçek zamanlı akıcılığı korumak amacıyla **YOLOv8s (Small)** modeline geçilmiş, ortam gürültülerini filtrelemek için güven eşiği (confidence threshold) `0.40` olarak ayarlanmıştır.

## Kurulum ve Çalıştırma
1. Gerekli kütüphaneleri yükleyin:
   ```bash
   pip install ultralytics opencv-python
   ```
2. Ana script dosyasını çalıştırın:
   ```bash
   python main.py
   ```
3. Kameradan çıkış yapmak için klavyeden `q` tuşuna basabilirsiniz.