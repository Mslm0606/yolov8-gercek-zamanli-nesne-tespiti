from ultralytics import YOLO
import cv2

# 1. MODEL YÜKLEME
# Canlı kamerada kasmayı önlemek ve yüksek FPS (saniyedeki kare hızı) almak için
# 'yolov8x' yerine hafif ve hızlı olan 'yolov8s' (Small) modelini kullanıyoruz.
model = YOLO("yolov8s.pt") 

# 2. KAMERA BAĞLANTISI
# OpenCV kütüphanesi ile bilgisayarın varsayılan (0. index) kamerasını başlatıyoruz.
kamera = cv2.VideoCapture(0)

# 3. GÖRÜNTÜ İŞLEME DÖNGÜSÜ
# Video dediğimiz şey art arda akan fotoğraflardır. Bu yüzden sonsuz bir while 
# döngüsü ile kameradan sürekli fotoğraf (frame) okuyoruz.
while True:
    basarili_mi, kare = kamera.read()
    
    # Kameradan görüntü alınamazsa (kamera bozuksa veya başka uygulama kullanıyorsa)
    # güvenli bir şekilde çıkış yap.
    if not basarili_mi:
        print("Hata: Kameradan görüntü okunamadı.")
        break

    # 4. NESNE TESPİTİ (INFERENCE)
    # Okunan her bir 'kare'yi yapay zeka modeline veriyoruz.
    # conf=0.40: Modelin %40'ın altında emin olduğu nesneleri elemesini sağlar,
    # böylece ekranda yanlış tespit edilen karmaşık kutular (noise) engellenir.
    sonuclar = model.predict(kare, conf=0.40, verbose=False)

    # 5. GÖRSELLEŞTİRME
    # Modelin tespit ettiği nesnelerin (bounding box, etiket ve doğruluk oranı) 
    # çizilmiş halini alıyoruz.
    cizilmis_kare = sonuclar[0].plot()

    # Çizilmiş olan yeni görüntüyü OpenCV penceresinde ekrana yansıtıyoruz.
    cv2.imshow("Canli Nesne Tespiti - YOLOv8", cizilmis_kare)

    # 6. ÇIKIŞ KONTROLÜ
    # cv2.waitKey(1): Görüntünün akması için 1 milisaniye bekler.
    # Kullanıcı klavyeden 'q' (quit) tuşuna basarsa döngü kırılır.
    if cv2.waitKey(1) & 0xFF == ord('q'):
        print("Kullanıcı tarafından çıkış yapıldı.")
        break

# ==============================================================================
# 7. TEMİZLİK (KAYNAK SERBEST BIRAKMA)
# ==============================================================================
# Program kapandığında kamerayı serbest bırak (ışığı sönsün) ve pencereleri yok et.
kamera.release()
cv2.destroyAllWindows()