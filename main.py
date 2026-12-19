import os
import sys
import time
import cv2
import customtkinter as ctk
from tkinter import filedialog
from PIL import Image, ImageTk
from ultralytics import YOLO

ctk.set_appearance_mode("Dark")
ctk.set_default_color_theme("blue")

class YOLOApp(ctk.CTk):
    def __init__(self):
        super().__init__()

        self.title("YOLOv8 Gerçek Zamanlı Nesne Tespiti")
        self.geometry("1100x680")
        self.resizable(True, True)

        # Çalışan klasörü bul (EXE veya Python fark etmez)
        if getattr(sys, "frozen", False):
            base_dir = os.path.dirname(sys.executable)
        else:
            base_dir = os.path.dirname(os.path.abspath(__file__))

        # Klasörde yolov8s.pt veya yolov8n.pt hangisi varsa onu otomatik yükle
        s_path = os.path.join(base_dir, "yolov8s.pt")
        n_path = os.path.join(base_dir, "yolov8n.pt")
        
        if os.path.exists(s_path):
            self.model = YOLO(s_path)
        elif os.path.exists(n_path):
            self.model = YOLO(n_path)
        else:
            self.model = YOLO("yolov8n.pt")

        self.cap = None
        self.is_camera_running = False
        self.conf_threshold = 0.40

        self.setup_ui()

    def setup_ui(self):
        self.grid_columnconfigure(1, weight=1)
        self.grid_rowconfigure(0, weight=1)

        # Sol Kontrol Paneli
        self.sidebar = ctk.CTkFrame(self, width=260, corner_radius=10)
        self.sidebar.grid(row=0, column=0, padx=15, pady=15, sticky="nsew")

        self.logo_label = ctk.CTkLabel(
            self.sidebar, text="YOLOv8\nNesne Tespiti",
            font=ctk.CTkFont(size=22, weight="bold")
        )
        self.logo_label.pack(pady=(25, 20))

        self.btn_start_cam = ctk.CTkButton(
            self.sidebar, text="Kamerayı Başlat",
            command=self.start_camera, height=40, font=ctk.CTkFont(size=14, weight="bold")
        )
        self.btn_start_cam.pack(pady=10, padx=20, fill="x")

        self.btn_stop_cam = ctk.CTkButton(
            self.sidebar, text="Kamerayı Durdur",
            command=self.stop_camera, height=40, fg_color="#C0392B", hover_color="#922B21",
            font=ctk.CTkFont(size=14, weight="bold")
        )
        self.btn_stop_cam.pack(pady=10, padx=20, fill="x")

        self.btn_upload = ctk.CTkButton(
            self.sidebar, text="Fotoğraf Yükle & Test Et",
            command=self.upload_image, height=40, fg_color="#27AE60", hover_color="#1E8449",
            font=ctk.CTkFont(size=14, weight="bold")
        )
        self.btn_upload.pack(pady=10, padx=20, fill="x")

        self.conf_label = ctk.CTkLabel(
            self.sidebar, text=f"Güven Eşiği (Conf): {self.conf_threshold:.2f}",
            font=ctk.CTkFont(size=13, weight="bold")
        )
        self.conf_label.pack(pady=(25, 5))

        self.conf_slider = ctk.CTkSlider(
            self.sidebar, from_=0.1, to=0.9, number_of_steps=80,
            command=self.update_conf
        )
        self.conf_slider.set(self.conf_threshold)
        self.conf_slider.pack(pady=5, padx=20, fill="x")

        # Bilgi Kutusu
        self.info_frame = ctk.CTkFrame(self.sidebar, corner_radius=8)
        self.info_frame.pack(pady=30, padx=20, fill="x")

        self.fps_label = ctk.CTkLabel(self.info_frame, text="FPS: --", font=ctk.CTkFont(size=15, weight="bold"))
        self.fps_label.pack(pady=(10, 5))

        self.count_label = ctk.CTkLabel(self.info_frame, text="Tespit Edilen: 0", font=ctk.CTkFont(size=14))
        self.count_label.pack(pady=(0, 10))

        # Sağ Görüntü Alanı
        self.display_frame = ctk.CTkFrame(self, corner_radius=10)
        self.display_frame.grid(row=0, column=1, padx=(0, 15), pady=15, sticky="nsew")

        self.video_label = ctk.CTkLabel(
            self.display_frame, text="Kamera veya Fotoğraf Bekleniyor...",
            font=ctk.CTkFont(size=18)
        )
        self.video_label.pack(expand=True, fill="both", padx=10, pady=10)

    def update_conf(self, val):
        self.conf_threshold = float(val)
        self.conf_label.configure(text=f"Güven Eşiği (Conf): {self.conf_threshold:.2f}")

    def start_camera(self):
        if self.is_camera_running:
            return
        # İlk çalışan orijinal kamera başlatma yöntemi
        self.cap = cv2.VideoCapture(0)
        if not self.cap.isOpened():
            self.video_label.configure(text="Kamera açılamadı!")
            return
        self.is_camera_running = True
        self.video_label.configure(text="")
        self.update_frame()

    def stop_camera(self):
        self.is_camera_running = False
        if self.cap is not None:
            self.cap.release()
            self.cap = None
        self.video_label.configure(image="", text="Kamera Durduruldu.")
        self.fps_label.configure(text="FPS: --")

    def update_frame(self):
        if not self.is_camera_running or self.cap is None:
            return

        start_time = time.time()
        ret, frame = self.cap.read()
        if ret:
            # Hızlı akış için imgsz=320 eklendi
            results = self.model(frame, conf=self.conf_threshold, imgsz=320, verbose=False)
            annotated_frame = results[0].plot()
            det_count = len(results[0].boxes)

            fps = 1.0 / (time.time() - start_time + 1e-6)
            self.fps_label.configure(text=f"FPS: {fps:.1f}")
            self.count_label.configure(text=f"Tespit Edilen: {det_count}")

            self.show_image(annotated_frame)

        self.after(10, self.update_frame)

    def upload_image(self):
        self.stop_camera()
        file_path = filedialog.askopenfilename(
            filetypes=[("Görüntü Dosyaları", "*.jpg *.jpeg *.png *.bmp")]
        )
        if not file_path:
            return

        img = cv2.imread(file_path)
        if img is None:
            return

        results = self.model(img, conf=self.conf_threshold, verbose=False)
        annotated_img = results[0].plot()
        det_count = len(results[0].boxes)

        self.fps_label.configure(text="FPS: Statik")
        self.count_label.configure(text=f"Tespit Edilen: {det_count}")
        self.video_label.configure(text="")
        self.show_image(annotated_img)

    def show_image(self, cv_img):
        rgb_img = cv2.cvtColor(cv_img, cv2.COLOR_BGR2RGB)
        pil_img = Image.fromarray(rgb_img)

        w = self.display_frame.winfo_width() - 20
        h = self.display_frame.winfo_height() - 20
        if w > 50 and h > 50:
            pil_img.thumbnail((w, h), Image.Resampling.LANCZOS)

        ctk_img = ctk.CTkImage(light_image=pil_img, dark_image=pil_img, size=pil_img.size)
        self.video_label.configure(image=ctk_img)
        self.video_label.image = ctk_img

    def on_closing(self):
        self.stop_camera()
        self.destroy()

if __name__ == "__main__":
    app = YOLOApp()
    app.protocol("WM_DELETE_WINDOW", app.on_closing)
    app.mainloop()
