"""
app_yolo_tkinter.py
GUI đơn giản bằng Tkinter để dùng YOLOv8 (ultralytics) nhận diện ảnh / video / webcam.
"""

import tkinter as tk
from tkinter import filedialog, messagebox
from PIL import Image, ImageTk
import threading
import cv2
from ultralytics import YOLO
import numpy as np
import time
import os

# --- Cấu hình ---
MODEL_PATH = "best.pt"  # đổi đường dẫn nếu cần
CAM_WIDTH = 640
CAM_HEIGHT = 480

# --- Load model (block) ---
try:
    model = YOLO(MODEL_PATH)
except Exception as e:
    print("Không thể load model:", e)
    model = None

# --- Hàm xử lý frame bằng YOLO ---
def detect_frame(frame):
    # frame: BGR numpy array (OpenCV)
    if model is None:
        return frame
    # ultralytics chấp nhận numpy array BGR hoặc PIL. Tận dụng .plot() để vẽ.
    results = model(frame)  # inference
    annotated = results[0].plot()  # trả về ảnh RGB
    if annotated is None:
        return frame
    return annotated  # giữ nguyên RGB


# --- GUI App ---
class YOLOApp:
    def __init__(self, root):
        self.root = root
        root.title("Nghiên cứu xây dựng mô hình trí tuệ nhân tạo dựa trên thời giân thực ")
        self.panel = tk.Label(root)
        self.panel.pack()

        # Controls
        btn_frame = tk.Frame(root)
        btn_frame.pack(fill="x", pady=8)

        self.btn_open_image = tk.Button(btn_frame, text="Open Image", command=self.open_image)
        self.btn_open_image.pack(side="left", padx=4)

        self.btn_open_video = tk.Button(btn_frame, text="Open Video", command=self.open_video)
        self.btn_open_video.pack(side="left", padx=4)

        self.btn_start_cam = tk.Button(btn_frame, text="Start Webcam", command=self.toggle_cam)
        self.btn_start_cam.pack(side="left", padx=3)

        self.btn_quit = tk.Button(btn_frame, text="Quit", command=self.quit_app)
        self.btn_quit.pack(side="right", padx=4)

        # State
        self.video_thread = None
        self.stop_event = threading.Event()
        self.cap = None
        self.playing_video = False

    def open_image(self):
        path = filedialog.askopenfilename(filetypes=[("Image files", "*.jpg *.jpeg *.png *.bmp")])
        if not path:
            return
        img_bgr = cv2.imread(path)
        if img_bgr is None:
            messagebox.showerror("Error", "Không thể đọc ảnh.")
            return
        annotated = detect_frame(img_bgr)
        self.show_image_cv(annotated)

    def open_video(self):
        path = filedialog.askopenfilename(filetypes=[("Video files", "*.mp4 *.avi *.mov *.mkv")])
        if not path:
            return
        # stop webcam if running
        self.stop_cam()
        # start a thread to play video
        self.playing_video = True
        def video_worker():
            cap = cv2.VideoCapture(path)
            fps = cap.get(cv2.CAP_PROP_FPS) or 25
            delay = 1.0 / fps
            while cap.isOpened() and self.playing_video:
                ret, frame = cap.read()
                if not ret:
                    break
                annotated = detect_frame(frame)
                self.show_image_cv(annotated)
                time.sleep(delay)
            cap.release()
        self.video_thread = threading.Thread(target=video_worker, daemon=True)
        self.video_thread.start()

    def toggle_cam(self):
        if self.cap is None:
            # start
            self.start_cam()
            self.btn_start_cam.config(text="Stop Webcam")
        else:
            # stop
            self.stop_cam()
            self.btn_start_cam.config(text="Start Webcam")

    def start_cam(self):
        self.stop_event.clear()
        self.cap = cv2.VideoCapture(0)
        self.cap.set(cv2.CAP_PROP_FRAME_WIDTH, CAM_WIDTH)
        self.cap.set(cv2.CAP_PROP_FRAME_HEIGHT, CAM_HEIGHT)
        def cam_loop():
            while not self.stop_event.is_set() and self.cap.isOpened():
                ret, frame = self.cap.read()
                if not ret:
                    break
                annotated = detect_frame(frame)
                self.show_image_cv(annotated)
                # small sleep to yield
                time.sleep(0.02)
        self.cam_thread = threading.Thread(target=cam_loop, daemon=True)
        self.cam_thread.start()

    def stop_cam(self):
        if self.cap is not None:
            self.stop_event.set()
            try:
                self.cap.release()
            except:
                pass
            self.cap = None
        self.playing_video = False

    def show_image_cv(self, img_bgr):
        # convert BGR -> RGB -> PIL -> ImageTk, then display
        try:
            img_rgb = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2RGB)
        except:
            img_rgb = img_bgr
        pil = Image.fromarray(img_rgb)
        # resize to fit window width (optional)
        w, h = pil.size
        max_w = 900
        if w > max_w:
            pil = pil.resize((max_w, int(h * max_w / w)))
        imgtk = ImageTk.PhotoImage(image=pil)
        # update panel in main thread using after
        def update():
            self.panel.imgtk = imgtk
            self.panel.config(image=imgtk)
        self.root.after(0, update)

    def quit_app(self):
        self.stop_cam()
        self.root.quit()
        self.root.destroy()

# --- Main ---
if __name__ == "__main__":
    # Quick check: model loaded?
    if model is None:
        print("Model chưa được load. Kiểm tra MODEL_PATH.")
    root = tk.Tk()
    app = YOLOApp(root)
    root.mainloop()
