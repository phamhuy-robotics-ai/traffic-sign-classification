import os
import numpy as np
from PIL import Image, ImageTk
import tkinter as tk
from tkinter import filedialog

from tensorflow.keras.models import load_model


# ===============================
# LABEL MAP (GTSRB – 0..42)
# ===============================
CLASSES = {
    0:'Speed limit (20km/h)', 1:'Speed limit (30km/h)', 2:'Speed limit (50km/h)',
    3:'Speed limit (60km/h)', 4:'Speed limit (70km/h)', 5:'Speed limit (80km/h)',
    6:'End of speed limit (80km/h)', 7:'Speed limit (100km/h)', 8:'Speed limit (120km/h)',
    9:'No passing', 10:'No passing veh over 3.5 tons', 11:'Right-of-way at intersection',
    12:'Priority road', 13:'Yield', 14:'Stop', 15:'No vehicles',
    16:'Veh > 3.5 tons prohibited', 17:'No entry', 18:'General caution',
    19:'Dangerous curve left', 20:'Dangerous curve right', 21:'Double curve',
    22:'Bumpy road', 23:'Slippery road', 24:'Road narrows on the right',
    25:'Road work', 26:'Traffic signals', 27:'Pedestrians',
    28:'Children crossing', 29:'Bicycles crossing', 30:'Beware of ice/snow',
    31:'Wild animals crossing', 32:'End speed + passing limits',
    33:'Turn right ahead', 34:'Turn left ahead', 35:'Ahead only',
    36:'Go straight or right', 37:'Go straight or left', 38:'Keep right',
    39:'Keep left', 40:'Roundabout mandatory', 41:'End of no passing',
    42:'End no passing veh > 3.5 tons'
}


# ===============================
# LOAD MODEL (.keras) from same folder
# ===============================
BASE_DIR = os.path.dirname(os.path.abspath(__file__))
MODEL_PATH = os.path.join(BASE_DIR, "traffic_classifier.keras")

if not os.path.exists(MODEL_PATH):
    raise FileNotFoundError(
        "❌ Không tìm thấy traffic_classifier.keras\n"
        f"➡️ Hãy đặt file model tại: {MODEL_PATH}\n\n"
        "Gợi ý: Trên Kaggle convert bằng:\n"
        "  model = tf.keras.models.load_model('/kaggle/working/traffic_classifier.h5', compile=False)\n"
        "  model.save('/kaggle/working/traffic_classifier.keras')\n"
        "rồi download file .keras về máy."
    )

# compile=False để load nhanh và tránh lỗi liên quan loss/optimizer
model = load_model(MODEL_PATH, compile=False)


# ===============================
# PREPROCESS
# ===============================
def preprocess_image(path):
    img = Image.open(path).convert("RGB")
    img = img.resize((30, 30))
    arr = np.array(img, dtype=np.float32) / 255.0
    arr = np.expand_dims(arr, axis=0)  # (1, 30, 30, 3)
    return arr


# ===============================
# GUI SETUP
# ===============================
root = tk.Tk()
root.title("Traffic Sign Classification (GTSRB)")
root.geometry("820x640")
root.configure(bg="#e6e6e6")

current_image_path = None
tk_img = None  # giữ reference để khỏi mất ảnh


def upload_image():
    global current_image_path, tk_img
    path = filedialog.askopenfilename(
        title="Chọn ảnh biển báo",
        filetypes=[("Images", "*.jpg *.png *.jpeg *.bmp *.webp"), ("All files", "*.*")]
    )
    if not path:
        return

    current_image_path = path

    img = Image.open(path).convert("RGB")
    img = img.resize((360, 360))
    tk_img = ImageTk.PhotoImage(img)
    image_label.config(image=tk_img)
    result_label.config(text="Ảnh đã load. Bấm 'Classify' để dự đoán.")


def classify_image():
    if current_image_path is None:
        result_label.config(text="❗ Chưa chọn ảnh")
        return

    try:
        x = preprocess_image(current_image_path)
        probs = model.predict(x, verbose=0)[0]
        pred = int(np.argmax(probs))
        conf = float(np.max(probs))

        name = CLASSES.get(pred, f"Class {pred}")
        result_label.config(text=f"📌 Dự đoán: {name}\n🎯 Confidence: {conf:.4f}")
    except Exception as e:
        result_label.config(text=f"❌ Lỗi classify: {e}")


# ===============================
# UI
# ===============================
title = tk.Label(
    root, text="Traffic Sign Classification (GTSRB)",
    font=("Arial", 22, "bold"),
    bg="#e6e6e6"
)
title.pack(pady=16)

image_label = tk.Label(root, bg="#e6e6e6")
image_label.pack(pady=10)

result_label = tk.Label(
    root, text="Upload ảnh để bắt đầu",
    font=("Arial", 14),
    bg="#e6e6e6"
)
result_label.pack(pady=10)

btn_frame = tk.Frame(root, bg="#e6e6e6")
btn_frame.pack(pady=20)

upload_btn = tk.Button(
    btn_frame, text="Upload Image",
    font=("Arial", 14),
    command=upload_image,
    width=15
)
upload_btn.grid(row=0, column=0, padx=10)

classify_btn = tk.Button(
    btn_frame, text="Classify",
    font=("Arial", 14),
    command=classify_image,
    width=15
)
classify_btn.grid(row=0, column=1, padx=10)

root.mainloop()
