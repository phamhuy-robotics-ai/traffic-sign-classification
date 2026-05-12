import os
import cv2
import numpy as np
from tensorflow.keras.models import load_model

# ===== label map 0..42 =====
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

# ===== load model (.keras) in same folder =====
BASE_DIR = os.path.dirname(os.path.abspath(__file__))
MODEL_PATH = os.path.join(BASE_DIR, "traffic_classifier.keras")
model = load_model(MODEL_PATH, compile=False)

# ===== camera settings =====
CAM_INDEX = 0          # đổi 1 nếu máy có nhiều cam
ROI_SIZE = 240         # kích thước khung crop (px). tăng nếu biển to
PRED_EVERY_N = 2       # dự đoán mỗi N frame để đỡ lag CPU

cap = cv2.VideoCapture(CAM_INDEX)
if not cap.isOpened():
    raise RuntimeError("Không mở được camera. Thử đổi CAM_INDEX = 1 hoặc kiểm tra quyền camera.")

frame_id = 0
last_pred = None
last_conf = 0.0

print("Camera demo started.")
print("Hướng dẫn: đưa biển báo vào KHUNG GIỮA màn hình.")
print("Nhấn 'q' để thoát.")

while True:
    ret, frame = cap.read()
    frame = cv2.flip(frame, 1)
    if not ret:
        break

    h, w = frame.shape[:2]
    cx, cy = w // 2, h // 2
    half = ROI_SIZE // 2

    x1 = max(cx - half, 0)
    y1 = max(cy - half, 0)
    x2 = min(cx + half, w)
    y2 = min(cy + half, h)

    roi = frame[y1:y2, x1:x2]

    # predict every N frames
    if frame_id % PRED_EVERY_N == 0:
        roi_rgb = cv2.cvtColor(roi, cv2.COLOR_BGR2RGB)
        roi_resized = cv2.resize(roi_rgb, (30, 30), interpolation=cv2.INTER_AREA)
        x = roi_resized.astype(np.float32) / 255.0
        x = np.expand_dims(x, axis=0)  # (1, 30, 30, 3)

        probs = model.predict(x, verbose=0)[0]
        pred = int(np.argmax(probs))
        conf = float(np.max(probs))

        last_pred = pred
        last_conf = conf

    # draw ROI box
    cv2.rectangle(frame, (x1, y1), (x2, y2), (0, 255, 0), 2)

    # overlay prediction
    if last_pred is not None:
        name = CLASSES.get(last_pred, f"Class {last_pred}")
        text = f"{name} | conf={last_conf:.2f}"
    else:
        text = "Predicting..."

    cv2.putText(frame, text, (10, 35), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (255, 255, 255), 2)

    cv2.imshow("Traffic Sign Camera Demo (ROI center) - press q to quit", frame)

    frame_id += 1
    if cv2.waitKey(1) & 0xFF == ord('q'):
        break

cap.release()
cv2.destroyAllWindows()
