# Traffic Sign Classification (GTSRB)

## 📌 Giới thiệu
Dự án nhận diện biển báo giao thông Đức (German Traffic Sign Recognition Benchmark - GTSRB) sử dụng Deep Learning với CNN (Convolutional Neural Network).

## 🎯 Kết quả
- **Test Accuracy: 96.7%** trên tập test GTSRB
- **43 classes** biển báo giao thông

## 🛠️ Công nghệ sử dụng
- Python 3.10
- TensorFlow / Keras
- OpenCV (xử lý ảnh)
- Tkinter (giao diện)
- NumPy, Pandas, Scikit-learn

## 📁 Cấu trúc dự án
```
traffic-sign-classification/
├── README.md                 # Tài liệu dự án
├── LICENSE                   # Giấy phép MIT
├── requirements.txt          # Thư viện cần cài
├── .gitignore                # Bỏ qua file không cần thiết
├── source/
│   ├── gui.py                # Giao diện Tkinter (upload ảnh)
│   ├── camera_demo.py        # Demo real-time qua camera
│   └── models/
│       └── traffic_classifier.keras  # Model đã train
└── docs/
    └── (tài liệu thêm nếu có)
```

## 🚀 Cách chạy dự án

### 1. Cài đặt thư viện
```bash
pip install -r requirements.txt
```

### 2. Chạy giao diện GUI
```bash
python source/gui.py
```
- Upload ảnh biển báo
- Click "Classify" để nhận diện

### 3. Chạy demo camera (real-time)
```bash
python source/camera_demo.py
```
- Đưa biển báo vào khung giữa màn hình
- Nhấn 'q' để thoát

## 📊 Model Architecture

```
Input (30x30x3)
    ↓
Conv2D(32, 5x5) → Conv2D(32, 5x5) → MaxPool(2x2) → Dropout(0.25)
    ↓
Conv2D(64, 3x3) → Conv2D(64, 3x3) → MaxPool(2x2) → Dropout(0.25)
    ↓
Flatten → Dense(256) → Dropout(0.5) → Dense(43, softmax)
```

**Total Parameters: ~242,251**

## 📋 Danh sách 43 classes biển báo

| Class | Tên biển báo |
|-------|--------------|
| 0 | Speed limit (20km/h) |
| 1 | Speed limit (30km/h) |
| 2 | Speed limit (50km/h) |
| 3 | Speed limit (60km/h) |
| 4 | Speed limit (70km/h) |
| 5 | Speed limit (80km/h) |
| 6 | End of speed limit (80km/h) |
| 7 | Speed limit (100km/h) |
| 8 | Speed limit (120km/h) |
| 9 | No passing |
| 10 | No passing veh over 3.5 tons |
| ... | ... |
| 42 | End no passing veh > 3.5 tons |

## 👤 Tác giả

**Phạm Huy Robotics AI**

- GitHub: [@phamhuy-robotics-ai](https://github.com/phamhuy-robotics-ai)
- Email: pduchuy1602@gmail.com

## 📝 License

MIT License - xem file [LICENSE](LICENSE)

## 🙏 Cảm ơn

- German Traffic Sign Recognition Benchmark (GTSRB)
- Dataset từ Kaggle