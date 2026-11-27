# Nhận diện hành vi học sinh trong lớp bằng YOLO

Dùng YOLO11 (Ultralytics) để phát hiện hành vi từng học sinh: giơ tay, viết bài, đọc sách, dùng điện thoại, ngủ gật, nói chuyện, nhìn bảng. Có thống kê tỉ lệ tập trung của cả lớp.

## Cấu trúc
```
configs/data.yaml        # đường dẫn dataset + danh sách lớp
configs/behaviors.yaml   # nhóm tập trung / mất tập trung
scripts/split_dataset.py # chia train/val/test
src/train.py             # huấn luyện
src/predict.py           # chạy trên video/webcam/RTSP + log CSV
```

## Cài đặt
```bash
python3 -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
```
Máy có GPU NVIDIA thì cài PyTorch bản CUDA trước (xem pytorch.org).

## Quy trình
1. **Thu thập dữ liệu**: ảnh/video lớp học (cần sự đồng ý, che/ẩn danh khuôn mặt nếu công bố). Có thể tham khảo dataset công khai trên Roboflow Universe / Kaggle ("student behavior", "classroom behavior").
2. **Gán nhãn** bằng Roboflow, CVAT hoặc Label Studio, xuất định dạng YOLO vào `datasets/raw/images` và `datasets/raw/labels`. Sửa `configs/data.yaml` nếu đổi lớp.
3. **Chia dữ liệu**: `python scripts/split_dataset.py`
4. **Huấn luyện**: `python src/train.py --model yolo11s.pt --epochs 100 --device 0`
5. **Chạy thử**: `python src/predict.py --weights runs/behavior/weights/best.pt --source lop.mp4 --show`

## Mẹo
- Ảnh lớp học đông, học sinh nhỏ -> `imgsz` 960–1280, hoặc model `m`.
- Mỗi lớp nên có ≥ 300–500 khung gán nhãn; cân bằng giữa các lớp (hành vi "ngủ", "dùng điện thoại" thường ít).
- Hành vi mơ hồ (nói chuyện, tập trung) khó hơn chỉ dùng ảnh tĩnh; nếu cần có thể thêm tracking (`model.track`) và xét theo chuỗi frame.
- Xuất model: `yolo export model=best.pt format=onnx` để triển khai.
