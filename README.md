# Nhận diện hành vi học sinh trong lớp bằng YOLO

Dùng YOLO11 (Ultralytics) để phát hiện hành vi từng học sinh: giơ tay, viết bài, đọc sách, dùng điện thoại, ngủ gật, nói chuyện, nhìn bảng. Có thống kê tỉ lệ tập trung của cả lớp.

## Cấu trúc
```
configs/data.yaml               # đường dẫn dataset + danh sách lớp
configs/behaviors.yaml          # nhóm tập trung / mất tập trung
scripts/download_scb_dataset.py # tải SCB-Dataset từ Hugging Face & dựng datasets/yolo
scripts/build_scb_dataset.py    # gộp SCB-Dataset thành định dạng YOLO (train/val/test)
scripts/split_dataset.py        # chia train/val/test cho dữ liệu tự gán nhãn
src/train.py                    # huấn luyện
src/predict.py                  # chạy trên video/webcam/RTSP + log CSV
```

## Cài đặt
```bash
python3 -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
```
Máy có GPU NVIDIA thì cài PyTorch bản CUDA trước (xem pytorch.org).

## Dữ liệu huấn luyện (Dataset)
Dự án sử dụng 3 bộ con từ **SCB-Dataset** trên Hugging Face ([wintonYF/SCB-Dataset](https://huggingface.co/datasets/wintonYF/SCB-Dataset)):
- `SCB5-Handrise-Read-write-2024-9-17.zip` (~743 MB) — giơ tay, đọc sách, viết bài
- `SCB_BowTurnHead_20250509.zip` (~300 MB) — cúi đầu/ngủ gật, quay đầu
- `SCB5-Discuss-2024-9-17.zip` (~115 MB) — thảo luận/nói chuyện

### Cách 1: Tự động tải & dựng dataset từ Hugging Face (khuyên dùng trên Colab/Kaggle/Server)
```bash
python scripts/download_scb_dataset.py
```
Lệnh này sẽ tự động tải 3 file từ Hugging Face vào `datasets/raw/scb_hf/`, giải nén và gộp thành `datasets/yolo/{images,labels}/{train,val,test}` (8.116 ảnh duy nhất: 5.681 train / 1.217 val / 1.218 test).

### Cách 2: Dùng file đóng gói sẵn `yolo_dataset.zip` (~915 MB)
Nếu bạn đã upload file `yolo_dataset.zip` lên GitHub Releases / Google Drive, chỉ cần tải về và giải nén vào thư mục `datasets/`:
```bash
unzip yolo_dataset.zip -d datasets/
```

## Quy trình
1. **Chuẩn bị dữ liệu**: chạy `python scripts/download_scb_dataset.py` (hoặc giải nén `yolo_dataset.zip` vào `datasets/`). Nếu dùng dữ liệu tự gán nhãn trong `datasets/raw/{images,labels}`, chạy `python scripts/split_dataset.py`.
2. **Huấn luyện**: `python src/train.py --model yolo11s.pt --epochs 100 --device 0`
3. **Chạy thử**: `python src/predict.py --weights runs/behavior/weights/best.pt --source lop.mp4 --show`

## Mẹo
- Ảnh lớp học đông, học sinh nhỏ -> `imgsz` 960–1280, hoặc model `m`.
- Mỗi lớp nên có ≥ 300–500 khung gán nhãn; cân bằng giữa các lớp (hành vi "ngủ", "dùng điện thoại" thường ít).
- Hành vi mơ hồ (nói chuyện, tập trung) khó hơn chỉ dùng ảnh tĩnh; nếu cần có thể thêm tracking (`model.track`) và xét theo chuỗi frame.
- Xuất model: `yolo export model=best.pt format=onnx` để triển khai.
