# Nhận diện hành vi học sinh trong lớp bằng YOLO

Dùng YOLO11 (Ultralytics) để phát hiện hành vi từng học sinh: giơ tay, viết bài, đọc sách, dùng điện thoại, ngủ gật, nói chuyện, nhìn bảng, quay đầu. Có thống kê tỉ lệ tập trung của cả lớp.

## Cấu trúc
```
configs/data.yaml               # đường dẫn dataset + danh sách lớp
configs/behaviors.yaml          # nhóm tập trung / mất tập trung
scripts/prepare_dataset.py      # chuẩn bị SCB và gộp ZIP YOLO cục bộ
scripts/dataset_sources.py      # tải ZIP SCB từ Hugging Face và dùng lại bản tải
scripts/download_scb_dataset.py # tải SCB-Dataset từ Hugging Face & dựng datasets/yolo
scripts/build_scb_dataset.py    # gộp SCB-Dataset thành định dạng YOLO (train/val/test)
scripts/split_dataset.py        # chia train/val/test cho dữ liệu tự gán nhãn
src/train.py                    # huấn luyện
src/training.py                 # quét, cách ly và xuất dataset YOLO
src/quality.py                  # cảnh báo chất lượng ảnh và khung
src/two_stage.py                # cơ chế 2 tầng (YOLO-Pose + khớp xương + best.pt)
src/predict.py                  # chạy trên video/webcam/RTSP + log CSV
```

## Cài đặt
```bash
python3 -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
```
Máy có GPU NVIDIA thì cài PyTorch bản CUDA trước (xem pytorch.org).

## Tải SCB và bổ sung dữ liệu cục bộ

Chạy từ thư mục dự án sau khi kích hoạt môi trường Python.

```bash
python scripts/prepare_dataset.py
```

Lệnh chỉ tải ba ZIP [SCB từ Hugging Face](https://huggingface.co/datasets/wintonYF/SCB-Dataset/tree/main) và dùng lại các tệp đã có trong `datasets/raw/scb_hf/`. SCB cung cấp 6 hành vi. Hai lớp Dùng điện thoại (ID 3) và Nhìn bảng (ID 6) vẫn có trong cấu hình 8 lớp nhưng cần bổ sung mẫu.

### Gộp thêm ZIP YOLO để train đủ 8 lớp

Thay đường dẫn bên dưới bằng ZIP cục bộ chứa hai hành vi còn thiếu. Nếu chia ra nhiều ZIP, dùng `--extra-zip` nhiều lần trong cùng lệnh.

```bash
python scripts/prepare_dataset.py --extra-zip ~/Downloads/bo_sung.zip
```

- ZIP bổ sung cần một `data.yaml` có `names` dạng danh sách hoặc bảng ID từ 0. Ví dụ `names: [using_phone, looking_front]`. Script chuyển ID theo tên lớp sang `configs/data.yaml`.
- Dùng các thư mục `images/train`, `labels/train` hoặc `train/images`, `train/labels`. Các tập val và test dùng cấu trúc tương tự. Tên `valid` cũng được nhận diện. Mỗi dòng nhãn có 5 cột YOLO. Rà soát nhãn hướng nhìn trước khi train.
- Script gộp khung của ảnh trùng từng byte theo SHA-256. Ảnh trong ZIP cục bộ giữ nguyên tập, ưu tiên train, val rồi test nếu trùng. Ảnh chỉ có ở SCB được chia theo tỉ lệ xấp xỉ 70/15/15 với seed 42.
- Khi dùng ZIP bổ sung, nếu tập train chưa đủ 8 lớp thì script báo lỗi và giữ nguyên bộ hiện có. Khi chỉ dùng SCB, script tạo bộ 6 lớp và cảnh báo về hai lớp thiếu. Mỗi lần dựng thành công, bộ cũ được chuyển vào `datasets/raw/backups/<mã>/`. Cần chỉ định lại các ZIP bổ sung khi dựng lại.
- Xem số khung từng hành vi và cảnh báo trong `datasets/yolo/merge_report.json`. `datasets/yolo/sources.csv` lưu tên tệp nguồn. Lưu ý [điều kiện sử dụng của SCB](https://github.com/Whiffe/SCB-dataset#4-commercial-use-restrictions).

## Các cách khác để chuẩn bị SCB

Lệnh SCB cũ dựng lại `datasets/yolo/` từ đầu. Tránh chạy sau khi đã gộp dữ liệu bổ sung.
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

## Làm sạch dữ liệu trước khi train

Chạy `python src/web_app.py` rồi mở [Huấn luyện](http://127.0.0.1:8765/#huan-luyen). Máy chủ đọc dữ liệu cục bộ theo `configs/data.yaml`.

1. Chọn **Quét dữ liệu** để xem số ảnh, số khung từng hành vi và số ảnh nền của train, val, test. Dùng bộ lọc **Gần trùng khác tập** để kiểm tra nguy cơ rò rỉ dữ liệu. Xem cả các mục **Nhãn Ngủ gật** vì SCB dùng nhãn cúi đầu.
2. Duyệt ảnh có khung và chọn **Cách ly** cho các mẫu muốn loại. Nếu cần sửa nhãn, sửa tệp nguồn rồi quét lại. Có thể tải báo cáo quét dạng JSON.
3. Chọn **Tạo bản sạch**. Mỗi lượt tạo một thư mục mới dưới `datasets/cleaned/<mã>/`, cần thêm dung lượng xấp xỉ một bản sao dataset. Thư mục chứa `clean/`, `quarantine/`, cấu hình `data.yaml` và báo cáo trước–sau `report.json`. Tập gốc, cấu hình gốc và cách chia train/val/test được giữ nguyên.
4. Kiểm tra thống kê sau khi làm sạch. Khi cả ba tập có khung hợp lệ và train có đủ các lớp, giao diện chọn bản sạch cho lệnh huấn luyện. Sao chép lệnh này rồi chạy từ thư mục dự án. Nếu mở lại trang, dùng đường dẫn `data.yaml` đã xuất với `--data`. Lệnh train mặc định vẫn dùng dữ liệu gốc.

### Quy tắc kiểm tra

- Tự cách ly cả ảnh và nhãn khi ảnh hỏng, quá nhỏ, thiếu tệp tương ứng, trùng tên tệp nhãn hoặc có dòng nhãn sai định dạng YOLO. Tệp nhãn rỗng biểu thị ảnh nền. Các dòng nhãn giống nhau chỉ giữ một lần trong bản sạch.
- Với ảnh trùng từng byte (SHA-256), giữ bản hợp lệ đầu tiên theo thứ tự train, val, test. Nếu nhãn khác nhau, báo để đối chiếu. Công cụ không ghép nhãn hay tự đoán hành vi.
- Chỉ cảnh báo khi ảnh tối hoặc sáng mạnh (độ sáng trung bình dưới 40 hoặc trên 215), có thể mờ (phương sai Laplacian dưới 60), gần trùng (dHash lệch tối đa 4 bit và chênh lệch mức xám trung bình tối đa 10), khung vượt mép hoặc chồng nhau với IoU từ 0,8. Các ngưỡng này là gợi ý và có thể bỏ sót ảnh tương tự. Khi có thông tin nguồn, nên chia theo video hoặc lớp học trước khi quét.
- Cảnh báo khi số khung train giữa hai lớp có dữ liệu chênh ít nhất 5 lần. Bổ sung mẫu thật cho lớp thiếu. Ba bộ SCB trong dự án chưa cung cấp Dùng điện thoại và Nhìn bảng.

Để chạy từ terminal, dùng `python src/training.py` để quét hoặc `python src/training.py --export` để tạo bản sao theo quy tắc tự động. Cảnh báo cần duyệt sẽ được giữ lại trong bản sao.

## Quy trình
1. **Chuẩn bị dữ liệu**: chạy `python scripts/prepare_dataset.py` cho SCB hoặc thêm `--extra-zip` để gộp các lớp còn thiếu. Nếu dùng dữ liệu tự gán nhãn trong `datasets/raw/{images,labels}`, chạy `python scripts/split_dataset.py`.
2. **Làm sạch và huấn luyện** theo hướng dẫn trên. Ví dụ `python src/train.py --data datasets/cleaned/<mã>/data.yaml --model yolo11s.pt --epochs 100 --device 0` (thay `<mã>` bằng mã đã xuất).
3. **Chạy thử**: `python src/predict.py --weights runs/behavior/weights/best.pt --source lop.mp4 --show`

## Mẹo
- Ảnh lớp học đông, học sinh nhỏ -> `imgsz` 960–1280, hoặc model `m`.
- Mỗi lớp nên có ≥ 300–500 khung gán nhãn; cân bằng giữa các lớp (hành vi "ngủ", "dùng điện thoại" thường ít).
- Hành vi mơ hồ (nói chuyện, tập trung) khó hơn chỉ dùng ảnh tĩnh; nếu cần có thể thêm tracking (`model.track`) và xét theo chuỗi frame.
- Xuất model: `yolo export model=best.pt format=onnx` để triển khai.
