# Nhận diện hành vi học sinh trong lớp học bằng YOLO11 & YOLO-Pose

Hệ thống phát hiện, theo dõi từng học sinh và thống kê mức độ tập trung của lớp học từ **video, ảnh, webcam hoặc camera IP (RTSP)**, đi kèm **giao diện web cục bộ** phục vụ quan sát trực tiếp, xem lại tiết học, làm sạch dữ liệu và kiểm thử mô hình.

---

## 1. Danh mục 8 hành vi

Cấu hình chi tiết tại `configs/data.yaml` và `configs/behaviors.yaml`:

| ID | Tên lớp | Hiển thị tiếng Việt | Nhóm thống kê | Nguồn dữ liệu |
| :-: | --- | --- | --- | --- |
| `0` | `raising_hand` | Giơ tay | Tập trung (`focused`) | SCB-Dataset |
| `1` | `writing` | Viết bài | Tập trung (`focused`) | SCB-Dataset |
| `2` | `reading` | Đọc sách | Tập trung (`focused`) | SCB-Dataset |
| `3` | `using_phone` | Dùng điện thoại | Mất tập trung (`distracted`) | Bổ sung ngoài SCB |
| `4` | `sleeping` | Ngủ gật | Mất tập trung (`distracted`) | SCB-Dataset (`BowHead`) |
| `5` | `talking` | Nói chuyện | Mất tập trung (`distracted`) | SCB-Dataset (`discuss`) |
| `6` | `looking_front` | Nhìn bảng | Tập trung (`focused`) | Bổ sung ngoài SCB |
| `7` | `turning_head` | Quay đầu | Mất tập trung (`distracted`) | SCB-Dataset (`TurnHead`) |

---

## 2. Cơ chế nhận diện 2 tầng & Làm mượt theo thời gian

Để khắc phục hiện tượng bỏ sót học sinh hoặc nhầm lẫn các tư thế gần giống nhau trên ảnh tĩnh (như cúi đầu viết bài vs ngủ gật, chống trán vs giơ tay), hệ thống kết hợp **2 tầng mô hình** trong `src/two_stage.py`:

1. **Tầng 1 — Bắt đủ học sinh & 17 khớp xương (`YOLO-Pose` + Tracker)**:
   - Dùng `yolo11n-pose.pt` (tự tải lần đầu ~6 MB; dự phòng `yolo11n.pt` nếu chạy offline) kết hợp `ByteTrack` hoặc `BoT-SORT` để gán `track_id` ổn định cho từng học sinh; tự động chọn độ phân giải tầng 1 phù hợp (`1280px` cho ảnh tĩnh, `800px` CPU / `960px` GPU cho video, ngưỡng `--person-conf 0.20`) và lọc trùng khung lồng nhau (`dedupe_persons`) để bắt tốt học sinh ngồi cuối lớp.
   - `PoseBehaviorAnalyzer` phân tích hình học & chuyển động theo từng `track_id`:
     - **Giơ tay thật**: yêu cầu cổ tay cao vượt đầu/vai và cao hơn khuỷu tay; lọc nhầm tư thế chống trán/gãi đầu.
     - **Viết bài vs Đọc sách**: đo độ hoạt động của cổ tay (`wrist_activity`) khi cúi đầu.
     - **Quay đầu**: đo độ lệch mũi so với trục vai và bất đối xứng 2 tai (hoặc khuất mũi/mắt khi quay hẳn ra sau).
     - **Ngủ gật**: phát hiện đầu cúi sâu và bất động liên tục ≥ 4,5 giây (không có chuyển động viết).
     - **Nói chuyện**: phát hiện tương tác cặp đôi khi 2 học sinh ngồi cạnh hướng đầu về nhau hoặc đầu áp sát.
2. **Tầng 2 — Phân loại 8 hành vi (`best.pt`) & Hợp nhất**:
   - Chạy mô hình `best.pt` với hai ngưỡng tin cậy tách biệt: nhóm tập trung (`--conf`, mặc định `0.30`) và nhóm mất tập trung (`--distracted-conf`, mặc định `0.20`).
   - Ghép khung hành vi vào từng học sinh ở tầng 1, ưu tiên cảnh báo hành vi mất tập trung và dùng khớp xương loại bỏ các dự đoán mâu thuẫn (ví dụ: báo `raising_hand` nhưng cổ tay thấp, hoặc `sleeping` nhưng đầu ngẩng).
3. **Làm mượt & Thống kê (`src/behavior_tracker.py`)**:
   - `BehaviorSmoother` bỏ phiếu có trọng số (`confidence × độ mới × hệ số ưu tiên mất tập trung 1.6`) trên cửa sổ trượt thời gian (`--window-sec`, mặc định `0.8s`).
   - `StudentLog` cộng dồn thời gian ở từng trạng thái và tính tỉ lệ tập trung cho từng `track_id` cũng như toàn lớp.
   - Đồng bộ tốc độ phân tích video (`--target-fps`, mặc định `8 FPS`) bằng bước nhảy khung hình để chạy nhanh hơn trong khi video xuất vẫn giữ nguyên FPS gốc.

---

## 3. Kết quả huấn luyện (`best.pt`)

Trọng số `best.pt` hiện có (kiến trúc **YOLO11s**, đủ **8 lớp**, lần train `behavior_800`) được huấn luyện với `imgsz=800`, `batch=4`, `optimizer=AdamW`, `lr0=0.000833`, `epochs=100` (dừng sớm ở **epoch 81** với `patience=30`, giữ lại checkpoint tốt nhất tại **epoch 51**).

### Chỉ số trên tập validation (epoch 51 — `best.pt`)

| Chỉ số | Giá trị |
| --- | :-: |
| **Precision (B)** | **75.0%** (`0.7504`) |
| **Recall (B)** | **70.8%** (`0.7081`) |
| **mAP50 (B)** | **78.5%** (`0.7848`) |
| **mAP50-95 (B)** | **61.2%** (`0.6121`) |

### Phân tích theo từng lớp (`confusion_matrix_normalized.png`)

- **Nhận diện tốt**: `looking_front` (1.00), `talking` (0.95), `raising_hand` (0.94), `using_phone` (0.92), `reading` (0.90), `turning_head` (0.87).
- **Các cặp hay nhầm trên ảnh tĩnh**: `sleeping` (0.68) dễ nhầm với `reading` (0.15) và `writing` (0.13); `writing` (0.74) dễ nhầm với `reading` (0.20) — đây cũng là lý do cơ chế 2 tầng `YOLO-Pose` được bổ sung để kiểm chứng theo thời gian và chuyển động khớp xương.

![Biểu đồ quá trình huấn luyện](results.png)

![Ma trận nhầm lẫn chuẩn hóa](confusion_matrix_normalized.png)

> Lưu ý: Tệp `best.pt` (~19,2 MB) không được commit lên Git (theo `.gitignore`). Đặt tệp ở thư mục gốc dự án (`best.pt`) hoặc tại `runs/behavior/weights/best.pt`. Chi tiết từng epoch nằm trong `results.csv`.

---

## 4. Cấu trúc dự án

```text
best.pt                            # trọng số YOLO11s 8 lớp đã huấn luyện (cục bộ)
results.csv                        # lịch sử loss và metrics theo từng epoch
results.png                        # biểu đồ quá trình huấn luyện
confusion_matrix_normalized.png    # ma trận nhầm lẫn chuẩn hóa trên tập đánh giá
requirements.txt                   # danh sách thư viện Python

configs/
  data.yaml                        # đường dẫn dataset + bảng ID 8 hành vi
  behaviors.yaml                   # phân nhóm focused/distracted + tên tiếng Việt
  classroom3.yaml                  # cấu hình 3 lớp cơ bản (giơ tay, viết, đọc)

scripts/
  prepare_dataset.py               # tải SCB từ Hugging Face và gộp ZIP YOLO bổ sung
  dataset_sources.py               # tải và kiểm tra hợp lệ các tệp ZIP SCB
  download_scb_dataset.py          # tải & giải nén SCB-Dataset rồi dựng datasets/yolo
  build_scb_dataset.py             # gộp 3 bộ SCB thành định dạng YOLO (train/val/test)
  prepare_classroom3.py            # tạo bộ 3 lớp từ datasets/yolo
  split_dataset.py                 # chia train/val/test cho dữ liệu tự gán nhãn

src/
  behavior_config.py               # đọc và kiểm tra tính nhất quán của cấu hình hành vi
  two_stage.py                     # cơ chế 2 tầng (YOLO-Pose + 17 khớp xương + best.pt)
  behavior_tracker.py              # làm mượt trạng thái theo track_id & thống kê thời gian
  predict.py                       # suy luận dòng lệnh trên ảnh/video/webcam/RTSP + xuất CSV
  observation.py                   # quản lý phiên quan sát, cache model, đọc camera realtime, SQLite
  web_app.py                       # máy chủ HTTP cục bộ cho giao diện web
  train.py                         # huấn luyện YOLO11 + tự đánh giá tập test (per_class.csv)
  training.py                      # quét, kiểm duyệt, cách ly và xuất bản sạch dataset YOLO
  quality.py                       # kiểm tra độ sáng, độ mờ (Laplacian), gần trùng (dHash), IoU

web/
  index.html                       # 3 màn hình: Quan sát lớp, Xem lại tiết học, Huấn luyện
  app.js                           # điều khiển quan sát, phát lại, biểu đồ và bảng học sinh
  training.js                      # sinh lệnh train, chạy thử .pt, hiển thị results/per_class CSV
  cleaning.js                      # duyệt ảnh lỗi/cảnh báo, chọn cách ly và tạo bản sạch
  style.css                        # giao diện web
```

---

## 5. Cài đặt môi trường

Yêu cầu Python 3.10+. Chạy từ thư mục gốc dự án:

**Windows (PowerShell):**
```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
pip install -r requirements.txt
```

**Linux / macOS:**
```bash
python3 -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
```

> Nếu máy có GPU NVIDIA, cài PyTorch bản CUDA (xem [pytorch.org](https://pytorch.org/get-started/locally/)) trước khi cài `requirements.txt`. Hệ thống tự động chọn thiết bị theo thứ tự `CUDA -> Apple Silicon MPS -> CPU`.

---

## 6. Chạy nhanh với `best.pt`

### Cách 1: Giao diện Web cục bộ (khuyến nghị)

Trọng số và kết quả huấn luyện đã được đặt sẵn tại `runs/behavior/` (`runs/behavior/weights/best.pt`, `results.csv`, `results.png`, `confusion_matrix_normalized.png`), nên có thể chạy trực tiếp không cần tham số:

```bash
python src/web_app.py
```

*(Có thể chỉ định trọng số khác bằng `--weights duong_dan/best.pt`; nếu chưa có trong `runs/`, máy chủ cũng tự tìm `best.pt` ở thư mục gốc.)*

Sau đó mở trình duyệt tại `http://127.0.0.1:8765`:

- **Quan sát lớp**: Chọn **một bức ảnh** (JPG, PNG, BMP, WEBP, TIF — tối đa 50 MB), tệp video, webcam hoặc camera IP (`rtsp://...`); tùy chỉnh ngưỡng tập trung (`0.30`), ngưỡng mất tập trung (`0.20`), `imgsz`, tracker (`ByteTrack` / `BoT-SORT`), tốc độ phân tích FPS (`6 / 8 / 12 / mọi frame`), bật/tắt nhận diện 2 tầng YOLO-Pose và agnostic NMS.
- **Xem lại tiết học**: Tua lại theo mốc thời gian trên biểu đồ hành vi, xem bảng chi tiết từng `track_id`, tải báo cáo `frames.csv` và `students.csv`.
- **Huấn luyện**: Quét và làm sạch dataset, sinh lệnh huấn luyện, chạy thử trực tiếp tệp `.pt` bất kỳ trên **ảnh hoặc video** kiểm thử; mục **Kết quả huấn luyện** tự động hiển thị biểu đồ `mAP50-95` từ `results.csv` cùng `results.png`, `confusion_matrix_normalized.png` (và cho phép nạp thêm `per_class.csv` / `results.csv` khác để đối chiếu).

### Cách 2: Chạy bằng dòng lệnh (`src/predict.py`)

```bash
# Chạy trên video (mở cửa sổ hiển thị realtime)
python src/predict.py --weights best.pt --source lop.mp4 --show

# Chạy trên webcam
python src/predict.py --weights best.pt --source 0 --show

# Chạy trên camera IP RTSP
python src/predict.py --weights best.pt --source "rtsp://user:pass@ip:554/stream" --show

# Chạy trên ảnh tĩnh
python src/predict.py --weights best.pt --source anh_lop.jpg --show
```

**Một số tham số tùy chọn phổ biến:**
- `--conf 0.30` / `--distracted-conf 0.20`: ngưỡng tin cậy cho nhóm tập trung và mất tập trung.
- `--target-fps 8`: tốc độ phân tích AI cho video (`0` để phân tích mọi frame).
- `--window-sec 0.8`: độ dài cửa sổ làm mượt hành vi (giây).
- `--no-person-tracker`: tắt chế độ 2 tầng YOLO-Pose để chạy 1 tầng chỉ bằng `best.pt`.
- `--device 0` / `mps` / `cpu`: chỉ định thiết bị chạy (mặc định tự động chọn).
- `--out outputs`: thư mục lưu kết quả.

**Kết quả xuất ra trong thư mục `outputs/`:**
- `<tên>.mp4` (hoặc `<tên>_out.jpg` với ảnh): hình ảnh đã vẽ khung, mã `#track_id`, nhãn hành vi và tỉ lệ tập trung.
- `<tên>_frames.csv`: số lượng học sinh theo từng hành vi và `focus_ratio` theo từng thời điểm.
- `<tên>_students.csv`: tổng thời gian xuất hiện, thời gian ở mỗi hành vi và `focus_ratio` của từng học sinh.

---

## 7. Chuẩn bị & Gộp dữ liệu huấn luyện

Chạy từ thư mục dự án sau khi kích hoạt môi trường Python:

```bash
python scripts/prepare_dataset.py
```

Lệnh tải ba tệp ZIP từ [SCB-Dataset trên Hugging Face](https://huggingface.co/datasets/wintonYF/SCB-Dataset/tree/main) vào `datasets/raw/scb_hf/` và tái sử dụng nếu đã tải trước đó. SCB cung cấp 6 hành vi; hai lớp **Dùng điện thoại (`3`)** và **Nhìn bảng (`6`)** cần bổ sung thêm mẫu cục bộ.

### Gộp thêm ZIP YOLO để huấn luyện đủ 8 lớp

Thay đường dẫn bên dưới bằng tệp ZIP YOLO chứa dữ liệu bổ sung (có thể truyền `--extra-zip` nhiều lần):

```bash
python scripts/prepare_dataset.py --extra-zip ~/Downloads/bo_sung.zip
```

- ZIP bổ sung cần có đúng một tệp `data.yaml` với `names` dạng danh sách hoặc bảng ID liên tiếp từ `0` (ví dụ `names: [using_phone, looking_front]`). Script tự ánh xạ tên lớp (và các alias phổ biến) sang `configs/data.yaml`.
- Hỗ trợ cấu trúc `images/{train,val,test}` + `labels/{train,val,test}` hoặc `{train,val,test}/{images,labels}` (nhận diện cả tên `valid`). Mỗi dòng nhãn có 5 cột chuẩn YOLO.
- Ảnh trùng từng byte theo SHA-256 sẽ được gộp bounding box. Ảnh từ ZIP bổ sung giữ nguyên tập (ưu tiên `train -> val -> test` nếu trùng); ảnh chỉ có ở SCB được chia tỉ lệ xấp xỉ `70/15/15` với `seed=42`.
- Khi dùng `--extra-zip`, nếu tập `train` chưa đủ 8 lớp thì script báo lỗi và giữ nguyên bộ cũ. Mỗi lần dựng thành công, bản cũ được sao lưu vào `datasets/raw/backups/<mã>/`.
- Xem thống kê số khung từng lớp và cảnh báo tại `datasets/yolo/merge_report.json` và truy xuất nguồn ảnh tại `datasets/yolo/sources.csv`. Lưu ý [điều kiện sử dụng thương mại của SCB](https://github.com/Whiffe/SCB-dataset#4-commercial-use-restrictions).

### Các cách chuẩn bị dữ liệu khác

Ba bộ con từ **SCB-Dataset** trên Hugging Face ([wintonYF/SCB-Dataset](https://huggingface.co/datasets/wintonYF/SCB-Dataset)):
- `SCB5-Handrise-Read-write-2024-9-17.zip` (~743 MB) — giơ tay, đọc sách, viết bài
- `SCB_BowTurnHead_20250509.zip` (~300 MB) — cúi đầu/ngủ gật, quay đầu
- `SCB5-Discuss-2024-9-17.zip` (~115 MB) — thảo luận/nói chuyện

- **Dựng nhanh SCB bằng script cũ** (8.116 ảnh duy nhất: 5.681 train / 1.217 val / 1.218 test; tránh chạy sau khi đã gộp dữ liệu bổ sung):
  ```bash
  python scripts/download_scb_dataset.py
  ```
- **Dùng gói `yolo_dataset.zip` đóng gói sẵn** (~915 MB):
  ```bash
  unzip yolo_dataset.zip -d datasets/
  ```
- **Dữ liệu tự gán nhãn trong `datasets/raw/{images,labels}`**:
  ```bash
  python scripts/split_dataset.py --raw datasets/raw --out datasets/yolo
  ```

---

## 8. Làm sạch dữ liệu trước khi huấn luyện

Chạy `python src/web_app.py` rồi mở mục **Huấn luyện** (`http://127.0.0.1:8765/#huan-luyen`):

1. Chọn **Quét dữ liệu** để kiểm tra số ảnh, số khung theo từng hành vi và số ảnh nền của `train`, `val`, `test`. Dùng bộ lọc **Gần trùng khác tập** để kiểm tra nguy cơ rò rỉ dữ liệu và rà soát các mục **Nhãn Ngủ gật** / **Nhìn bảng**.
2. Duyệt ảnh có khung vẽ sẵn và chọn **Cách ly** cho các mẫu cần loại bỏ. Có thể tải báo cáo quét dạng JSON.
3. Chọn **Tạo bản sạch**. Mỗi lượt xuất một thư mục độc lập `datasets/cleaned/<mã>/` gồm `clean/`, `quarantine/`, `data.yaml` và báo cáo trước–sau `report.json` (giữ nguyên dữ liệu gốc và cách chia tập).
4. Sao chép lệnh huấn luyện đã điền sẵn đường dẫn bản sạch và chạy từ terminal.

### Quy tắc kiểm tra

- **Tự động cách ly**: ảnh hỏng, kích thước `< 10px`, thiếu ảnh hoặc thiếu nhãn, nhiều ảnh trùng tên tệp nhãn, nhãn sai định dạng YOLO. Tệp `.txt` rỗng biểu thị ảnh nền hợp lệ; các dòng nhãn trùng lặp trong cùng tệp chỉ giữ một lần.
- **Trùng chính xác (SHA-256)**: giữ bản hợp lệ đầu tiên theo thứ tự `train -> val -> test`; nếu hai bản trùng có nhãn khác nhau sẽ báo xung đột để đối chiếu.
- **Cảnh báo cần duyệt**: ảnh tối/sáng mạnh (độ sáng trung bình `< 40` hoặc `> 215`), có thể mờ (phương sai Laplacian `< 60`), gần trùng (dHash 64-bit lệch ≤ 4 bit và chênh lệch mức xám trung bình ≤ 10), khung vượt mép, khung chồng lấn IoU ≥ 0,8, hoặc tập `train` mất cân bằng giữa hai lớp ≥ 5 lần.

Có thể chạy quét/xuất nhanh từ terminal (chỉ tự động cách ly lỗi chắc chắn, giữ lại các cảnh báo):

```bash
python src/training.py          # chỉ quét và in báo cáo
python src/training.py --export # tạo bản sạch trong datasets/cleaned/<mã>/
```

---

## 9. Huấn luyện, Đánh giá & Xuất mô hình

```bash
# Huấn luyện từ bản dữ liệu sạch (thay <mã> bằng thư mục đã xuất)
python src/train.py --data datasets/cleaned/<mã>/data.yaml --model yolo11s.pt --epochs 100 --imgsz 800 --batch 16 --device 0 --name behavior
```

- Sau khi huấn luyện xong, `src/train.py` tự nạp `runs/<name>/weights/best.pt` để chạy đánh giá độc lập trên tập `test` và ghi báo cáo chi tiết từng hành vi vào `runs/<name>/test/per_class.csv`.
- Để tiếp tục lần train bị gián đoạn, thêm cờ `--resume`.
- Xuất sang ONNX để triển khai:
  ```bash
  yolo export model=best.pt format=onnx
  ```

---

## 10. Mẹo tối ưu

- **Lớp học đông, học sinh nhỏ**: dùng `imgsz` từ `800–1280` hoặc mô hình `yolo11m.pt`.
- **Cân bằng dữ liệu**: mỗi lớp nên có tối thiểu `300–500` khung gán nhãn; đặc biệt chú ý bổ sung mẫu đa dạng cho `using_phone`, `sleeping`, `looking_front`.
- **Giảm nhầm lẫn trên video thực tế**: luôn bật chế độ 2 tầng (`--person-tracker`, mặc định bật) kết hợp `--window-sec 0.8` để tận dụng khớp xương YOLO-Pose và làm mượt theo chuỗi thời gian.
