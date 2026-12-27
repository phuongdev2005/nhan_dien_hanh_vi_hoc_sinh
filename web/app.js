"use strict";
const el = (id) => document.getElementById(id);

const BEHAVIOR_EN = {
  raising_hand: "Raising hand",
  writing: "Writing",
  reading: "Reading",
  using_phone: "Using phone",
  sleeping: "Sleeping",
  talking: "Talking",
  looking_front: "Looking at board",
  turning_head: "Turning head",
};

const I18N = {
  vi: {
    brand: "Lớp học",
    "lang.aria": "Ngôn ngữ",
    "nav.aria": "Màn hình",
    "nav.observe": "Quan sát lớp",
    "nav.review": "Xem lại tiết học",
    "nav.training": "Huấn luyện",
    "group.focused": "Tập trung",
    "group.distracted": "Mất tập trung",

    "obs.stop": "Dừng phân tích",
    "obs.chooseSource": "Chọn ảnh / video",
    "obs.emptySource": "Chọn một bức ảnh, tệp video, webcam hoặc camera IP để bắt đầu quan sát.",
    "obs.playerAria": "Hình ảnh lớp học",
    "obs.frameAlt": "Khung hình quan sát lớp học",
    "obs.playAria": "Phát lại",
    "obs.pauseAria": "Tạm dừng",
    "obs.seekAria": "Chọn thời điểm xem",
    "obs.showLabels": "Hiện khung và nhãn",
    "obs.expand": "Phóng to",
    "obs.fullscreenUnsupported": "Trình duyệt chưa hỗ trợ phóng to khung hình.",
    "obs.atTimestamp": "Tại thời điểm đang xem",
    "obs.inFrame": "Trong khung hình",
    "obs.studentsUnit": "học sinh",
    "obs.summaryCounts": "Số lượng theo hành vi quan sát được.",
    "obs.summaryWaiting": "Đang chờ khung hình.",
    "obs.summaryEmpty": "Chưa phát hiện học sinh trong khung hình này.",
    "obs.groupSummary": "Nhóm tập trung: {focused} · Nhóm mất tập trung: {distracted}. Tỉ lệ nhóm tập trung: {ratio}.",
    "obs.phase.starting": "Đang mở nguồn",
    "obs.phase.running": "Đang phân tích",
    "obs.phase.done": "Hoàn tất",
    "obs.phase.stopped": "Đã dừng",
    "obs.phase.error": "Lỗi nguồn",
    "obs.noticeStopped": "Đã dừng ở {time}. Có thể xem lại đoạn đã phân tích.",
    "obs.noticeImageDone": "Đã nhận diện xong bức ảnh. Có thể phóng to, bật/tắt khung hoặc mở “Xem lại tiết học” để tải CSV.",
    "obs.noticeVideoDone": "Đã phân tích xong. Chọn “Xem lại tiết học” để mở báo cáo.",
    "obs.noticeStopping": "Đang hoàn tất phần đã phân tích.",
    "obs.noticeOffline": "Mất kết nối với ứng dụng. Đang thử kết nối lại.",

    "review.behaviorOverTime": "Hành vi theo thời gian",
    "review.metricAria": "Hành vi trên biểu đồ",
    "review.yAxis": "Số học sinh",
    "review.chartAria": "Biểu đồ theo thời gian",
    "review.xAxis": "Thời gian trong phiên",
    "review.chartHint": "Chọn một mốc trên biểu đồ để xem khung hình tương ứng.",
    "review.chartBarTitle": "{time} · {n} học sinh",
    "review.trackDetails": "Chi tiết theo mã theo dõi",
    "review.colId": "Mã",
    "review.colVisible": "Thời gian xuất hiện",
    "review.noTracks": "Chưa có mã theo dõi trong phiên này.",
    "review.exportCsv": "Xuất CSV",
    "review.byTime": "Theo thời điểm ↓",
    "review.byTrack": "Theo mã theo dõi ↓",

    "dlg.title": "Chọn nguồn phân tích",
    "dlg.closeAria": "Đóng",
    "dlg.source": "Nguồn",
    "dlg.srcImage": "Một bức ảnh",
    "dlg.srcVideo": "Tệp video",
    "dlg.srcWebcam": "Webcam trên máy",
    "dlg.srcRtsp": "Camera IP (RTSP)",
    "dlg.imageField": "Ảnh lớp học",
    "dlg.previewImageAlt": "Xem trước ảnh lớp học",
    "dlg.videoField": "Video lớp học",
    "dlg.rtspField": "Địa chỉ camera",
    "dlg.previewCam": "Xem thử camera",
    "dlg.cameraImageAlt": "Hình xem thử từ camera",
    "dlg.settings": "Tùy chỉnh nhận diện",
    "dlg.conf": "Ngưỡng tập trung",
    "dlg.distractedConf": "Ngưỡng mất tập trung",
    "dlg.imgsz": "Kích thước ảnh (imgsz)",
    "dlg.imgszAuto": "Tự động theo mô hình",
    "dlg.tracker": "Bộ theo dõi (tracker)",
    "dlg.targetFps": "Tốc độ phân tích video (đồng bộ theo thời gian thực)",
    "dlg.fps6": "6 FPS (Nhanh)",
    "dlg.fps8": "8 FPS (Cân bằng · khuyến nghị)",
    "dlg.fps12": "12 FPS (Mượt hơn)",
    "dlg.fps0": "Đủ mọi frame (Chậm)",
    "dlg.twoStage": "Nhận diện 2 tầng (YOLO-Pose bắt đủ học sinh + khớp xương)",
    "dlg.agnosticNms": "Gộp khung trùng nhau trên cùng học sinh (agnostic NMS)",
    "dlg.weightNote": "Cần cấu hình tệp trọng số best.pt để phân tích nguồn thật.",
    "dlg.weightBehavior": "Hành vi: {name}",
    "dlg.weightStage1": "Tầng 1: {name}",
    "dlg.start": "Bắt đầu phân tích",
    "dlg.starting": "Đang mở…",
    "dlg.errConf": "Ngưỡng tập trung phải từ 0,05 đến 0,95.",
    "dlg.errDistractedConf": "Ngưỡng mất tập trung phải từ 0,05 đến 0,95.",
    "dlg.errPickImage": "Hãy chọn một tệp ảnh.",
    "dlg.errImageSize": "Chọn tệp ảnh từ 1 byte đến 50 MB.",
    "dlg.errPickVideo": "Hãy chọn một tệp video.",
    "dlg.errRtsp": "Nhập địa chỉ bắt đầu bằng rtsp://.",
    "dlg.errVideoPreview": "Trình duyệt chưa xem thử được định dạng này. Bạn vẫn có thể thử phân tích.",

    "clean.title": "Làm sạch dữ liệu",
    "clean.descBefore": "Quét ảnh và nhãn trong cả ba tập theo ",
    "clean.descAfter": ". Dữ liệu gốc được giữ nguyên.",
    "clean.scanBtn": "Quét dữ liệu",
    "clean.behaviorGroupsAria": "Nhóm hành vi và ID lớp",
    "clean.autoRule": "Ảnh hỏng, thiếu nhãn, nhãn sai định dạng, nhãn thiếu ảnh và bản trùng chính xác được cách ly tự động. Với ảnh trùng, ưu tiên bản hợp lệ đầu tiên theo thứ tự train, val, test. Dòng nhãn lặp chỉ được giữ một lần.",
    "clean.reviewHeading": "Duyệt ảnh và nhãn",
    "clean.filterAria": "Lọc theo loại vấn đề",
    "clean.reviewHint": "Các cảnh báo chỉ là gợi ý. Chọn “Cách ly” để loại cả ảnh và nhãn khỏi bản sạch. Tệp nhãn rỗng được giữ cho ảnh nền.",
    "clean.prevPage": "Trang trước",
    "clean.nextPage": "Trang sau",
    "clean.exportBtn": "Tạo bản sạch",
    "clean.downloadScan": "Tải báo cáo quét",
    "clean.afterHeading": "Thống kê sau khi làm sạch",
    "clean.downloadClean": "Tải báo cáo trước và sau",
    "clean.colSplit": "Tập",
    "clean.colImages": "Ảnh",
    "clean.colEmptyLabels": "Nhãn rỗng",
    "clean.sampleAlt": "Ảnh có khung gán nhãn trong tập {split}",
    "clean.statScanned": "Ảnh đã quét",
    "clean.statAuto": "Mục tự động cách ly",
    "clean.statReview": "Mục cần xem lại",
    "clean.scanDone": "Đã quét xong. Bảng dưới đây đếm các khung hợp lệ, mỗi dòng trùng chỉ tính một lần.",
    "clean.scanning": "Đang kiểm tra ảnh, nhãn và tìm ảnh trùng trong ba tập…",
    "clean.exporting": "Đang tạo bản sao và tách các mục cách ly…",
    "clean.loadingImg": "Đang tải ảnh…",
    "clean.imgCurrent": "Ảnh đang duyệt",
    "clean.imgRef": "Ảnh đối chiếu",
    "clean.autoTag": "Tự động cách ly",
    "clean.quarantineChoice": "Cách ly",
    "clean.selectedCount": "{n} mục được chọn thêm để cách ly",
    "clean.cleanPath": "Cấu hình {data} · Báo cáo {report}",
    "clean.exportedReady": "Đã cách ly {quarantined} mục và bỏ {removed} dòng lặp. Lệnh huấn luyện đã chuyển sang bản sạch.",
    "clean.exportedNotReady": "Đã cách ly {quarantined} mục và bỏ {removed} dòng lặp. Bản sạch còn thiếu dữ liệu. Hãy bổ sung rồi quét lại.",
    "clean.cleanOption": "Bản sạch {name}",
    "clean.cleanOptionIncomplete": "Bản sạch {name} · Chưa đủ mẫu",
    "clean.scanFile": "kiem-tra.json",
    "clean.cleanFile": "lam-sach.json",
    "clean.issue.all": "Tất cả",
    "clean.issue.auto": "Tự động cách ly",
    "clean.issue.review": "Cần xem lại",
    "clean.issue.leak": "Gần trùng khác tập",
    "clean.issue.near": "Ảnh gần trùng",
    "clean.issue.conflict": "Bản trùng khác nhãn",
    "clean.issue.blur": "Ảnh mờ",
    "clean.issue.dark": "Ảnh tối",
    "clean.issue.bright": "Ảnh quá sáng",
    "clean.issue.overlap": "Khung chồng lấn",
    "clean.issue.edge": "Khung vượt mép",
    "clean.issue.repeat": "Dòng nhãn trùng",
    "clean.issue.sleeping": "Nhãn Ngủ gật",
    "clean.issue.looking_front": "Nhãn Nhìn bảng",

    "prep.summary": "Chuẩn bị dữ liệu",
    "prep.step1": "Chạy lệnh sau từ thư mục dự án để tải và gộp dữ liệu SCB từ Hugging Face.",
    "prep.step2Before": "SCB có 6 hành vi. Để có đủ 8 lớp, thêm dữ liệu Dùng điện thoại (ID 3) và Nhìn bảng (ID 6) bằng ZIP YOLO có ",
    "prep.step2After": ". Thay tên file bên dưới bằng đường dẫn thực tế.",
    "prep.step3Before": "Xem ",
    "prep.step3After": " rồi bấm Quét dữ liệu. Rà soát các mẫu cúi đầu được gán nhãn Ngủ gật.",
    "prep.step4Before": "Ảnh và nhãn tự gán cũng có thể đặt trong ",
    "prep.step4After": " sau khi gộp.",

    "cmd.title": "Lệnh huấn luyện",
    "cmd.desc": "Chạy lệnh từ thư mục dự án. Khi hoàn tất, gửi best.pt và per_class.csv theo đường dẫn được in ra, kèm configs/data.yaml, configs/behaviors.yaml và video đối chiếu.",
    "cmd.dataset": "Bộ dữ liệu",
    "cmd.originalData": "Dữ liệu gốc",
    "cmd.model": "Mô hình",
    "cmd.device": "Thiết bị",
    "cmd.epochs": "Số epoch",
    "cmd.runName": "Tên lần train",
    "cmd.runNameHint": "Bắt đầu bằng chữ, số hoặc dấu gạch dưới.",
    "cmd.copyBtn": "Sao chép lệnh",
    "cmd.incomplete": "Bản sạch chưa đủ dữ liệu để train. Xem báo cáo ở trên.",
    "cmd.copied": "Đã sao chép lệnh.",
    "cmd.copyFallback": "Hãy chọn và sao chép lệnh trong ô phía trên.",

    "trial.title": "Chạy thử trên ảnh / video",
    "trial.desc": "Nạp best.pt từ người huấn luyện và ảnh hoặc video đối chiếu. Khi hoàn tất, kiểm tra khung bao và nhãn ngay trên giao diện.",
    "trial.weights": "Trọng số best.pt",
    "trial.media": "Ảnh hoặc video kiểm thử",
    "trial.startBtn": "Chạy thử",
    "trial.errWeights": "Chọn trọng số .pt từ 1 byte đến 512 MB.",
    "trial.errImage": "Chọn tệp ảnh từ 1 byte đến 50 MB.",
    "trial.errVideo": "Chọn tệp video từ 1 byte đến 2 GB.",
    "trial.loadingImage": "Đang nạp trọng số và ảnh…",
    "trial.loadingVideo": "Đang nạp trọng số và video…",

    "results.title": "Kết quả huấn luyện",
    "results.desc": "Tự động hiển thị kết quả của mô hình đang dùng nếu có sẵn, hoặc chọn tệp CSV khác để đối chiếu.",
    "results.testHeading": "Kết quả trên tập test",
    "results.testFile": "Báo cáo từng hành vi (per_class.csv)",
    "results.valHeading": "mAP50-95 trên tập validation",
    "results.valFile": "Lịch sử theo epoch (results.csv)",
    "results.reading": "Đang đọc báo cáo…",
    "results.readError": "Không đọc được tệp CSV.",
    "results.showingFrom": "Đang hiển thị từ {path}.",
    "results.legacyCaption": "Kết quả mô hình ba lớp cũ",
    "results.colBehavior": "Hành vi",
    "results.colGroup": "Nhóm",
    "results.colSamples": "Số mẫu",
    "results.noEvalSamples": "Chưa có mẫu đánh giá",
    "results.epochCaption": "Cao nhất {best} ở epoch {bestEpoch}. Epoch cuối ({lastEpoch}) đạt {last}.",
    "results.epochAria": "mAP50-95 trên tập validation theo epoch. {caption}",
    "results.plot.results.png": "Biểu đồ quá trình huấn luyện",
    "results.plot.confusion_matrix_normalized.png": "Ma trận nhầm lẫn chuẩn hóa",
    "results.errMissingCols": "Thiếu cột {cols}. Kiểm tra loại tệp đã chọn.",
    "results.errNoRows": "Tệp chỉ có tiêu đề, chưa có số liệu.",
    "results.errColCount": "Sai số cột ở dòng {line}.",
    "results.errRange": "Cột {col} cần giá trị từ 0 đến 1.",
    "results.errClassMismatch": "ID và tên lớp phải khớp configs/data.yaml, mỗi lớp xuất hiện một lần.",
    "results.errIntInstances": "Số mẫu test phải là số nguyên không âm.",
    "results.errMissingClass": "Báo cáo thiếu lớp trong configs/data.yaml.",
    "results.errEpochOrder": "Epoch phải là số nguyên dương, tăng dần theo từng dòng.",

    "err.server": "Lỗi máy chủ (HTTP {status}).",
  },
  en: {
    brand: "Classroom",
    "lang.aria": "Language",
    "nav.aria": "Screens",
    "nav.observe": "Observe",
    "nav.review": "Session Review",
    "nav.training": "Training",
    "group.focused": "Focused",
    "group.distracted": "Distracted",

    "obs.stop": "Stop analysis",
    "obs.chooseSource": "Choose image / video",
    "obs.emptySource": "Choose an image, video file, webcam, or IP camera to begin observing.",
    "obs.playerAria": "Classroom feed",
    "obs.frameAlt": "Observed classroom frame",
    "obs.playAria": "Play",
    "obs.pauseAria": "Pause",
    "obs.seekAria": "Seek timestamp",
    "obs.showLabels": "Show boxes and labels",
    "obs.expand": "Fullscreen",
    "obs.fullscreenUnsupported": "Your browser does not support fullscreen mode.",
    "obs.atTimestamp": "At current timestamp",
    "obs.inFrame": "In frame",
    "obs.studentsUnit": "students",
    "obs.summaryCounts": "Student counts by observed behavior.",
    "obs.summaryWaiting": "Waiting for frame.",
    "obs.summaryEmpty": "No students detected in this frame.",
    "obs.groupSummary": "Focused: {focused} · Distracted: {distracted}. Focus ratio: {ratio}.",
    "obs.phase.starting": "Opening source",
    "obs.phase.running": "Analyzing",
    "obs.phase.done": "Completed",
    "obs.phase.stopped": "Stopped",
    "obs.phase.error": "Source error",
    "obs.noticeStopped": "Stopped at {time}. You can review the analyzed portion.",
    "obs.noticeImageDone": "Image analysis complete. You can zoom in, toggle overlays, or open “Session Review” to download CSVs.",
    "obs.noticeVideoDone": "Analysis complete. Select “Session Review” to view the report.",
    "obs.noticeStopping": "Finalizing the analyzed segment.",
    "obs.noticeOffline": "Lost connection to the application. Reconnecting…",

    "review.behaviorOverTime": "Behavior over time",
    "review.metricAria": "Behavior plotted on chart",
    "review.yAxis": "Students",
    "review.chartAria": "Timeline chart",
    "review.xAxis": "Session time",
    "review.chartHint": "Click a bar on the chart to jump to the corresponding frame.",
    "review.chartBarTitle": "{time} · {n} students",
    "review.trackDetails": "Details by track ID",
    "review.colId": "ID",
    "review.colVisible": "Visible time",
    "review.noTracks": "No tracked students in this session.",
    "review.exportCsv": "Export CSV",
    "review.byTime": "By timestamp ↓",
    "review.byTrack": "By track ID ↓",

    "dlg.title": "Choose analysis source",
    "dlg.closeAria": "Close",
    "dlg.source": "Source",
    "dlg.srcImage": "Image",
    "dlg.srcVideo": "Video file",
    "dlg.srcWebcam": "Local webcam",
    "dlg.srcRtsp": "IP camera (RTSP)",
    "dlg.imageField": "Classroom image",
    "dlg.previewImageAlt": "Classroom image preview",
    "dlg.videoField": "Classroom video",
    "dlg.rtspField": "Camera URL",
    "dlg.previewCam": "Preview camera",
    "dlg.cameraImageAlt": "Camera preview frame",
    "dlg.settings": "Detection settings",
    "dlg.conf": "Focused confidence",
    "dlg.distractedConf": "Distracted confidence",
    "dlg.imgsz": "Image size (imgsz)",
    "dlg.imgszAuto": "Auto from model",
    "dlg.tracker": "Tracker",
    "dlg.targetFps": "Video analysis rate (real-time synced)",
    "dlg.fps6": "6 FPS (Fast)",
    "dlg.fps8": "8 FPS (Balanced · recommended)",
    "dlg.fps12": "12 FPS (Smoother)",
    "dlg.fps0": "Every frame (Slow)",
    "dlg.twoStage": "Two-stage detection (YOLO-Pose student & keypoints)",
    "dlg.agnosticNms": "Merge overlapping boxes per student (agnostic NMS)",
    "dlg.weightNote": "Configure a best.pt weight file to analyze real sources.",
    "dlg.weightBehavior": "Behavior: {name}",
    "dlg.weightStage1": "Stage 1: {name}",
    "dlg.start": "Start analysis",
    "dlg.starting": "Opening…",
    "dlg.errConf": "Focused confidence must be between 0.05 and 0.95.",
    "dlg.errDistractedConf": "Distracted confidence must be between 0.05 and 0.95.",
    "dlg.errPickImage": "Please choose an image file.",
    "dlg.errImageSize": "Choose an image file between 1 byte and 50 MB.",
    "dlg.errPickVideo": "Please choose a video file.",
    "dlg.errRtsp": "Enter a camera URL starting with rtsp://.",
    "dlg.errVideoPreview": "Browser cannot preview this format, but you can still run analysis.",

    "clean.title": "Dataset Cleaning",
    "clean.descBefore": "Scan images and labels across all three splits defined in ",
    "clean.descAfter": ". Original data remains untouched.",
    "clean.scanBtn": "Scan dataset",
    "clean.behaviorGroupsAria": "Behavior groups and class IDs",
    "clean.autoRule": "Corrupt images, missing labels, invalid label formats, orphan labels, and exact duplicates are quarantined automatically. For duplicates, the first valid copy in train, val, test order is kept. Repeated label rows are deduplicated.",
    "clean.reviewHeading": "Review images & labels",
    "clean.filterAria": "Filter by issue type",
    "clean.reviewHint": "Warnings are advisory. Check “Quarantine” to exclude both image and label from the clean copy. Empty label files are kept as background images.",
    "clean.prevPage": "Previous",
    "clean.nextPage": "Next",
    "clean.exportBtn": "Create clean copy",
    "clean.downloadScan": "Download scan report",
    "clean.afterHeading": "Post-cleaning statistics",
    "clean.downloadClean": "Download before/after report",
    "clean.colSplit": "Split",
    "clean.colImages": "Images",
    "clean.colEmptyLabels": "Empty labels",
    "clean.sampleAlt": "Labeled sample image in {split} split",
    "clean.statScanned": "Images scanned",
    "clean.statAuto": "Auto-quarantined",
    "clean.statReview": "Needs review",
    "clean.scanDone": "Scan complete. The table counts valid bounding boxes with duplicate rows removed.",
    "clean.scanning": "Checking images, labels, and duplicates across all three splits…",
    "clean.exporting": "Creating clean copy and separating quarantined items…",
    "clean.loadingImg": "Loading image…",
    "clean.imgCurrent": "Current image",
    "clean.imgRef": "Reference image",
    "clean.autoTag": "Auto-quarantined",
    "clean.quarantineChoice": "Quarantine",
    "clean.selectedCount": "{n} additional item(s) selected for quarantine",
    "clean.cleanPath": "Config {data} · Report {report}",
    "clean.exportedReady": "Quarantined {quarantined} item(s) and removed {removed} duplicate row(s). Training command switched to the clean copy.",
    "clean.exportedNotReady": "Quarantined {quarantined} item(s) and removed {removed} duplicate row(s). The clean copy still lacks required samples; add data and scan again.",
    "clean.cleanOption": "Clean copy {name}",
    "clean.cleanOptionIncomplete": "Clean copy {name} · Incomplete",
    "clean.scanFile": "scan-report.json",
    "clean.cleanFile": "clean-report.json",
    "clean.issue.all": "All",
    "clean.issue.auto": "Auto-quarantined",
    "clean.issue.review": "Needs review",
    "clean.issue.leak": "Cross-split near-duplicate",
    "clean.issue.near": "Near-duplicate",
    "clean.issue.conflict": "Duplicate label conflict",
    "clean.issue.blur": "Blurry image",
    "clean.issue.dark": "Dark image",
    "clean.issue.bright": "Overexposed image",
    "clean.issue.overlap": "Overlapping boxes",
    "clean.issue.edge": "Out-of-bounds box",
    "clean.issue.repeat": "Duplicate label rows",
    "clean.issue.sleeping": "Sleeping label",
    "clean.issue.looking_front": "Looking at board label",

    "prep.summary": "Prepare dataset",
    "prep.step1": "Run the following command from the project root to download and merge the SCB dataset from Hugging Face.",
    "prep.step2Before": "SCB covers 6 behaviors. For all 8 classes, add Using phone (ID 3) and Looking at board (ID 6) using a YOLO ZIP containing ",
    "prep.step2After": ". Replace the filename below with your actual file path.",
    "prep.step3Before": "Check ",
    "prep.step3After": " then click Scan dataset. Review head-down samples labeled as Sleeping.",
    "prep.step4Before": "Custom-labeled images and labels can also be placed in ",
    "prep.step4After": " after merging.",

    "cmd.title": "Training command",
    "cmd.desc": "Run from the project root. Once finished, share best.pt and per_class.csv from the printed paths along with configs/data.yaml, configs/behaviors.yaml, and a reference video.",
    "cmd.dataset": "Dataset",
    "cmd.originalData": "Original dataset",
    "cmd.model": "Model",
    "cmd.device": "Device",
    "cmd.epochs": "Epochs",
    "cmd.runName": "Run name",
    "cmd.runNameHint": "Must start with a letter, digit, or underscore.",
    "cmd.copyBtn": "Copy command",
    "cmd.incomplete": "Clean dataset does not have enough samples to train. Check the report above.",
    "cmd.copied": "Command copied.",
    "cmd.copyFallback": "Please select and copy the command above.",

    "trial.title": "Run trial on image / video",
    "trial.desc": "Load a trained best.pt weight file and a test image or video to inspect bounding boxes and labels directly in the UI.",
    "trial.weights": "Weights best.pt",
    "trial.media": "Test image or video",
    "trial.startBtn": "Run trial",
    "trial.errWeights": "Choose a .pt weight file between 1 byte and 512 MB.",
    "trial.errImage": "Choose an image file between 1 byte and 50 MB.",
    "trial.errVideo": "Choose a video file between 1 byte and 2 GB.",
    "trial.loadingImage": "Loading weights and image…",
    "trial.loadingVideo": "Loading weights and video…",

    "results.title": "Training Results",
    "results.desc": "Automatically displays results for the active model when available, or select other CSV files to compare.",
    "results.testHeading": "Test set results",
    "results.testFile": "Per-class report (per_class.csv)",
    "results.valHeading": "Validation mAP50-95",
    "results.valFile": "Epoch history (results.csv)",
    "results.reading": "Reading report…",
    "results.readError": "Could not read CSV file.",
    "results.showingFrom": "Showing from {path}.",
    "results.legacyCaption": "Legacy 3-class model results",
    "results.colBehavior": "Behavior",
    "results.colGroup": "Group",
    "results.colSamples": "Samples",
    "results.noEvalSamples": "No evaluation samples",
    "results.epochCaption": "Best {best} at epoch {bestEpoch}. Final epoch ({lastEpoch}) reached {last}.",
    "results.epochAria": "Validation mAP50-95 over epochs. {caption}",
    "results.plot.results.png": "Training curves",
    "results.plot.confusion_matrix_normalized.png": "Normalized confusion matrix",
    "results.errMissingCols": "Missing column(s): {cols}. Check the selected file type.",
    "results.errNoRows": "File contains only a header with no data rows.",
    "results.errColCount": "Invalid column count on line {line}.",
    "results.errRange": "Column {col} must be between 0 and 1.",
    "results.errClassMismatch": "Class IDs and names must match configs/data.yaml, with each class appearing once.",
    "results.errIntInstances": "Test sample count must be a non-negative integer.",
    "results.errMissingClass": "Report is missing classes defined in configs/data.yaml.",
    "results.errEpochOrder": "Epochs must be strictly increasing positive integers.",

    "err.server": "Server error (HTTP {status}).",
  },
};

const VI_LABEL_TO_EN = {
  "Giơ tay": "Raising hand",
  "Viết bài": "Writing",
  "Đọc sách": "Reading",
  "Dùng điện thoại": "Using phone",
  "Ngủ gật": "Sleeping",
  "Nói chuyện": "Talking",
  "Nhìn bảng": "Looking at board",
  "Quay đầu": "Turning head",
};

const BACKEND_EXACT_EN = {
  "Yêu cầu không hợp lệ.": "Invalid request.",
  "Không tìm thấy tệp.": "File not found.",
  "Không tìm thấy biểu đồ huấn luyện.": "Training plot not found.",
  "Không tìm thấy kết quả.": "Result not found.",
  "Chưa có khung hình ở thời điểm này.": "No frame available at this timestamp.",
  "Đang xử lý dữ liệu. Hãy thử lại sau.": "Dataset operation in progress. Please try again later.",
  "Hãy dừng phiên đang chạy trước.": "Please stop the active session first.",
  "Chưa tìm thấy best.pt. Hãy cấu hình trọng số để phân tích nguồn thật.": "best.pt not found. Configure a weight file to analyze real sources.",
  "Chỉ nạp mô hình trong mục Huấn luyện.": "Custom models can only be loaded in the Training tab.",
  "Chọn camera để xem thử.": "Select a camera source to preview.",
  "Không đọc được camera. Kiểm tra kết nối và quyền truy cập.": "Could not read camera. Check connection and permissions.",
  "Chọn video (tối đa 2 GB) hoặc ảnh (tối đa 50 MB) hợp lệ.": "Select a valid video (up to 2 GB) or image (up to 50 MB).",
  "Chọn trọng số .pt từ 1 byte đến 512 MB.": "Choose a .pt weight file between 1 byte and 512 MB.",
  "Chọn tệp ảnh từ 1 byte đến 50 MB.": "Choose an image file between 1 byte and 50 MB.",
  "Định dạng ảnh hỗ trợ: JPG, PNG, BMP, WEBP, TIF.": "Supported image formats: JPG, PNG, BMP, WEBP, TIF.",
  "Chọn nguồn ảnh hoặc video hợp lệ.": "Select a valid image or video source.",
  "Chọn tệp video từ 1 byte đến 2 GB.": "Choose a video file between 1 byte and 2 GB.",
  "Tải tệp bị gián đoạn.": "File upload was interrupted.",
  "Nhập địa chỉ camera bắt đầu bằng rtsp://.": "Enter a camera URL starting with rtsp://.",
  "Yêu cầu làm sạch không hợp lệ.": "Invalid dataset cleaning request.",
  "Phiên kiểm tra đã thay đổi. Hãy quét lại.": "Scan session has expired. Please scan again.",
  "Mã ảnh không hợp lệ.": "Invalid image ID.",
  "Bộ theo dõi phải là bytetrack.yaml hoặc botsort.yaml.": "Tracker must be bytetrack.yaml or botsort.yaml.",
  "Kích thước ảnh (imgsz) phải từ 320 đến 1920 hoặc 0 để tự động.": "Image size (imgsz) must be between 320 and 1920, or 0 for auto.",
  "Tốc độ phân tích (FPS) không hợp lệ.": "Invalid analysis rate (FPS).",
  "Tốc độ phân tích phải bằng 0 (mọi frame) hoặc từ 1 đến 60 FPS.": "Analysis rate must be 0 (every frame) or between 1 and 60 FPS.",
  "Không mở được nguồn. Kiểm tra tệp hoặc kết nối camera.": "Could not open source. Check the file or camera connection.",
  "Không đọc được khung hình. Kiểm tra lại nguồn video.": "Could not read frames. Check the video source.",
  "Không đọc được ảnh. Kiểm tra lại tệp ảnh hợp lệ (JPG, PNG, BMP, WEBP, TIF).": "Could not read image. Verify it is a valid JPG, PNG, BMP, WEBP, or TIF file.",
  "Không thể lưu khung hình.": "Could not encode frame.",
  "Mô hình cần dùng tác vụ detect và đúng ID hành vi trong configs/data.yaml hoặc cấu hình ba lớp cũ.": "Model must use the detect task and match the class IDs in configs/data.yaml or the legacy 3-class config.",
  "Mô hình đã chọn chưa có nhãn hành vi lớp học.": "The selected model does not contain classroom behavior labels.",
  "Không thể phân tích nguồn. Kiểm tra trọng số và các thư viện trong requirements.txt.": "Could not analyze source. Check model weights and requirements.txt dependencies.",
  "Nhiều ảnh dùng chung một tên tệp nhãn.": "Multiple images share the same label filename.",
  "Thiếu tệp nhãn. Nếu là ảnh nền, hãy tạo tệp .txt rỗng.": "Missing label file. Create an empty .txt file for background images.",
  "Có nhãn nhưng thiếu ảnh.": "Orphan label file without matching image.",
  "Hai bản có nhãn khác nhau, cần đối chiếu.": "Duplicate copies have conflicting labels; please compare.",
  "Hai ảnh ở hai tập khác nhau, có nguy cơ rò rỉ dữ liệu.": "Images belong to different splits — potential data leakage.",
  "Nhãn không phải UTF-8.": "Label file is not valid UTF-8.",
  "Không có ảnh xem trước.": "Preview image unavailable.",
  "Danh sách cách ly không hợp lệ.": "Invalid quarantine selection.",
  "Cấu hình đã thay đổi. Hãy quét lại.": "Configuration changed. Please scan again.",
  "Danh sách tệp đã thay đổi. Hãy quét lại.": "File list changed on disk. Please scan again.",
  "Thư mục xuất nằm trong dữ liệu gốc. Hãy kiểm tra configs/data.yaml.": "Export directory is inside the source dataset. Check configs/data.yaml.",
  "Cần đường dẫn thư mục cho path, train, val và test.": "configs/data.yaml must specify path, train, val, and test directories.",
  "Kiểm tra nhãn Ngủ gật, dễ nhầm với cúi đầu viết bài.": "Review Sleeping label — easily confused with bowing head while writing.",
  "Kiểm tra xem học sinh có thực sự nhìn về phía bảng.": "Verify whether the student is actually looking toward the board.",
  "Khung vượt mép ảnh.": "Bounding box extends beyond image bounds.",
};

let lang = (() => {
  try {
    return localStorage.getItem("lang") === "en" ? "en" : "vi";
  } catch {
    return "vi";
  }
})();

function t(key, vars) {
  const table = I18N[lang] || I18N.vi;
  let text = table[key] ?? I18N.vi[key] ?? key;
  if (vars) {
    for (const [k, v] of Object.entries(vars)) {
      text = text.replaceAll("{" + k + "}", String(v));
    }
  }
  return text;
}

function locale() {
  return lang === "en" ? "en-US" : "vi-VN";
}

function formatPercent(value) {
  return new Intl.NumberFormat(locale(), { style: "percent", maximumFractionDigits: 2 }).format(value);
}

function formatInt(value) {
  return Number(value).toLocaleString(locale());
}

function groupTitleOf(group) {
  return t("group." + group);
}

function trViLabel(label) {
  return VI_LABEL_TO_EN[label] || label;
}

function trBackend(msg) {
  if (lang !== "en" || !msg) return msg || "";
  if (Object.hasOwn(BACKEND_EXACT_EN, msg)) return BACKEND_EXACT_EN[msg];
  if (msg.startsWith("Không thể xử lý bộ dữ liệu. ")) {
    return "Could not process dataset. " + trBackend(msg.slice("Không thể xử lý bộ dữ liệu. ".length));
  }
  if (msg.startsWith("Không thể đọc báo cáo huấn luyện. ")) {
    return "Could not read training report. " + msg.slice("Không thể đọc báo cáo huấn luyện. ".length);
  }
  const rules = [
    [/^Ảnh tối \(độ sáng (\d+)\/255\)\.$/, (_, v) => `Dark image (brightness ${v}/255).`],
    [/^Ảnh sáng mạnh \(độ sáng (\d+)\/255\)\.$/, (_, v) => `Overexposed image (brightness ${v}/255).`],
    [/^Có thể bị mờ \(phương sai Laplacian ([^)]+)\)\.$/, (_, v) => `Possibly blurry (Laplacian variance ${v}).`],
    [/^Ảnh trùng chính xác với (.+)\.$/, (_, f) => `Exact duplicate of ${f}.`],
    [/^Ảnh gần trùng với (.+)\.$/, (_, f) => `Near-duplicate of ${f}.`],
    [/^Nhãn khác với bản trùng (.+)\. Kiểm tra bản giữ lại\.$/, (_, f) => `Labels differ from duplicate ${f}. Check the kept copy.`],
    [/^Sẽ bỏ (\d+) dòng nhãn trùng\.$/, (_, n) => `Will drop ${n} duplicate label row(s).`],
    [/^Khung chồng ≥ 80% IoU \(([^,]+), ([^)]+)\)\.$/, (_, a, b) => `Overlapping boxes ≥ 80% IoU (${trViLabel(a)}, ${trViLabel(b)}).`],
    [/^(train|val|test) cần có ảnh và khung đã gán nhãn để huấn luyện hoặc đánh giá\.$/, (_, s) => `${s} requires images and labeled boxes for training or evaluation.`],
    [/^(train|val|test) thiếu mẫu (.+) \(([^)]+)\)\.$/, (_, s, lbl, name) => `${s} is missing samples for ${trViLabel(lbl)} (${name}).`],
    [/^Train mất cân bằng giữa (.+) \((\d+) khung\) và (.+) \((\d+) khung\)\.$/, (_, a, na, b, nb) => `Train imbalance between ${trViLabel(a)} (${na} boxes) and ${trViLabel(b)} (${nb} boxes).`],
    [/^Dòng (\d+) — (.+)$/, (_, line, detail) => `Line ${line} — ${trBackend(detail)}`],
    [/^Cần ID lớp và 4 tọa độ YOLO\.$/, () => "Expected class ID and 4 YOLO coordinates."],
    [/^ID lớp phải từ 0 đến (\d+)\.$/, (_, m) => `Class ID must be between 0 and ${m}.`],
    [/^Tọa độ phải là số\.$/, () => "Coordinates must be numeric."],
    [/^Tọa độ phải thuộc \[0, 1\] và kích thước phải dương\.$/, () => "Coordinates must be in [0, 1] with positive width and height."],
    [/^Ảnh không hợp lệ — (.+)$/, (_, d) => `Invalid image — ${d === "Ảnh quá nhỏ." ? "Image too small." : d}`],
    [/^Chưa có bộ dữ liệu tại (.+)\.$/, (_, p) => `Dataset not found at ${p}.`],
    [/^(train|val|test) thiếu thư mục ảnh hoặc nhãn hợp lệ\.$/, (_, s) => `${s} is missing valid images or labels directory.`],
    [/^Không hỗ trợ liên kết tượng trưng ở (.+)\.$/, (_, f) => `Symbolic links are not supported at ${f}.`],
    [/^(.+) đã thay đổi\. Hãy quét lại\.$/, (_, f) => `${f} changed on disk. Please scan again.`],
    [/^Tham số (.+) không hợp lệ\.$/, (_, p) => `Invalid parameter ${p}.`],
  ];
  for (const [re, fn] of rules) {
    const m = msg.match(re);
    if (m) return fn(...m);
  }
  return msg;
}

function formatSessionName(raw) {
  if (!raw || lang !== "en") return raw || "";
  if (raw === "Camera IP") return "IP Camera";
  if (raw.startsWith("Chạy thử · ")) return "Trial · " + raw.slice("Chạy thử · ".length);
  return raw;
}

function applyStaticI18n() {
  document.documentElement.lang = lang;
  const viBtn = el("langVi");
  const enBtn = el("langEn");
  if (viBtn) viBtn.setAttribute("aria-pressed", String(lang === "vi"));
  if (enBtn) enBtn.setAttribute("aria-pressed", String(lang === "en"));
  for (const node of document.querySelectorAll("[data-i18n]")) {
    node.textContent = t(node.dataset.i18n);
  }
  for (const node of document.querySelectorAll("[data-i18n-aria]")) {
    node.setAttribute("aria-label", t(node.dataset.i18nAria));
  }
  for (const node of document.querySelectorAll("[data-i18n-alt]")) {
    node.setAttribute("alt", t(node.dataset.i18nAlt));
  }
  for (const node of document.querySelectorAll("[data-i18n-title]")) {
    node.setAttribute("title", t(node.dataset.i18nTitle));
  }
}

let behaviorClasses = [];
function renderBehaviorGroups() {
  const container = el("behaviorGroups");
  if (!container) return;
  container.replaceChildren();
  for (const key of ["focused", "distracted"]) {
    const line = element("p");
    line.append(element("strong", groupTitleOf(key) + " · "));
    line.append(
      behaviorClasses
        .filter((c) => c.group === key)
        .map((c) => titleOf(c.name) + " (" + c.id + ")")
        .join(", "),
    );
    container.append(line);
  }
}
function updateBehaviorClasses(classes) {
  if (!classes || JSON.stringify(classes) === JSON.stringify(behaviorClasses)) return;
  behaviorClasses = classes;
  el("testReport").disabled = false;
  renderBehaviorGroups();
  if (typeof renderDefaultTrainingResults === "function") renderDefaultTrainingResults();
}
const format = (tSec) =>
  [Math.floor(tSec / 60), Math.floor(tSec % 60)]
    .map((n) => String(n).padStart(2, "0"))
    .join(":");
const element = (tag, text, cls) => {
  const node = document.createElement(tag);
  if (text !== undefined) node.textContent = text;
  if (cls) node.className = cls;
  return node;
};
let session = null,
  ready = false,
  weightsName = "",
  personWeightsName = "",
  defaultsApplied = false,
  online = false,
  tab = location.hash === "#huan-luyen" ? "trainTab" : "observe",
  points = [],
  students = [];
let frame = null,
  sampleId = null,
  generation = 0,
  playing = null,
  pending = false;
let fileURL = "",
  imageURL = "",
  cameraURL = "";
let noticeState = null;

const busy = () => session && ["starting", "running"].includes(session.phase);
const complete = () => session && ["done", "stopped"].includes(session.phase);
const endpoint = (path) => "/api/" + session.id + "/" + path;
const titleOf = (key) => {
  if (lang === "en" && Object.hasOwn(BEHAVIOR_EN, key)) return BEHAVIOR_EN[key];
  return behaviorClasses.find((c) => c.name === key)?.label || key;
};
function message(id, text) {
  el(id).textContent = text;
  el(id).hidden = !text;
}
function setNoticeKey(key, vars) {
  noticeState = key ? { key, vars } : null;
  message("notice", key ? t(key, vars) : "");
}
function setNoticeRaw(raw) {
  noticeState = raw ? { raw } : null;
  message("notice", raw ? trBackend(raw) : "");
}
function refreshNotice() {
  if (!noticeState) return;
  if (noticeState.key) message("notice", t(noticeState.key, noticeState.vars));
  else if (noticeState.raw) message("notice", trBackend(noticeState.raw));
}
async function api(path, options) {
  const res = await fetch(path, options);
  if (!res.ok) {
    let errMsg = t("err.server", { status: res.status });
    try {
      const data = await res.json();
      if (data?.error) errMsg = trBackend(data.error);
    } catch {
      // Phản hồi lỗi từ proxy/tunnel có thể rỗng hoặc không phải JSON.
    }
    throw new Error(errMsg);
  }
  return res;
}
function post(headers, body) {
  return {
    method: "POST",
    headers: { "X-Classroom-Request": "1", ...headers },
    body,
  };
}
function pause() {
  clearInterval(playing);
  playing = null;
  el("play").textContent = "▶";
  el("play").setAttribute("aria-label", t("obs.playAria"));
}
function controls() {
  el("workspace").hidden = !session;
  el("emptySource").hidden = !!session;
  el("name").textContent = formatSessionName(session?.name || "");
  el("state").textContent = session?.phase ? t("obs.phase." + session.phase) : "";
  el("stop").hidden = !busy();
  el("source").disabled = !!busy();
  el("review").disabled = !complete();
  el("title").textContent = tab === "observe" ? t("nav.observe") : t("nav.review");
  el("training").hidden = tab !== "trainTab";
  el("observation").hidden = tab === "trainTab";
  document.title = (tab === "trainTab" ? t("nav.training") : el("title").textContent) + " · " + t("brand");
  for (const id of ["observe", "review", "trainTab"]) {
    if (tab === id) el(id).setAttribute("aria-current", "page");
    else el(id).removeAttribute("aria-current");
  }
  el("report").hidden = tab !== "review";
  el("transport").hidden = !!session?.is_image;
  el("seek").disabled = points.length <= 1 || !!busy();
  el("play").disabled = !points.length || !!busy() || points.length === 1;
  el("play").setAttribute("aria-label", playing ? t("obs.pauseAria") : t("obs.playAria"));
  el("seek").max = points.at(-1)?.[1] || session?.total || 0;
  const end = busy() ? session.total : points.at(-1)?.[1];
  el("clock").textContent =
    format(frame?.time || 0) + (end != null ? " / " + format(end) : "");
  if (busy() && session.total)
    el("state").textContent +=
      " · " +
      Math.min(100, Math.round((100 * session.time) / session.total)) +
      "%";
}
function renderFrame() {
  const pic = el("frame");
  el("picture").style.minHeight = frame?.image ? "" : "240px";
  pic.hidden = !frame?.image;
  if (frame?.image) {
    if (pic.getAttribute("src") !== frame.image) pic.src = frame.image;
  }
  el("boxes").replaceChildren();
  for (const [id, key, x, y, right, bottom] of frame?.boxes || []) {
    const isDistracted = behaviorClasses.find((c) => c.name === key)?.group === "distracted";
    const box = element("div", undefined, isDistracted ? "box distracted" : "box");
    Object.assign(box.style, {
      left: x * 100 + "%",
      top: y * 100 + "%",
      width: (right - x) * 100 + "%",
      height: (bottom - y) * 100 + "%",
    });
    box.append(
      element(
        "span",
        (id == null ? "" : "#" + String(id).padStart(2, "0") + " · ") +
          titleOf(key),
      ),
    );
    el("boxes").append(box);
  }
  const frameCounts = frame?.counts || {};
  const total = Object.values(frameCounts).reduce((s, n) => s + n, 0);
  el("count").textContent = frame ? total : "—";
  const groupTotals = { focused: 0, distracted: 0 };
  for (const c of behaviorClasses) groupTotals[c.group] += frameCounts[c.name] || 0;
  const grouped = groupTotals.focused + groupTotals.distracted;
  let summary = "";
  if (frame && session?.has_focus_groups) {
    const ratio = grouped ? Math.round((100 * groupTotals.focused) / grouped) + "%" : "—";
    summary = t("obs.groupSummary", {
      focused: groupTotals.focused,
      distracted: groupTotals.distracted,
      ratio,
    });
  }
  message("groupSummary", summary);
  el("bars").replaceChildren();
  const activeKeys = new Set(
    session?.states?.length
      ? session.states
      : behaviorClasses.map((c) => c.name),
  );
  for (const key of Object.keys(frameCounts)) activeKeys.add(key);
  const groupOf = (key) => behaviorClasses.find((c) => c.name === key)?.group;
  const appendBar = (key, group) => {
    const n = frameCounts[key] || 0;
    const cls = ["barrow", n ? "" : "zero", group === "distracted" ? "distracted" : ""]
      .filter(Boolean)
      .join(" ");
    const row = element("div", undefined, cls),
      line = element("div");
    line.append(element("span", titleOf(key)), element("b", String(n)));
    const track = element("div", undefined, "track"),
      fill = element("i");
    fill.style.width = total ? (n * 100) / total + "%" : "0%";
    track.append(fill);
    row.append(line, track);
    el("bars").append(row);
  };
  const keys = Array.from(activeKeys);
  const hasBothGroups =
    keys.some((k) => groupOf(k) === "focused") &&
    keys.some((k) => groupOf(k) === "distracted");
  if (hasBothGroups) {
    for (const group of ["focused", "distracted"]) {
      const members = keys.filter((k) => groupOf(k) === group);
      if (!members.length) continue;
      el("bars").append(element("div", groupTitleOf(group), "bargroup"));
      for (const key of members) appendBar(key, group);
    }
    for (const key of keys.filter((k) => !groupOf(k))) appendBar(key);
  } else {
    for (const key of keys) appendBar(key, groupOf(key));
  }
  el("summaryNote").textContent = !frame
    ? t("obs.summaryWaiting")
    : total
      ? t("obs.summaryCounts")
      : t("obs.summaryEmpty");
  controls();
  el("seek").value = frame?.time || 0;
}
async function selectFrame(index) {
  const token = ++generation;
  const value = await (await api(endpoint("frame/" + index))).json();
  if (token !== generation) return;
  sampleId = index;
  frame = value;
  renderFrame();
  if (tab === "review") highlightChart();
}
function nearest(timeSec) {
  let lo = 0,
    hi = points.length - 1;
  while (lo < hi) {
    const mid = Math.floor((lo + hi + 1) / 2);
    if (points[mid][1] <= timeSec) lo = mid;
    else hi = mid - 1;
  }
  return points[lo];
}
async function seek(timeSec) {
  if (!points.length) return;
  const point = nearest(timeSec);
  if (point[0] !== sampleId) await selectFrame(point[0]);
}
el("seek").oninput = (e) => {
  pause();
  seek(Number(e.target.value)).catch(showError);
};
el("play").onclick = async () => {
  if (playing) return pause();
  if (!points.length) return;
  try {
    if (sampleId === points.at(-1)[0]) await selectFrame(points[0][0]);
    const from = frame.time,
      start = performance.now();
    el("play").textContent = "Ⅱ";
    el("play").setAttribute("aria-label", t("obs.pauseAria"));
    playing = setInterval(async () => {
      if (pending) return;
      pending = true;
      try {
        const cur = from + (performance.now() - start) / 1000;
        await seek(cur);
        if (cur >= points.at(-1)[1]) pause();
      } catch (e) {
        pause();
        showError(e);
      } finally {
        pending = false;
      }
    }, 125);
  } catch (e) {
    showError(e);
  }
};
el("labels").onchange = () => {
  el("boxes").hidden = !el("labels").checked;
};
el("expand").onclick = async () => {
  try {
    await el("stage").requestFullscreen();
  } catch {
    setNoticeKey("obs.fullscreenUnsupported");
  }
};
el("frame").onload = () => {
  el("picture").style.setProperty(
    "--ratio",
    el("frame").naturalWidth / el("frame").naturalHeight,
  );
};
const showError = (e) => setNoticeRaw(e.message);
function highlightChart() {
  let selected;
  for (const b of el("chart").children) {
    if (+b.dataset.time <= (frame?.time ?? 0)) selected = b;
    b.classList.remove("selected");
  }
  selected?.classList.add("selected");
}
function chart() {
  const key = el("metric").value,
    buckets = [],
    size = Math.max(1, Math.ceil(points.length / 80));
  for (let i = 0; i < points.length; i += size) {
    const group = points.slice(i, i + size);
    buckets.push(
      group.reduce((best, p) =>
        (p[2][key] || 0) > (best[2][key] || 0) ? p : best,
      ),
    );
  }
  const max = Math.max(1, ...buckets.map((p) => p[2][key] || 0));
  el("chart").replaceChildren();
  for (const [id, timeSec, counts] of buckets) {
    const b = element("button"),
      v = counts[key] || 0;
    b.title = t("review.chartBarTitle", { time: format(timeSec), n: v });
    b.setAttribute("aria-label", b.title);
    b.dataset.time = timeSec;
    const bar = element("i");
    bar.style.height = (100 * v) / max + "%";
    b.append(bar);
    b.onclick = () => {
      pause();
      selectFrame(id).catch(showError);
    };
    el("chart").append(b);
  }
  el("chartEnd").textContent = format(points.at(-1)?.[1] || 0);
  highlightChart();
}
function report() {
  const keys = new Set(session?.states || []);
  for (const p of points) Object.keys(p[2]).forEach((k) => keys.add(k));
  const select = el("metric");
  const old = select.value;
  select.replaceChildren();
  for (const k of keys) select.add(new Option(titleOf(k), k));
  if (keys.has(old)) select.value = old;
  select.disabled = !keys.size;
  chart();
  const wrap = el("students");
  wrap.replaceChildren();
  if (students.length) {
    const table = element("table"),
      head = table.createTHead().insertRow();
    [t("review.colId"), t("review.colVisible"), ...Array.from(keys, titleOf)].forEach((s) =>
      head.append(element("th", s)),
    );
    const body = table.createTBody();
    for (const row of students) {
      const tr = body.insertRow();
      [
        "#" + row.track_id,
        row.visible_s + " s",
        ...Array.from(keys, (k) => (row[k + "_s"] || 0) + " s"),
      ].forEach((s) => (tr.insertCell().textContent = s));
    }
    wrap.append(table);
  } else wrap.append(element("p", t("review.noTracks"), "muted"));
  el("framesCsv").href = endpoint("frames.csv");
  el("studentsCsv").href = endpoint("students.csv");
}
el("metric").onchange = chart;
el("trainTab").onclick = () => {
  pause();
  tab = "trainTab";
  controls();
};
el("observe").onclick = () => {
  tab = "observe";
  controls();
};
el("review").onclick = () => {
  tab = "review";
  report();
  controls();
};
async function finish() {
  const id = session.id;
  const data = await (await api(endpoint("review"))).json();
  if (session?.id !== id) return;
  points = data.points;
  students = data.students;
  if (points.length) await selectFrame(points.at(-1)[0]);
  if (tab === "review") report();
  controls();
}
async function sync() {
  const statusOptions =
    typeof AbortSignal !== "undefined" && typeof AbortSignal.timeout === "function"
      ? { signal: AbortSignal.timeout(10000) }
      : undefined;
  const data = await (await api("/api/status", statusOptions)).json();
  if (!online && noticeState?.key === "obs.noticeOffline") setNoticeKey("");
  online = true;
  ready = data.ready;
  weightsName = data.weights || "";
  personWeightsName = data.stage1_weights || "";
  el("inferPersonTracker").disabled = !personWeightsName;
  if (data.defaults && !defaultsApplied) {
    defaultsApplied = true;
    el("inferConf").value = String(data.defaults.conf);
    el("inferDistractedConf").value = String(data.defaults.distracted_conf ?? 0.2);
    const size = String(data.defaults.imgsz ?? 0);
    if (![...el("inferImgsz").options].some((o) => o.value === size)) {
      el("inferImgsz").add(new Option(size, size));
    }
    el("inferImgsz").value = size;
    el("inferTracker").value = data.defaults.tracker || "bytetrack.yaml";
    const tfps = String(data.defaults.target_fps ?? 8);
    if (![...el("inferTargetFps").options].some((o) => o.value === tfps)) {
      el("inferTargetFps").add(new Option(tfps + " FPS", tfps));
    }
    el("inferTargetFps").value = tfps;
    el("inferPersonTracker").checked = !!data.defaults.person_tracker && !!personWeightsName;
    el("inferAgnostic").checked = data.defaults.agnostic_nms !== false;
  }
  updateBehaviorClasses(data.classes);
  const next = data.session,
    changed = session?.id !== next?.id;
  const prior = session?.phase;
  if (changed) {
    pause();
    generation++;
    if (tab !== "trainTab") tab = "observe";
    points = [];
    frame = null;
    sampleId = null;
    students = [];
  }
  session = next;
  if (changed) {
    setNoticeKey("");
    renderFrame();
  }
  if (!session) return;
  if (
    complete() &&
    (changed ||
      prior !== session.phase ||
      (!points.length && session.frame !== null))
  ) {
    await finish();
    if (session.phase === "stopped") {
      setNoticeKey("obs.noticeStopped", { time: format(session.time) });
    } else if (session.is_image) {
      setNoticeKey("obs.noticeImageDone");
    } else {
      setNoticeKey("obs.noticeVideoDone");
    }
  } else if (busy() && session.frame !== null && sampleId !== session.frame)
    await selectFrame(session.frame);
  else if (session.phase === "error") setNoticeRaw(session.error);
  controls();
}
let pollFailures = 0;
async function poll() {
  try {
    await sync();
    pollFailures = 0;
  } catch {
    online = false;
    pollFailures = Math.min(pollFailures + 1, 4);
    setNoticeKey("obs.noticeOffline");
  }
  const delay = !online
    ? Math.min(5000, 1200 * pollFailures)
    : busy()
      ? 850
      : 2000;
  setTimeout(poll, delay);
}
const dialog = el("dialog");
function updateSource() {
  const kind = el("kind").value;
  el("imageRow").hidden = kind !== "image";
  el("fileRow").hidden = kind !== "file";
  el("urlRow").hidden = kind !== "rtsp";
  el("previewCam").hidden = kind === "file" || kind === "image";
  el("targetFpsRow").hidden = kind === "image";
  el("cameraImage").hidden = true;
  const infoParts = [];
  if (ready && weightsName) infoParts.push(t("dlg.weightBehavior", { name: weightsName }));
  if (personWeightsName) infoParts.push(t("dlg.weightStage1", { name: personWeightsName }));
  message("weightInfo", infoParts.join(" · "));
  el("weightNote").hidden = ready;
  el("start").disabled = !online || !ready;
  message("sourceError", "");
}
function inferenceHeaders() {
  const conf = Number(el("inferConf").value);
  const distractedConf = Number(el("inferDistractedConf").value);
  if (!Number.isFinite(conf) || conf < 0.05 || conf > 0.95) {
    throw new Error(t("dlg.errConf"));
  }
  if (!Number.isFinite(distractedConf) || distractedConf < 0.05 || distractedConf > 0.95) {
    throw new Error(t("dlg.errDistractedConf"));
  }
  return {
    "X-Conf": String(conf),
    "X-Distracted-Conf": String(distractedConf),
    "X-Imgsz": el("inferImgsz").value,
    "X-Tracker": el("inferTracker").value,
    "X-Target-Fps": el("inferTargetFps").value,
    "X-Person-Tracker": el("inferPersonTracker").checked && !el("inferPersonTracker").disabled ? "1" : "0",
    "X-Agnostic-Nms": el("inferAgnostic").checked ? "1" : "0",
  };
}
el("source").onclick = () => {
  updateSource();
  dialog.showModal();
};
el("kind").onchange = updateSource;
el("imageFile").onchange = () => {
  URL.revokeObjectURL(imageURL);
  const f = el("imageFile").files[0];
  imageURL = f ? URL.createObjectURL(f) : "";
  el("previewImage").hidden = !f;
  if (f) el("previewImage").src = imageURL;
  else el("previewImage").removeAttribute("src");
};
el("file").onchange = () => {
  URL.revokeObjectURL(fileURL);
  const f = el("file").files[0];
  fileURL = f ? URL.createObjectURL(f) : "";
  el("previewVideo").hidden = !f;
  if (f) el("previewVideo").src = fileURL;
  else el("previewVideo").removeAttribute("src");
};
el("previewVideo").onerror = () => message("sourceError", t("dlg.errVideoPreview"));
dialog.onclose = () => el("previewVideo").pause();
function headers() {
  const kind = el("kind").value,
    h = { "X-Source-Type": kind };
  if (kind === "image") {
    const f = el("imageFile").files[0];
    if (!f) throw new Error(t("dlg.errPickImage"));
    if (!f.size || f.size > 50 * 1024 ** 2) throw new Error(t("dlg.errImageSize"));
    h["X-File-Name"] = encodeURIComponent(f.name);
  } else if (kind === "file") {
    const f = el("file").files[0];
    if (!f) throw new Error(t("dlg.errPickVideo"));
    h["X-File-Name"] = encodeURIComponent(f.name);
  } else if (kind === "rtsp") {
    const url = el("url").value.trim();
    if (!/^rtsp:\/\//i.test(url)) throw new Error(t("dlg.errRtsp"));
    h["X-Source-Url"] = encodeURIComponent(url);
  }
  return h;
}
el("previewCam").onclick = async () => {
  const b = el("previewCam");
  b.disabled = true;
  message("sourceError", "");
  try {
    const res = await api("/api/preview", post(headers()));
    URL.revokeObjectURL(cameraURL);
    cameraURL = URL.createObjectURL(await res.blob());
    el("cameraImage").src = cameraURL;
    el("cameraImage").hidden = false;
  } catch (e) {
    message("sourceError", e.message);
  } finally {
    b.disabled = false;
  }
};
el("start").onclick = async () => {
  const b = el("start");
  b.disabled = true;
  b.textContent = t("dlg.starting");
  message("sourceError", "");
  try {
    const h = { ...headers(), ...inferenceHeaders() };
    const body =
      h["X-Source-Type"] === "image"
        ? el("imageFile").files[0]
        : h["X-Source-Type"] === "file"
          ? el("file").files[0]
          : undefined;
    await api("/api/start", post(h, body));
    setNoticeKey("");
    dialog.close();
    await sync();
  } catch (e) {
    message("sourceError", e.message);
  } finally {
    b.textContent = t("dlg.start");
    b.disabled = !ready;
  }
};
el("stop").onclick = async () => {
  el("stop").disabled = true;
  try {
    await api(endpoint("stop"), post({}));
    setNoticeKey("obs.noticeStopping");
  } catch (e) {
    showError(e);
  } finally {
    el("stop").disabled = false;
  }
};

function setLang(nextLang) {
  const normalized = nextLang === "en" ? "en" : "vi";
  if (normalized === lang) return;
  lang = normalized;
  try {
    localStorage.setItem("lang", lang);
  } catch {
    // Ignore storage errors in restricted browsing modes.
  }
  applyStaticI18n();
  refreshNotice();
  renderBehaviorGroups();
  renderFrame();
  if (tab === "review") report();
  if (dialog.open) updateSource();
  if (typeof window.onLangChangeTraining === "function") window.onLangChangeTraining();
  if (typeof window.onLangChangeCleaning === "function") window.onLangChangeCleaning();
}

el("langVi").onclick = () => setLang("vi");
el("langEn").onclick = () => setLang("en");

applyStaticI18n();
renderFrame();
poll();
