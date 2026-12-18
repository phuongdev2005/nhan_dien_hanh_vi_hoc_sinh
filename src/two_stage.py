"""Cơ chế nhận diện 2 tầng: YOLO-Pose (bắt đủ học sinh + 17 khớp xương) kết hợp best.pt."""
from __future__ import annotations

from dataclasses import dataclass
import math
from pathlib import Path


# Chỉ số 17 điểm khớp COCO của YOLO-Pose
NOSE = 0
LEFT_EYE, RIGHT_EYE = 1, 2
LEFT_EAR, RIGHT_EAR = 3, 4
LEFT_SHOULDER, RIGHT_SHOULDER = 5, 6
LEFT_ELBOW, RIGHT_ELBOW = 7, 8
LEFT_WRIST, RIGHT_WRIST = 9, 10


def auto_device(preferred: str | None = None) -> str:
    """Tự chọn GPU phù hợp (CUDA -> Apple Silicon MPS -> CPU) nếu chưa chỉ định --device."""
    if preferred:
        return str(preferred)
    try:
        import torch
        if torch.cuda.is_available():
            return "0"
        mps = getattr(torch.backends, "mps", None)
        if mps is not None and mps.is_available():
            return "mps"
    except Exception:
        pass
    return "cpu"


def resolve_stage1_imgsz(
    effective_imgsz: int,
    user_imgsz: int | None,
    device: str,
    is_image: bool = False,
) -> int:
    """Chọn kích thước ảnh tầng 1 đủ lớn để bắt học sinh ngồi cuối lớp."""
    if user_imgsz:
        return effective_imgsz
    if is_image:
        return max(effective_imgsz, 1280)
    if device != "cpu":
        return max(effective_imgsz, 960)
    return max(effective_imgsz, 800)


def compute_stride(source_fps: float, target_fps: float) -> int:
    """Tính bước nhảy khung hình để đạt tốc độ phân tích target_fps (0 = xử lý mọi frame)."""
    if target_fps <= 0 or source_fps <= 0:
        return 1
    return max(1, round(source_fps / target_fps))


def resolve_pose_weights(root: Path) -> Path:
    """Ưu tiên trọng số YOLO-Pose cục bộ; nếu chưa có sẽ trả về đường dẫn yolo11n-pose.pt để Ultralytics tự tải."""
    for name in ("yolo11n-pose.pt", "yolo11s-pose.pt", "yolo11m-pose.pt"):
        candidate = root / name
        if candidate.is_file():
            return candidate
    return root / "yolo11n-pose.pt"


def resolve_person_weights(root: Path) -> Path | None:
    """Trọng số dự phòng phát hiện person (dùng khi không tải được bản pose hoặc chạy offline)."""
    for name in ("yolo11n.pt", "yolo11s.pt", "yolo11m.pt"):
        candidate = root / name
        if candidate.is_file():
            return candidate
    return None


def load_stage1_model(yolo_cls, pose_weights: Path | None, person_weights: Path | None = None):
    """Nạp mô hình tầng 1: ưu tiên YOLO-Pose (tự tải yolo11n-pose.pt nếu cần), dự phòng sang yolo11n.pt."""
    if pose_weights is not None:
        try:
            candidate = yolo_cls(str(pose_weights))
            if getattr(candidate, "task", None) == "pose" or candidate.names.get(0) == "person":
                return candidate, getattr(candidate, "task", None) == "pose"
        except Exception:
            pass
    if person_weights is not None and Path(person_weights).is_file():
        candidate = yolo_cls(str(person_weights))
        if candidate.names.get(0) == "person":
            return candidate, getattr(candidate, "task", None) == "pose"
    return None, False


def extract_keypoints(res) -> list[list[tuple[float, float, float]] | None] | None:
    """Trích 17 khớp xương dạng [(x_norm, y_norm, conf), ...] cho từng người từ kết quả YOLO-Pose."""
    kpts = getattr(res, "keypoints", None)
    if kpts is None or getattr(kpts, "xyn", None) is None or len(kpts.xyn) == 0:
        return None
    xyn_list = kpts.xyn.tolist()
    conf_tensor = getattr(kpts, "conf", None)
    conf_list = conf_tensor.tolist() if conf_tensor is not None else None
    out: list[list[tuple[float, float, float]] | None] = []
    for i, coords in enumerate(xyn_list):
        confs = conf_list[i] if conf_list is not None else None
        pts = []
        for j, (x, y) in enumerate(coords):
            c = float(confs[j]) if confs is not None else (1.0 if (x > 0 or y > 0) else 0.0)
            pts.append((float(x), float(y), c))
        out.append(pts)
    return out


def _box_area(box: tuple[float, float, float, float]) -> float:
    return max(0.0, box[2] - box[0]) * max(0.0, box[3] - box[1])


def _intersection(a: tuple[float, float, float, float], b: tuple[float, float, float, float]) -> float:
    w = max(0.0, min(a[2], b[2]) - max(a[0], b[0]))
    h = max(0.0, min(a[3], b[3]) - max(a[1], b[1]))
    return w * h


def box_iou(a: tuple[float, float, float, float], b: tuple[float, float, float, float]) -> float:
    inter = _intersection(a, b)
    if inter <= 0.0:
        return 0.0
    union = _box_area(a) + _box_area(b) - inter
    return inter / union if union > 0.0 else 0.0


def filter_behavior_boxes(
    behavior_boxes: list[tuple[str, float, float, float, float, float]],
    distracted: set[str],
    focused_conf: float,
    distracted_conf: float,
) -> list[tuple[str, float, float, float, float, float]]:
    """Lọc khung hành vi theo ngưỡng riêng cho nhóm tập trung và mất tập trung."""
    kept = []
    for item in behavior_boxes:
        state, conf = item[0], item[1]
        thresh = distracted_conf if state in distracted else focused_conf
        if conf >= thresh:
            kept.append(item)
    return kept


def _head_center(kpts) -> tuple[float, float] | None:
    if not kpts:
        return None
    pts = [(x, y) for x, y, c in kpts[:5] if c >= 0.25 and (x > 0.0 or y > 0.0)]
    if not pts:
        return None
    return sum(p[0] for p in pts) / len(pts), sum(p[1] for p in pts) / len(pts)


def dedupe_persons(
    persons: list[tuple[int | None, float, float, float, float, float]],
    keypoints_list: list[list[tuple[float, float, float]] | None] | None = None,
    iou_thresh: float = 0.65,
    contain_thresh: float = 0.80,
) -> tuple[
    list[tuple[int | None, float, float, float, float, float]],
    list[list[tuple[float, float, float]] | None] | None,
]:
    """Loại khung person trùng lặp (vd khung nửa thân lồng trong khung cả thân của cùng một học sinh)."""
    if len(persons) <= 1:
        return persons, keypoints_list
    order = sorted(range(len(persons)), key=lambda i: persons[i][1], reverse=True)
    kept_idxs: list[int] = []
    heads = [
        _head_center(keypoints_list[i]) if keypoints_list and i < len(keypoints_list) else None
        for i in range(len(persons))
    ]
    for idx in order:
        cbox = persons[idx][2:6]
        carea = _box_area(cbox)
        if carea <= 0.0:
            continue
        duplicate = False
        for k in kept_idxs:
            kbox = persons[k][2:6]
            if box_iou(cbox, kbox) >= iou_thresh:
                duplicate = True
                break
            inter = _intersection(cbox, kbox)
            min_area = min(carea, _box_area(kbox))
            if min_area > 0.0 and (inter / min_area) >= contain_thresh:
                max_w = max(cbox[2] - cbox[0], kbox[2] - kbox[0], 1e-4)
                max_h = max(cbox[3] - cbox[1], kbox[3] - kbox[1], 1e-4)
                same_top = abs(cbox[1] - kbox[1]) <= 0.10 * max_h
                same_head = (
                    heads[idx] is not None
                    and heads[k] is not None
                    and math.hypot(heads[idx][0] - heads[k][0], heads[idx][1] - heads[k][1]) <= 0.35 * max_w
                )
                if same_top or same_head:
                    duplicate = True
                    break
        if not duplicate:
            kept_idxs.append(idx)
    kept_idxs.sort()
    out_persons = [persons[i] for i in kept_idxs]
    out_kpts = [keypoints_list[i] for i in kept_idxs] if keypoints_list is not None else None
    return out_persons, out_kpts


def dedupe_prioritize_distracted(
    boxes: list[tuple[int | None, str, float, float, float, float, float]],
    distracted: set[str],
    iou_thresh: float = 0.55,
) -> list[tuple[int | None, str, float, float, float, float, float]]:
    """Gộp khung trùng nhau trên cùng học sinh (chế độ 1 tầng), ưu tiên giữ hành vi mất tập trung."""
    ordered = sorted(
        boxes,
        key=lambda b: (1 if b[1] in distracted else 0, b[2]),
        reverse=True,
    )
    kept: list[tuple[int | None, str, float, float, float, float, float]] = []
    for cand in ordered:
        cbox = cand[3:7]
        if any(box_iou(cbox, k[3:7]) >= iou_thresh for k in kept):
            continue
        kept.append(cand)
    return kept


@dataclass
class PoseSignal:
    """Kết quả phân tích tư thế hình học cho một học sinh trong một frame."""
    state: str | None = None
    conf: float = 0.0
    yaw_dir: int = 0          # -1: quay trái, 0: thẳng, +1: quay phải (theo ảnh)
    head_down: bool = False   # đầu đang cúi xuống bàn
    head_up: bool = False     # đầu đang ngẩng rõ phía trước
    arm_raised: bool = False  # tay giơ cao thật sự (vượt đầu)
    wrists_low: bool = False  # cả 2 cổ tay chắc chắn thấp hơn đầu/vai (loại nhầm chống trán thành giơ tay)
    head_xy: tuple[float, float] | None = None


@dataclass
class _TrackPoseMemory:
    prev_head: tuple[float, float] | None = None
    prev_wrists: tuple[tuple[float, float] | None, tuple[float, float] | None] = (None, None)
    still_down_s: float = 0.0
    wrist_activity: float = 0.0
    last_seen_s: float = 0.0


class PoseBehaviorAnalyzer:
    """Suy luận tư thế từ 17 khớp xương COCO + theo dõi thời gian bất động theo từng track_id."""

    def __init__(self, sleep_still_sec: float = 4.5):
        self.sleep_still_sec = max(1.0, float(sleep_still_sec))
        self._mem: dict[int, _TrackPoseMemory] = {}

    def _pt(self, kpts, idx: int, min_c: float = 0.30) -> tuple[float, float] | None:
        if not kpts or idx >= len(kpts):
            return None
        x, y, c = kpts[idx]
        if c < min_c or (x == 0.0 and y == 0.0):
            return None
        return float(x), float(y)

    def _conf(self, kpts, idx: int) -> float:
        if not kpts or idx >= len(kpts):
            return 0.0
        return float(kpts[idx][2])

    def analyze_frame(
        self,
        persons: list[tuple[int | None, float, float, float, float, float]],
        keypoints_list: list[list[tuple[float, float, float]] | None] | None,
        dt: float,
        now_s: float,
    ) -> list[PoseSignal | None]:
        """Phân tích tư thế cho toàn bộ học sinh trong 1 frame, gồm cả tương tác nói chuyện cặp đôi."""
        if not keypoints_list:
            return [None] * len(persons)

        signals: list[PoseSignal | None] = []
        for idx, person in enumerate(persons):
            kpts = keypoints_list[idx] if idx < len(keypoints_list) else None
            signals.append(self._analyze_one(person, kpts, dt, now_s))

        # Kiểm tra tương tác nói chuyện (talking): 2 học sinh ngồi cạnh nhau hướng đầu về nhau.
        n = len(persons)
        for i in range(n):
            si = signals[i]
            if si is None or si.arm_raised or si.state == "sleeping":
                continue
            _, _, x1i, y1i, x2i, y2i = persons[i]
            cxi, cyi = (x1i + x2i) * 0.5, (y1i + y2i) * 0.5
            bwi, bhi = max(x2i - x1i, 1e-4), max(y2i - y1i, 1e-4)
            for j in range(i + 1, n):
                sj = signals[j]
                if sj is None or sj.arm_raised or sj.state == "sleeping":
                    continue
                _, _, x1j, y1j, x2j, y2j = persons[j]
                cxj, cyj = (x1j + x2j) * 0.5, (y1j + y2j) * 0.5
                bwj, bhj = max(x2j - x1j, 1e-4), max(y2j - y1j, 1e-4)

                max_bw = max(bwi, bwj)
                max_bh = max(bhi, bhj)
                if abs(cyi - cyj) > 0.45 * max_bh:
                    continue
                horiz = abs(cxj - cxi)
                if horiz > 1.35 * max_bw:
                    continue

                left_s, right_s = (si, sj) if cxi <= cxj else (sj, si)
                mutual_turn = (left_s.yaw_dir == 1 and right_s.yaw_dir == -1)
                close_heads = False
                if left_s.head_xy and right_s.head_xy:
                    hd = math.hypot(
                        left_s.head_xy[0] - right_s.head_xy[0],
                        left_s.head_xy[1] - right_s.head_xy[1],
                    )
                    close_heads = hd <= 0.78 * max_bw and (left_s.yaw_dir == 1 or right_s.yaw_dir == -1)
                if mutual_turn or close_heads:
                    left_s.state = "talking"
                    left_s.conf = max(left_s.conf, 0.58)
                    right_s.state = "talking"
                    right_s.conf = max(right_s.conf, 0.58)

        # Dọn bộ nhớ các track cũ quá 30 giây để tránh phình RAM ở video dài.
        if len(self._mem) > 200:
            stale = [tid for tid, m in self._mem.items() if now_s - m.last_seen_s > 30.0]
            for tid in stale:
                del self._mem[tid]

        return signals

    def _analyze_one(
        self,
        person: tuple[int | None, float, float, float, float, float],
        kpts: list[tuple[float, float, float]] | None,
        dt: float,
        now_s: float,
    ) -> PoseSignal | None:
        if not kpts or len(kpts) < 11:
            return None
        tid, _, px1, py1, px2, py2 = person
        bw = max(px2 - px1, 1e-4)

        ls = self._pt(kpts, LEFT_SHOULDER, 0.30)
        rs = self._pt(kpts, RIGHT_SHOULDER, 0.30)
        if ls and rs:
            sh_cx = (ls[0] + rs[0]) * 0.5
            sh_cy = (ls[1] + rs[1]) * 0.5
            sw = max(math.hypot(ls[0] - rs[0], ls[1] - rs[1]), bw * 0.25)
        elif ls or rs:
            sh = ls or rs
            sh_cx = (px1 + px2) * 0.5
            sh_cy = sh[1]
            sw = bw * 0.5
        else:
            return None

        nose = self._pt(kpts, NOSE, 0.28)
        le = self._pt(kpts, LEFT_EYE, 0.28)
        re = self._pt(kpts, RIGHT_EYE, 0.28)
        lear = self._pt(kpts, LEFT_EAR, 0.28)
        rear = self._pt(kpts, RIGHT_EAR, 0.28)
        head_pts = [p for p in (nose, le, re, lear, rear) if p is not None]
        if not head_pts:
            return None

        head_cx = sum(p[0] for p in head_pts) / len(head_pts)
        head_cy = nose[1] if nose else (sum(p[1] for p in head_pts) / len(head_pts))
        sig = PoseSignal(head_xy=(head_cx, head_cy))

        lw = self._pt(kpts, LEFT_WRIST, 0.35)
        rw = self._pt(kpts, RIGHT_WRIST, 0.35)
        lelb = self._pt(kpts, LEFT_ELBOW, 0.28)
        relb = self._pt(kpts, RIGHT_ELBOW, 0.28)

        # 1. Kiểm tra giơ tay thật (cổ tay cao vượt đầu & trên khuỷu tay; loại bỏ chống trán/gãi đầu).
        for wrist, elbow in ((lw, lelb), (rw, relb)):
            if wrist is None:
                continue
            above_shoulder = wrist[1] < sh_cy - 0.35 * sw
            above_head = wrist[1] < head_cy - 0.08 * sw
            above_elbow = (elbow is None) or (wrist[1] < elbow[1] - 0.12 * sw and elbow[1] < sh_cy + 0.18 * sw)
            if above_shoulder and above_head and above_elbow:
                sig.arm_raised = True
                break

        visible_wrists = [w for w in (lw, rw) if w is not None]
        if visible_wrists and all(w[1] >= head_cy + 0.02 * sw and w[1] >= sh_cy - 0.25 * sw for w in visible_wrists):
            sig.wrists_low = True

        # 2. Tư thế đầu: ngẩng thẳng vs cúi xuống bàn.
        head_rel_y = (head_cy - sh_cy) / sw  # âm nhiều = đầu cao ngẩng; gần 0 hoặc dương = đầu cúi thấp
        sig.head_up = head_rel_y <= -0.24
        sig.head_down = head_rel_y >= -0.16

        # 3. Phát hiện quay đầu (yaw) theo độ lệch mũi so với trục vai + bất đối xứng tai.
        yaw_dir = 0
        if nose is not None:
            dx = (nose[0] - sh_cx) / sw
            lear_c = self._conf(kpts, LEFT_EAR)
            rear_c = self._conf(kpts, RIGHT_EAR)
            one_ear_only = (lear_c >= 0.42 and rear_c < 0.15) or (rear_c >= 0.42 and lear_c < 0.15)
            thresh = 0.32 if not sig.head_down else 0.40
            if abs(dx) >= thresh or (one_ear_only and abs(dx) >= 0.22):
                yaw_dir = 1 if dx > 0 else -1
        elif ls and rs and not sig.head_down:
            # Hai vai rõ, đầu vẫn ở vị trí cao nhưng mũi & 2 mắt biến mất -> quay hẳn ra sau.
            eye_max = max(self._conf(kpts, LEFT_EYE), self._conf(kpts, RIGHT_EYE))
            if self._conf(kpts, NOSE) < 0.15 and eye_max < 0.15 and head_rel_y < -0.18:
                yaw_dir = 1 if head_cx >= sh_cx else -1
        sig.yaw_dir = yaw_dir

        # 4. Cập nhật bộ nhớ thời gian cho track_id (phát hiện ngủ gật bất động & viết bài).
        deep_down = head_rel_y >= 0.02
        writing_active = False
        if tid is not None:
            mem = self._mem.setdefault(tid, _TrackPoseMemory())
            head_move = 0.0
            if mem.prev_head is not None:
                head_move = math.hypot(head_cx - mem.prev_head[0], head_cy - mem.prev_head[1]) / sw
            wrist_move = 0.0
            for cur_w, prev_w in zip((lw, rw), mem.prev_wrists):
                if cur_w is not None and prev_w is not None:
                    wrist_move = max(wrist_move, math.hypot(cur_w[0] - prev_w[0], cur_w[1] - prev_w[1]) / sw)
            mem.wrist_activity = 0.75 * mem.wrist_activity + 0.25 * wrist_move
            writing_active = mem.wrist_activity >= 0.018

            if deep_down and head_move < 0.035 and not writing_active:
                mem.still_down_s += max(0.0, dt)
            else:
                mem.still_down_s = max(0.0, mem.still_down_s - 2.0 * max(0.0, dt))

            mem.prev_head = (head_cx, head_cy)
            mem.prev_wrists = (lw, rw)
            mem.last_seen_s = now_s
            is_sleeping = mem.still_down_s >= self.sleep_still_sec
        else:
            is_sleeping = False

        # 5. Tổng hợp nhãn gợi ý từ tư thế khớp xương.
        if sig.arm_raised:
            sig.state, sig.conf = "raising_hand", 0.65
        elif is_sleeping:
            sig.state, sig.conf = "sleeping", 0.60
        elif yaw_dir != 0:
            sig.state, sig.conf = "turning_head", 0.52
        elif sig.head_down:
            sig.state = "writing" if writing_active else "reading"
            sig.conf = 0.30
        elif sig.head_up:
            sig.state, sig.conf = "looking_front", 0.28

        return sig


def match_behaviors_to_persons(
    persons: list[tuple[int | None, float, float, float, float, float]],
    behaviors: list[tuple[str, float, float, float, float, float]],
    distracted: set[str],
    pose_signals: list[PoseSignal | None] | None = None,
    allowed_states: set[str] | None = None,
    fallback_state: str | None = "looking_front",
    fallback_weight: float = 0.22,
    include_unmatched_conf: float | None = None,
) -> list[tuple[int | None, str, float, float, float, float, float]]:
    """Gán khung hành vi từ best.pt vào từng học sinh (tầng 1) và kết hợp luật tư thế YOLO-Pose."""
    assigned: list[list[tuple[str, float, float]]] = [[] for _ in persons]
    matched_behavior_idxs: set[int] = set()

    # 1. Mỗi khung hành vi best.pt chỉ gán cho 1 học sinh khớp nhất để tránh lem sang bạn ngồi cạnh.
    for b_idx, (state, b_conf, bx1, by1, bx2, by2) in enumerate(behaviors):
        bbox = (bx1, by1, bx2, by2)
        b_area = _box_area(bbox)
        if b_area <= 0.0:
            continue
        bcx, bcy = (bx1 + bx2) * 0.5, (by1 + by2) * 0.5

        best_p = -1
        best_score = 0.0
        for p_idx, (_, _, px1, py1, px2, py2) in enumerate(persons):
            pbox = (px1, py1, px2, py2)
            inter = _intersection(pbox, bbox)
            if inter <= 0.0:
                continue
            p_area = _box_area(pbox)
            iou = inter / (p_area + b_area - inter) if (p_area + b_area - inter) > 0.0 else 0.0
            overlap_b = inter / b_area
            overlap_p = inter / p_area if p_area > 0.0 else 0.0
            pad_x = (px2 - px1) * 0.08
            pad_y = (py2 - py1) * 0.08
            center_inside = (px1 - pad_x <= bcx <= px2 + pad_x) and (py1 - pad_y <= bcy <= py2 + pad_y)

            min_overlap_p = 0.03 if state == "using_phone" else 0.12
            if not (iou >= 0.20 or (center_inside and overlap_b >= 0.45 and overlap_p >= min_overlap_p)):
                continue
            score = max(iou, 0.75 * overlap_b) + (0.1 if center_inside else 0.0)
            if score > best_score:
                best_score = score
                best_p = p_idx

        if best_p >= 0:
            assigned[best_p].append((state, b_conf, best_score))
            matched_behavior_idxs.add(b_idx)

    # 2. Hợp nhất dự đoán best.pt + kiểm chứng & bổ sung bằng khớp xương YOLO-Pose.
    results: list[tuple[int | None, str, float, float, float, float, float]] = []
    for p_idx, (tid, _, px1, py1, px2, py2) in enumerate(persons):
        sig = pose_signals[p_idx] if pose_signals and p_idx < len(pose_signals) else None
        cands = assigned[p_idx]

        # Loại bỏ các lỗi dự đoán rõ ràng trái ngược tư thế khớp xương.
        if sig is not None and cands:
            filtered = []
            for st, bc, sc in cands:
                if st == "raising_hand" and sig.wrists_low and not sig.arm_raised and bc < 0.78:
                    continue
                if st == "sleeping" and sig.head_up and bc < 0.75:
                    continue
                filtered.append((st, bc, sc))
            cands = filtered

        pose_state = sig.state if (sig and sig.state and (allowed_states is None or sig.state in allowed_states)) else None
        dist_cands = [c for c in cands if c[0] in distracted]

        if dist_cands:
            chosen_state, chosen_conf, _ = max(dist_cands, key=lambda c: c[1] * (0.6 + 0.4 * c[2]))
            # Nếu best.pt chỉ bắt được turning_head nhưng Pose xác nhận 2 bạn đang nói chuyện -> nâng lên talking.
            if chosen_state == "turning_head" and pose_state == "talking":
                chosen_state, chosen_conf = "talking", max(chosen_conf, sig.conf)
            results.append((tid, chosen_state, chosen_conf, px1, py1, px2, py2))
        elif pose_state in distracted:
            results.append((tid, pose_state, sig.conf, px1, py1, px2, py2))
        elif pose_state == "raising_hand":
            results.append((tid, "raising_hand", sig.conf, px1, py1, px2, py2))
        elif cands:
            chosen_state, chosen_conf, _ = max(cands, key=lambda c: c[1] * (0.6 + 0.4 * c[2]))
            results.append((tid, chosen_state, chosen_conf, px1, py1, px2, py2))
        elif pose_state is not None:
            results.append((tid, pose_state, sig.conf, px1, py1, px2, py2))
        elif fallback_state is not None:
            results.append((tid, fallback_state, fallback_weight, px1, py1, px2, py2))

    # 3. Giữ khung hành vi rất rõ từ best.pt nếu tầng 1 bị che khuất bỏ sót.
    if include_unmatched_conf is not None:
        unmatched = [
            (None, state, b_conf, bx1, by1, bx2, by2)
            for b_idx, (state, b_conf, bx1, by1, bx2, by2) in enumerate(behaviors)
            if b_idx not in matched_behavior_idxs and b_conf >= include_unmatched_conf
        ]
        if unmatched:
            results.extend(dedupe_prioritize_distracted(unmatched, distracted))

    return results
