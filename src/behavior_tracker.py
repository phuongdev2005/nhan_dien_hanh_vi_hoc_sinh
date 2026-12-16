"""Làm mượt hành vi theo thời gian cho từng học sinh (theo track ID) và tổng hợp thời gian.

Ý tưởng:
- Mỗi học sinh có một ID từ bộ theo dõi (ByteTrack/BoT-SORT).
- Với mỗi ID, giữ N dự đoán gần nhất và bỏ phiếu có trọng số theo độ tin cậy.
  Nhờ vậy một frame nhiễu (ví dụ "quay đầu" xen giữa "đọc sách") không làm đổi trạng thái.
- Cộng dồn số giây ở mỗi trạng thái cho từng ID.
"""
from __future__ import annotations

from collections import Counter, defaultdict, deque
from dataclasses import dataclass, field


class BehaviorSmoother:
    """Bỏ phiếu đa số có trọng số theo confidence và độ mới trên cửa sổ thời gian (giây) hoặc N frame."""

    def __init__(
        self,
        window: int = 20,
        distracted: set[str] | None = None,
        distracted_boost: float = 1.6,
        window_sec: float | None = None,
    ):
        self.window = max(1, int(window))
        self.window_sec = float(window_sec) if window_sec is not None and window_sec > 0 else None
        self.distracted = distracted or set()
        self.distracted_boost = max(1.0, float(distracted_boost))
        self._hist: dict[int, deque] = defaultdict(
            lambda: deque() if self.window_sec is not None else deque(maxlen=self.window)
        )

    def update(self, tid: int, label: str, conf: float, timestamp: float | None = None) -> str:
        hist = self._hist[tid]
        hist.append((timestamp, label, float(conf)))
        if self.window_sec is not None and timestamp is not None:
            cutoff = timestamp - self.window_sec
            while len(hist) > 1 and hist[0][0] is not None and hist[0][0] < cutoff:
                hist.popleft()
        elif len(hist) > self.window:
            while len(hist) > self.window:
                hist.popleft()
        return self.state(tid)

    def state(self, tid: int) -> str:
        hist = self._hist[tid]
        n = len(hist)
        votes = Counter()
        use_time = self.window_sec is not None and n > 1 and hist[0][0] is not None and hist[-1][0] is not None
        t0 = hist[0][0] if use_time else 0.0
        span = (hist[-1][0] - t0) if use_time else 0.0
        for idx, (ts, label, conf) in enumerate(hist):
            # Khung mới hơn có trọng số cao hơn (0.5 -> 1.5) để phản ứng nhanh khi đổi hành vi.
            if use_time and span > 1e-6 and ts is not None:
                recency = 0.5 + ((ts - t0) / span)
            else:
                recency = 1.0 if n <= 1 else 0.5 + (idx / (n - 1))
            boost = self.distracted_boost if label in self.distracted else 1.0
            votes[label] += conf * recency * boost
        return votes.most_common(1)[0][0]


@dataclass
class StudentStats:
    first_frame: int
    last_frame: int
    seconds: Counter = field(default_factory=Counter)  # trạng thái -> số giây


class StudentLog:
    """Cộng dồn thời gian ở từng trạng thái cho mỗi học sinh (track ID)."""

    def __init__(self, fps: float, focused: set[str], distracted: set[str]):
        self.dt = 1.0 / fps
        self.focused = focused
        self.distracted = distracted
        self.students: dict[int, StudentStats] = {}

    def add(self, tid: int, frame_idx: int, state: str, duration: float | None = None) -> None:
        st = self.students.get(tid)
        if st is None:
            st = self.students[tid] = StudentStats(first_frame=frame_idx, last_frame=frame_idx)
        st.last_frame = frame_idx
        st.seconds[state] += self.dt if duration is None else duration

    def focus_ratio(self, st: StudentStats) -> float:
        f = sum(v for k, v in st.seconds.items() if k in self.focused)
        d = sum(v for k, v in st.seconds.items() if k in self.distracted)
        return f / (f + d) if (f + d) else 0.0

    def rows(self, fps: float, states: list[str]) -> list[dict]:
        out = []
        has_focus_groups = bool(self.focused.intersection(states) and self.distracted.intersection(states))
        for tid in sorted(self.students):
            st = self.students[tid]
            out.append({
                "track_id": tid,
                "first_time_s": round(st.first_frame / fps, 2),
                "last_time_s": round(st.last_frame / fps, 2),
                "visible_s": round(sum(st.seconds.values()), 2),
                "focus_ratio": round(self.focus_ratio(st), 3) if has_focus_groups else "",
                **{f"{s}_s": round(st.seconds.get(s, 0.0), 2) for s in states},
            })
        return out
