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
    """Bỏ phiếu đa số có trọng số theo confidence trên cửa sổ N frame gần nhất của mỗi ID."""

    def __init__(self, window: int):
        self.window = max(1, int(window))
        self._hist: dict[int, deque] = defaultdict(lambda: deque(maxlen=self.window))

    def update(self, tid: int, label: str, conf: float) -> str:
        self._hist[tid].append((label, float(conf)))
        return self.state(tid)

    def state(self, tid: int) -> str:
        votes = Counter()
        for label, conf in self._hist[tid]:
            votes[label] += conf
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
