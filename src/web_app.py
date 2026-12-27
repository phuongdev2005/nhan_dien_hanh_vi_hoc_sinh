"""Giao diện quan sát lớp, chỉ phục vụ trên máy chạy mô hình."""
from __future__ import annotations

import argparse
import json
import math
import mimetypes
import re
import tempfile
import threading
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from urllib.parse import unquote, urlsplit

import yaml

from observation import ModelCache, Observation, VALID_TRACKERS, cleanup_sessions, jpeg, open_capture
from behavior_config import ROOT, behavior_catalog
from predict import IMAGE_EXTS
from training import DatasetScan
from two_stage import auto_device, resolve_person_weights, resolve_pose_weights

STATIC = ROOT / "web"
LIMIT = 2 * 1024**3
IMAGE_LIMIT = 50 * 1024**2
TUNNEL_HOST_RE = re.compile(
    r"^[a-z0-9](?:[a-z0-9-]*[a-z0-9])?(?:\.[a-z0-9](?:[a-z0-9-]*[a-z0-9])?)*\."
    r"(?:devtunnels\.ms|ngrok-free\.app|ngrok\.io|trycloudflare\.com)$"
)


def _normalize_host(raw: str | None) -> str:
    if not raw:
        return ""
    return raw.split(",", 1)[0].strip().lower()


def _strip_port(host: str) -> str:
    if host.startswith("["):
        return host.split("]", 1)[0] + "]"
    return host.rsplit(":", 1)[0] if ":" in host else host


def _is_tunnel_host(host: str) -> bool:
    return bool(TUNNEL_HOST_RE.fullmatch(_strip_port(host)))


class ClassroomHTTPServer(ThreadingHTTPServer):
    daemon_threads = True
    allow_reuse_address = True


TRAINING_PLOTS = (
    ("results.png", "Biểu đồ quá trình huấn luyện"),
    ("confusion_matrix_normalized.png", "Ma trận nhầm lẫn chuẩn hóa"),
)


def resolve_default_weights(root: Path = ROOT) -> Path:
    """Ưu tiên runs/behavior/weights/best.pt, rồi best.pt mới nhất trong runs/, cuối cùng là best.pt ở gốc."""
    preferred = root / "runs/behavior/weights/best.pt"
    if preferred.is_file():
        return preferred
    candidates = [p for p in root.glob("runs/*/weights/best.pt") if p.is_file()]
    if candidates:
        return max(candidates, key=lambda p: p.stat().st_mtime)
    root_best = root / "best.pt"
    if root_best.is_file():
        return root_best
    return preferred


def display_weights(path: Path, root: Path = ROOT) -> str:
    try:
        return path.resolve().relative_to(root.resolve()).as_posix()
    except ValueError:
        return path.name


def training_artifact_dirs(weights: Path, root: Path = ROOT) -> list[Path]:
    """Các thư mục ưu tiên chứa báo cáo huấn luyện tương ứng với trọng số đang dùng."""
    dirs = []
    if weights.parent.name == "weights":
        dirs.append(weights.parent.parent)
    dirs.append(weights.parent)
    dirs.append(root / "runs/behavior")
    dirs.append(root)
    unique = []
    for folder in dirs:
        resolved = folder.resolve()
        if resolved.is_dir() and resolved not in unique:
            unique.append(resolved)
    return unique


def find_training_file(weights: Path, relative_candidates: tuple[str, ...], root: Path = ROOT) -> Path | None:
    for folder in training_artifact_dirs(weights, root):
        for rel in relative_candidates:
            candidate = folder / rel
            if candidate.is_file():
                return candidate
    return None


def training_results_payload(weights: Path, root: Path = ROOT) -> dict:
    """Đọc sẵn results.csv, per_class.csv và danh sách biểu đồ huấn luyện hiện có cho giao diện demo."""
    results_file = find_training_file(weights, ("results.csv",), root)
    per_class_file = find_training_file(weights, ("test/per_class.csv", "per_class.csv"), root)
    plots = []
    for filename, label in TRAINING_PLOTS:
        plot_file = find_training_file(weights, (filename,), root)
        if plot_file is not None:
            plots.append({
                "name": filename,
                "label": label,
                "path": display_weights(plot_file, root),
                "url": f"/api/training/artifact/{filename}",
            })
    return {
        "weights": display_weights(weights, root) if weights.is_file() else "",
        "results_csv": results_file.read_text(encoding="utf-8-sig") if results_file else None,
        "results_csv_path": display_weights(results_file, root) if results_file else "",
        "per_class_csv": per_class_file.read_text(encoding="utf-8-sig") if per_class_file else None,
        "per_class_csv_path": display_weights(per_class_file, root) if per_class_file else "",
        "plots": plots,
    }


class Handler(BaseHTTPRequestHandler):
    protocol_version = "HTTP/1.1"
    timeout = 60

    def send(self, data=b"", mime="application/json", status=200, attachment=None, head_only=False):
        if status == 204:
            body = b""
        elif mime == "application/json":
            body = json.dumps(data, ensure_ascii=False).encode()
        else:
            body = data
        try:
            self.send_response(status)
            if status != 204:
                self.send_header("Content-Type", mime)
            self.send_header("Content-Length", str(len(body)))
            self.send_header("Cache-Control", "no-store")
            self.send_header("X-Content-Type-Options", "nosniff")
            self.send_header("Referrer-Policy", "no-referrer")
            if attachment:
                self.send_header("Content-Disposition", f'attachment; filename="{attachment}"')
            self.end_headers()
            if not head_only and body:
                self.wfile.write(body)
        except (BrokenPipeError, ConnectionResetError):
            pass

    def _host_allowed(self, host: str) -> bool:
        if not host:
            return False
        port = self.server.server_port
        if host in {f"localhost:{port}", f"127.0.0.1:{port}", f"[::1]:{port}", "localhost", "127.0.0.1", "[::1]"}:
            return True
        if host in self.server.allowed_hosts or _strip_port(host) in self.server.allowed_hosts:
            return True
        if self.server.allow_tunnels and _is_tunnel_host(host):
            return True
        return False

    def allowed(self, mutation=False):
        host = _normalize_host(self.headers.get("Host"))
        fwd_host = _normalize_host(
            self.headers.get("X-Forwarded-Host") or self.headers.get("X-Original-Host")
        )
        valid = self._host_allowed(host)
        if fwd_host:
            valid &= self._host_allowed(fwd_host)
        if mutation:
            valid &= self.headers.get("X-Classroom-Request") == "1"
            origin = (self.headers.get("Origin") or "").strip()
            if origin:
                parsed = urlsplit(origin)
                origin_host = parsed.netloc.lower()
                allowed_origins = {host}
                if fwd_host:
                    allowed_origins.add(fwd_host)
                origin_ok = parsed.scheme in {"http", "https"} and (
                    origin_host in allowed_origins
                    or origin_host in self.server.allowed_hosts
                    or _strip_port(origin_host) in self.server.allowed_hosts
                    or (self.server.allow_tunnels and _is_tunnel_host(origin_host))
                )
                valid &= origin_ok
        if not valid:
            self.send({"error": "Yêu cầu không hợp lệ."}, status=403)
        return valid

    def do_HEAD(self):
        self._handle_get(head_only=True)

    def do_GET(self):
        self._handle_get(head_only=False)

    def _handle_get(self, head_only=False):
        if not self.allowed():
            return
        path = urlsplit(self.path).path
        if path == "/favicon.ico":
            return self.send(status=204, head_only=head_only)
        if path in {"/", "/app.js", "/training.js", "/cleaning.js", "/style.css"}:
            file = STATIC / ("index.html" if path == "/" else path[1:])
            if not file.is_file():
                return self.send({"error": "Không tìm thấy tệp."}, status=404, head_only=head_only)
            return self.send(
                file.read_bytes(),
                mimetypes.guess_type(file.name)[0] or "text/plain",
                head_only=head_only,
            )
        if path == "/api/training/results":
            try:
                return self.send(training_results_payload(self.server.weights), head_only=head_only)
            except (OSError, UnicodeDecodeError) as exc:
                return self.send({"error": f"Không thể đọc báo cáo huấn luyện. {exc}"}, status=500, head_only=head_only)
        if path.startswith("/api/training/artifact/"):
            name = path.removeprefix("/api/training/artifact/")
            allowed_plots = {filename for filename, _ in TRAINING_PLOTS}
            if name in allowed_plots:
                plot_file = find_training_file(self.server.weights, (name,))
                if plot_file is not None:
                    return self.send(plot_file.read_bytes(), "image/png", head_only=head_only)
            return self.send({"error": "Không tìm thấy biểu đồ huấn luyện."}, status=404, head_only=head_only)
        with self.server.lock:
            session = self.server.current
            session_status = session.status if session else None
        if path == "/api/status":
            weights_ready = self.server.weights.is_file()
            return self.send({
                "session": session_status,
                "classes": self.server.classes,
                "labels": self.server.labels,
                "ready": weights_ready,
                "weights": display_weights(self.server.weights) if weights_ready else "",
                "stage1_weights": display_weights(self.server.pose_weights) if self.server.pose_weights else (
                    display_weights(self.server.person_weights) if self.server.person_weights else ""
                ),
                "defaults": self.server.defaults,
            }, head_only=head_only)
        if session and path.startswith("/api/" + session.id + "/"):
            part = path.rsplit("/", 1)[-1]
            try:
                if "/frame/" in path and part.isdecimal():
                    return self.send(session.sample(int(part)), head_only=head_only)
                if session.status["phase"] in {"done", "stopped"}:
                    if part == "review":
                        return self.send(session.review(), head_only=head_only)
                    if part in {"frames.csv", "students.csv"}:
                        return self.send(
                            (session.folder / part).read_bytes(),
                            "text/csv; charset=utf-8",
                            attachment=part,
                            head_only=head_only,
                        )
            except ValueError as exc:
                return self.send({"error": str(exc)}, status=404, head_only=head_only)
        self.send({"error": "Không tìm thấy kết quả."}, status=404, head_only=head_only)

    def header_int(self, name, default=0):
        raw = self.headers.get(name)
        if raw is None or raw == "":
            return default
        try:
            return int(raw)
        except ValueError:
            raise ValueError(f"Tham số {name} không hợp lệ.") from None

    def _parse_conf(self, header_name, fallback, label):
        raw = self.headers.get(header_name)
        if not raw:
            return fallback
        try:
            value = float(raw)
        except ValueError:
            raise ValueError(f"{label} không hợp lệ.") from None
        if not math.isfinite(value) or not 0.05 <= value <= 0.95:
            raise ValueError(f"{label} phải từ 0,05 đến 0,95.")
        return round(value, 3)

    def _parse_bool(self, header_name, fallback, label):
        raw = self.headers.get(header_name)
        if raw is None or raw == "":
            return fallback
        low = raw.lower()
        if low in {"1", "true"}:
            return True
        if low in {"0", "false"}:
            return False
        raise ValueError(f"Tùy chọn {label} không hợp lệ.")

    def inference_options(self):
        defaults = self.server.defaults
        conf = self._parse_conf("X-Conf", defaults["conf"], "Ngưỡng tập trung")
        distracted_conf = self._parse_conf("X-Distracted-Conf", defaults["distracted_conf"], "Ngưỡng mất tập trung")

        imgsz_raw = self.headers.get("X-Imgsz")
        if imgsz_raw:
            imgsz = self.header_int("X-Imgsz")
            if imgsz != 0 and not 320 <= imgsz <= 1920:
                raise ValueError("Kích thước ảnh (imgsz) phải từ 320 đến 1920 hoặc 0 để tự động.")
        else:
            imgsz = defaults["imgsz"]

        tracker = self.headers.get("X-Tracker") or defaults["tracker"]
        if tracker not in VALID_TRACKERS:
            raise ValueError("Bộ theo dõi phải là bytetrack.yaml hoặc botsort.yaml.")

        agnostic_nms = self._parse_bool("X-Agnostic-Nms", defaults["agnostic_nms"], "gộp khung (agnostic NMS)")
        use_stage1 = self._parse_bool("X-Person-Tracker", defaults["person_tracker"], "nhận diện 2 tầng")
        pose_weights = self.server.pose_weights if use_stage1 else None
        person_weights = self.server.person_weights if use_stage1 else None

        fps_raw = self.headers.get("X-Target-Fps")
        if fps_raw is not None and fps_raw != "":
            try:
                target_fps = float(fps_raw)
            except ValueError:
                raise ValueError("Tốc độ phân tích (FPS) không hợp lệ.") from None
            if not math.isfinite(target_fps) or not (target_fps == 0 or 1.0 <= target_fps <= 60.0):
                raise ValueError("Tốc độ phân tích phải bằng 0 (mọi frame) hoặc từ 1 đến 60 FPS.")
        else:
            target_fps = defaults["target_fps"]

        return {
            "conf": conf,
            "distracted_conf": distracted_conf,
            "imgsz": imgsz or None,
            "tracker": tracker,
            "agnostic_nms": agnostic_nms,
            "device": self.server.device,
            "sample_interval": self.server.sample_interval,
            "pose_weights": pose_weights,
            "person_weights": person_weights,
            "person_conf": self.server.person_conf,
            "window_sec": self.server.window_sec,
            "target_fps": target_fps,
            "model_cache": self.server.model_cache,
        }

    def source(self, video_size=None):
        kind = self.headers.get("X-Source-Type")
        if kind == "webcam":
            return 0, "Webcam"
        if kind == "rtsp":
            url = unquote(self.headers.get("X-Source-Url", ""))
            if urlsplit(url).scheme != "rtsp" or not urlsplit(url).hostname:
                raise ValueError("Nhập địa chỉ camera bắt đầu bằng rtsp://.")
            return url, "Camera IP"
        if kind == "image":
            size = self.header_int("Content-Length", 0) if video_size is None else video_size
            if not 0 < size <= IMAGE_LIMIT:
                raise ValueError("Chọn tệp ảnh từ 1 byte đến 50 MB.")
            name = Path(unquote(self.headers.get("X-File-Name", "image.jpg"))).name
            suffix = Path(name).suffix.lower() or ".jpg"
            if suffix not in IMAGE_EXTS:
                raise ValueError("Định dạng ảnh hỗ trợ: JPG, PNG, BMP, WEBP, TIF.")
            return self.receive_file(size, suffix[:10]), name
        if kind != "file":
            raise ValueError("Chọn nguồn ảnh hoặc video hợp lệ.")
        size = self.header_int("Content-Length", 0) if video_size is None else video_size
        if not 0 < size <= LIMIT:
            raise ValueError("Chọn tệp video từ 1 byte đến 2 GB.")
        name = Path(unquote(self.headers.get("X-File-Name", "video.mp4"))).name
        return self.receive_file(size, Path(name).suffix[:10]), name

    def receive_file(self, size, suffix):
        with tempfile.NamedTemporaryFile(dir=self.server.temp, suffix=suffix, delete=False) as f:
            try:
                while size:
                    chunk = self.rfile.read(min(size, 1024 * 1024))
                    if not chunk:
                        raise ValueError("Tải tệp bị gián đoạn.")
                    f.write(chunk)
                    size -= len(chunk)
            except Exception:
                Path(f.name).unlink(missing_ok=True)
                raise
        return f.name

    def dataset_request(self, action):
        if action == "check":
            scan = DatasetScan(ROOT)
            self.server.scan = scan
            return scan.report()
        size = self.header_int("Content-Length", 0)
        if not 0 < size <= 2 * 1024**2:
            raise ValueError("Yêu cầu làm sạch không hợp lệ.")
        data = json.loads(self.rfile.read(size))
        scan = self.server.scan
        if not isinstance(data, dict) or not scan or data.get("scan") != scan.id:
            raise ValueError("Phiên kiểm tra đã thay đổi. Hãy quét lại.")
        if action == "preview":
            index = data.get("id")
            if type(index) is not int or not 0 <= index < len(scan.items):
                raise ValueError("Mã ảnh không hợp lệ.")
            return {"image": scan.preview(index)}
        return scan.export(data.get("selected"))

    def do_POST(self):
        if not self.allowed(True):
            return
        path = urlsplit(self.path).path
        if path in {"/api/training/check", "/api/training/preview", "/api/training/clean"}:
            preview = path.endswith("/preview")
            if not preview and not self.server.dataset_lock.acquire(blocking=False):
                return self.send({"error": "Đang xử lý dữ liệu. Hãy thử lại sau."}, status=409)
            try:
                result = self.dataset_request(path.rsplit("/", 1)[1])
            except (KeyError, TypeError, ValueError, OSError, yaml.YAMLError) as exc:
                return self.send({"error": f"Không thể xử lý bộ dữ liệu. {exc}"}, status=400)
            finally:
                if not preview:
                    self.server.dataset_lock.release()
            return self.send(result)

        stopped = False
        with self.server.lock:
            current = self.server.current
            if current and path == f"/api/{current.id}/stop":
                current.stop.set()
                stopped = True
            active = bool(current and current.status["phase"] in {"starting", "running"})
        if stopped:
            return self.send({"ok": True})

        trial = path == "/api/training/trial"
        if path not in {"/api/start", "/api/preview"} and not trial:
            return self.send({"error": "Yêu cầu không hợp lệ."}, status=404)
        if active:
            return self.send({"error": "Hãy dừng phiên đang chạy trước."}, status=409)
        if path == "/api/start" and not self.server.weights.is_file():
            return self.send({"error": "Chưa tìm thấy best.pt. Hãy cấu hình trọng số để phân tích nguồn thật."}, status=409)

        # Nhận tệp tải lên và xem thử camera bên ngoài khóa để không chặn /api/status.
        temporary = []
        try:
            weights = self.server.weights
            video_size = None
            options = None
            if path == "/api/preview":
                if "X-Model-Bytes" in self.headers:
                    raise ValueError("Chỉ nạp mô hình trong mục Huấn luyện.")
                if self.headers.get("X-Source-Type") not in {"webcam", "rtsp"}:
                    raise ValueError("Chọn camera để xem thử.")
                source, _ = self.source()
                cap = open_capture(source)
                try:
                    ok, frame = cap.read()
                    if not ok:
                        raise ValueError("Không đọc được camera. Kiểm tra kết nối và quyền truy cập.")
                    return self.send(jpeg(frame), "image/jpeg")
                finally:
                    cap.release()

            options = self.inference_options()
            if trial:
                model_size = self.header_int("X-Model-Bytes", 0)
                video_size = self.header_int("Content-Length", 0) - model_size
                src_kind = self.headers.get("X-Source-Type")
                max_media = IMAGE_LIMIT if src_kind == "image" else LIMIT
                if src_kind not in {"file", "image"} or not 0 < video_size <= max_media:
                    raise ValueError("Chọn video (tối đa 2 GB) hoặc ảnh (tối đa 50 MB) hợp lệ.")
                if not 0 < model_size <= 512 * 1024**2:
                    raise ValueError("Chọn trọng số .pt từ 1 byte đến 512 MB.")
                weights = Path(self.receive_file(model_size, ".pt"))
                temporary.append(weights)
            elif "X-Model-Bytes" in self.headers:
                raise ValueError("Chỉ nạp mô hình trong mục Huấn luyện.")

            source, name = self.source(video_size)
            src_kind = self.headers.get("X-Source-Type")
            uploaded = src_kind in {"file", "image"}
            options["is_image"] = src_kind == "image"
            if uploaded:
                temporary.append(Path(source))

            busy_conflict = False
            session = None
            session_status = None
            with self.server.lock:
                current = self.server.current
                if current and current.status["phase"] in {"starting", "running"}:
                    busy_conflict = True
                else:
                    session = Observation(self.server.output, ("Chạy thử · " if trial else "") + name)
                    self.server.current = session
                    session_status = session.status
                    threading.Thread(
                        target=session.run,
                        args=(weights, source, uploaded, trial),
                        kwargs=options,
                        daemon=True,
                    ).start()
                    temporary.clear()  # Phiên chịu trách nhiệm dọn tệp sau khi xử lý.
            if busy_conflict:
                return self.send({"error": "Hãy dừng phiên đang chạy trước."}, status=409)
            cleanup_sessions(self.server.output, keep=self.server.max_sessions, active_id=session.id)
            self.send(session_status)
        except (ValueError, OSError) as exc:
            self.send({"error": str(exc)}, status=400)
        finally:
            for file in temporary:
                file.unlink(missing_ok=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--weights", type=Path, default=None,
                        help="đường dẫn best.pt (mặc định tự tìm best.pt mới nhất trong runs/)")
    parser.add_argument("--pose-weights", type=Path, default=None,
                        help="trọng số YOLO-Pose cho tầng 1 (mặc định tự dùng/tải yolo11n-pose.pt)")
    parser.add_argument("--person-weights", type=Path, default=None,
                        help="trọng số YOLO person dự phòng khi chạy offline (mặc định tự tìm yolo11n.pt)")
    parser.add_argument("--person-tracker", action=argparse.BooleanOptionalAction, default=True,
                        help="bật chế độ 2 tầng: YOLO-Pose bắt đủ học sinh + khớp xương + best.pt")
    parser.add_argument("--host", default="127.0.0.1",
                        help="địa chỉ bind máy chủ (mặc định 127.0.0.1)")
    parser.add_argument("--port", type=int, default=8765)
    parser.add_argument("--allow-tunnels", action=argparse.BooleanOptionalAction, default=True,
                        help="cho phép truy cập qua tên miền tunnel (*.devtunnels.ms, ngrok, trycloudflare)")
    parser.add_argument("--allow-host", action="append", default=[],
                        help="tên miền bổ sung được phép truy cập qua reverse proxy")
    parser.add_argument("--conf", type=float, default=0.30, help="ngưỡng tin cậy nhóm tập trung (0.05–0.95)")
    parser.add_argument("--distracted-conf", type=float, default=0.20,
                        help="ngưỡng tin cậy nhóm mất tập trung (0.05–0.95)")
    parser.add_argument("--person-conf", type=float, default=0.20,
                        help="ngưỡng tin cậy phát hiện học sinh ở tầng 1 (0.05–0.95)")
    parser.add_argument("--window-sec", type=float, default=0.8,
                        help="cửa sổ làm mượt hành vi theo thời gian (giây)")
    parser.add_argument("--target-fps", type=float, default=8.0,
                        help="tốc độ phân tích cho video có sẵn (FPS; 0 = xử lý đủ mọi frame)")
    parser.add_argument("--imgsz", type=int, default=0,
                        help="kích thước ảnh suy luận (0 = tự lấy theo mô hình, vd 800)")
    parser.add_argument("--tracker", choices=VALID_TRACKERS, default="bytetrack.yaml")
    parser.add_argument("--agnostic-nms", action=argparse.BooleanOptionalAction, default=True,
                        help="gộp khung trùng nhau giữa các lớp trên cùng một học sinh")
    parser.add_argument("--device", default=None, help="'0', 'mps', 'cpu' (mặc định tự chọn GPU)")
    parser.add_argument("--max-sessions", type=int, default=5,
                        help="số phiên cũ tối đa giữ lại trong outputs/sessions")
    parser.add_argument("--sample-interval", type=float, default=0.25,
                        help="khoảng cách lưu khung hình xem lại (giây)")
    args = parser.parse_args()
    for flag, val in (("--conf", args.conf), ("--distracted-conf", args.distracted_conf), ("--person-conf", args.person_conf)):
        if not 0.05 <= val <= 0.95:
            raise SystemExit(f"{flag} phải nằm trong [0.05, 0.95].")
    if args.imgsz != 0 and not 320 <= args.imgsz <= 1920:
        raise SystemExit("--imgsz phải bằng 0 (tự động) hoặc nằm trong [320, 1920].")
    if args.target_fps != 0 and not 1.0 <= args.target_fps <= 60.0:
        raise SystemExit("--target-fps phải bằng 0 (mọi frame) hoặc nằm trong [1, 60].")
    if args.sample_interval < 0.05:
        raise SystemExit("--sample-interval phải >= 0.05 giây.")
    if args.window_sec <= 0:
        raise SystemExit("--window-sec phải > 0.")
    if args.max_sessions < 0:
        raise SystemExit("--max-sessions phải >= 0.")

    weights = (args.weights if args.weights is not None else resolve_default_weights(ROOT)).resolve()
    pose_weights = (args.pose_weights if args.pose_weights is not None else resolve_pose_weights(ROOT)).resolve()
    person_weights = args.person_weights.resolve() if args.person_weights is not None else resolve_person_weights(ROOT)
    if person_weights is not None and not person_weights.is_file():
        person_weights = None

    effective_device = auto_device(args.device)
    server = ClassroomHTTPServer((args.host, args.port), Handler)
    server.allow_tunnels = bool(args.allow_tunnels)
    server.allowed_hosts = {_normalize_host(h) for h in args.allow_host if _normalize_host(h)}
    server.weights = weights
    server.pose_weights = pose_weights
    server.person_weights = person_weights
    server.person_conf = round(args.person_conf, 3)
    server.window_sec = args.window_sec
    server.defaults = {
        "conf": round(args.conf, 3),
        "distracted_conf": round(args.distracted_conf, 3),
        "imgsz": args.imgsz,
        "tracker": args.tracker,
        "agnostic_nms": bool(args.agnostic_nms),
        "person_tracker": bool(args.person_tracker),
        "target_fps": args.target_fps,
    }
    server.device = effective_device
    server.model_cache = ModelCache()
    server.max_sessions = args.max_sessions
    server.sample_interval = args.sample_interval
    server.classes = behavior_catalog()
    server.labels = {c["name"]: c["label"] for c in server.classes}
    server.current = None
    server.lock = threading.Lock()
    server.scan = None
    server.dataset_lock = threading.Lock()
    server.output = ROOT / "outputs" / "sessions"
    cleanup_sessions(server.output, keep=server.max_sessions)
    print(f"Mở giao diện tại http://127.0.0.1:{server.server_port} (thiết bị: {effective_device})", flush=True)
    if server.weights.is_file():
        print(f"Trọng số hành vi: {display_weights(server.weights)}", flush=True)
    else:
        print(f"Chưa tìm thấy trọng số tại {display_weights(server.weights)}", flush=True)
    if server.defaults["person_tracker"]:
        note = "" if server.pose_weights.is_file() else " (tự tải lần đầu ~6 MB)"
        print(f"Tầng 1 (YOLO-Pose): {display_weights(server.pose_weights)}{note}", flush=True)
    with tempfile.TemporaryDirectory() as server.temp, server:
        try:
            server.serve_forever()
        except KeyboardInterrupt:
            if server.current:
                server.current.stop.set()


if __name__ == "__main__":
    main()
