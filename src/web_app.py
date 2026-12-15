"""Giao diện quan sát lớp, chỉ phục vụ trên máy chạy mô hình."""
import argparse
import json
import mimetypes
import tempfile
import threading
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from urllib.parse import unquote, urlsplit

import yaml

from observation import Observation, jpeg, open_capture
from behavior_config import ROOT, behavior_catalog
from training import DatasetScan

STATIC = ROOT / "web"
LIMIT = 2 * 1024**3


class Handler(BaseHTTPRequestHandler):
    def send(self, data, mime="application/json", status=200, attachment=None):
        if mime == "application/json":
            data = json.dumps(data, ensure_ascii=False).encode()
        self.send_response(status)
        self.send_header("Content-Type", mime)
        self.send_header("Content-Length", str(len(data)))
        self.send_header("Cache-Control", "no-store")
        self.send_header("X-Content-Type-Options", "nosniff")
        self.send_header("Referrer-Policy", "no-referrer")
        if attachment:
            self.send_header("Content-Disposition", f'attachment; filename="{attachment}"')
        self.end_headers()
        self.wfile.write(data)

    def allowed(self, mutation=False):
        host = self.headers.get("Host", "")
        port = self.server.server_port
        valid = host in {f"localhost:{port}", f"127.0.0.1:{port}"}
        if mutation:
            valid &= self.headers.get("Origin", "http://" + host) == "http://" + host
            valid &= self.headers.get("X-Classroom-Request") == "1"
        if not valid:
            self.send({"error": "Yêu cầu không hợp lệ."}, status=403)
        return valid

    def do_GET(self):
        if not self.allowed():
            return
        path = urlsplit(self.path).path
        if path in {"/", "/app.js", "/training.js", "/cleaning.js", "/style.css"}:
            file = STATIC / ("index.html" if path == "/" else path[1:])
            if not file.is_file():
                return self.send({"error": "Không tìm thấy tệp."}, status=404)
            return self.send(file.read_bytes(), mimetypes.guess_type(file.name)[0] or "text/plain")
        with self.server.lock:
            session = self.server.current
            if path == "/api/status":
                return self.send({"session": session.status if session else None,
                                  "classes": self.server.classes, "labels": self.server.labels, "ready": self.server.weights.is_file()})
        if session and path.startswith("/api/" + session.id + "/"):
            part = path.rsplit("/", 1)[-1]
            try:
                if "/frame/" in path and part.isdecimal():
                    return self.send(session.sample(int(part)))
                if session.status["phase"] in {"done", "stopped"}:
                    if part == "review":
                        return self.send(session.review())
                    if part in {"frames.csv", "students.csv"}:
                        return self.send((session.folder / part).read_bytes(), "text/csv; charset=utf-8", attachment=part)
            except ValueError as exc:
                return self.send({"error": str(exc)}, status=404)
        self.send({"error": "Không tìm thấy kết quả."}, status=404)

    def source(self, video_size=None):
        kind = self.headers.get("X-Source-Type")
        if kind == "webcam":
            return 0, "Webcam"
        if kind == "rtsp":
            url = unquote(self.headers.get("X-Source-Url", ""))
            if urlsplit(url).scheme != "rtsp" or not urlsplit(url).hostname:
                raise ValueError("Nhập địa chỉ camera bắt đầu bằng rtsp://.")
            return url, "Camera IP"
        if kind != "file":
            raise ValueError("Chọn nguồn video hợp lệ.")
        size = int(self.headers.get("Content-Length", 0)) if video_size is None else video_size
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
        size = int(self.headers.get("Content-Length", 0))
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
        trial = path == "/api/training/trial"
        with self.server.lock:
            current = self.server.current
            active = current and current.status["phase"] in {"starting", "running"}
            if current and path == f"/api/{current.id}/stop":
                current.stop.set()
                return self.send({"ok": True})
            if path not in {"/api/start", "/api/preview"} and not trial:
                return self.send({"error": "Yêu cầu không hợp lệ."}, status=404)
            if active:
                return self.send({"error": "Hãy dừng phiên đang chạy trước."}, status=409)
            if path == "/api/start" and not self.server.weights.is_file():
                return self.send({"error": "Chưa tìm thấy best.pt. Hãy cấu hình trọng số để phân tích nguồn thật."}, status=409)
            temporary = []
            try:
                weights = self.server.weights
                video_size = None
                if trial:
                    model_size = int(self.headers.get("X-Model-Bytes", 0))
                    video_size = int(self.headers.get("Content-Length", 0)) - model_size
                    if self.headers.get("X-Source-Type") != "file" or not 0 < video_size <= LIMIT:
                        raise ValueError("Chọn video từ 1 byte đến 2 GB.")
                    if not 0 < model_size <= 512 * 1024**2:
                        raise ValueError("Chọn trọng số .pt từ 1 byte đến 512 MB.")
                    weights = Path(self.receive_file(model_size, ".pt"))
                    temporary.append(weights)
                elif "X-Model-Bytes" in self.headers:
                    raise ValueError("Chỉ nạp mô hình trong mục Huấn luyện.")
                if path == "/api/preview" and self.headers.get("X-Source-Type") not in {"webcam", "rtsp"}:
                    raise ValueError("Chọn camera để xem thử.")
                source, name = self.source(video_size)
                uploaded = self.headers.get("X-Source-Type") == "file"
                if uploaded:
                    temporary.append(Path(source))
                if path == "/api/preview":
                    cap = open_capture(source)
                    try:
                        ok, frame = cap.read()
                        if not ok:
                            raise ValueError("Không đọc được camera. Kiểm tra kết nối và quyền truy cập.")
                        return self.send(jpeg(frame), "image/jpeg")
                    finally:
                        cap.release()
                session = Observation(self.server.output, ("Chạy thử · " if trial else "") + name)
                threading.Thread(target=session.run, args=(weights, source, uploaded, trial), daemon=True).start()
                temporary.clear()  # Phiên chịu trách nhiệm dọn tệp sau khi xử lý.
                self.server.current = session
                self.send(session.status)
            except (ValueError, OSError) as exc:
                self.send({"error": str(exc)}, status=400)
            finally:
                for file in temporary:
                    file.unlink(missing_ok=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--weights", type=Path, default=ROOT / "runs/behavior/weights/best.pt")
    parser.add_argument("--port", type=int, default=8765)
    args = parser.parse_args()
    server = ThreadingHTTPServer(("127.0.0.1", args.port), Handler)
    server.weights = args.weights.resolve()
    server.classes = behavior_catalog()
    server.labels = {c["name"]: c["label"] for c in server.classes}
    server.current = None
    server.lock = threading.Lock()
    server.scan = None
    server.dataset_lock = threading.Lock()
    server.output = ROOT / "outputs" / "sessions"
    print(f"Mở giao diện tại http://127.0.0.1:{server.server_port}", flush=True)
    with tempfile.TemporaryDirectory() as server.temp, server:
        try:
            server.serve_forever()
        except KeyboardInterrupt:
            if server.current:
                server.current.stop.set()


if __name__ == "__main__":
    main()
