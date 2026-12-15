from pathlib import Path
import tempfile
import time
from urllib.error import HTTPError, URLError
from urllib.parse import urlsplit
from urllib.request import Request, urlopen
from zipfile import BadZipFile, ZipFile

from download_scb_dataset import FILES


def request(url, source):
    if urlsplit(url).scheme != "https":
        raise ValueError(f"{source}: cần đường dẫn HTTPS.")
    for attempt in range(3):
        try:
            return urlopen(Request(url, headers={"User-Agent": "ClassroomDataset/1.0"}), timeout=120)
        except HTTPError as exc:
            if exc.code in (401, 403):
                raise ValueError(f"{source}: HTTP {exc.code}. Kiểm tra quyền tải hoặc dùng ZIP cục bộ.") from None
            if attempt == 2 or exc.code not in (429, 500, 502, 503, 504):
                raise ValueError(f"{source}: HTTP {exc.code}. Kiểm tra nguồn và phiên bản.") from None
        except (URLError, TimeoutError):
            if attempt == 2:
                raise ValueError(f"{source}: không thể kết nối. Hãy kiểm tra mạng.") from None
        time.sleep(2 ** attempt)


def check_zip(path):
    if not path.is_file():
        raise ValueError(f"Thiếu ZIP {path}.")
    try:
        with ZipFile(path) as archive:
            if not archive.namelist():
                raise ValueError(f"ZIP rỗng: {path}.")
    except BadZipFile:
        raise ValueError(f"ZIP không hợp lệ: {path}. Hãy thay bằng bản tải đầy đủ.") from None


def download(url, dest):
    if dest.exists():
        check_zip(dest)
        print(f"Dùng lại {dest.name}")
        return dest
    dest.parent.mkdir(parents=True, exist_ok=True)
    print(f"Đang tải {dest.name}…", flush=True)
    with tempfile.TemporaryDirectory(dir=dest.parent) as tmp:
        partial = Path(tmp) / dest.name
        with request(url, dest.name) as response, partial.open("wb") as out:
            length = int(response.headers.get("Content-Length") or 0)
            while chunk := response.read(1024 * 1024):
                out.write(chunk)
                if out.tell() % (32 * 1024 * 1024) == 0:
                    print(f"  {out.tell() // (1024 * 1024)} MB", flush=True)
            if length and out.tell() != length:
                raise ValueError(f"Tải chưa đủ {dest.name}. Hãy chạy lại.")
        check_zip(partial)
        partial.replace(dest)
    return dest


def sources(root, extra_zips=()):
    local = {}
    for i, path in enumerate(extra_zips, start=1):
        check_zip(path)
        local[f"local-{i}/{path.name}"] = path
    cache = root / "datasets/raw/scb_hf"
    scb = {name: download(url, cache / name) for name, url in FILES.items()}
    return {**scb, **local}
