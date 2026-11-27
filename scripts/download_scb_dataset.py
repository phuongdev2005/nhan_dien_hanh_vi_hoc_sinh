"""Tải bộ SCB5-Dataset từ Hugging Face, giải nén và dựng dataset YOLO sẵn để train.

Nguồn: https://huggingface.co/datasets/wintonYF/SCB-Dataset

Ví dụ:
    python scripts/download_scb_dataset.py            # tải + giải nén + dựng datasets/yolo
    python scripts/download_scb_dataset.py --no-build # chỉ tải và giải nén vào datasets/raw/scb_hf
"""
import argparse
import subprocess
import sys
import urllib.request
import zipfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
RAW_DIR = ROOT / "datasets/raw/scb_hf"
EXTRACT_DIR = RAW_DIR / "extracted"

HF_BASE = "https://huggingface.co/datasets/wintonYF/SCB-Dataset/resolve/main"
FILES = {
    "handrise_read_write.zip": f"{HF_BASE}/SCB5-Handrise-Read-write-2024-9-17/SCB5-Handrise-Read-write-2024-9-17.zip",
    "bow_turn_head.zip": f"{HF_BASE}/SCB_BowTurnHead_20250509/SCB_BowTurnHead_20250509.zip",
    "discuss.zip": f"{HF_BASE}/SCB5-Discuss-2024-9-17/SCB5-Discuss-2024-9-17.zip",
}


def download_file(url: str, dst: Path) -> None:
    if dst.exists() and dst.stat().st_size > 0:
        print(f"[skip] Đã có {dst.name} ({dst.stat().st_size / (1 << 20):.1f} MB)")
        return
    print(f"[download] {dst.name} <- {url}")
    tmp = dst.with_suffix(".part")
    req = urllib.request.Request(url, headers={"User-Agent": "Mozilla/5.0"})
    with urllib.request.urlopen(req) as resp, open(tmp, "wb") as f:
        total = int(resp.headers.get("Content-Length", 0))
        done = 0
        while True:
            chunk = resp.read(1 << 20)
            if not chunk:
                break
            f.write(chunk)
            done += len(chunk)
            if total:
                pct = done * 100 / total
                print(f"\r  {done / (1 << 20):.1f} / {total / (1 << 20):.1f} MB ({pct:.1f}%)", end="", flush=True)
    print()
    tmp.rename(dst)


def extract_zip(zip_path: Path, dst_dir: Path) -> None:
    print(f"[extract] {zip_path.name} -> {dst_dir}")
    with zipfile.ZipFile(zip_path, "r") as zf:
        zf.extractall(dst_dir)


def main() -> None:
    parser = argparse.ArgumentParser(description="Tải SCB-Dataset từ Hugging Face và dựng dataset YOLO.")
    parser.add_argument("--no-build", action="store_true", help="Chỉ tải và giải nén, không chạy build_scb_dataset.py")
    args = parser.parse_args()

    RAW_DIR.mkdir(parents=True, exist_ok=True)
    EXTRACT_DIR.mkdir(parents=True, exist_ok=True)

    for filename, url in FILES.items():
        zip_path = RAW_DIR / filename
        download_file(url, zip_path)
        extract_zip(zip_path, EXTRACT_DIR)

    if not args.no_build:
        print("[build] Đang dựng datasets/yolo ...")
        subprocess.run([sys.executable, str(ROOT / "scripts/build_scb_dataset.py")], check=True)
        print("[done] Dataset đã sẵn sàng tại datasets/yolo/")


if __name__ == "__main__":
    main()
