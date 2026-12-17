#!/usr/bin/env python3
"""Download official Google MediaPipe models required by VanishCam into ./models/."""
from __future__ import annotations

import os
import sys
import urllib.request
from pathlib import Path

BASE = Path(__file__).resolve().parent
MODELS_DIR = BASE / "models"

MODELS = [
    (
        "face_landmarker.task",
        "https://storage.googleapis.com/mediapipe-models/face_landmarker/face_landmarker/float16/1/face_landmarker.task",
    ),
    (
        "hand_landmarker.task",
        "https://storage.googleapis.com/mediapipe-models/hand_landmarker/hand_landmarker/float16/1/hand_landmarker.task",
    ),
    (
        "selfie_multiclass_256x256.tflite",
        "https://storage.googleapis.com/mediapipe-models/image_segmenter/selfie_multiclass_256x256/float32/latest/selfie_multiclass_256x256.tflite",
    ),
    (
        "selfie_segmenter_landscape.tflite",
        "https://storage.googleapis.com/mediapipe-models/image_segmenter/selfie_segmenter_landscape/float16/latest/selfie_segmenter_landscape.tflite",
    ),
]


def download_file(url: str, dst: Path) -> None:
    tmp = dst.with_suffix(dst.suffix + ".part")
    req = urllib.request.Request(url, headers={"User-Agent": "VanishCam-Setup/1.0"})
    with urllib.request.urlopen(req, timeout=120) as resp, open(tmp, "wb") as out:
        total = int(resp.headers.get("Content-Length") or 0)
        done = 0
        while True:
            chunk = resp.read(262144)
            if not chunk:
                break
            out.write(chunk)
            done += len(chunk)
            if total > 0:
                pct = done * 100.0 / total
                print(f"\r  -> {dst.name}: {done / 1e6:5.1f} / {total / 1e6:5.1f} MB ({pct:5.1f}%)", end="", flush=True)
    tmp.replace(dst)
    print(f"\r  [OK] {dst.name} ({dst.stat().st_size / 1e6:.2f} MB)            ")


def main() -> None:
    MODELS_DIR.mkdir(parents=True, exist_ok=True)
    print(f"Downloading MediaPipe models into {MODELS_DIR} ...")
    for name, url in MODELS:
        dst = MODELS_DIR / name
        if dst.exists() and dst.stat().st_size > 100_000:
            print(f"  [SKIP] {name} already exists ({dst.stat().st_size / 1e6:.2f} MB)")
            continue
        try:
            download_file(url, dst)
        except Exception as exc:
            print(f"\n  [ERROR] Failed to download {name}: {exc}", file=sys.stderr)
            sys.exit(1)
    print("All 4 MediaPipe models are ready!")


if __name__ == "__main__":
    main()
