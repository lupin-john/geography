"""사진 속 글자 읽기 (한국어+영어). EasyOCR 사용.

원본 geo-sleuth ocr.py처럼 전체 사진 한 번 + 확대한 조각(타일)으로 한 번 더 읽고 합침.
조각에서만 읽힌 글자는 pass='tile'로 표시 (작은 글자일수록 틀릴 수 있음).
"""
from __future__ import annotations

import threading

import numpy as np
from PIL import Image

_reader = None
_lock = threading.Lock()
status = {"ready": False, "error": None}


def _get_reader():
    global _reader
    with _lock:
        if _reader is None:
            try:
                import easyocr

                _reader = easyocr.Reader(["ko", "en"], gpu=False, verbose=False)
                status["ready"] = True
            except Exception as e:  # noqa: BLE001
                status["error"] = f"{type(e).__name__}: {e}"[:300]
                raise
    return _reader


def _iou(a, b) -> float:
    x0, y0, x1, y1 = max(a[0], b[0]), max(a[1], b[1]), min(a[2], b[2]), min(a[3], b[3])
    inter = max(0, x1 - x0) * max(0, y1 - y0)
    ua = (a[2] - a[0]) * (a[3] - a[1]) + (b[2] - b[0]) * (b[3] - b[1]) - inter
    return inter / ua if ua > 0 else 0.0


def _run(reader, im: Image.Image, scale: float, ox: int, oy: int, tag: str, min_conf: float):
    arr = np.asarray(im)
    out = []
    for box, text, conf in reader.readtext(arr, paragraph=False):
        if conf < min_conf or not text.strip():
            continue
        xs = [p[0] for p in box]
        ys = [p[1] for p in box]
        out.append({
            "text": text.strip(),
            "conf": round(float(conf), 3),
            "box": [int(ox + min(xs) / scale), int(oy + min(ys) / scale),
                    int(ox + max(xs) / scale), int(oy + max(ys) / scale)],
            "pass": tag,
        })
    return out


def read_text(im: Image.Image, tiles: int = 2, min_conf: float = 0.25, progress=None) -> list[dict]:
    reader = _get_reader()
    W, H = im.size
    # 1) 전체 (긴 변 1600px)
    s = min(1.0, 1600 / max(W, H))
    full = im.resize((int(W * s), int(H * s))) if s < 1 else im
    found = _run(reader, full, s, 0, 0, "full", min_conf)
    if progress:
        progress("글자 읽기: 전체")
    # 2) 조각을 확대해서 한 번 더 (멀리 있는 작은 간판용)
    if tiles > 1:
        tw, th = W / tiles, H / tiles
        pad = 0.15
        for i in range(tiles):
            for j in range(tiles):
                x0 = int(max(0, (i - pad) * tw)); y0 = int(max(0, (j - pad) * th))
                x1 = int(min(W, (i + 1 + pad) * tw)); y1 = int(min(H, (j + 1 + pad) * th))
                crop = im.crop((x0, y0, x1, y1))
                cs = min(2.0, 1400 / max(crop.size))
                if cs > 1.05:
                    crop = crop.resize((int(crop.size[0] * cs), int(crop.size[1] * cs)), Image.LANCZOS)
                else:
                    cs = 1.0
                found += _run(reader, crop, cs, x0, y0, "tile", min_conf)
                if progress:
                    progress(f"글자 읽기: 조각 {i * tiles + j + 1}/{tiles * tiles}")
    return merge(found)


def merge(items: list[dict]) -> list[dict]:
    items = sorted(items, key=lambda t: (-t["conf"], t["pass"] != "full"))
    kept: list[dict] = []
    for t in items:
        dup = False
        for k in kept:
            if _iou(t["box"], k["box"]) > 0.3 or (t["text"] == k["text"] and _iou(t["box"], k["box"]) > 0):
                dup = True
                if len(t["text"]) > len(k["text"]) and t["conf"] >= k["conf"] - 0.1:
                    k.update(text=t["text"], conf=t["conf"])
                break
        if not dup:
            kept.append(dict(t))
    return kept
