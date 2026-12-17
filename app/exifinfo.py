"""사진 메타데이터(EXIF): GPS, 촬영 시각, 방향, 초점거리. 원본 geo-sleuth exif.py 참고."""
from __future__ import annotations

from datetime import datetime
from pathlib import Path

from PIL import Image, ImageOps

try:
    import pillow_heif

    pillow_heif.register_heif_opener()
except Exception:  # noqa: BLE001
    pass


def open_photo(path: Path) -> Image.Image:
    im = Image.open(path)
    im = ImageOps.exif_transpose(im)
    return im.convert("RGB")


def _deg(v, ref) -> float | None:
    try:
        d, m, s = (float(x) for x in v)
        val = d + m / 60 + s / 3600
        return -val if ref in ("S", "W") else val
    except Exception:  # noqa: BLE001
        return None


def read(path: Path) -> dict:
    out: dict = {}
    try:
        im = Image.open(path)
        ex = im.getexif()
    except Exception as e:  # noqa: BLE001
        return {"error": str(e)}
    base = dict(ex)
    sub = {}
    try:
        sub = dict(ex.get_ifd(0x8769))
    except Exception:  # noqa: BLE001
        pass
    gps = {}
    try:
        gps = dict(ex.get_ifd(0x8825))
    except Exception:  # noqa: BLE001
        pass

    make, model = base.get(271), base.get(272)
    if make or model:
        out["camera"] = " ".join(str(x).strip() for x in (make, model) if x)
    dt = sub.get(36867) or base.get(306)
    if dt:
        out["datetime"] = str(dt)
        off = sub.get(36881) or sub.get(36880)
        if off:
            out["tz_offset"] = str(off)
    f35 = sub.get(41989)
    if f35:
        out["focal35"] = float(f35)
    elif sub.get(37386):
        out["focal_mm"] = float(sub.get(37386))
    if gps:
        lat = _deg(gps.get(2), gps.get(1))
        lon = _deg(gps.get(4), gps.get(3))
        if lat is not None and lon is not None and not (lat == 0 and lon == 0):
            out["lat"], out["lon"] = lat, lon
            if gps.get(31):
                out["gps_error_m"] = float(gps[31])
        if gps.get(17) is not None:
            out["heading"] = float(gps[17])
    out["size"] = list(im.size)
    return out


def parse_dt(s: str | None) -> datetime | None:
    if not s:
        return None
    for fmt in ("%Y:%m:%d %H:%M:%S", "%Y-%m-%d %H:%M:%S", "%Y-%m-%dT%H:%M", "%Y-%m-%d %H:%M"):
        try:
            return datetime.strptime(s.strip()[:19], fmt)
        except ValueError:
            continue
    return None
