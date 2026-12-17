"""산 능선 비교: 사진의 하늘-산 경계선과, 후보 위치에서 지형 고도 데이터로 그린 능선을 맞춰 봄.

- 고도 데이터: AWS Terrain Tiles (Terrarium PNG, 공개, 키 필요 없음)
- 광선 계산·하늘 경계 찾기 방식은 Oldcircle/geo-sleuth terrain.py (MIT)를 단순화해서 가져옴
- 한국 전체를 훑기엔 무거워서, 다른 단서로 생긴 후보 주변(반경 3 km)만 비교
- 사진 기울기(피치)는 모르므로 능선 '모양'만 비교 (평균 높이는 빼고)
"""
from __future__ import annotations

import io
import math
from concurrent.futures import ThreadPoolExecutor

import numpy as np
from PIL import Image

from . import netio
from .config import CACHE, TERRAIN_TILES
from .fusion import Evidence

R_EARTH = 6371008.8
K_REFRACTION = 0.13
ZOOM = 11
TILE_DIR = CACHE / "terrain"
TILE_DIR.mkdir(parents=True, exist_ok=True)


# ---------------------------------------------------------------- 고도 타일

def _tile_xy(lat, lon, z):
    n = 2 ** z
    x = (lon + 180) / 360 * n
    y = (1 - math.asinh(math.tan(math.radians(lat))) / math.pi) / 2 * n
    return x, y


def _tile(z, x, y) -> np.ndarray | None:
    p = TILE_DIR / f"{z}_{x}_{y}.png"
    if not p.exists():
        b = netio.get_bytes(TERRAIN_TILES.format(z=z, x=x, y=y))
        if not b:
            return None
        p.write_bytes(b)
    try:
        a = np.asarray(Image.open(p).convert("RGB"), dtype=np.float32)
    except Exception:  # noqa: BLE001
        p.unlink(missing_ok=True)
        return None
    if a.shape[:2] != (256, 256):
        return None
    return a[..., 0] * 256 + a[..., 1] + a[..., 2] / 256 - 32768


class DEM:
    def __init__(self, s, w, n, e, z=ZOOM):
        self.z = z
        x0, y0 = _tile_xy(n, w, z)
        x1, y1 = _tile_xy(s, e, z)
        self.tx0, self.ty0 = int(x0), int(y0)
        tx1, ty1 = int(x1), int(y1)
        nx, ny = tx1 - self.tx0 + 1, ty1 - self.ty0 + 1
        self.arr = np.zeros((ny * 256, nx * 256), np.float32)
        jobs = [(tx, ty) for ty in range(self.ty0, ty1 + 1) for tx in range(self.tx0, tx1 + 1)]
        with ThreadPoolExecutor(6) as ex:
            tiles = list(ex.map(lambda t: _tile(z, t[0], t[1]), jobs))
        self.missing = 0
        for (tx, ty), a in zip(jobs, tiles):
            if a is None:
                self.missing += 1
                continue
            r, c = (ty - self.ty0) * 256, (tx - self.tx0) * 256
            self.arr[r:r + 256, c:c + 256] = np.maximum(a, 0)  # 바다는 0 m
        self.total = len(jobs)

    def sample(self, lat: np.ndarray, lon: np.ndarray) -> np.ndarray:
        n = 2 ** self.z
        x = ((lon + 180) / 360 * n - self.tx0) * 256
        y = ((1 - np.arcsinh(np.tan(np.radians(lat))) / np.pi) / 2 * n - self.ty0) * 256
        H, W = self.arr.shape
        x = np.clip(x, 0, W - 1.001)
        y = np.clip(y, 0, H - 1.001)
        x0, y0 = x.astype(np.int32), y.astype(np.int32)
        fx, fy = x - x0, y - y0
        a = self.arr
        return (a[y0, x0] * (1 - fx) * (1 - fy) + a[y0, x0 + 1] * fx * (1 - fy)
                + a[y0 + 1, x0] * (1 - fx) * fy + a[y0 + 1, x0 + 1] * fx * fy)


def horizon(dem: DEM, lat, lon, az: np.ndarray, rng=30000.0, near=60.0, n=260, eye=1.6) -> np.ndarray:
    """위치 (lat, lon)에서 방위각 az마다 보이는 가장 높은 지형의 올려본 각(도)."""
    dist = near * (rng / near) ** (np.arange(n) / (n - 1))
    la1, lo1 = math.radians(lat), math.radians(lon)
    b = np.radians(az)[:, None]
    d = (dist / R_EARTH)[None, :]
    la2 = np.arcsin(math.sin(la1) * np.cos(d) + math.cos(la1) * np.sin(d) * np.cos(b))
    lo2 = lo1 + np.arctan2(np.sin(b) * np.sin(d) * math.cos(la1), np.cos(d) - math.sin(la1) * np.sin(la2))
    h = dem.sample(np.degrees(la2), np.degrees(lo2))
    ground = float(dem.sample(np.array([lat]), np.array([lon]))[0])
    drop = dist ** 2 / (2 * R_EARTH) * (1 - K_REFRACTION)
    ang = np.degrees(np.arctan2(h - drop[None, :] - (ground + eye), dist[None, :]))
    return ang.max(1)


# ---------------------------------------------------------------- 사진의 능선

def _sky_edge(prof, k=4, drop=18.0, hold=8):
    """한 세로줄 밝기에서, 위는 밝고(하늘) 아래는 어두운(산) 첫 경계. geo-sleuth 방식."""
    n = len(prof)
    cs = np.concatenate([[0.0], np.cumsum(prof, dtype=np.float64)])
    y = np.arange(k, n - k - hold)
    if y.size == 0:
        return None
    above = (cs[y] - cs[y - k]) / k
    below = (cs[y + k] - cs[y]) / k
    held = (cs[y + k + hold] - cs[y + k]) / hold
    ok = (above - below >= drop) & (above - held >= drop)
    if not ok.any():
        return None
    y0 = int(y[np.argmax(ok)])
    yy = np.arange(max(k, y0 - k), min(n - k, y0 + k + 1))
    g = (cs[yy] - cs[yy - k]) / k - (cs[yy + k] - cs[yy]) / k
    return int(yy[np.argmax(g)])


def photo_skyline(im: Image.Image, width: int = 360) -> dict:
    W0, H0 = im.size
    s = width / W0
    small = np.asarray(im.convert("RGB").resize((width, max(20, int(H0 * s)))), dtype=np.float32)
    H = small.shape[0]
    L = small @ np.array([0.299, 0.587, 0.114], np.float32)
    blue = small[..., 2] - small[..., 0]
    rows = np.full(width, np.nan)
    for c in range(width):
        top = L[: max(3, H // 25), c]
        if top.mean() < 110 and blue[: max(3, H // 25), c].mean() < 10:
            continue  # 맨 위가 하늘이 아님
        r = _sky_edge(L[:, c])
        if r is not None and r < H * 0.85:
            rows[c] = r
    valid = ~np.isnan(rows)
    info = {"valid_frac": float(valid.mean()), "rows": rows, "H": H, "W": width}
    if valid.mean() < 0.6:
        info["reason"] = "하늘과 산 경계가 잘 안 보임"
        return info
    # 작은 튐 제거 (전선·나뭇가지)
    r = rows.copy()
    idx = np.where(valid)[0]
    r[~valid] = np.interp(np.where(~valid)[0], idx, rows[idx])
    k = 5
    med = np.array([np.median(r[max(0, i - k):i + k + 1]) for i in range(width)])
    jumps = np.mean(np.abs(np.diff(med)) > H * 0.05)
    info.update(rows=med, jump_frac=float(jumps), relief=float(med.std() / H))
    if jumps > 0.12:
        info["reason"] = "경계가 각져 있음 (건물일 가능성)"
    elif med.std() / H < 0.015:
        info["reason"] = "경계가 너무 평평함 (산 모양 정보가 적음)"
    else:
        info["ok"] = True
    return info


# ---------------------------------------------------------------- 비교

def _fit(photo_ang: np.ndarray, offs: np.ndarray, hz: np.ndarray, az: np.ndarray):
    """모든 방향(heading)에 대해 모양 차이(RMS, 평균 제거)를 구해 가장 좋은 것."""
    best = (1e9, 0.0)
    p = photo_ang - photo_ang.mean()
    for h in range(0, 360, 2):
        m = np.interp((h + offs) % 360, az, hz, period=360)
        if m.std() < 0.3:
            continue
        d = p - (m - m.mean())
        rms = float(np.sqrt(np.mean(d ** 2)))
        if rms < best[0]:
            best = (rms, float(h))
    return best


def run(im: Image.Image, centers: list[tuple[float, float]], focal35: float | None,
        radius_m: float = 3000, step_m: float = 300, progress=None) -> tuple[dict, Evidence | None]:
    sk = photo_skyline(im)
    info = {k: v for k, v in sk.items() if k not in ("rows",)}
    if not sk.get("ok"):
        return info, None
    W, H = sk["W"], sk["H"]
    hfovs = [2 * math.degrees(math.atan(36 / (2 * focal35)))] if focal35 else [55.0, 68.0, 80.0]
    cols = np.arange(W)
    az = np.arange(0, 360, 1.0)
    results = []
    for ci, (clat, clon) in enumerate(centers[:3]):
        dlat = (radius_m + 32000) / 111000
        dlon = dlat / math.cos(math.radians(clat))
        dem = DEM(clat - dlat, clon - dlon, clat + dlat, clon + dlon)
        if dem.missing > dem.total * 0.3:
            info["error"] = "지형 타일을 받지 못함"
            return info, None
        n = int(radius_m // step_m)
        for i in range(-n, n + 1):
            for j in range(-n, n + 1):
                if i * i + j * j > n * n:
                    continue
                lat = clat + i * step_m / 111000
                lon = clon + j * step_m / (111000 * math.cos(math.radians(clat)))
                hz = horizon(dem, lat, lon, az)
                for hfov in hfovs:
                    f = W / (2 * math.tan(math.radians(hfov / 2)))
                    offs = np.degrees(np.arctan((cols - W / 2) / f))
                    ang = np.degrees(np.arctan((H / 2 - sk["rows"]) / f))
                    rms, head = _fit(ang, offs, hz, az)
                    results.append((rms / max(ang.std(), 0.3), lat, lon, head, hfov, rms))
        if progress:
            progress(f"지형 비교 {ci + 1}/{min(3, len(centers))}")
    if not results:
        return info, None
    results.sort()
    best = results[0]
    info.update(best_ratio=round(best[0], 3), heading=best[3], hfov=round(best[4]), lat=best[1], lon=best[2])
    if best[0] > 0.45:  # 모양이 충분히 맞지 않음
        info["note"] = "맞는 능선을 찾지 못함"
        return info, None
    good = [r for r in results if r[0] <= best[0] * 1.15][:15]
    strength = 2.5 * max(0.2, min(1.0, (0.45 - best[0]) / 0.25))
    pts = [(r[1], r[2], 400, best[0] / r[0]) for r in good]
    ev = Evidence("terrain", "지형-능선", f"산 능선 모양이 맞음 (방향 약 {best[3]:.0f}°, 차이 비율 {best[0]:.2f})",
                  strength, points=pts, detail={"heading": best[3]})
    return info, ev
