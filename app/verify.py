"""정밀 비교: 비슷한 참조 사진 상위 몇 장을 특징점(SIFT)으로 하나하나 맞춰 봄.

같은 건물·간판이 찍혀 있으면 기하학적으로 맞는 점(inlier)이 많이 나옴.
CLIP 비교는 '분위기'가 비슷해도 높게 나오지만, 이 단계는 같은 물체일 때만 높게 나옴.
"""
from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor

import cv2
import numpy as np
from PIL import Image

from . import reflib
from .fusion import Evidence, haversine


def _gray(im: Image.Image, max_side: int = 1000) -> np.ndarray:
    a = cv2.cvtColor(np.asarray(im.convert("RGB")), cv2.COLOR_RGB2GRAY)
    s = max_side / max(a.shape)
    if s < 1:
        a = cv2.resize(a, (int(a.shape[1] * s), int(a.shape[0] * s)), interpolation=cv2.INTER_AREA)
    return a


_sift = None


def inliers(a: Image.Image, b: Image.Image) -> int:
    global _sift
    if _sift is None:
        _sift = cv2.SIFT_create(nfeatures=3000)
    ga, gb = _gray(a), _gray(b)
    ka, da = _sift.detectAndCompute(ga, None)
    kb, db = _sift.detectAndCompute(gb, None)
    if da is None or db is None or len(ka) < 8 or len(kb) < 8:
        return 0
    m = cv2.BFMatcher(cv2.NORM_L2).knnMatch(da, db, k=2)
    good = [x[0] for x in m if len(x) == 2 and x[0].distance < 0.75 * x[1].distance]
    if len(good) < 8:
        return 0
    pa = np.float32([ka[g.queryIdx].pt for g in good])
    pb = np.float32([kb[g.trainIdx].pt for g in good])
    _, mask = cv2.findFundamentalMat(pa, pb, cv2.FM_RANSAC, 3.0, 0.99)
    if mask is None:
        return 0
    return int(mask.sum())


def run(photo: Image.Image, matches: list[dict], n: int = 12, progress=None) -> tuple[list[dict], Evidence | None]:
    # 같은 곳 사진이 여러 장이면 위치가 다른 것부터 골고루
    picked: list[dict] = []
    for m in matches:
        if len(picked) >= n:
            break
        if sum(1 for p in picked if haversine((m["lat"], m["lon"]), (p["lat"], p["lon"])) < 100) < 2:
            picked.append(m)
    with ThreadPoolExecutor(4) as ex:
        ims = list(ex.map(reflib.fetch_for_verify, picked))
    results = []
    for i, (m, im) in enumerate(zip(picked, ims)):
        if progress:
            progress(f"정밀 비교 {i + 1}/{len(picked)}")
        k = inliers(photo, im) if im is not None else 0
        results.append(dict(m, inliers=k))
    good = [r for r in results if r["inliers"] >= 25]
    if not good:
        return results, None
    best = max(r["inliers"] for r in good)
    pts = [(r["lat"], r["lon"], 150, min(1.0, r["inliers"] / max(best, 1))) for r in good]
    strength = min(7.0, 3.0 + best / 25)
    ev = Evidence("verify", "참조사진-정밀확인",
                  f"참조 사진과 같은 물체가 맞물림 (맞는 점 {best}개, {len(good)}장)", strength, points=pts,
                  detail={"matches": [{k: r[k] for k in ('title', 'page', 'thumb', 'inliers', 'lat', 'lon')} for r in good]})
    return results, ev
