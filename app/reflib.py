"""참조 사진 라이브러리: 위치가 기록된 공개 사진을 미리 모아 두고, 올린 사진과 모양을 비교.

- 출처 1 (기본): 위키미디어 공용(Wikimedia Commons)의 위치 정보가 있는 사진
- 출처 2 (선택): Mapillary 거리 사진 — 무료 토큰(MAPILLARY_TOKEN)이 있을 때만
- 사진 파일은 저장하지 않고, CLIP 특징값(512개 숫자)과 위치·링크만 저장 → 용량이 작음
  (사진 10만 장 ≈ 100 MB)
- 중간에 멈춰도 다시 시작하면 이어서 받음
"""
from __future__ import annotations

import io
import json
import math
import threading
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
from PIL import Image

from . import netio, regions, vision
from .config import COMMONS_API, KR_BBOX, LIBRARY, MAPILLARY_TOKEN
from .fusion import Evidence, haversine

AREAS = {
    "seoul": ("서울", (37.41, 126.75, 37.72, 127.20)),
    "busan": ("부산", (34.95, 128.75, 35.40, 129.33)),
    "daegu": ("대구", (35.60, 128.35, 36.30, 128.80)),
    "incheon": ("인천", (37.20, 126.35, 37.80, 126.80)),
    "gyeonggi": ("경기", (36.89, 126.50, 38.30, 127.85)),
    "daejeon": ("대전·세종", (36.18, 127.15, 36.75, 127.55)),
    "gwangju": ("광주", (35.05, 126.65, 35.27, 127.02)),
    "ulsan": ("울산", (35.32, 128.95, 35.73, 129.48)),
    "jeju": ("제주", (33.10, 126.10, 33.60, 127.00)),
    "korea": ("한국 전체", KR_BBOX),
}
SOURCES = ("commons", "mapillary")
THUMB_W = 330          # 위키미디어 표준 썸네일 폭
VERIFY_W = 960

_stop = threading.Event()
_run_lock = threading.Lock()
progress: dict = {"running": False}


def _dir(source: str) -> Path:
    d = LIBRARY / source
    d.mkdir(parents=True, exist_ok=True)
    return d


def _state(source: str) -> dict:
    p = _dir(source) / "state.json"
    if p.exists():
        return json.loads(p.read_text(encoding="utf-8"))
    return {"areas": {}}


def _save_state(source: str, st: dict):
    p = _dir(source) / "state.json"
    tmp = p.with_suffix(".tmp")
    tmp.write_text(json.dumps(st, ensure_ascii=False), encoding="utf-8")
    tmp.replace(p)


# ---------------------------------------------------------------- 격자

def grid(bbox, side_km: float) -> list[tuple[float, float, float]]:
    """bbox를 side_km 정사각형 칸으로 나눔 → [(중심 위도, 중심 경도, 한 변 km)]. 바다 칸은 뺌."""
    s, w, n, e = bbox
    out = []
    lat = s + side_km / 222
    while lat < n + side_km / 222:
        dlon = side_km / (111.32 * math.cos(math.radians(lat)))
        lon = w + dlon / 2
        while lon < e + dlon / 2:
            if regions.near_land(lat, lon, km=side_km * 0.75):
                out.append((round(lat, 5), round(lon, 5), side_km))
            lon += dlon
        lat += side_km / 111
    return out


def _cell_key(c) -> str:
    return f"{c[0]:.4f},{c[1]:.4f},{c[2]:g}"


# ---------------------------------------------------------------- 위키미디어 공용

def commons_cell(lat, lon, side_km, depth=0) -> list[dict]:
    """한 칸의 위치 기록 사진 목록. 500장이 꽉 차면 4칸으로 나눠 다시 물어봄."""
    r = min(10000, int(side_km * 1000 * 0.71))
    data = netio.get_json(COMMONS_API, {
        "action": "query", "list": "geosearch", "gscoord": f"{lat}|{lon}", "gsradius": r,
        "gslimit": 500, "gsnamespace": 6, "format": "json", "formatversion": 2,
    }, kind="commons", gap=0.25)
    if data is None:
        raise RuntimeError(netio.last_error.get("commons", "위키미디어 응답 없음"))
    items = data.get("query", {}).get("geosearch", [])
    if len(items) >= 500 and side_km > 1.0 and depth < 4:
        half = side_km / 2
        dlat = half / 222
        dlon = half / (222 * math.cos(math.radians(lat)))
        out = []
        for a in (-1, 1):
            for b in (-1, 1):
                out += commons_cell(lat + a * dlat, lon + b * dlon, half, depth + 1)
        return out
    return [{"id": f"c{it['pageid']}", "pageid": it["pageid"], "title": it["title"],
             "lat": it["lat"], "lon": it["lon"]} for it in items]


_SKIP_WORDS = ("map", "logo", "diagram", "plan", "chart", "flag", "seal", "coat of arms", "지도", "로고", "symbol")


def commons_resolve(items: list[dict], width: int = THUMB_W) -> list[dict]:
    """pageid → 썸네일 주소. 그림 파일이 아닌 것(지도·로고·SVG)은 뺌."""
    out = []
    for i in range(0, len(items), 50):
        chunk = items[i:i + 50]
        data = netio.get_json(COMMONS_API, {
            "action": "query", "pageids": "|".join(str(x["pageid"]) for x in chunk),
            "prop": "imageinfo", "iiprop": "url|mime|size", "iiurlwidth": width,
            "format": "json", "formatversion": 2,
        }, kind="commons", gap=0.25)
        if not data:
            continue
        pages = {p["pageid"]: p for p in data.get("query", {}).get("pages", [])}
        for it in chunk:
            p = pages.get(it["pageid"])
            if not p or not p.get("imageinfo"):
                continue
            ii = p["imageinfo"][0]
            t = it["title"].lower()
            if ii.get("mime") not in ("image/jpeg", "image/png", "image/webp") or any(w in t for w in _SKIP_WORDS):
                continue
            if min(ii.get("width", 0), ii.get("height", 0)) < 300:
                continue
            out.append(dict(it, thumb=ii.get("thumburl"), page=ii.get("descriptionurl")))
    return out


# ---------------------------------------------------------------- Mapillary (선택)

def mapillary_cell(lat, lon, side_km, limit=250) -> list[dict]:
    if not MAPILLARY_TOKEN:
        return []
    dlat = side_km / 222
    dlon = side_km / (222 * math.cos(math.radians(lat)))
    data = netio.get_json("https://graph.mapillary.com/images", {
        "access_token": MAPILLARY_TOKEN, "fields": "id,computed_geometry,geometry,thumb_256_url",
        "bbox": f"{lon - dlon},{lat - dlat},{lon + dlon},{lat + dlat}", "limit": limit,
    }, kind="mapillary", gap=0.2, ttl_days=7)
    if data is None:
        raise RuntimeError(netio.last_error.get("mapillary", "Mapillary 응답 없음"))
    out = []
    for it in data.get("data", []):
        g = it.get("computed_geometry") or it.get("geometry")
        if not g or not it.get("thumb_256_url"):
            continue
        lo, la = g["coordinates"]
        out.append({"id": f"m{it['id']}", "mid": it["id"], "title": "Mapillary", "lat": la, "lon": lo,
                    "thumb": it["thumb_256_url"], "page": f"https://www.mapillary.com/app/?pKey={it['id']}"})
    return out


# ---------------------------------------------------------------- 저장소

class Store:
    """shard_000.npy (float16 특징값) + shard_000.jsonl (같은 순서의 정보)."""

    def __init__(self, source: str):
        self.dir = _dir(source)
        self.buf_e: list[np.ndarray] = []
        self.buf_m: list[dict] = []

    def ids(self) -> set[str]:
        s = set()
        for p in sorted(self.dir.glob("shard_*.jsonl")):
            if not p.with_suffix(".npy").exists():
                continue
            for ln in p.read_text(encoding="utf-8").splitlines():
                if ln:
                    s.add(json.loads(ln)["id"])
        return s

    def add(self, emb: np.ndarray, meta: dict):
        self.buf_e.append(emb.astype(np.float16))
        self.buf_m.append(meta)
        if len(self.buf_m) >= 512:
            self.flush()

    def flush(self):
        if not self.buf_m:
            return
        n = len(list(self.dir.glob("shard_*.npy")))
        base = self.dir / f"shard_{n:04d}"
        base.with_suffix(".jsonl").write_text(
            "\n".join(json.dumps(m, ensure_ascii=False) for m in self.buf_m) + "\n", encoding="utf-8")
        tmp = self.dir / f"shard_{n:04d}.tmp"
        with open(tmp, "wb") as f:
            np.save(f, np.stack(self.buf_e), allow_pickle=False)
        tmp.replace(base.with_suffix(".npy"))  # .npy가 생겨야 찾기에 쓰임
        self.buf_e, self.buf_m = [], []


def _pending_path(source):
    return _dir(source) / "pending.jsonl"


# ---------------------------------------------------------------- 만들기

def build(area: str, source: str = "commons", log=print):
    if area not in AREAS:
        raise ValueError(f"모르는 지역: {area}")
    if source == "mapillary" and not MAPILLARY_TOKEN:
        raise ValueError("Mapillary 토큰(MAPILLARY_TOKEN)이 없습니다.")
    if not _run_lock.acquire(blocking=False):
        raise RuntimeError("이미 다른 라이브러리를 만드는 중입니다.")
    _stop.clear()
    try:
        _build(area, source, log)
    finally:
        _run_lock.release()
        progress["running"] = False


def _build(area, source, log):
    name, bbox = AREAS[area]
    progress.update(running=True, area=area, source=source, stage="칸 나누기", done=0, total=0,
                    started=time.time(), error=None)
    st = _state(source)
    ast = st["areas"].setdefault(area, {"cells_done": []})
    side = 14.0 if source == "commons" else 2.0
    cells = grid(bbox, side)
    done = set(ast["cells_done"])
    ast["cells_total"] = len(cells)
    store = Store(source)
    have = store.ids()
    pend_p = _pending_path(source)
    pending: dict[str, dict] = {}
    if pend_p.exists():
        for ln in pend_p.read_text(encoding="utf-8").splitlines():
            if ln:
                it = json.loads(ln)
                pending[it["id"]] = it

    # 1단계: 목록 모으기
    progress.update(stage="사진 목록 모으는 중", total=len(cells), done=len(done))
    with pend_p.open("a", encoding="utf-8") as pf:
        for c in cells:
            if _stop.is_set():
                break
            k = _cell_key(c)
            if k in done:
                continue
            try:
                items = commons_cell(*c) if source == "commons" else mapillary_cell(*c)
            except Exception as e:  # noqa: BLE001
                progress["error"] = str(e)[:200]
                log(f"칸 {k} 실패: {e}")
                time.sleep(3)
                continue
            for it in items:
                if it["id"] not in have and it["id"] not in pending:
                    pending[it["id"]] = it
                    pf.write(json.dumps(it, ensure_ascii=False) + "\n")
            pf.flush()
            done.add(k)
            ast["cells_done"] = sorted(done)
            ast["listed"] = len(pending) + len(have)
            _save_state(source, st)
            progress.update(done=len(done), found=len(pending) + len(have))

    # 2단계: 썸네일 받아서 특징값 만들기
    todo = [it for k, it in pending.items() if k not in have]
    progress.update(stage="사진 비교값 만드는 중", total=len(todo), done=0)
    log(f"{name}: 새로 처리할 사진 {len(todo)}장")
    pool = ThreadPoolExecutor(6)
    B = 48
    for i in range(0, len(todo), B):
        if _stop.is_set():
            break
        batch = todo[i:i + B]
        if source == "commons":
            batch = commons_resolve(batch)
        imgs = list(pool.map(_fetch_thumb, [b.get("thumb") for b in batch]))
        ok = [(b, im) for b, im in zip(batch, imgs) if im is not None]
        if ok:
            embs = vision.embed_images([im for _, im in ok])
            for (b, _), e in zip(ok, embs):
                store.add(e, {k: b[k] for k in ("id", "lat", "lon", "title", "thumb", "page") if k in b})
                have.add(b["id"])
        progress.update(done=min(i + B, len(todo)))
        if (i // B) % 10 == 9:
            store.flush()
    store.flush()
    pool.shutdown()
    left = [it for k, it in pending.items() if k not in have]
    pend_p.write_text("".join(json.dumps(it, ensure_ascii=False) + "\n" for it in left), encoding="utf-8")
    ast["embedded_total"] = len(have)
    ast["finished"] = not _stop.is_set() and len(done) >= len(cells)
    ast["updated"] = time.strftime("%Y-%m-%d %H:%M")
    _save_state(source, st)
    progress.update(stage="멈춤" if _stop.is_set() else "완료")
    _cache.clear()


def _fetch_thumb(url):
    if not url:
        return None
    b = netio.get_bytes(url, timeout=20, retries=1)
    if not b:
        return None
    try:
        im = Image.open(io.BytesIO(b))
        im.draft("RGB", (400, 400))
        return im.convert("RGB")
    except Exception:  # noqa: BLE001
        return None


def stop():
    _stop.set()


def status() -> dict:
    out = {"progress": dict(progress), "sources": {}, "areas": {k: v[0] for k, v in AREAS.items()},
           "mapillary_token": bool(MAPILLARY_TOKEN)}
    for s in SOURCES:
        st = _state(s)
        n = sum(1 for p in _dir(s).glob("shard_*.jsonl") for ln in p.open(encoding="utf-8") if ln.strip())
        out["sources"][s] = {"photos": n, "areas": {
            a: {"cells_done": len(v.get("cells_done", [])), "cells_total": v.get("cells_total"),
                "finished": v.get("finished", False), "updated": v.get("updated")}
            for a, v in st["areas"].items()}}
    if progress.get("running") and progress.get("done") and progress.get("started"):
        el = time.time() - progress["started"]
        out["progress"]["elapsed_min"] = round(el / 60, 1)
    return out


# ---------------------------------------------------------------- 찾기

_cache: dict = {}


def _load_all():
    files = sorted(p for s in SOURCES for p in _dir(s).glob("shard_*.npy"))
    key = tuple((str(p), p.stat().st_mtime) for p in files)
    if _cache.get("key") == key:
        return _cache["E"], _cache["M"]
    E, M = [], []
    for p in files:
        try:
            e = np.load(p)
            m = [json.loads(x) for x in p.with_suffix(".jsonl").read_text(encoding="utf-8").splitlines() if x]
        except Exception:  # noqa: BLE001
            continue
        if len(m) == len(e):
            E.append(e)
            M += m
    E = np.concatenate(E) if E else np.zeros((0, vision.DIM), np.float16)
    _cache.update(key=key, E=E, M=M)
    return E, M


def size() -> int:
    return len(_load_all()[1])


def search(q: np.ndarray, k: int = 60) -> list[dict]:
    """q: (조각 수, DIM) 정규화된 특징값. 조각 중 가장 비슷한 값으로 순위."""
    E, M = _load_all()
    if not len(M):
        return []
    sims = np.full(len(M), -1.0, np.float32)
    Q = q.astype(np.float32).T
    for i in range(0, len(M), 200000):
        sims[i:i + 200000] = (E[i:i + 200000].astype(np.float32) @ Q).max(1)
    idx = np.argpartition(-sims, min(k, len(M) - 1))[:k]
    idx = idx[np.argsort(-sims[idx])]
    return [dict(M[i], sim=round(float(sims[i]), 4)) for i in idx]


def evidence(matches: list[dict]) -> Evidence | None:
    """비슷한 사진들이 몰린 곳에 점수. 가장 비슷한 사진이 충분히 비슷할 때만 힘을 줌."""
    if not matches:
        return None
    smax = matches[0]["sim"]
    w = [math.exp((m["sim"] - smax) / 0.02) for m in matches]
    clusters: list[dict] = []
    for m, wi in zip(matches, w):
        for c in clusters:
            if haversine((m["lat"], m["lon"]), (c["lat"], c["lon"])) < 400:
                c["w"] += wi
                c["n"] += 1
                break
        else:
            clusters.append({"lat": m["lat"], "lon": m["lon"], "w": wi, "n": 1})
    clusters.sort(key=lambda c: -c["w"])
    wmax = clusters[0]["w"]
    # ViT-B-32 기준: 같은 장소 사진끼리 보통 0.85 이상, 관계없는 사진 0.5~0.75
    strength = max(0.0, min(4.0, (smax - 0.78) / 0.12 * 4.0))
    if strength > 0 and clusters[0]["n"] >= 3:
        strength = min(5.0, strength + 0.5)
    if strength < 0.2:
        return None
    pts = [(c["lat"], c["lon"], 400, c["w"] / wmax) for c in clusters[:12]]
    return Evidence("refphoto", "참조사진-비교",
                    f"비슷한 참조 사진 (가장 비슷함 {smax:.2f}, 같은 곳 {clusters[0]['n']}장)",
                    strength, points=pts)


def verify_url(m: dict) -> str | None:
    """정밀 비교용 큰 썸네일 주소."""
    if m["id"].startswith("c") and m.get("thumb"):
        t = m["thumb"]
        return t.replace(f"/{THUMB_W}px-", f"/{VERIFY_W}px-")
    if m["id"].startswith("m") and MAPILLARY_TOKEN:
        d = netio.get_json(f"https://graph.mapillary.com/{m['id'][1:]}",
                           {"access_token": MAPILLARY_TOKEN, "fields": "thumb_1024_url"}, kind="mapillary", ttl_days=0.5)
        return d.get("thumb_1024_url") if d else None
    return m.get("thumb")


def fetch_for_verify(m: dict) -> Image.Image | None:
    return _fetch_thumb(verify_url(m)) or _fetch_thumb(m.get("thumb"))
