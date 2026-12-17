"""지자체마다 모양이 다른 물건(맨홀 뚜껑, 버스, 정류장, 가로등 배너 등) 비교.

위키미디어 공용의 'Manhole covers in South Korea' 같은 분류를 따라 내려가며
분류 이름에 도시 이름이 들어 있으면(예: 'Buses in Busan') 그 사진들을 그 도시 예시로 저장.
올린 사진의 조각이 어떤 도시 예시와 많이 닮았는지 보고 약한 지역 단서로 씀.
"""
from __future__ import annotations

import json
import re
import threading
import time
from functools import lru_cache

import numpy as np

from . import netio, reflib, vision
from .config import COMMONS_API, LIBRARY, PKG_DATA
from .fusion import Evidence

ROOTS = {
    "맨홀 뚜껑": ["Category:Manhole covers in South Korea"],
    "버스": ["Category:Buses in South Korea"],
    "버스 정류장": ["Category:Bus stops in South Korea"],
    "택시": ["Category:Taxis in South Korea"],
    "도로 표지": ["Category:Road signs in South Korea"],
    "보도블록·가로시설": ["Category:Street furniture in South Korea"],
}
DIR = LIBRARY / "cues"
DIR.mkdir(parents=True, exist_ok=True)
progress: dict = {"running": False}
_lock = threading.Lock()

_PROV_EN = {
    "seoul": "서울특별시", "busan": "부산광역시", "daegu": "대구광역시", "incheon": "인천광역시",
    "gwangju": "광주광역시", "daejeon": "대전광역시", "ulsan": "울산광역시", "sejong": "세종특별자치시",
    "gyeonggi": "경기도", "gangwon": "강원도", "north chungcheong": "충청북도", "south chungcheong": "충청남도",
    "north jeolla": "전라북도", "south jeolla": "전라남도", "north gyeongsang": "경상북도",
    "south gyeongsang": "경상남도", "jeju": "제주특별자치도",
}


@lru_cache(maxsize=1)
def _muni_en() -> dict[str, tuple[str, str]]:
    """영어 이름 → (level, 2013 한글 이름). 구 이름은 같은 이름이 많아서 시·군만."""
    d = json.loads((PKG_DATA / "municipalities.geojson").read_text(encoding="utf-8"))
    out = {}
    for f in d["features"]:
        en = f["properties"]["name_eng"].lower()
        if en.endswith(("-si", "-gun")):
            out[re.sub(r"-(si|gun)$", "", en)] = ("municipality", f["properties"]["name"])
    return out


def region_from_title(title: str):
    t = title.lower().replace("category:", "")
    for en, ko in sorted(_PROV_EN.items(), key=lambda x: -len(x[0])):
        if re.search(rf"\b{en}\b", t):
            return ("province", ko)
    for en, v in _muni_en().items():
        if re.search(rf"\b{re.escape(en)}\b", t):
            return v
    return None


def _members(cat: str, kind: str, limit: int = 200) -> list[dict]:
    data = netio.get_json(COMMONS_API, {
        "action": "query", "list": "categorymembers", "cmtitle": cat, "cmtype": kind,
        "cmlimit": limit, "format": "json", "formatversion": 2,
    }, kind="commons", gap=0.25, ttl_days=30)
    return (data or {}).get("query", {}).get("categorymembers", [])


def build(log=print, per_cat: int = 60):
    if not _lock.acquire(blocking=False):
        raise RuntimeError("이미 만드는 중입니다.")
    try:
        progress.update(running=True, stage="분류 찾는 중", done=0, total=0, started=time.time())
        targets = []  # (cue, level, name, category)
        for cue, roots in ROOTS.items():
            stack = [(r, 0) for r in roots]
            seen = set()
            while stack:
                cat, depth = stack.pop()
                if cat in seen:
                    continue
                seen.add(cat)
                reg = region_from_title(cat)
                if reg:
                    targets.append((cue, reg[0], reg[1], cat))
                if depth < 2:
                    stack += [(m["title"], depth + 1) for m in _members(cat, "subcat")]
        progress.update(stage="예시 사진 받는 중", total=len(targets))
        E, M = [], []
        for i, (cue, level, name, cat) in enumerate(targets):
            files = [m for m in _members(cat, "file", per_cat) if "pageid" in m]
            items = reflib.commons_resolve([{"id": f"c{m['pageid']}", "pageid": m["pageid"], "title": m["title"],
                                             "lat": 0, "lon": 0} for m in files])
            ims = [reflib._fetch_thumb(it["thumb"]) for it in items]
            ok = [(it, im) for it, im in zip(items, ims) if im is not None]
            if ok:
                E.append(vision.embed_images([im for _, im in ok]))
                M += [{"cue": cue, "level": level, "name": name, "cat": cat, "thumb": it["thumb"]} for it, _ in ok]
            progress.update(done=i + 1)
        if E:
            np.save(DIR / "cues.npy", np.concatenate(E).astype(np.float16))
            (DIR / "cues.json").write_text(json.dumps(M, ensure_ascii=False), encoding="utf-8")
        progress.update(stage=f"완료: 예시 {len(M)}장, 분류 {len(targets)}개")
        _load.cache_clear()
    finally:
        progress["running"] = False
        _lock.release()


@lru_cache(maxsize=1)
def _load():
    p = DIR / "cues.npy"
    if not p.exists():
        return None, []
    return np.load(p).astype(np.float32), json.loads((DIR / "cues.json").read_text(encoding="utf-8"))


def count() -> int:
    return len(_load()[1])


def evidence(q: np.ndarray) -> list[Evidence]:
    E, M = _load()
    if E is None or not len(M):
        return []
    sims = (E @ q.astype(np.float32).T).max(1)
    out = []
    for cue in {m["cue"] for m in M}:
        idx = [i for i, m in enumerate(M) if m["cue"] == cue]
        top = sorted(idx, key=lambda i: -sims[i])[:7]
        if sims[top[0]] < 0.80:
            continue
        votes: dict[tuple, float] = {}
        for i in top:
            votes[(M[i]["level"], M[i]["name"])] = votes.get((M[i]["level"], M[i]["name"]), 0) + float(sims[i])
        (level, name), v = max(votes.items(), key=lambda t: t[1])
        share = v / sum(votes.values())
        if share < 0.5:
            continue
        s = min(2.0, (float(sims[top[0]]) - 0.78) / 0.1 * 2.0) * share
        out.append(Evidence(f"cue:{cue}", "지자체-시설물",
                            f"{cue} 모양이 {name} 예시와 닮음 (유사도 {sims[top[0]]:.2f})",
                            s, regions=[(level, name, 1.0)], penalize=False,
                            detail={"examples": [M[i]["thumb"] for i in top[:3]]}))
    return out
