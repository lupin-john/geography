"""단서 합치기: 각 단계가 낸 증거를 모아 후보 위치에 점수를 매김.

규칙 (원본 geo-sleuth board.py의 생각을 단순화)
- 같은 group 안의 증거는 서로 독립이 아니므로 그 후보에 가장 잘 맞는 하나만 셈
- 서로 다른 group은 더함 → 독립된 단서가 같은 곳을 가리킬수록 점수가 커짐
- 지역(시·도, 시·군·구) 증거는 '그 안이면 +, 밖이면 약하게 −'
- 인구나 유명함은 점수에 넣지 않음
"""
from __future__ import annotations

import math
from dataclasses import asdict, dataclass, field

from . import regions


@dataclass
class Evidence:
    group: str                      # 독립성 단위 (같은 group은 하나만 셈)
    source: str                     # 어느 단계가 냈는지
    label: str                      # 사람이 읽을 설명
    strength: float                 # 0~10, 얼마나 믿을 만한지
    points: list = field(default_factory=list)    # [(lat, lon, radius_m, w)]
    regions: list = field(default_factory=list)   # [(level, raw_name, w)]  level: province|municipality
    lat_band: tuple | None = None   # (남, 북) 위도 범위
    detail: dict = field(default_factory=dict)
    penalize: bool = True           # 지역 밖이면 감점할지 (약한 장면 단서는 감점 안 함)

    def to_json(self):
        d = asdict(self)
        d["points"] = [list(p) for p in self.points][:30]
        return d


def haversine(a, b) -> float:
    la1, lo1, la2, lo2 = map(math.radians, (a[0], a[1], b[0], b[1]))
    h = math.sin((la2 - la1) / 2) ** 2 + math.cos(la1) * math.cos(la2) * math.sin((lo2 - lo1) / 2) ** 2
    return 2 * 6371000 * math.asin(math.sqrt(h))


_muni_cache: dict = {}


def _muni(lat, lon):
    k = (round(lat, 3), round(lon, 3))
    if k not in _muni_cache:
        m = regions.municipality_of(lat, lon)
        _muni_cache[k] = (m.name if m else None, m.province if m else regions.province_of(lat, lon))
    return _muni_cache[k]


def contribution(e: Evidence, lat: float, lon: float) -> float:
    best = None
    if e.points:
        v = 0.0
        for plat, plon, r, w in e.points:
            d = haversine((lat, lon), (plat, plon))
            if d < 4 * r:
                v = max(v, e.strength * w * math.exp(-0.5 * (d / max(r, 1)) ** 2))
        best = v
    if e.regions:
        mname, pname = _muni(lat, lon)
        inside = 0.0
        for level, name, w in e.regions:
            hit = (level == "municipality" and name == mname) or (level == "province" and name == pname)
            if hit:
                inside = max(inside, w)
        v = e.strength * inside if inside > 0 else (-0.5 * e.strength if e.penalize else 0.0)
        best = v if best is None else max(best, v)
    if e.lat_band:
        lo, hi = e.lat_band
        v = e.strength if lo <= lat <= hi else -0.5 * e.strength
        best = v if best is None else max(best, v)
    return best or 0.0


def _seed_points(evs: list[Evidence]) -> list[tuple[float, float]]:
    seeds = []
    for e in evs:
        for plat, plon, r, w in e.points:
            if w * e.strength >= 0.3:
                seeds.append((plat, plon))
    if not seeds:  # 지역 단서만 있으면 그 지역 중심을 후보로
        names = {(lv, n) for e in evs for lv, n, w in e.regions}
        for lv, n in names:
            pool = regions.municipalities() if lv == "municipality" else regions.provinces()
            for a in pool:
                if a.name == n:
                    seeds.append(a.center)
    # 500 m 안쪽은 하나로 합침
    merged: list[tuple[float, float]] = []
    for s in seeds:
        if all(haversine(s, m) > 500 for m in merged):
            merged.append(s)
    return merged[:4000]


def rank(evs: list[Evidence], top: int = 8) -> dict:
    groups: dict[str, list[Evidence]] = {}
    for e in evs:
        groups.setdefault(e.group, []).append(e)

    cands = []
    for lat, lon in _seed_points(evs):
        total, parts = 0.0, []
        for g, items in groups.items():
            vals = [(contribution(e, lat, lon), e) for e in items]
            # 가장 잘 맞는 하나만 셈 (모두 반대면 가장 약한 반대)
            v, e = max(vals, key=lambda t: t[0])
            if abs(v) >= 0.05:
                total += v
                parts.append({"group": g, "label": e.label, "source": e.source, "score": round(v, 2)})
        cands.append({"lat": lat, "lon": lon, "score": total, "parts": sorted(parts, key=lambda p: -p["score"])})

    cands.sort(key=lambda c: -c["score"])
    # 너무 가까운 후보는 하나만 남김 (같은 곳을 여러 번 보여주지 않게)
    picked: list[dict] = []
    for c in cands:
        if all(haversine((c["lat"], c["lon"]), (p["lat"], p["lon"])) > 1500 for p in picked):
            picked.append(c)
        if len(picked) >= top:
            break

    for c in picked:
        m, p = _muni(c["lat"], c["lon"])
        c["municipality"] = m
        c["province"] = regions.display(p) if p else None
        # 오차 반경: 이 후보를 지지한 점 증거 중 가장 작은 반경
        rs = []
        for e in evs:
            for plat, plon, r, w in e.points:
                if haversine((c["lat"], c["lon"]), (plat, plon)) < 2 * r and e.strength * w >= 1:
                    rs.append(r)
        c["radius_m"] = int(min(rs)) if rs else None
        c["score"] = round(c["score"], 2)

    regions_rank = _region_rank(cands)
    conf = _confidence(picked)
    return {"candidates": picked, "regions": regions_rank, "confidence": conf}


def _region_rank(cands: list[dict]) -> list[dict]:
    best: dict[str, float] = {}
    for c in cands:
        m, p = _muni(c["lat"], c["lon"])
        key = f"{regions.display(p) if p else '?'} {m or ''}".strip()
        best[key] = max(best.get(key, -1e9), c["score"])
    return [{"name": k, "score": round(v, 2)} for k, v in sorted(best.items(), key=lambda t: -t[1])[:10]]


def _confidence(picked: list[dict]) -> dict:
    if not picked or picked[0]["score"] <= 0.5:
        return {"tier": "모름", "text": "위치를 좁힐 만한 단서가 부족합니다."}
    s1 = picked[0]["score"]
    s2 = picked[1]["score"] if len(picked) > 1 else 0.0
    n_indep = sum(1 for p in picked[0]["parts"] if p["score"] >= 1)
    if s1 >= 6 and s1 - s2 >= 2 and n_indep >= 2:
        return {"tier": "높음", "text": f"서로 다른 단서 {n_indep}개가 같은 곳을 가리킵니다."}
    if s1 >= 3 and s1 - s2 >= 1:
        return {"tier": "중간", "text": "가장 유력하지만 다른 후보도 남아 있습니다."}
    return {"tier": "낮음", "text": "후보끼리 점수 차이가 작습니다. 아래 후보를 함께 확인하세요."}
