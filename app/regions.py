"""한국 행정구역 경계(시·도, 시·군·구)와 지역 표: 지역번호, 우편번호.

경계 데이터: KOSTAT 2013 센서스용 행정구역경계 (southkorea/southkorea-maps, 자유 이용).
2013년 이후 바뀐 점은 CURRENT_NAME 표로 이름만 맞춤 (경계 자체는 2013년 기준).
지역번호 예외 목록은 Oldcircle/geo-sleuth regions/kr (MIT, ko.wikipedia 출처)를 따름.
"""
from __future__ import annotations

import json
import math
import re
from functools import lru_cache

from .config import PKG_DATA

# 2013년 이름 → 지금 부르는 이름
CURRENT_NAME = {
    "강원도": "강원특별자치도",
    "전라북도": "전북특별자치도",
    "광주광역시": "광주(전남광주통합특별시)",
    "전라남도": "전남(전남광주통합특별시)",
}


def display(name: str) -> str:
    return CURRENT_NAME.get(name, name)


class Area:
    __slots__ = ("code", "name", "province", "rings", "bbox", "center", "area_km2")

    def __init__(self, code, name, province, rings):
        self.code, self.name, self.province, self.rings = code, name, province, rings
        xs = [p[0] for r in rings for p in r]
        ys = [p[1] for r in rings for p in r]
        self.bbox = (min(ys), min(xs), max(ys), max(xs))  # s, w, n, e
        # 가장 큰 고리의 무게중심을 대표점으로
        big = max(rings, key=lambda r: abs(_ring_area(r)))
        self.center = _ring_centroid(big)
        self.area_km2 = sum(abs(_ring_area(r)) for r in rings) * (111.32**2) * math.cos(
            math.radians(self.center[0])
        )

    def contains(self, lat: float, lon: float) -> bool:
        s, w, n, e = self.bbox
        if not (s <= lat <= n and w <= lon <= e):
            return False
        inside = False
        for ring in self.rings:  # 짝홀 규칙: 구멍과 섬을 함께 처리
            if _in_ring(lon, lat, ring):
                inside = not inside
        return inside

    def to_json(self):
        return {"name": display(self.name), "raw": self.name, "center": self.center}


def _ring_area(r):
    a = 0.0
    for (x0, y0), (x1, y1) in zip(r, r[1:] + r[:1]):
        a += x0 * y1 - x1 * y0
    return a / 2


def _ring_centroid(r):
    a = _ring_area(r)
    if abs(a) < 1e-12:
        return (sum(p[1] for p in r) / len(r), sum(p[0] for p in r) / len(r))
    cx = cy = 0.0
    for (x0, y0), (x1, y1) in zip(r, r[1:] + r[:1]):
        f = x0 * y1 - x1 * y0
        cx += (x0 + x1) * f
        cy += (y0 + y1) * f
    return (cy / (6 * a), cx / (6 * a))


def _in_ring(x, y, ring) -> bool:
    inside = False
    j = len(ring) - 1
    for i in range(len(ring)):
        xi, yi = ring[i]
        xj, yj = ring[j]
        if (yi > y) != (yj > y) and x < (xj - xi) * (y - yi) / (yj - yi + 1e-15) + xi:
            inside = not inside
        j = i
    return inside


def _rings(geom):
    if geom["type"] == "Polygon":
        return [[tuple(p) for p in r] for r in geom["coordinates"]]
    out = []
    for poly in geom["coordinates"]:
        out += [[tuple(p) for p in r] for r in poly]
    return out


@lru_cache(maxsize=1)
def provinces() -> list[Area]:
    d = json.loads((PKG_DATA / "provinces.geojson").read_text(encoding="utf-8"))
    return [
        Area(f["properties"]["code"], f["properties"]["name"], f["properties"]["name"], _rings(f["geometry"]))
        for f in d["features"]
    ]


@lru_cache(maxsize=1)
def municipalities() -> list[Area]:
    prov_by_code = {p.code: p.name for p in provinces()}
    d = json.loads((PKG_DATA / "municipalities.geojson").read_text(encoding="utf-8"))
    out = []
    for f in d["features"]:
        pr = f["properties"]
        out.append(Area(pr["code"], pr["name"], prov_by_code.get(pr["code"][:2], ""), _rings(f["geometry"])))
    return out


def province_of(lat: float, lon: float) -> str | None:
    for p in provinces():
        if p.contains(lat, lon):
            return p.name
    return None


def municipality_of(lat: float, lon: float) -> Area | None:
    for m in municipalities():
        if m.contains(lat, lon):
            return m
    return None


def near_land(lat: float, lon: float, km: float = 15.0) -> bool:
    """격자 칸이 땅(또는 해안 가까이)인지: 시·군·구 경계 상자에서 km 안쪽이면 참."""
    dlat = km / 111.0
    dlon = km / (111.0 * math.cos(math.radians(lat)))
    for m in municipalities():
        s, w, n, e = m.bbox
        if s - dlat <= lat <= n + dlat and w - dlon <= lon <= e + dlon:
            return True
    return False


# ---------------------------------------------------------------- 이름 찾기

_SUFFIX = re.compile(r"(특별자치시|특별자치도|특별시|광역시|자치시|자치도|시|군|구|도)$")


def _short(name: str) -> str:
    """'수원시장안구' → '장안구'처럼 붙은 이름도 처리할 수 있게 접미사 앞부분만."""
    return _SUFFIX.sub("", name)


@lru_cache(maxsize=1)
def _muni_index():
    idx: dict[str, list[Area]] = {}
    for m in municipalities():
        idx.setdefault(m.name, []).append(m)
        # '수원시장안구' 같은 구 이름은 끝 '○○구'로도 찾게 함
        mm = re.search(r"([가-힣]+[시군])([가-힣]+구)$", m.name)
        if mm:
            idx.setdefault(mm.group(2), []).append(m)
            idx.setdefault(mm.group(1), []).append(m)
    return idx


def find_municipality(token: str) -> list[Area]:
    """'해운대구', '해운대' 같은 글자를 시·군·구 경계로 바꿈. 동명이 여럿이면 모두."""
    idx = _muni_index()
    if token in idx:
        return idx[token]
    if len(token) >= 2:
        for suf in ("구", "시", "군"):
            if token + suf in idx:
                return idx[token + suf]
    return []


def find_province(token: str) -> list[Area]:
    out = []
    for p in provinces():
        names = {p.name, _short(p.name), display(p.name)}
        if token in names:
            out.append(p)
    # 줄임말 (서울, 부산, 경기, 경남 ...)
    short_map = {
        "서울": "서울특별시", "부산": "부산광역시", "대구": "대구광역시", "인천": "인천광역시",
        "광주": "광주광역시", "대전": "대전광역시", "울산": "울산광역시", "세종": "세종특별자치시",
        "경기": "경기도", "강원": "강원도", "충북": "충청북도", "충남": "충청남도",
        "전북": "전라북도", "전남": "전라남도", "경북": "경상북도", "경남": "경상남도", "제주": "제주특별자치도",
    }
    if not out and token in short_map:
        out = [p for p in provinces() if p.name == short_map[token]]
    return out


# ---------------------------------------------------------------- 지역번호

# 번호 → [(2013 시·도 이름, 가중치, 설명)]  (가중치 1 = 주 지역, 0.3 = 예외 지역)
AREA_CODES: dict[str, list[tuple[str, float, str]]] = {
    "02": [("서울특별시", 1, ""), ("경기도", 0.3, "과천·광명 등 일부")],
    "031": [("경기도", 1, "")],
    "032": [("인천광역시", 1, ""), ("경기도", 0.3, "부천 등")],
    "033": [("강원도", 1, "")],
    "041": [("충청남도", 1, ""), ("세종특별자치시", 0.3, "2012년 전 간판")],
    "042": [("대전광역시", 1, ""), ("충청남도", 0.3, "계룡 등"), ("충청북도", 0.2, "청주 일부")],
    "043": [("충청북도", 1, "")],
    "044": [("세종특별자치시", 1, "")],
    "051": [("부산광역시", 1, "")],
    "052": [("울산광역시", 1, "")],
    "053": [("대구광역시", 1, ""), ("경상북도", 0.3, "경산·칠곡 일부")],
    "054": [("경상북도", 1, ""), ("대구광역시", 0.3, "군위군")],
    "055": [("경상남도", 1, ""), ("울산광역시", 0.2, "울주 일부")],
    "061": [("전라남도", 1, "")],
    "062": [("광주광역시", 1, "")],
    "063": [("전라북도", 1, "")],
    "064": [("제주특별자치도", 1, "")],
}

_PHONE = re.compile(r"(?<!\d)\(?(0\d{1,2})\)?[\s.\-~]{0,2}(\d{3,4})[\s.\-~]{0,2}(\d{4})(?!\d)")


def phones_in(text: str) -> list[tuple[str, str]]:
    """글자 속 유선 전화번호 → [(지역번호, 원문)]. 010·070·15xx는 빼고 돌려줌."""
    out = []
    for m in _PHONE.finditer(text):
        code = m.group(1)
        if code in AREA_CODES:
            out.append((code, m.group(0)))
    return out


# ---------------------------------------------------------------- 우편번호 (2015년 5자리)

POSTAL_RANGES = [
    (1, 9, "서울특별시"), (10, 20, "경기도"), (21, 23, "인천광역시"), (24, 26, "강원도"),
    (27, 29, "충청북도"), (30, 30, "세종특별자치시"), (31, 33, "충청남도"), (34, 35, "대전광역시"),
    (36, 40, "경상북도"), (41, 43, "대구광역시"), (44, 45, "울산광역시"), (46, 49, "부산광역시"),
    (50, 53, "경상남도"), (54, 56, "전라북도"), (57, 60, "전라남도"), (61, 62, "광주광역시"),
    (63, 63, "제주특별자치도"),
]


def postal_province(code: str) -> str | None:
    if not re.fullmatch(r"\d{5}", code):
        return None
    head = int(code[:2])
    for a, b, name in POSTAL_RANGES:
        if a <= head <= b:
            return name
    return None
