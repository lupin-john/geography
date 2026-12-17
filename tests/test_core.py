import json
import math

import numpy as np
import pytest
from PIL import Image, ImageDraw

from app import fusion, netio, regions, reflib, sun, terrain, textclues, verify
from app.fusion import Evidence

SEOUL = (37.5665, 126.9780)
BUSAN_HAEUNDAE = (35.1631, 129.1635)


# ---------------------------------------------------------------- 지역 표

def test_regions_lookup():
    assert regions.province_of(*BUSAN_HAEUNDAE) == "부산광역시"
    assert regions.province_of(33.4996, 126.5312) == "제주특별자치도"
    assert regions.province_of(35.0, 124.6) is None  # 바다
    assert [m.name for m in regions.find_municipality("해운대구")] == ["해운대구"]
    assert len(regions.find_municipality("중구")) >= 5  # 같은 이름이 여러 곳
    assert regions.find_province("경남")[0].name == "경상남도"


def test_phone_and_postal():
    got = regions.phones_in("예약 051-747-1234 / 휴대폰 010-1234-5678 / 1588-0000 / (02)312 3456")
    assert [c for c, _ in got] == ["051", "02"]
    assert regions.postal_province("48095") == "부산광역시"
    assert regions.postal_province("63309") == "제주특별자치도"
    assert regions.postal_province("1234") is None


def test_table_evidence():
    evs = textclues.table_evidence(["문의 051-747-1234", "해운대구청", "양산 23km", "우편번호 48095"])
    groups = {e.group for e in evs}
    assert {"phone:051", "postal:48095", "sign:양산"} <= groups


def test_road_regex_split():
    m = textclues._ROAD.search("마린시티2로 38")
    assert m.group(1) == "마린시티2로" and m.group(2) == "38"
    m = textclues._ROAD.search("해운대로570번길 11")
    assert m.group(1) == "해운대로570번길" or (m.group(1) + (m.group(2) or "")).startswith("해운대로570번길")
    assert textclues._bad_road("그대로") and not textclues._bad_road("세종대로")


def test_name_candidates_skip_noise():
    c = textclues.name_candidates(["GS25", "문의 051-747-1234", "해운대구", "동백섬 횟집", "주차장"])
    assert "동백섬" in c and "GS25" not in c and "주차장" not in c and "해운대구" not in c


# ---------------------------------------------------------------- 지도 대조 (가짜 응답)

@pytest.fixture
def fake_net(monkeypatch):
    calls = {"overpass": [], "get": []}
    db = {
        "달맞이카페": [(35.1590, 129.1780)],
        "해운대전통시장": [(35.1625, 129.1620)],
        "동백섬": [(35.1530, 129.1520)],
    }

    def fake_post(ep, body):
        calls["overpass"].append(body)
        for name, pts in db.items():
            if f'"{name}"' in body or f'"^{name}"' in body:
                els = [{"type": "count", "tags": {"total": str(len(pts))}}]
                els += [{"type": "node", "lat": a, "lon": b} for a, b in pts]
                return {"elements": els}
        if '"highway"' in body and "구남로" in body:
            return {"elements": [{"type": "way", "center": {"lat": 35.1625, "lon": 129.1610}}]}
        return {"elements": [{"type": "count", "tags": {"total": "0"}}]}

    def fake_get(url, params):
        calls["get"].append((url, params))
        if "nominatim" in url:
            return []
        return {}

    monkeypatch.setattr(netio, "_http_post", fake_post)
    monkeypatch.setattr(netio, "_http_get", fake_get)
    monkeypatch.setattr(netio, "CACHE", netio.CACHE)  # 캐시는 임시 폴더
    return calls


def test_text_to_location(fake_net):
    lines = ["달맞이카페", "해운대전통시장", "구남로", "TEL 051-742-0000"]
    evs = textclues.analyze(lines, log=lambda m: None)
    names = {e.group for e in evs}
    assert {"name:달맞이카페", "name:해운대전통시장", "road:구남로", "phone:051"} <= names
    r = fusion.rank(evs)
    top = r["candidates"][0]
    assert fusion.haversine((top["lat"], top["lon"]), (35.1625, 129.1620)) < 1500
    assert top["province"] == "부산광역시"
    assert r["confidence"]["tier"] in ("높음", "중간")


# ---------------------------------------------------------------- 단서 합치기

def test_fusion_independent_clues_add_up():
    a = Evidence("name:A", "t", "A", 4.0, points=[(37.50, 127.00, 150, 1), (35.10, 129.00, 150, 1)])
    b = Evidence("name:B", "t", "B", 4.0, points=[(35.1005, 129.0005, 150, 1)])
    c = Evidence("phone:051", "t", "051", 3.0, regions=[("province", "부산광역시", 1.0)])
    r = fusion.rank([a, b, c])
    top = r["candidates"][0]
    assert abs(top["lat"] - 35.10) < 0.01
    assert top["score"] > 8
    # 서울 후보는 051 단서 때문에 감점
    seoul = [x for x in r["candidates"] if abs(x["lat"] - 37.5) < 0.01][0]
    assert seoul["score"] < top["score"] - 5


def test_fusion_same_group_counts_once():
    a1 = Evidence("refphoto", "t", "a", 3.0, points=[(35.1, 129.0, 400, 1)])
    a2 = Evidence("refphoto", "t", "a", 3.0, points=[(35.1, 129.0, 400, 1)])
    r = fusion.rank([a1, a2])
    assert r["candidates"][0]["score"] == pytest.approx(3.0, abs=0.01)


def test_fusion_region_only():
    c = Evidence("phone:064", "t", "064", 3.0, regions=[("province", "제주특별자치도", 1.0)])
    r = fusion.rank([c])
    assert r["candidates"][0]["province"] == "제주특별자치도"


# ---------------------------------------------------------------- 태양

def test_sun_band():
    from datetime import datetime
    info, ev = sun.evidence(datetime(2026, 6, 21, 12, 30), 1.0, 0.25)  # 해 높이 약 76°
    assert info["sun_elevation"] == pytest.approx(76.0, abs=0.5)
    assert info["lat_band"] is not None


# ---------------------------------------------------------------- 참조 라이브러리

def _unit(v):
    return v / np.linalg.norm(v)


def test_reflib_store_search_evidence(monkeypatch):
    rng = np.random.default_rng(0)
    st = reflib.Store("commons")
    target = _unit(rng.normal(size=512))
    for i in range(1200):
        if i < 5:  # 같은 장소 사진 5장
            e = _unit(target + 0.015 * rng.normal(size=512))
            lat, lon = 35.1586 + i * 1e-4, 129.1604
        else:
            e = _unit(rng.normal(size=512))
            lat, lon = 37 + rng.random(), 127 + rng.random()
        st.add(e, {"id": f"c{i}", "lat": lat, "lon": lon, "title": f"File:{i}.jpg", "thumb": f"https://x/330px-{i}.jpg"})
    st.flush()
    assert len(st.ids()) == 1200
    m = reflib.search(np.stack([target, _unit(rng.normal(size=512))]), k=20)
    assert m[0]["id"] in {f"c{i}" for i in range(5)}
    ev = reflib.evidence(m)
    assert ev is not None and ev.strength > 2
    assert fusion.haversine(ev.points[0][:2], (35.1588, 129.1604)) < 400
    assert reflib.verify_url(m[0]).count("960px-") == 1


def test_reflib_grid_skips_sea():
    cells = reflib.grid((32.2, 127.2, 32.6, 127.6), 14)  # 제주 남쪽 먼 바다
    assert cells == []
    assert len(reflib.grid(reflib.AREAS["seoul"][1], 14)) >= 4


def test_reflib_build_resumes(monkeypatch):
    from app import vision
    calls = {"cell": 0}

    def fake_cell(lat, lon, side, depth=0):
        calls["cell"] += 1
        return [{"id": f"c9{calls['cell']}{k}", "pageid": 9, "title": "File:a.jpg", "lat": lat, "lon": lon} for k in range(3)]

    monkeypatch.setattr(reflib, "commons_cell", fake_cell)
    monkeypatch.setattr(reflib, "commons_resolve", lambda items, width=330: [dict(i, thumb="t", page="p") for i in items])
    monkeypatch.setattr(reflib, "_fetch_thumb", lambda url: Image.new("RGB", (64, 64)))
    monkeypatch.setattr(vision, "embed_images", lambda ims, batch=32: np.tile(_unit(np.ones(512)), (len(ims), 1)))
    reflib.build("daegu", "commons", log=lambda m: None)
    first = calls["cell"]
    assert first > 0 and reflib.status()["sources"]["commons"]["areas"]["daegu"]["finished"]
    reflib.build("daegu", "commons", log=lambda m: None)
    assert calls["cell"] == first  # 이미 받은 칸은 다시 묻지 않음


# ---------------------------------------------------------------- 정밀 확인

def _scene(seed):
    rng = np.random.default_rng(seed)
    im = Image.new("RGB", (640, 480), (200, 200, 200))
    d = ImageDraw.Draw(im)
    for _ in range(120):
        x, y = rng.integers(0, 600), rng.integers(0, 440)
        d.rectangle([x, y, x + rng.integers(8, 40), y + rng.integers(8, 40)],
                    fill=tuple(int(v) for v in rng.integers(0, 255, 3)))
    return im


def test_verify_inliers_same_vs_different():
    a = _scene(1)
    b = a.rotate(4, resample=Image.BICUBIC).resize((560, 420))
    c = _scene(2)
    assert verify.inliers(a, b) >= 40
    assert verify.inliers(a, c) < 25


# ---------------------------------------------------------------- 산 능선

def _fake_tile_factory(bumps):
    def tile(z, x, y):
        n = 2 ** z
        px = (np.arange(256) + 0.5)[None, :] / 256 + x
        py = (np.arange(256) + 0.5)[:, None] / 256 + y
        lon = px / n * 360 - 180
        lat = np.degrees(np.arctan(np.sinh(np.pi * (1 - 2 * py / n))))
        h = np.zeros((256, 256), np.float32)
        for blat, blon, hgt, sig_km in bumps:
            dy = (lat - blat) * 111.0
            dx = (lon - blon) * 111.0 * math.cos(math.radians(blat))
            h += hgt * np.exp(-(dx ** 2 + dy ** 2) / (2 * sig_km ** 2))
        return h
    return tile


def test_terrain_recovers_position(monkeypatch):
    lat0, lon0 = 35.80, 128.60
    bumps = [(35.86, 128.62, 900, 2.0), (35.84, 128.70, 700, 3.0), (35.88, 128.55, 600, 1.5), (35.83, 128.64, 300, 0.8)]
    monkeypatch.setattr(terrain, "_tile", _fake_tile_factory(bumps))
    true = (lat0 + 0.0081, lon0 + 0.0055)  # 후보 중심에서 약 1 km 떨어진 실제 위치
    dem = terrain.DEM(lat0 - 0.4, lon0 - 0.4, lat0 + 0.4, lon0 + 0.4)
    az = np.arange(0, 360, 1.0)
    hz = terrain.horizon(dem, *true, az)
    # 북북동(20°)을 화각 68°로 찍은 가짜 사진
    W, H, hfov, head = 720, 480, 68.0, 20.0
    f = W / (2 * math.tan(math.radians(hfov / 2)))
    xs = np.arange(W)
    a = np.interp((head + np.degrees(np.arctan((xs - W / 2) / f))) % 360, az, hz, period=360)
    rows = H / 2 - f * np.tan(np.radians(a + 1.0))
    img = np.zeros((H, W, 3), np.uint8)
    img[:] = (60, 80, 50)
    for x in range(W):
        img[: max(1, int(rows[x])), x] = (150, 190, 235)
    im = Image.fromarray(img)
    info, ev = terrain.run(im, [(lat0, lon0)], focal35=36 / (2 * math.tan(math.radians(hfov / 2))),
                           radius_m=1500, step_m=300)
    assert ev is not None, info
    assert fusion.haversine(ev.points[0][:2], true) < 700
    assert abs(((info["heading"] - head + 180) % 360) - 180) <= 6


def test_skyline_rejects_flat_or_no_sky():
    im = Image.new("RGB", (400, 300), (60, 60, 60))
    assert not terrain.photo_skyline(im).get("ok")


def test_fuzzy_misread_road_and_shop(monkeypatch):
    def fake_post(ep, body):
        if "시[0-9]?티[0-9]?로" in body:
            return {"elements": [{"type": "way", "center": {"lat": 35.1560, "lon": 129.1450}, "tags": {"name": "마린시티2로"}},
                                 {"type": "way", "center": {"lat": 37.0, "lon": 127.0}, "tags": {"name": "전혀다른로"}}]}
        if "불[0-9]?갈[0-9]?비" in body or "달[0-9]?맞[0-9]?이" in body:
            return {"elements": [{"type": "node", "lat": 35.1591, "lon": 129.1700, "tags": {"name": "달맞이숯불갈비"}}]}
        return {"elements": [{"type": "count", "tags": {"total": "0"}}]}

    def fake_get(url, params):
        if "nominatim" in url and params["q"] == "마린시티2로 38":
            return [{"lat": "35.1561", "lon": "129.1451"}]
        return []

    monkeypatch.setattr(netio, "_http_post", fake_post)
    monkeypatch.setattr(netio, "_http_get", fake_get)
    evs = textclues.analyze(["마련시티?로 38", "달맞이 솟불갈비"], log=lambda m: None)
    labels = " | ".join(e.label for e in evs)
    assert "마린시티2로 38" in labels and "달맞이숯불갈비" in labels, labels
    assert "전혀다른로" not in labels
    top = fusion.rank(evs)["candidates"][0]
    assert fusion.haversine((top["lat"], top["lon"]), (35.1561, 129.1451)) < 300
