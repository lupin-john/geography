"""읽은 글자에서 위치 단서 뽑기 (한국).

1. 유선 전화번호 → 지역번호 → 시·도
2. 우편번호 → 시·도
3. 시·군·구 이름 (이정표 '부산 35km' 같은 거리 표시는 따로 처리)
4. 동·읍·면 이름 → OpenStreetMap 위치
5. 도로명(○○로, ○○길) → 같은 이름 도로 위치 / 건물번호까지 있으면 정확한 주소
6. 가게·건물·아파트 이름 → OpenStreetMap에서 같은 이름 위치
   서로 다른 이름 2개 이상이 한 거리에 모이면 점수가 크게 오름 (fusion에서 자동)
"""
from __future__ import annotations

import difflib
import math
import re

from . import netio, regions
from .fusion import Evidence, haversine

HANGUL = re.compile(r"[가-힣]")

# 위치 정보가 거의 없는 흔한 단어
STOP = set("""
주차 주차장 출구 입구 금연 영업 영업중 할인 전화 문의 오픈 세일 화장실 안내 매장 공사 위험 주의 금지 정문 후문
대표 전문 상담 예약 배달 포장 신규 오픈기념 임대 매매 분양 사무실 상가 시장 식당 카페 커피 치킨 피자 맥주 노래방
횟집 고깃집 분식 국밥 한식 중식 일식 양식 미용실 세탁소 부동산 공인중개사 철물점 정육점 반찬
병원 의원 치과 약국 한의원 학원 교회 성당 마트 슈퍼 편의점 은행 우체국 경찰서 소방서 주민센터 행정복지센터 구청 시청
대한민국 한국 서울 부산 대구 인천 광주 대전 울산 세종 경기 강원 충북 충남 전북 전남 경북 경남 제주 지하철 버스 정류장
택시 승강장 방면 방향 하차 승차 환승 노선 시간 운행 첫차 막차 요금 무료 유료 원 층 호 동 번지 출입 관계자외 외부인
open close sale coffee cafe parking exit entrance toilet bus stop hotel motel
""".split())

# 지점이 수백 곳이라 단독으로는 의미가 없는 체인 이름
CHAINS = set("""
gs25 cu 씨유 세븐일레븐 이마트24 이마트 홈플러스 롯데마트 스타벅스 starbucks 파리바게뜨 뚜레쥬르 올리브영 다이소 맥도날드
롯데리아 버거킹 kfc 투썸플레이스 투썸 이디야 메가커피 메가mgc커피 컴포즈커피 빽다방 할리스 폴바셋 배스킨라빈스 던킨
농협 nh농협 국민은행 kb국민은행 신한은행 우리은행 하나은행 기업은행 ibk기업은행 새마을금고 신협 우체국 하이마트
교촌치킨 bbq bhc 굽네치킨 네네치킨 맘스터치 서브웨이 subway 본죽 김밥천국 홍콩반점 sk텔레콤 kt lgu+ 삼성디지털프라자
""".split())

_ROAD = re.compile(r"([가-힣][가-힣0-9]{0,12}(?:대로|로|길))\s*(\d{1,4}(?:번길|번안길)?)?\s*(?:[-‐]\s*)?(\d{1,4})?")
_ROAD_WORDS = set("새로 그대로 따로 바로 서로 홀로 스스로 대로 도로 경로 진로 통로 항로 철로 활주로 하수로 미로 선로 차로 산책로 자전거길 골목길 오솔길 지름길 등산로 출입로 비상로 고속도로".split())


def _bad_road(name: str) -> bool:
    return name in _ROAD_WORDS or name.endswith(("으로", "에로", "차로", "고속도로"))
_DONG = re.compile(r"([가-힣]{1,8}\d?(?:동|읍|면|리|가))(?![가-힣])")
_KM = re.compile(r"([가-힣]{2,8})\s*(\d{1,3}(?:\.\d)?)\s*(?:km|㎞|키로)", re.I)
_POSTAL = re.compile(r"(?:우편번호|우\)|\(|\[)\s*(\d{5})\s*(?:\)|\])?")


def clean(t: str) -> str:
    return re.sub(r"[^\w가-힣\s\-().,&+/:]", " ", t).strip()


def tokens(lines: list[str]) -> list[str]:
    out = []
    for ln in lines:
        for w in re.split(r"[\s,./()\[\]:·|]+", ln):
            w = w.strip("-&+")
            if len(w) >= 2 and not w.isdigit():
                out.append(w)
    return out


# ---------------------------------------------------------------- 1~3: 표만 보고 판단

def table_evidence(lines: list[str]) -> list[Evidence]:
    evs: list[Evidence] = []
    text = "\n".join(lines)

    by_code: dict[str, list[str]] = {}
    for code, raw in regions.phones_in(text):
        by_code.setdefault(code, []).append(raw)
    for code, raws in by_code.items():
        regs = [("province", name, w) for name, w, _ in regions.AREA_CODES[code]]
        main = regions.display(regions.AREA_CODES[code][0][0])
        evs.append(Evidence(f"phone:{code}", "글자-전화번호", f"전화번호 {raws[0]} → 지역번호 {code} ({main})",
                            3.0, regions=regs, detail={"numbers": raws}))

    for m in _POSTAL.finditer(text):
        prov = regions.postal_province(m.group(1))
        if prov:
            evs.append(Evidence(f"postal:{m.group(1)}", "글자-우편번호", f"우편번호 {m.group(1)} → {regions.display(prov)}",
                                2.5, regions=[("province", prov, 1.0)]))

    seen = set()
    km_names = set()
    for m in _KM.finditer(text):  # 이정표: '부산 35km' → 여기서 35km쯤 떨어진 곳
        name, km = m.group(1), float(m.group(2))
        areas = regions.find_municipality(name) or regions.find_province(name)
        if areas and km >= 1:
            km_names.add(name)
            pts = [(a.center[0], a.center[1], km * 1000 * 0.9, 1.0) for a in areas[:3]]
            evs.append(Evidence(f"sign:{name}", "글자-이정표", f"이정표 '{name} {m.group(2)}km' → {name}에서 약 {km:g}km 거리",
                                1.0, points=pts))
            seen.add(name)

    for tok in tokens(lines):
        if tok in seen or tok in km_names:
            continue
        if re.search(r"(특별시|광역시|특별자치시|특별자치도|도)$", tok) and regions.find_province(tok):
            seen.add(tok)
            ps = regions.find_province(tok)
            evs.append(Evidence(f"admin:{tok}", "글자-지명", f"지명 '{tok}'", 1.5,
                                regions=[("province", p.name, 1.0) for p in ps]))
        elif re.search(r"(시|군|구)$", tok) and len(tok) >= 2:
            areas = regions.find_municipality(tok)
            if 0 < len(areas) <= 3:
                seen.add(tok)
                evs.append(Evidence(f"admin:{tok}", "글자-지명", f"지명 '{tok}' (같은 이름 {len(areas)}곳)",
                                    2.0 / len(areas), regions=[("municipality", a.name, 1.0) for a in areas]))
    return evs


# ---------------------------------------------------------------- 4~6: 지도 데이터 대조

KR_AREA = 'area["ISO3166-1"="KR"][admin_level=2]->.kr;'


def _cluster(points: list[tuple[float, float]], km: float) -> list[tuple[float, float, float]]:
    """가까운 점끼리 묶어 (중심 위도, 경도, 반경 m)."""
    groups: list[list[tuple[float, float]]] = []
    for p in points:
        for g in groups:
            if haversine(p, g[0]) < km * 1000:
                g.append(p)
                break
        else:
            groups.append([p])
    out = []
    for g in groups:
        lat = sum(p[0] for p in g) / len(g)
        lon = sum(p[1] for p in g) / len(g)
        r = max([haversine((lat, lon), p) for p in g] + [150])
        out.append((lat, lon, min(r, 3000)))
    return out


# ---------------------------------------------------------------- 글자를 잘못 읽었을 때 (비슷한 이름 찾기)

def _norm(t: str) -> str:
    return re.sub(r"[^0-9a-z가-힣]", "", t.lower())


def _anchor(part: str) -> str:
    """세 글자 조각 → 사이에 숫자가 빠졌어도 맞게 하는 정규식 (예: 시티로 → 시[0-9]?티[0-9]?로)."""
    return "[0-9]?".join(netio.ql_re(c) for c in part)


def similar(a: str, b: str) -> float:
    return difflib.SequenceMatcher(None, _norm(a), _norm(b)).ratio()


def fuzzy_lookup(text: str, road: bool, min_sim: float = 0.65) -> dict[str, list[tuple[float, float]]]:
    """OCR 글자와 비슷한 이름의 위치. 앞 세 글자, 뒤 세 글자로 후보를 모은 뒤 글자 닮음 정도로 거름."""
    n = re.sub(r"[^0-9가-힣]", "", text)
    han = re.sub(r"[^가-힣]", "", n)
    if len(han) < 3:
        return {}
    parts = {han[:3], han[-3:]}
    sel = 'way["highway"]' if road else "nwr"
    body = "".join(f'{sel}["name"~"{_anchor(p)}"](area.kr);' for p in parts)
    data = netio.overpass(f"{KR_AREA}({body});out tags center 400;")
    if not data:
        return {}
    out: dict[str, list[tuple[float, float]]] = {}
    for el in data.get("elements", []):
        name = (el.get("tags") or {}).get("name")
        c = netio.element_center(el)
        if name and c and similar(text, name) >= min_sim:
            out.setdefault(name, []).append(c)
    return out


def road_evidence(lines: list[str], log=print) -> list[Evidence]:
    evs = []
    seen = set()
    for ln in lines:
        for m in _ROAD.finditer(ln.replace(" ", "") if len(ln) < 20 else ln):
            name, sub, num = m.group(1), m.group(2), m.group(3)
            if len(name) < 3 or _bad_road(name) or name in seen:
                continue
            seen.add(name)
            if sub and sub.endswith("길"):
                full, number = name + sub, num
            else:
                full, number = name, sub
            data = netio.overpass(f'{KR_AREA}way["highway"]["name"="{netio.ql_str(full)}"](area.kr);out center 300;')
            if data is None:
                log(f"도로 '{full}' 조회 실패: {netio.last_error.get('overpass', '')}")
                continue
            found = {full: [c for c in (netio.element_center(e) for e in data.get("elements", [])) if c]}
            fuzzy = False
            if not found[full]:  # 잘못 읽었을 수 있음 → 비슷한 도로 이름
                found = fuzzy_lookup(full, road=True)
                fuzzy = True
            for rname, cents in sorted(found.items(), key=lambda t: -similar(full, t[0]))[:3]:
                if number:
                    q = f"{rname} {number}"
                    res = netio.nominatim_search(q, limit=5)
                    pts = [(float(r["lat"]), float(r["lon"]), 80, 1.0) for r in res]
                    if pts:
                        sim = similar(full, rname)
                        evs.append(Evidence(f"addr:{full} {number}", "글자-도로명주소",
                                            f"도로명주소 '{q}'" + (f" (읽은 글자 '{full}'와 비슷)" if fuzzy else ""),
                                            7.0 * sim / len(pts), points=pts))
                        continue
                inst = _cluster(cents, 2.5)
                if not inst:
                    continue
                sim = similar(full, rname)
                evs.append(Evidence(f"road:{full}", "글자-도로명",
                                    f"도로명 '{rname}' (같은 이름 도로 {len(inst)}곳)" + (f", 읽은 글자 '{full}'와 비슷" if fuzzy else ""),
                                    3.0 * sim / math.sqrt(len(inst)), points=[(a, b, r, 1.0) for a, b, r in inst[:80]]))
    return evs


def dong_evidence(lines: list[str]) -> list[Evidence]:
    evs = []
    seen = set()
    for tok in tokens(lines):
        m = _DONG.fullmatch(tok)
        if not m or tok in seen or tok in STOP or len(tok) < 3:
            continue
        seen.add(tok)
        res = [r for r in netio.nominatim_search(tok, limit=15)
               if r.get("addresstype") in ("quarter", "suburb", "neighbourhood", "village", "town", "hamlet", "city_district")
               or r.get("type") in ("administrative", "village", "suburb", "quarter", "neighbourhood")]
        if not res:
            continue
        pts = [(float(r["lat"]), float(r["lon"]), 1500, 1.0) for r in res]
        evs.append(Evidence(f"dong:{tok}", "글자-동네이름", f"동네 이름 '{tok}' (같은 이름 {len(pts)}곳)",
                            2.5 / math.sqrt(len(pts)), points=pts))
    if len(evs) > 8:
        evs = sorted(evs, key=lambda e: -e.strength)[:8]
    return evs


def _is_place_word(w: str) -> bool:
    return bool(regions.find_province(w) or regions.find_municipality(w) or _DONG.fullmatch(w))


def name_candidates(lines: list[str]) -> list[str]:
    cands = []
    for ln in lines:
        c = re.sub(r"\s+", " ", clean(ln))
        if regions.phones_in(c) or _KM.search(c) or _ROAD.search(c) or re.search(r"\d{3,}", c):
            continue  # 전화번호·주소·거리 표시 줄은 이름이 아님
        if any(_is_place_word(w) for w in c.split()):
            continue
        if 2 <= len(c) <= 20:
            cands.append(c)
            if " " in c:
                cands.append(c.replace(" ", ""))
    cands += tokens(lines)
    out = []
    for c in cands:
        k = c.lower()
        if k in STOP or k in CHAINS or c.isdigit() or c in out or _is_place_word(c):
            continue
        if _ROAD.fullmatch(c) or re.fullmatch(r"[\d\-\s()~.]+", c):
            continue
        han = len(HANGUL.findall(c))
        if han >= 2 or (han == 0 and re.fullmatch(r"[A-Za-z][A-Za-z0-9&' ]{3,}", c)):
            out.append(c)
    return out[:25]


def name_evidence(lines: list[str], log=print, max_queries: int = 16) -> list[Evidence]:
    evs = []
    queried = 0
    done_fuzzy: set[str] = set()
    for name in name_candidates(lines):
        if queried >= max_queries:
            break
        e = netio.ql_str(name)
        q = (f'{KR_AREA}nwr["name"="{e}"](area.kr)->.a;'
             f'nwr["name:ko"="{e}"](area.kr)->.b;(.a;.b;)->.c;.c out count;.c out center 60;')
        data = netio.overpass(q)
        queried += 1
        if data is None:
            log(f"이름 '{name}' 조회 실패: {netio.last_error.get('overpass', '')}")
            continue
        els = data.get("elements", [])
        count = next((int(x["tags"].get("total", 0)) for x in els if x.get("type") == "count"), 0)
        pts = [c for c in (netio.element_center(x) for x in els if x.get("type") != "count") if c]
        if pts and count <= 60:
            evs.append(Evidence(f"name:{name}", "글자-상호·건물명", f"이름 '{name}' (지도에 {count}곳)",
                                4.0 / (1 + math.log2(max(count, 1))), points=[(a, b, 150, 1.0) for a, b in pts]))
            continue
        # 정확히 같은 이름이 없으면: 간판이 더 길게 쓰였거나 글자를 잘못 읽은 경우 → 비슷한 이름
        key = _norm(name)
        if pts or len(HANGUL.findall(name)) < 3 or any(key in k or k in key for k in done_fuzzy):
            continue
        done_fuzzy.add(key)
        found = fuzzy_lookup(name, road=False, min_sim=0.7)
        queried += 1
        total = sum(len(v) for v in found.values())
        if not found or total > 60:
            continue
        best = max(found, key=lambda k: similar(name, k))
        sim = similar(name, best)
        pts = [c for k, v in found.items() for c in v if similar(name, k) >= sim - 0.05]
        evs.append(Evidence(f"name:{name}", "글자-상호·건물명",
                            f"이름 '{best}' (읽은 글자 '{name}'와 {sim:.0%} 비슷, 지도에 {len(pts)}곳)",
                            3.5 * sim / (1 + math.log2(len(pts))), points=[(a, b, 150, 1.0) for a, b in pts]))
    return evs


def analyze(lines: list[str], log=print, online: bool = True) -> list[Evidence]:
    lines = [clean(x) for x in lines if x and x.strip()]
    evs = table_evidence(lines)
    if online:
        evs += road_evidence(lines, log)
        evs += dong_evidence(lines)
        evs += name_evidence(lines, log)
    return evs
