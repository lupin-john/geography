"""사진 한 장을 처음부터 끝까지 분석하는 순서.

1 메타데이터 → 2 글자 읽기 → 3 글자 단서를 지도와 대조 → 4 장면·시설물 → 5 참조 사진 비교
→ 6 정밀 확인 → 7 1차 순위 → 8 산 능선 비교(후보 주변) → 9 그림자 → 10 최종 순위

한 단계가 실패해도 나머지는 계속 진행하고, 실패 이유를 결과에 남김.
무거운 결과(글자, 특징값)는 저장해 두어 '단서 추가 후 다시 분석'은 빠르게 끝남.
"""
from __future__ import annotations

import json
import time
import traceback
from pathlib import Path

import numpy as np

from . import cues, exifinfo, fusion, netio, ocr, reflib, sun, terrain, textclues, verify, vision
from .fusion import Evidence

STEPS = [
    ("exif", "사진 정보(EXIF)"),
    ("ocr", "글자 읽기"),
    ("text", "글자 단서 → 지도 대조"),
    ("scene", "장면·시설물 분석"),
    ("ref", "참조 사진 비교"),
    ("verify", "정밀 확인"),
    ("terrain", "산 능선 비교"),
    ("sun", "그림자 계산"),
    ("rank", "단서 합치기"),
]


class Job:
    def __init__(self, d: Path):
        self.dir = d
        self.state_p = d / "state.json"
        self.state = json.loads(self.state_p.read_text(encoding="utf-8")) if self.state_p.exists() else {}

    def save(self):
        tmp = self.state_p.with_suffix(".tmp")
        tmp.write_text(json.dumps(self.state, ensure_ascii=False, default=_js), encoding="utf-8")
        tmp.replace(self.state_p)

    def step(self, key, status, note=""):
        st = self.state.setdefault("steps", {})
        st[key] = {"status": status, "note": note, "t": time.time()}
        self.save()

    def msg(self, text):
        self.state["message"] = text
        self.save()


def _js(o):
    if isinstance(o, (np.floating, np.integer)):
        return o.item()
    if isinstance(o, np.ndarray):
        return o.tolist()
    if isinstance(o, tuple):
        return list(o)
    return str(o)


def _links(lat, lon):
    return {
        "google": f"https://www.google.com/maps?q={lat:.6f},{lon:.6f}",
        "kakao": f"https://map.kakao.com/link/map/후보,{lat:.6f},{lon:.6f}",
        "kakao_roadview": f"https://map.kakao.com/link/roadview/{lat:.6f},{lon:.6f}",
        "osm": f"https://www.openstreetmap.org/?mlat={lat:.6f}&mlon={lon:.6f}#map=17/{lat:.6f}/{lon:.6f}",
    }


def run(job: Job):
    d = job.dir
    photo_p = next(d.glob("photo.*"))
    opts = job.state.get("options", {})
    job.state.update(status="running", started=time.time(), error=None)
    job.state["steps"] = {}
    job.save()
    evs: list[Evidence] = []
    result: dict = {"notes": []}
    log = lambda m: result["notes"].append(m)  # noqa: E731

    def safe(key, fn):
        job.step(key, "running")
        job.msg(dict(STEPS)[key] + " 중…")
        try:
            note = fn() or ""
            job.step(key, "done", note)
        except Exception as e:  # noqa: BLE001
            job.step(key, "error", f"{type(e).__name__}: {e}"[:300])
            (d / "errors.log").open("a", encoding="utf-8").write(traceback.format_exc() + "\n")

    im = exifinfo.open_photo(photo_p)

    # 1. EXIF
    def s_exif():
        ex = exifinfo.read(photo_p)
        result["exif"] = ex
        if "lat" in ex:
            r = max(30.0, ex.get("gps_error_m", 30.0))
            evs.append(Evidence("exif", "EXIF-GPS", "사진에 저장된 GPS 좌표", 10.0, points=[(ex["lat"], ex["lon"], r, 1.0)]))
            return "GPS 좌표 있음"
        return "GPS 없음" + (f", 촬영 시각 {ex['datetime']}" if ex.get("datetime") else "")
    safe("exif", s_exif)

    # 2. OCR (저장된 결과가 있으면 재사용)
    ocr_p = d / "ocr.json"

    def s_ocr():
        if ocr_p.exists():
            items = json.loads(ocr_p.read_text(encoding="utf-8"))
        else:
            items = ocr.read_text(im, tiles=2 if max(im.size) > 1200 else 1, progress=job.msg)
            ocr_p.write_text(json.dumps(items, ensure_ascii=False), encoding="utf-8")
        result["ocr"] = items
        return f"글자 {len(items)}개"
    safe("ocr", s_ocr)

    # 3. 글자 단서
    def s_text():
        lines = [t["text"] for t in result.get("ocr", [])]
        extra = [x.strip() for x in (opts.get("extra_text") or "").splitlines() if x.strip()]
        lines += extra
        found = textclues.analyze(lines, log=log, online=True)
        for e in found:
            if any(x in e.label for x in extra):
                e.label += " (직접 입력)"
        evs.extend(found)
        result["text_errors"] = dict(netio.last_error)
        return f"단서 {len(found)}개"
    safe("text", s_text)

    # 4. 장면·시설물 + 특징값
    emb_p = d / "emb.npy"
    q = None

    def s_scene():
        nonlocal q
        if emb_p.exists():
            q = np.load(emb_p)
        else:
            q = vision.embed_images(vision.crops(im))
            np.save(emb_p, q)
        tags, sev, signals = vision.scene(q[0])
        result["scene"] = tags
        result["signals"] = signals
        evs.extend(sev)
        cev = cues.evidence(q)
        evs.extend(cev)
        return f"장면 태그 {len(tags)}개, 지역 단서 {len(sev) + len(cev)}개" + ("" if cues.count() else " (시설물 예시 없음)")
    safe("scene", s_scene)

    # 5. 참조 사진 비교
    matches: list[dict] = []

    def s_ref():
        nonlocal matches
        if q is None:
            return "특징값 없음"
        n = reflib.size()
        if not n:
            return "참조 라이브러리가 비어 있음 (라이브러리 화면에서 만들기)"
        matches = reflib.search(q, k=60)
        ev = reflib.evidence(matches)
        if ev:
            evs.append(ev)
        result["refmatches"] = matches[:24]
        return f"라이브러리 {n}장 중 가장 비슷함 {matches[0]['sim']:.2f}" if matches else "없음"
    safe("ref", s_ref)

    # 6. 정밀 확인
    def s_verify():
        if not matches or opts.get("fast"):
            return "건너뜀"
        res, ev = verify.run(im, matches, n=12, progress=job.msg)
        byid = {r["id"]: r["inliers"] for r in res}
        for m in result.get("refmatches", []):
            if m["id"] in byid:
                m["inliers"] = byid[m["id"]]
        if ev:
            evs.append(ev)
            return ev.label
        return f"{len(res)}장 확인, 같은 물체 없음"
    safe("verify", s_verify)

    # 7. 1차 순위 → 8. 산 능선
    def s_terrain():
        sig = result.get("signals", {})
        mountain = sig.get("view:먼 산 능선", 0) >= 0.3
        if not mountain and not opts.get("force_terrain"):
            return "먼 산이 안 보여서 건너뜀"
        first = fusion.rank(evs, top=3)["candidates"]
        if not first:
            result["terrain"] = {"note": "다른 단서로 후보가 생겨야 비교할 수 있음"}
            return "후보가 없어 건너뜀"
        centers = [(c["lat"], c["lon"]) for c in first]
        focal = result.get("exif", {}).get("focal35")
        info, ev = terrain.run(im, centers, focal, progress=job.msg)
        result["terrain"] = info
        if ev:
            evs.append(ev)
            return ev.label
        return info.get("reason") or info.get("note") or info.get("error") or "맞는 곳 없음"
    safe("terrain", s_terrain)

    # 9. 그림자
    def s_sun():
        sh = opts.get("shadow") or {}
        dt = exifinfo.parse_dt(sh.get("time")) or exifinfo.parse_dt(result.get("exif", {}).get("datetime"))
        info, ev = sun.evidence(dt, sh.get("height"), sh.get("shadow"))
        result["sun"] = info
        if ev:
            evs.append(ev)
            return ev.label
        return "그림자 측정값이 없어 건너뜀" if not sh else (info.get("note") or "범위가 넓어 사용 안 함")
    safe("sun", s_sun)

    # 10. 최종
    def s_rank():
        r = fusion.rank(evs, top=8)
        for c in r["candidates"]:
            c["links"] = _links(c["lat"], c["lon"])
        result["ranking"] = r
        result["evidence"] = [e.to_json() for e in evs]
        top = r["candidates"][0] if r["candidates"] else None
        return f"1위 {top['province'] or ''} {top['municipality'] or ''} (신뢰도 {r['confidence']['tier']})" if top else "후보 없음"
    safe("rank", s_rank)

    (d / "result.json").write_text(json.dumps(result, ensure_ascii=False, default=_js), encoding="utf-8")
    job.state.update(status="done", finished=time.time(), message="완료")
    job.save()
