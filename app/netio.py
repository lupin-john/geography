"""외부 지도 데이터 요청: OpenStreetMap(Nominatim, Overpass), 위키미디어 공용, 지형 타일.

- 모든 응답은 geo-data/cache 에 저장해 같은 질문을 다시 보내지 않음
- Nominatim 이용 규칙(초당 1회)을 지킴
- 실패하면 예외 대신 None 을 돌려주고, 이유는 last_error 에 남김
"""
from __future__ import annotations

import hashlib
import json
import threading
import time
from pathlib import Path

import requests

from .config import CACHE, NOMINATIM, OVERPASS, USER_AGENT

_session = requests.Session()
_session.headers["User-Agent"] = USER_AGENT
_lock = threading.Lock()
_last_call: dict[str, float] = {}
last_error: dict[str, str] = {}

# 테스트에서 바꿔 끼울 수 있는 함수 (오프라인 테스트용)
_http_get = None
_http_post = None


def _key(*parts) -> str:
    return hashlib.sha1(json.dumps(parts, ensure_ascii=False, sort_keys=True).encode()).hexdigest()


def _cache_path(kind: str, key: str) -> Path:
    p = CACHE / kind / key[:2]
    p.mkdir(parents=True, exist_ok=True)
    return p / f"{key}.json"


def _throttle(host: str, gap: float):
    with _lock:
        wait = _last_call.get(host, 0) + gap - time.time()
        if wait > 0:
            time.sleep(wait)
        _last_call[host] = time.time()


def get_json(url: str, params: dict | None = None, kind: str = "http", gap: float = 0.0,
             ttl_days: float = 60, timeout: int = 30, retries: int = 2):
    key = _key(url, params)
    cp = _cache_path(kind, key)
    if cp.exists() and time.time() - cp.stat().st_mtime < ttl_days * 86400:
        try:
            return json.loads(cp.read_text(encoding="utf-8"))
        except Exception:
            pass
    for attempt in range(retries + 1):
        try:
            if gap:
                _throttle(url.split("/")[2], gap)
            if _http_get:
                data = _http_get(url, params)
            else:
                r = _session.get(url, params=params, timeout=timeout)
                if r.status_code == 429:
                    time.sleep(5 * (attempt + 1))
                    continue
                r.raise_for_status()
                data = r.json()
            cp.write_text(json.dumps(data, ensure_ascii=False), encoding="utf-8")
            return data
        except Exception as e:  # noqa: BLE001
            last_error[kind] = f"{type(e).__name__}: {e}"[:300]
            time.sleep(1.5 * (attempt + 1))
    return None


def get_bytes(url: str, timeout: int = 30, retries: int = 2) -> bytes | None:
    for attempt in range(retries + 1):
        try:
            if _http_get:
                return _http_get(url, None)
            r = _session.get(url, timeout=timeout)
            if r.status_code == 429:
                time.sleep(5 * (attempt + 1))
                continue
            if r.status_code == 404:
                return None
            r.raise_for_status()
            return r.content
        except Exception as e:  # noqa: BLE001
            last_error["bytes"] = f"{type(e).__name__}: {e}"[:300]
            time.sleep(1.5 * (attempt + 1))
    return None


# ---------------------------------------------------------------- Nominatim

def nominatim_search(q: str, limit: int = 10) -> list[dict]:
    data = get_json(
        f"{NOMINATIM}/search",
        {"q": q, "format": "jsonv2", "countrycodes": "kr", "limit": limit,
         "accept-language": "ko", "addressdetails": 1},
        kind="nominatim", gap=1.1,
    )
    return data or []


# ---------------------------------------------------------------- Overpass

def overpass(ql: str, timeout: int = 90) -> dict | None:
    key = _key("overpass", ql)
    cp = _cache_path("overpass", key)
    if cp.exists():
        try:
            return json.loads(cp.read_text(encoding="utf-8"))
        except Exception:
            pass
    body = f"[out:json][timeout:{timeout}];{ql}"
    for ep in OVERPASS:
        try:
            _throttle(ep.split("/")[2], 1.0)
            if _http_post:
                data = _http_post(ep, body)
            else:
                r = _session.post(ep, data={"data": body}, timeout=timeout + 20)
                if r.status_code in (429, 504):
                    last_error["overpass"] = f"{ep}: HTTP {r.status_code}"
                    continue
                r.raise_for_status()
                data = r.json()
            if data.get("remark", "").startswith("runtime error"):
                last_error["overpass"] = data["remark"][:200]
                continue
            cp.write_text(json.dumps(data, ensure_ascii=False), encoding="utf-8")
            return data
        except Exception as e:  # noqa: BLE001
            last_error["overpass"] = f"{ep}: {type(e).__name__}: {e}"[:300]
    return None


def element_center(el: dict) -> tuple[float, float] | None:
    if "lat" in el:
        return el["lat"], el["lon"]
    c = el.get("center")
    if c:
        return c["lat"], c["lon"]
    return None


def ql_str(s: str) -> str:
    """Overpass "문자열" 안에 넣을 값 (정확히 같은 이름 찾기용)."""
    return s.replace("\\", "\\\\").replace('"', '\\"')


def ql_re(s: str) -> str:
    """Overpass 정규식 안에 넣을 값: 정규식 특수문자를 글자 그대로로."""
    out = []
    for ch in s:
        if ch in '\\"':
            out.append("\\" + ch)
        elif ch in ".^$*+?()[]{}|":
            out.append("\\\\" + ch)
        else:
            out.append(ch)
    return "".join(out)
