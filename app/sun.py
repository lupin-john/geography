"""태양 위치와 그림자로 위도 범위 좁히기.

태양 계산 함수(_sun_core, _refraction, sun_position)는 Oldcircle/geo-sleuth sun.py (MIT)에서 가져옴.
사용: 촬영 시각(EXIF나 직접 입력)과 그림자 비율(물체 높이 : 그림자 길이)을 알면
그 순간 해 높이가 맞는 위도 범위를 계산 → 한국 안에서 남북 방향을 좁힘.
"""
from __future__ import annotations

import math
from datetime import datetime, timedelta, timezone

from .fusion import Evidence

_D = math.degrees
_R = math.radians


def _sun_core(dt_utc: datetime) -> tuple[float, float]:
    """Returns (solar declination °, equation of time in minutes)."""
    jd = dt_utc.timestamp() / 86400 + 2440587.5
    t = (jd - 2451545) / 36525
    l0 = (280.46646 + t * (36000.76983 + t * 0.0003032)) % 360
    m = 357.52911 + t * (35999.05029 - 0.0001537 * t)
    e = 0.016708634 - t * (0.000042037 + 0.0000001267 * t)
    c = (math.sin(_R(m)) * (1.914602 - t * (0.004817 + 0.000014 * t))
         + math.sin(_R(2 * m)) * (0.019993 - 0.000101 * t) + math.sin(_R(3 * m)) * 0.000289)
    app_long = l0 + c - 0.00569 - 0.00478 * math.sin(_R(125.04 - 1934.136 * t))
    obliq0 = 23 + (26 + (21.448 - t * (46.815 + t * (0.00059 - t * 0.001813))) / 60) / 60
    obliq = obliq0 + 0.00256 * math.cos(_R(125.04 - 1934.136 * t))
    decl = _D(math.asin(math.sin(_R(obliq)) * math.sin(_R(app_long))))
    y = math.tan(_R(obliq / 2)) ** 2
    eqt = 4 * _D(y * math.sin(2 * _R(l0)) - 2 * e * math.sin(_R(m))
                 + 4 * e * y * math.sin(_R(m)) * math.cos(2 * _R(l0))
                 - 0.5 * y * y * math.sin(4 * _R(l0)) - 1.25 * e * e * math.sin(2 * _R(m)))
    return decl, eqt


def _refraction(h: float) -> float:
    if h > 85:
        return 0.0
    te = math.tan(_R(h))
    if h > 5:
        r = 58.1 / te - 0.07 / te ** 3 + 0.000086 / te ** 5
    elif h > -0.575:
        r = 1735 + h * (-518.2 + h * (103.4 + h * (-12.79 + h * 0.711)))
    else:
        r = -20.772 / te
    return r / 3600


def sun_position(lat: float, lon: float, dt_utc: datetime, refraction: bool = True) -> tuple[float, float]:
    """(azimuth °, elevation angle °). dt_utc must carry the UTC time zone."""
    decl, eqt = _sun_core(dt_utc)
    minutes = dt_utc.hour * 60 + dt_utc.minute + dt_utc.second / 60 + dt_utc.microsecond / 6e7
    tst = (minutes + eqt + 4 * lon) % 1440
    ha = tst / 4 + 180 if tst / 4 < 0 else tst / 4 - 180
    cz = math.sin(_R(lat)) * math.sin(_R(decl)) + math.cos(_R(lat)) * math.cos(_R(decl)) * math.cos(_R(ha))
    zen = _D(math.acos(max(-1.0, min(1.0, cz))))
    elev = 90 - zen
    denom = math.cos(_R(lat)) * math.sin(_R(zen))
    if abs(denom) < 1e-9:
        az = 180.0
    else:
        ca = max(-1.0, min(1.0, (math.sin(_R(lat)) * math.cos(_R(zen)) - math.sin(_R(decl))) / denom))
        az = (_D(math.acos(ca)) + 180) % 360 if ha > 0 else (540 - _D(math.acos(ca))) % 360
    if refraction:
        elev += _refraction(elev)
    return az, elev


KST = timezone(timedelta(hours=9))


def elev_from_ratio(height: float, shadow: float) -> float:
    """물체 높이와 그림자 길이(같은 단위)로 해 높이(도)."""
    return _D(math.atan2(height, shadow))


def lat_band(dt_local: datetime, elev: float, tol: float = 2.0, lons=(125.5, 130.5),
             lats=(33.0, 38.7)) -> tuple[float, float] | None:
    """한국 시각 dt_local에 해 높이가 elev±tol 인 위도 범위 (한국 경도 안에서)."""
    dt = dt_local.replace(tzinfo=KST).astimezone(timezone.utc)
    ok = []
    lat = lats[0]
    while lat <= lats[1]:
        for lon in (lons[0], (lons[0] + lons[1]) / 2, lons[1]):
            _, e = sun_position(lat, lon, dt)
            if abs(e - elev) <= tol:
                ok.append(lat)
                break
        lat += 0.05
    if not ok:
        return None
    return (round(min(ok), 2), round(max(ok), 2))


def evidence(dt_local: datetime | None, height: float | None, shadow: float | None) -> tuple[dict, Evidence | None]:
    if not dt_local or not height or not shadow:
        return {}, None
    el = elev_from_ratio(height, shadow)
    band = lat_band(dt_local, el)
    info = {"sun_elevation": round(el, 1), "lat_band": band, "time": dt_local.strftime("%Y-%m-%d %H:%M")}
    if not band:
        info["note"] = "이 시각 한국 어디에서도 해 높이가 맞지 않음 (시각이나 측정을 확인하세요)"
        return info, None
    width = band[1] - band[0]
    if width >= 5:  # 한국 전체를 덮으면 의미 없음
        return info, None
    return info, Evidence("sun", "그림자", f"그림자로 잰 해 높이 {el:.0f}° → 위도 {band[0]}~{band[1]}°",
                          1.5, lat_band=band)
