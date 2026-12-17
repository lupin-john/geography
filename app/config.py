"""공통 설정: 데이터 폴더 위치와 외부 서비스 주소."""
from __future__ import annotations

import os
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
APP = ROOT / "app"
PKG_DATA = APP / "data"

# 사진·참조 라이브러리·모델·캐시는 모두 여기 저장 (GitHub에는 올라가지 않음)
DATA = Path(os.environ.get("GEO_DATA", ROOT / "geo-data"))
JOBS = DATA / "jobs"
LIBRARY = DATA / "library"
CACHE = DATA / "cache"
MODELS = DATA / "models"
for _p in (JOBS, LIBRARY, CACHE, MODELS):
    _p.mkdir(parents=True, exist_ok=True)

# 모델 파일도 geo-data 안에 받아 두어 Codespace를 다시 만들어도 남게 함
os.environ.setdefault("HF_HOME", str(MODELS / "hf"))
os.environ.setdefault("EASYOCR_MODULE_PATH", str(MODELS / "easyocr"))
os.environ.setdefault("TORCH_HOME", str(MODELS / "torch"))

USER_AGENT = os.environ.get(
    "GEO_UA", "my-geo/1.0 (personal photo geolocation tool; based on Oldcircle/geo-sleuth)"
)
NOMINATIM = os.environ.get("GEO_NOMINATIM", "https://nominatim.openstreetmap.org")
OVERPASS = [
    u.strip()
    for u in os.environ.get(
        "GEO_OVERPASS",
        "https://overpass-api.de/api/interpreter,"
        "https://overpass.private.coffee/api/interpreter,"
        "https://maps.mail.ru/osm/tools/overpass/api/interpreter",
    ).split(",")
    if u.strip()
]
COMMONS_API = "https://commons.wikimedia.org/w/api.php"
TERRAIN_TILES = "https://s3.amazonaws.com/elevation-tiles-prod/terrarium/{z}/{x}/{y}.png"
MAPILLARY_TOKEN = os.environ.get("MAPILLARY_TOKEN", "").strip()

# 대한민국 대략 범위 (남, 서, 북, 동)
KR_BBOX = (33.0, 124.5, 38.7, 131.0)
