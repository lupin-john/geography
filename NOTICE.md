# 출처와 저작권

이 프로젝트는 아래 자료와 코드를 바탕으로 합니다.

- **Oldcircle/geo-sleuth** (MIT License, Copyright (c) 2026 Oldcircle) — https://github.com/Oldcircle/geo-sleuth
  - 태양 위치 계산(`app/sun.py`), 지형 광선 계산과 하늘 경계 찾기(`app/terrain.py`), EXIF·OCR 처리 방식,
    단서를 독립 단위로 묶어 점수를 매기는 방식(`app/fusion.py`)을 가져오거나 참고함
  - 한국 지역번호 예외 목록(regions/kr, ko.wikipedia 출처)
  - 원본 라이선스 전문: `app/data/UPSTREAM_LICENSE.txt`
- **행정구역 경계**: KOSTAT 2013 센서스용 행정구역경계, southkorea/southkorea-maps 경유 (자유 이용)
- **지도 데이터**: © OpenStreetMap contributors (ODbL) — Nominatim, Overpass API
- **참조 사진**: Wikimedia Commons (사진마다 저작자·라이선스가 다름, 결과 화면의 링크에서 확인).
  이 도구는 사진 파일을 저장하지 않고 비교값과 링크만 저장함
- **고도 데이터**: AWS Terrain Tiles (Mapzen, 여러 공개 출처)
- **모델**: OpenCLIP ViT-B-32 (LAION-2B), EasyOCR
