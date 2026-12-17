"""설치할 때 모델 파일을 미리 받아 둠 (첫 분석이 느려지지 않게)."""
from __future__ import annotations

from . import ocr, vision

if __name__ == "__main__":
    print("1/2 그림 모델(CLIP ViT-B-32)…", flush=True)
    vision.embed_texts(["a photo"])
    print("2/2 글자 읽기 모델(EasyOCR 한국어·영어)…", flush=True)
    ocr._get_reader()
    print("완료", flush=True)
