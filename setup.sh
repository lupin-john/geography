#!/usr/bin/env bash
# 처음 한 번 설치 (Codespace를 만들면 자동으로 실행됨). 10~20분 걸릴 수 있음.
set -e
cd "$(dirname "$0")"
python -m pip install --upgrade pip
python -m pip install torch torchvision --index-url https://download.pytorch.org/whl/cpu
python -m pip install -r requirements.txt
mkdir -p geo-data
echo "모델 파일 받는 중 (글자 읽기, 그림 비교)…"
python -m app.prefetch
echo "설치 끝. ./run.sh 로 서버를 켜세요."
