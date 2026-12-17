#!/usr/bin/env bash
# 서버 켜기. 이미 켜져 있으면 아무것도 안 함.
cd "$(dirname "$0")"
mkdir -p geo-data
if curl -s -o /dev/null http://127.0.0.1:8000/api/health; then
  echo "이미 켜져 있음: 포트 8000"
  exit 0
fi
if [ "$1" = "--fg" ]; then
  exec python -m uvicorn app.server:app --host 0.0.0.0 --port 8000
fi
nohup setsid python -m uvicorn app.server:app --host 0.0.0.0 --port 8000 > geo-data/server.log 2>&1 < /dev/null &
echo "서버를 켰습니다. 포트 탭에서 8000번을 여세요. 기록: geo-data/server.log"
