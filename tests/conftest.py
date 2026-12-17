"""테스트는 인터넷·모델 없이 돌아가도록 가짜 응답을 끼워 넣음."""
import os
import sys
import tempfile
from pathlib import Path

os.environ["GEO_DATA"] = tempfile.mkdtemp(prefix="geo-test-")
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
