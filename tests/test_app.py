"""웹 서버 전체 흐름: 올리기 → 분석 → 결과 → 단서 추가 후 다시 분석 → 기록 → 삭제 (모델·인터넷 없이)."""
import hashlib
import io
import time

import numpy as np
import pytest
from fastapi.testclient import TestClient
from PIL import Image

from app import netio, ocr, vision


def _vec(s: str):
    h = hashlib.sha256(s.encode()).digest()
    v = np.random.default_rng(int.from_bytes(h[:8], "little")).normal(size=512)
    return (v / np.linalg.norm(v)).astype(np.float32)


@pytest.fixture
def client(monkeypatch):
    monkeypatch.setattr(ocr, "read_text", lambda im, tiles=2, progress=None: [
        {"text": "달맞이카페", "conf": 0.9, "box": [10, 10, 120, 40], "pass": "full"},
        {"text": "TEL 051-742-0000", "conf": 0.8, "box": [10, 50, 200, 80], "pass": "full"},
    ])
    monkeypatch.setattr(ocr, "_get_reader", lambda: None)
    monkeypatch.setattr(vision, "embed_images", lambda ims, batch=32: np.stack([_vec(f"img{i}") for i in range(len(ims))]))
    monkeypatch.setattr(vision, "embed_texts", lambda texts: np.stack([_vec(t) for t in texts]))

    def fake_post(ep, body):
        if '"달맞이카페"' in body:
            return {"elements": [{"type": "count", "tags": {"total": "1"}}, {"type": "node", "lat": 35.1590, "lon": 129.1780}]}
        if '"해운대시장"' in body:
            return {"elements": [{"type": "count", "tags": {"total": "1"}}, {"type": "node", "lat": 35.1600, "lon": 129.1770}]}
        return {"elements": [{"type": "count", "tags": {"total": "0"}}]}

    monkeypatch.setattr(netio, "_http_post", fake_post)
    monkeypatch.setattr(netio, "_http_get", lambda url, params: [])
    from app.server import app
    with TestClient(app) as c:
        yield c


def _wait(c, jid, timeout=60):
    t0 = time.time()
    while time.time() - t0 < timeout:
        st = c.get(f"/api/job/{jid}").json()
        if st["status"] in ("done", "error"):
            return st
        time.sleep(0.2)
    raise AssertionError("분석이 끝나지 않음")


def test_full_flow(client):
    buf = io.BytesIO()
    Image.new("RGB", (800, 600), (120, 160, 200)).save(buf, "JPEG")
    r = client.post("/api/analyze", files={"photo": ("test.jpg", buf.getvalue(), "image/jpeg")},
                    data={"extra_text": "", "fast": "true"})
    assert r.status_code == 200, r.text
    jid = r.json()["id"]
    st = _wait(client, jid)
    assert st["status"] == "done", st
    res = st["result"]
    steps = st["steps"]
    assert steps["ocr"]["status"] == "done" and steps["text"]["status"] == "done"
    assert steps["rank"]["status"] == "done", steps
    top = res["ranking"]["candidates"][0]
    assert top["province"] == "부산광역시"
    assert abs(top["lat"] - 35.159) < 0.01
    assert "kakao_roadview" in top["links"]

    # 단서 추가 → 다시 분석 (글자 읽기는 저장된 결과 재사용)
    r = client.post(f"/api/job/{jid}/rerun", json={"extra_text": "해운대시장", "shadow_height": 100, "shadow_length": 60,
                                                    "shadow_time": "2026-06-21 12:30"})
    assert r.status_code == 200, r.text
    st2 = _wait(client, jid)
    res2 = st2["result"]
    labels = [e["label"] for e in res2["evidence"]]
    assert any("해운대시장" in x and "직접 입력" in x for x in labels), labels
    assert res2["sun"]["sun_elevation"] > 50
    assert res2["ranking"]["candidates"][0]["score"] > top["score"]

    assert client.get(f"/api/job/{jid}/photo").status_code == 200
    hist = client.get("/api/jobs").json()
    assert hist[0]["id"] == jid and hist[0]["top"][0].startswith("부산")
    lib = client.get("/api/library").json()
    assert "seoul" in lib["areas"] and lib["cues"]["count"] == 0
    assert client.get("/").status_code == 200
    assert client.delete(f"/api/job/{jid}").json()["ok"]
    assert client.get(f"/api/job/{jid}").status_code == 404


def test_rejects_non_photo(client):
    r = client.post("/api/analyze", files={"photo": ("a.txt", b"hello", "text/plain")})
    assert r.status_code == 400
    assert client.get("/api/job/../../etc").status_code == 404
