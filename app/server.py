"""웹 서버: 탭(폰) 브라우저에서 사진을 올리고 결과를 보는 화면.

실행: ./run.sh  (Codespaces에서는 포트 8000이 자동으로 열림)
"""
from __future__ import annotations

import json
import queue
import re
import shutil
import threading
import time
import uuid
from pathlib import Path

from contextlib import asynccontextmanager

from fastapi import FastAPI, File, Form, HTTPException, UploadFile
from fastapi.responses import FileResponse, JSONResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel

from . import cues, ocr, pipeline, reflib, vision
from .config import APP, JOBS

_q: queue.Queue = queue.Queue()
_ALLOWED = {".jpg", ".jpeg", ".png", ".webp", ".heic", ".heif"}
_ID = re.compile(r"^[0-9a-f]{12}$")


def _worker():
    while True:
        jid = _q.get()
        try:
            pipeline.run(pipeline.Job(JOBS / jid))
        except Exception as e:  # noqa: BLE001
            j = pipeline.Job(JOBS / jid)
            j.state.update(status="error", error=str(e)[:300])
            j.save()


def _warm():
    for fn in (lambda: vision.embed_texts(["warm up"]), ocr._get_reader):
        try:
            fn()
        except Exception:  # noqa: BLE001
            pass


def _start():
    threading.Thread(target=_worker, daemon=True).start()
    threading.Thread(target=_warm, daemon=True).start()
    # 서버가 꺼질 때 하던 분석은 다시 줄 세움
    for d in JOBS.iterdir():
        sp = d / "state.json"
        if sp.exists():
            st = json.loads(sp.read_text(encoding="utf-8"))
            if st.get("status") in ("queued", "running"):
                _q.put(d.name)


@asynccontextmanager
async def _life(_app):
    _start()
    yield


app = FastAPI(title="사진 위치 찾기", lifespan=_life)


def _job_dir(jid: str) -> Path:
    if not _ID.match(jid) or not (JOBS / jid).is_dir():
        raise HTTPException(404, "없는 분석입니다")
    return JOBS / jid


@app.post("/api/analyze")
async def analyze(photo: UploadFile = File(...), extra_text: str = Form(""), fast: bool = Form(False)):
    ext = Path(photo.filename or "x.jpg").suffix.lower()
    if ext not in _ALLOWED:
        raise HTTPException(400, f"사진 파일만 올릴 수 있어요 ({', '.join(sorted(_ALLOWED))})")
    jid = uuid.uuid4().hex[:12]
    d = JOBS / jid
    d.mkdir(parents=True)
    with (d / f"photo{ext}").open("wb") as f:
        shutil.copyfileobj(photo.file, f)
    job = pipeline.Job(d)
    job.state = {"id": jid, "status": "queued", "created": time.time(), "name": photo.filename,
                 "options": {"extra_text": extra_text[:2000], "fast": fast}}
    job.save()
    _q.put(jid)
    return {"id": jid}


class Rerun(BaseModel):
    extra_text: str = ""
    shadow_height: float | None = None
    shadow_length: float | None = None
    shadow_time: str | None = None
    force_terrain: bool = False


@app.post("/api/job/{jid}/rerun")
def rerun(jid: str, body: Rerun):
    d = _job_dir(jid)
    job = pipeline.Job(d)
    if job.state.get("status") in ("queued", "running"):
        raise HTTPException(409, "아직 분석 중입니다")
    o = job.state.setdefault("options", {})
    o["extra_text"] = body.extra_text[:2000]
    o["force_terrain"] = body.force_terrain
    if body.shadow_height and body.shadow_length:
        o["shadow"] = {"height": body.shadow_height, "shadow": body.shadow_length, "time": body.shadow_time}
    else:
        o.pop("shadow", None)
    job.state["status"] = "queued"
    job.save()
    _q.put(jid)
    return {"id": jid}


@app.get("/api/job/{jid}")
def job_status(jid: str):
    d = _job_dir(jid)
    st = json.loads((d / "state.json").read_text(encoding="utf-8"))
    st["step_names"] = pipeline.STEPS
    st["queue"] = _q.qsize()
    rp = d / "result.json"
    if st.get("status") == "done" and rp.exists():
        st["result"] = json.loads(rp.read_text(encoding="utf-8"))
    return st


@app.get("/api/job/{jid}/photo")
def job_photo(jid: str):
    d = _job_dir(jid)
    p = next(d.glob("photo.*"), None)
    if not p:
        raise HTTPException(404)
    if p.suffix.lower() in (".heic", ".heif"):  # 브라우저가 못 여는 형식은 JPEG로 바꿔 보냄
        jp = d / "preview.jpg"
        if not jp.exists():
            from .exifinfo import open_photo
            open_photo(p).save(jp, quality=88)
        p = jp
    return FileResponse(p)


@app.delete("/api/job/{jid}")
def job_delete(jid: str):
    d = _job_dir(jid)
    shutil.rmtree(d)
    return {"ok": True}


@app.get("/api/jobs")
def jobs():
    out = []
    for d in sorted(JOBS.iterdir(), key=lambda p: p.stat().st_mtime, reverse=True)[:50]:
        sp = d / "state.json"
        if not sp.exists():
            continue
        st = json.loads(sp.read_text(encoding="utf-8"))
        top = None
        rp = d / "result.json"
        if rp.exists():
            r = json.loads(rp.read_text(encoding="utf-8")).get("ranking", {})
            c = (r.get("candidates") or [None])[0]
            if c:
                top = f"{c.get('province') or ''} {c.get('municipality') or ''}".strip()
            top = (top, r.get("confidence", {}).get("tier"))
        out.append({"id": d.name, "name": st.get("name"), "status": st.get("status"),
                    "created": st.get("created"), "top": top})
    return out


# ---------------------------------------------------------------- 라이브러리

class Build(BaseModel):
    area: str
    source: str = "commons"


@app.get("/api/library")
def library():
    s = reflib.status()
    s["cues"] = {"count": cues.count(), "progress": dict(cues.progress)}
    return s


@app.post("/api/library/build")
def library_build(b: Build):
    if b.source not in reflib.SOURCES or b.area not in reflib.AREAS:
        raise HTTPException(400, "지역이나 출처가 잘못되었습니다")
    if reflib.progress.get("running"):
        raise HTTPException(409, "이미 만드는 중입니다")
    if b.source == "mapillary" and not reflib.MAPILLARY_TOKEN:
        raise HTTPException(400, "Mapillary 토큰이 설정되지 않았습니다")
    threading.Thread(target=_safe_build, args=(b.area, b.source), daemon=True).start()
    return {"ok": True}


def _safe_build(area, source):
    try:
        reflib.build(area, source)
    except Exception as e:  # noqa: BLE001
        reflib.progress.update(running=False, error=str(e)[:300], stage="오류")


@app.post("/api/library/stop")
def library_stop():
    reflib.stop()
    return {"ok": True}


@app.post("/api/library/cues")
def library_cues():
    if cues.progress.get("running"):
        raise HTTPException(409, "이미 만드는 중입니다")

    def go():
        try:
            cues.build()
        except Exception as e:  # noqa: BLE001
            cues.progress.update(running=False, stage=f"오류: {e}"[:200])
    threading.Thread(target=go, daemon=True).start()
    return {"ok": True}


@app.get("/api/health")
def health():
    return {"ocr": ocr.status, "clip": vision.status, "library": reflib.size(), "cues": cues.count(),
            "queue": _q.qsize()}


@app.get("/")
def index():
    return FileResponse(APP / "static" / "index.html")


app.mount("/static", StaticFiles(directory=APP / "static"), name="static")


@app.exception_handler(Exception)
async def _err(_, exc: Exception):
    return JSONResponse({"detail": f"서버 오류: {exc}"[:300]}, status_code=500)
