"""그림 이해: CLIP 모델로 장면 단서를 뽑고, 참조 사진 비교용 특징값(임베딩)을 만듦.

모델: open_clip ViT-B-32 (laion2b_s34b_b79k). CPU에서도 돌아가는 크기.
장면 단서 목록과 지역 연결은 data/scene_cues.json 에 있음 (근거가 약한 단서는 점수를 낮게).
"""
from __future__ import annotations

import json
import threading

import numpy as np
from PIL import Image

from .config import PKG_DATA
from .fusion import Evidence

MODEL_NAME, PRETRAINED = "ViT-B-32", "laion2b_s34b_b79k"
DIM = 512
_lock = threading.Lock()
_m = {}
status = {"ready": False, "error": None}


def _load():
    with _lock:
        if not _m:
            try:
                import open_clip
                import torch

                torch.set_num_threads(max(1, torch.get_num_threads()))
                model, _, preprocess = open_clip.create_model_and_transforms(MODEL_NAME, pretrained=PRETRAINED)
                model.eval()
                _m.update(model=model, pre=preprocess, tok=open_clip.get_tokenizer(MODEL_NAME), torch=torch)
                status["ready"] = True
            except Exception as e:  # noqa: BLE001
                status["error"] = f"{type(e).__name__}: {e}"[:300]
                raise
    return _m


def embed_images(ims: list[Image.Image], batch: int = 32) -> np.ndarray:
    m = _load()
    torch = m["torch"]
    out = []
    with torch.no_grad():
        for i in range(0, len(ims), batch):
            x = torch.stack([m["pre"](im.convert("RGB")) for im in ims[i:i + batch]])
            f = m["model"].encode_image(x)
            f = f / f.norm(dim=-1, keepdim=True)
            out.append(f.float().numpy())
    return np.concatenate(out) if out else np.zeros((0, DIM), np.float32)


def embed_texts(texts: list[str]) -> np.ndarray:
    m = _load()
    torch = m["torch"]
    with torch.no_grad():
        f = m["model"].encode_text(m["tok"](texts))
        f = f / f.norm(dim=-1, keepdim=True)
    return f.float().numpy()


def crops(im: Image.Image) -> list[Image.Image]:
    """비교용 조각: 전체, 가운데, 네 귀퉁이(겹치게), 위쪽 절반(건물·스카이라인)."""
    W, H = im.size
    out = [im]
    cw, ch = int(W * 0.6), int(H * 0.6)
    out.append(im.crop(((W - cw) // 2, (H - ch) // 2, (W + cw) // 2, (H + ch) // 2)))
    for x0, y0 in ((0, 0), (W - cw, 0), (0, H - ch), (W - cw, H - ch)):
        out.append(im.crop((x0, y0, x0 + cw, y0 + ch)))
    out.append(im.crop((0, 0, W, H // 2)))
    return out


# ---------------------------------------------------------------- 장면 단서

_cue_cache = {}


def _cues():
    if "cues" not in _cue_cache:
        _cue_cache["cues"] = json.loads((PKG_DATA / "scene_cues.json").read_text(encoding="utf-8"))
    return _cue_cache["cues"]


def _text_emb(key: str, prompts: list[str]) -> np.ndarray:
    if key not in _cue_cache:
        e = embed_texts(prompts)
        e = e.mean(0)
        _cue_cache[key] = e / np.linalg.norm(e)
    return _cue_cache[key]


def scene(img_emb: np.ndarray) -> tuple[list[dict], list[Evidence], dict]:
    """img_emb: 전체 사진 임베딩 (DIM,). 돌려줌: (표시용 태그, 지역 증거, 기타 신호)."""
    cfg = _cues()
    tags, evs, signals = [], [], {}
    for gname, group in cfg["groups"].items():
        labels = list(group["options"].keys())
        embs = np.stack([_text_emb(f"{gname}:{k}", v["prompts"]) for k, v in group["options"].items()])
        logits = 100.0 * embs @ img_emb
        p = np.exp(logits - logits.max())
        p /= p.sum()
        order = np.argsort(-p)
        for i in order[:2]:
            if p[i] >= group.get("show_min", 0.2):
                tags.append({"group": group["title"], "tag": labels[i], "p": round(float(p[i]), 2)})
        for i, lab in enumerate(labels):
            signals[f"{gname}:{lab}"] = float(p[i])
            opt = group["options"][lab]
            for eff in opt.get("regions", []):
                if p[i] >= eff.get("min_p", 0.5):
                    evs.append(Evidence(
                        f"scene:{lab}", "장면", f"장면 '{lab}' (확률 {p[i]:.0%}) → {eff['why']}",
                        eff["strength"] * float(p[i]),
                        regions=[(eff["level"], n, 1.0) for n in eff["names"]], penalize=False,
                    ))
    return tags, evs, signals
