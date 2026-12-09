"""Local inference for the deployed student model.

No network, no LLM API: the checkpoint plus the shared character vocabulary
are sufficient, which is the deliverable the task book requires ("推理阶段不
依赖大模型 API").

Preprocessing is imported from the SAME function the training pipeline uses
(`utils.textclean.build_input` with the configured input form), so a
prediction cannot be computed on a different view of the text than the model
was trained on.  tests/test_inference_consistency.py guards that.

Checkpoint contract (written by training/export_checkpoint.py):
    {"state_dict", "hyper", "vocab", "labels", "input_form",
     "created_at", "data_sha256", "val_macro_f1", "params"}
"""
from __future__ import annotations

import json
import statistics
import sys
import time
from pathlib import Path

import numpy as np
import torch

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from utils.config import CFG                                       # noqa: E402
from utils.textclean import build_input, parse_document            # noqa: E402

LABELS_EN = {"科技": "Technology", "财经": "Finance", "体育": "Sports",
             "教育": "Education", "娱乐": "Entertainment"}
_CACHE: dict[str, dict] = {}


def _ckpt_path(model: str) -> Path:
    return ROOT / "checkpoints" / f"{model}.pt"


def load(model: str) -> dict:
    if model in _CACHE:
        return _CACHE[model]
    path = _ckpt_path(model)
    if not path.exists():
        raise FileNotFoundError(str(path.relative_to(ROOT)))
    blob = torch.load(path, map_location="cpu", weights_only=False)
    from models import char_textcnn
    hp = dict(blob["hyper"])
    hp["max_len"] = int(hp.get("max_len", CFG["pilot"]["max_len"]))
    net, enc = char_textcnn.build(blob["vocab"], len(blob["labels"]), hp)
    net.load_state_dict(blob["state_dict"])
    net.eval()
    _CACHE[model] = {"net": net, "enc": enc, "hp": hp, "blob": blob,
                     "labels": blob["labels"], "path": path}
    return _CACHE[model]


def _clean(text: str) -> dict:
    """Same parsing the dataset pipeline applies, so input views match."""
    C = CFG["cleaning"]
    return parse_document(
        text,
        strip_source=bool(C["strip_source"]),
        byline_max_len=int(C["byline_max_len"]),
        lead_max_chars=int(C["lead_max_chars"]),
        head_chars=int(CFG["calibration"]["head_chars"]))


def predict(text: str, model: str, top_k: int = 5) -> dict:
    m = load(model)
    doc = _clean(text)
    view = build_input(doc, m["blob"]["input_form"])
    if not view.strip():
        raise ValueError("input is empty after cleaning")
    ids = m["enc"].encode_batch([view])[0]

    with torch.no_grad():
        logits = m["net"](ids)
        probs = torch.softmax(logits, dim=1)[0].detach().numpy()

    # latency: warm up, then repeat, reporting the spread.  Preprocessing is
    # measured separately and its inclusion is stated explicitly.
    reps = 30
    for _ in range(5):
        with torch.no_grad():
            m["net"](ids)
    lat = []
    for _ in range(reps):
        t0 = time.perf_counter()
        with torch.no_grad():
            m["net"](ids)
        lat.append((time.perf_counter() - t0) * 1000)
    p0 = time.perf_counter()
    for _ in range(reps):
        _clean(text)
        build_input(doc, m["blob"]["input_form"])
        m["enc"].encode_batch([view])
    prep = (time.perf_counter() - p0) * 1000 / reps
    total = [a + prep for a in lat]

    order = np.argsort(probs)[::-1]
    ranked = [{"label": LABELS_EN.get(m["labels"][i], m["labels"][i]),
               "probability": round(float(probs[i]), 6)} for i in order]
    size_mb = m["path"].stat().st_size / (1024 * 1024)
    return {
        "model": model,
        "input_form": m["blob"]["input_form"],
        "probabilities": [
            {"label": LABELS_EN.get(l, l),
             "probability": round(float(probs[i]), 6)}
            for i, l in enumerate(m["labels"])],
        "top_k": ranked[:max(1, min(top_k, len(ranked)))],
        "predicted": ranked[0]["label"],
        "confidence": ranked[0]["probability"],
        "latency_ms": round(statistics.mean(total), 3),
        "latency_p50_ms": round(statistics.median(total), 3),
        "latency_p95_ms": round(float(np.percentile(total, 95)), 3),
        "latency_model_only_ms": round(statistics.mean(lat), 3),
        "latency_preprocess_ms": round(prep, 3),
        "latency_includes_preprocessing": True,
        "latency_reps": reps,
        "model_size_mb": round(size_mb, 3),
        "params": m["blob"].get("params"),
        "runtime": "CPU · PyTorch",
        "device": "cpu",
        "threads": torch.get_num_threads(),
        "checkpoint": str(m["path"].relative_to(ROOT)).replace("\\", "/"),
        "trained_on": {
            "created_at": m["blob"].get("created_at"),
            "val_macro_f1": m["blob"].get("val_macro_f1"),
            "data_sha256": m["blob"].get("data_sha256"),
            "seed": m["blob"].get("seed"),
        },
        "synthetic_note": "prediction is produced entirely offline",
    }


if __name__ == "__main__":      # manual smoke: python web/inference.py M2b "..."
    mdl = sys.argv[1] if len(sys.argv) > 1 else "M2b"
    txt = sys.argv[2] if len(sys.argv) > 2 else "央行宣布下调存款准备金率"
    print(json.dumps(predict(txt, mdl), ensure_ascii=False, indent=1))