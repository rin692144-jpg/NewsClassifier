"""Flask backend for the NewsClassifier research studio.

Two kinds of route:

  pages   /  /demo.html /experiment.html /deploy.html
          /classify.html  /dataset.html  /comparison.html /deployment.html
  api     /api/dataset  /api/augmentation  /api/teacher
          /api/comparison  /api/deployment  /api/predict  /api/health

Design rules, inherited from the frontend contract and V3.0 s13:

* **Numbers come from artefacts only.**  evaluation.artifacts reads results/
  and data/manifests/; anything not measured is null, and the frontend
  renders "待测".  No endpoint fabricates a value.
* **A panel whose artefacts do not exist reports available=false** rather than
  zeros, so an unfinished experiment can never be screenshotted as a result.
* **The frozen test set is never read by /api/predict** and never appears in
  any payload.  Cases come from the train/valid/synthetic side only.
* Same-origin only: no CORS headers are emitted, so a stray page cannot read
  this API.
* API keys are never returned or logged; they stay in .env.
"""
from __future__ import annotations

import os
import sys
import time
from pathlib import Path

WEB_DIR = Path(__file__).resolve().parent
ROOT = WEB_DIR.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from flask import Flask, jsonify, render_template, request          # noqa: E402

from evaluation.artifacts import Artifacts                          # noqa: E402
from utils.config import CFG                                        # noqa: E402

PAGES = {"index", "demo", "experiment", "deploy", "classify", "dataset",
         "comparison", "deployment"}
CLASSES_EN = ["Technology", "Finance", "Sports", "Education", "Entertainment"]
# models the web UI may ask for; M0 is the offline SVM reference and is not
# served for interactive inference
MODEL_WHITELIST = {"M1", "M2a", "M2b", "M2c", "M3a", "M3b", "M3c", "D1"}
MAX_CHARS = int(CFG["pilot"]["max_len"]) * 8
START = time.time()

app = Flask(__name__, template_folder=str(WEB_DIR / "templates"),
            static_folder=str(WEB_DIR / "static"))
ART = Artifacts(ROOT)


def _json(payload, status=200):
    return jsonify(payload), status


# ------------------------------------------------------------------- pages
@app.get("/")
def page_index():
    return render_template("demo.html")


@app.get("/<page>.html")
def page(page: str):
    if page not in PAGES:
        return "", 404
    return render_template(f"{page}.html")


# ---------------------------------------------------------------- health
def panels() -> dict:
    """Which panels currently have measured artefacts behind them.

    Kept out of the view function so that `main()` can call it without an
    application context (calling api_health() from main() raised
    "Working outside of application context").
    """
    return {
        "dataset": ART.dataset().get("available"),
        "augmentation": ART.augmentation().get("available"),
        "teacher": ART.teacher().get("available"),
        "comparison": ART.comparison().get("available"),
        "deployment": ART.deployment().get("available"),
    }


@app.get("/api/health")
def api_health():
    return _json({
        "status": "ok",
        "uptime_sec": round(time.time() - START, 1),
        "panels": panels(),
        "predict_ready": os.environ.get("NC_ENABLE_INFERENCE") == "1",
        "meta": ART.meta(),
    })


# ---------------------------------------------------------------- panels
@app.get("/api/dataset")
def api_dataset():
    return _json(ART.dataset())


@app.get("/api/augmentation")
def api_augmentation():
    return _json(ART.augmentation())


@app.get("/api/teacher")
def api_teacher():
    return _json(ART.teacher())


@app.get("/api/comparison")
def api_comparison():
    return _json(ART.comparison())


@app.get("/api/deployment")
def api_deployment():
    return _json(ART.deployment())


# ---------------------------------------------------------------- predict
@app.post("/api/predict")
def api_predict():
    body = request.get_json(silent=True) or {}
    text = str(body.get("text") or "").strip()
    model = str(body.get("model") or "")
    top_k = body.get("top_k", 5)

    if not text:
        return _json({"error": "text is empty", "status": 400}, 400)
    if len(text) > MAX_CHARS:
        return _json({"error": f"text exceeds {MAX_CHARS} characters",
                      "status": 400}, 400)
    if model not in MODEL_WHITELIST:
        return _json({"error": f"model {model!r} is not deployed for "
                               "interactive inference",
                      "allowed": sorted(MODEL_WHITELIST), "status": 400}, 400)
    try:
        top_k = int(top_k)
    except (TypeError, ValueError):
        return _json({"error": "top_k must be an integer", "status": 400}, 400)
    top_k = max(1, min(top_k, len(CLASSES_EN)))

    if os.environ.get("NC_ENABLE_INFERENCE") != "1":
        return _json({
            "error": "inference is not enabled; no trained checkpoint has been "
                     "deployed yet. Set NC_ENABLE_INFERENCE=1 after "
                     "training/export. This endpoint will not return a "
                     "simulated prediction.",
            "status": "unavailable", "model": model}, 503)
    try:
        from web.inference import predict as _predict
    except Exception as exc:                                # noqa: BLE001
        return _json({"error": f"inference module unavailable: {exc}",
                      "status": "unavailable"}, 503)
    try:
        out = _predict(text, model, top_k)
    except FileNotFoundError as exc:
        return _json({"error": f"checkpoint missing: {exc}",
                      "status": "unavailable"}, 503)
    out.setdefault("meta", ART.meta())
    return _json(out)


@app.errorhandler(404)
def not_found(_e):
    return _json({"error": "not found", "hint": "see /api/health"}, 404)


@app.errorhandler(500)
def server_error(e):
    # never echo environment variables or absolute paths back to the client
    return _json({"error": "internal error", "type": type(e).__name__}, 500)


def main() -> int:
    import argparse
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--host", default="127.0.0.1")
    ap.add_argument("--port", type=int, default=5000)
    ap.add_argument("--debug", action="store_true")
    a = ap.parse_args()
    print("panel availability:", panels())
    print(f"http://{a.host}:{a.port}/")
    app.run(host=a.host, port=a.port, debug=a.debug, use_reloader=False)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
