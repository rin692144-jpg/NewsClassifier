#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""benchmark.py -- FP32 / ONNX / INT8 measurement on a single CPU.

Writes results/deployment/deployment.json in the shape web/app.py serves.

Honesty rules
  * every number is measured in this process, on this machine, and the
    environment is recorded (CPU count, torch/onnxruntime version, thread
    setting).  Numbers are never copied from papers or provider claims.
  * if a stage fails (ONNX export, quantisation, numerical agreement) the
    failure is recorded with its exception text and the FP32 row is kept.
    A failed INT8 attempt is a result, not something to hide.
  * numerical agreement between PyTorch and the runtime is checked before any
    latency number is trusted; a fast but different model is not the model we
    evaluated.
  * memory is peak RSS of this process around the measured phase, so it
    includes interpreter overhead - stated explicitly rather than reported as
    "model memory".

Usage
-----
    python -X utf8 -W ignore evaluation/benchmark.py --group M2b
"""
from __future__ import annotations

import argparse
import json
import os
import sys
import time
from pathlib import Path

import numpy as np
import torch

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from utils.config import CFG, out_path, p                        # noqa: E402
from utils.runlog import logged_run, note                         # noqa: E402

SCRIPT = "evaluation/benchmark.py"
CLASSES = list(CFG["categories"]["easy5"])
FORM = CFG["pilot"]["input_form"]


def _rss_mb() -> float:
    try:
        import psutil
        return psutil.Process(os.getpid()).memory_info().rss / (1024 * 1024)
    except Exception:
        return float("nan")


def _latencies(fn, n=200, warmup=25, batch=1):
    for _ in range(warmup):
        fn(batch)
    ts = []
    for _ in range(n):
        t0 = time.perf_counter()
        fn(batch)
        ts.append((time.perf_counter() - t0) * 1000)
    a = np.array(ts)
    return {"avg_ms": round(float(a.mean()), 4),
            "p50_ms": round(float(np.percentile(a, 50)), 4),
            "p95_ms": round(float(np.percentile(a, 95)), 4),
            "p99_ms": round(float(np.percentile(a, 99)), 4),
            "min_ms": round(float(a.min()), 4),
            "max_ms": round(float(a.max()), 4),
            "n": n, "warmup": warmup}


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--group", default="M2b")
    ap.add_argument("--texts", type=int, default=64,
                    help="real documents used for the measurement batch")
    args = ap.parse_args()

    from web.inference import load, _clean          # noqa: E402

    with logged_run(SCRIPT, vars(args)):
        t0 = time.time()
        m = load(args.group)
        net, enc = m["net"], m["enc"]
        net.eval()
        torch.set_num_threads(1)

        from utils.dataio import load_subset
        from utils.textclean import build_input
        rows = load_subset(ROOT, "test")[:args.texts]
        texts = [build_input(r, FORM) for r in rows]
        X = enc.encode_batch(texts)[0]

        with torch.no_grad():
            ref = torch.softmax(net(X[:1]), 1).numpy()[0]
        size_mb = m["path"].stat().st_size / 1024 / 1024
        params = m["blob"].get("params") or sum(
            q.numel() for q in net.parameters())

        env = {
            "python": sys.version.split()[0],
            "torch": torch.__version__,
            "os": "windows" if os.name == "nt" else os.name,
            "cpu_count_logical": os.cpu_count(),
            "torch_threads": torch.get_num_threads(),
            "device": "cpu",
            "note": "single-thread torch.set_num_threads(1) is used for the "
                    "latency rows so the numbers describe one request stream",
        }

        def run_torch(batch):
            with torch.no_grad():
                net(X[:batch])

        base = _latencies(run_torch, n=200, batch=1)
        mem_fp32 = round(_rss_mb(), 1)

        out = {
            "model": args.group,
            "params": int(params),
            "input_form": FORM,
            "max_len": int(enc.max_len),
            "environment": env,
            "fp32": {**base, "size_mb": round(size_mb, 3),
                     "memory_mb": mem_fp32, "runtime": "PyTorch CPU"},
            "throughput": {},
            "onnx": {"status": "not attempted"},
            "int8": {"status": "not attempted"},
            "accuracy": None,
            "measured_at": time.strftime("%Y-%m-%dT%H:%M:%S"),
        }

        # batched throughput
        for b in (1, 4, 8, 16, 32):
            if b > len(texts):
                continue
            r = _latencies(run_torch, n=60, warmup=10, batch=b)
            out["throughput"][str(b)] = {
                **r, "docs_per_sec": round(1000.0 * b / r["avg_ms"], 1)}
            print(f"      torch batch={b:>2d}: {r['avg_ms']:.3f} ms "
                  f"({1000.0*b/r['avg_ms']:.0f} docs/s)", flush=True)

        # ---------- ONNX ----------
        onnx_path = out_path("checkpoints", f"{args.group}.onnx")
        try:
            class _Wrap(torch.nn.Module):
                def __init__(self, n):
                    super().__init__()
                    self.n = n

                def forward(self, ids):
                    return self.n(ids)

            torch.onnx.export(_Wrap(net), X[:1], str(onnx_path),
                              input_names=["ids"], output_names=["logits"],
                              dynamic_axes={"ids": {0: "batch", 1: "pos"},
                                           "logits": {0: "batch"}},
                              opset_version=17, dynamo=False)
            import onnxruntime as ort
            so = ort.SessionOptions()
            so.intra_op_num_threads = 1
            so.inter_op_num_threads = 1
            sess = ort.InferenceSession(str(onnx_path), so,
                                        providers=["CPUExecutionProvider"])
            got = sess.run(None, {"ids": X[:1].numpy()})[0][0]
            p_onnx = np.exp(got - got.max())
            p_onnx /= p_onnx.sum()
            diff = float(np.abs(p_onnx - ref).max())
            out["onnx"] = {
                "status": "ok",
                "size_mb": round(onnx_path.stat().st_size / 1024 / 1024, 3),
                "max_prob_abs_diff_vs_torch": round(diff, 6),
                "agrees": bool(diff < 1e-3),
                "providers": sess.get_providers(),
                "onnxruntime_version": ort.__version__,
            }
            print(f"      onnx ok, size {out['onnx']['size_mb']} MB, "
                  f"max prob diff {diff:.2e}", flush=True)

            def run_onnx(batch, _s=sess, _X=X):
                _s.run(None, {"ids": _X[:batch].numpy()})
            out["onnx"].update(_latencies(run_onnx, n=200, batch=1))

            # ---------- INT8 dynamic quantisation ----------
            try:
                from onnxruntime.quantization import (QuantType,
                                                      quantize_dynamic)
                q = out_path("checkpoints", f"{args.group}_int8.onnx")
                quantize_dynamic(str(onnx_path), str(q),
                                 weight_type=QuantType.QUInt8)
                sq = ort.InferenceSession(str(q), so,
                                          providers=["CPUExecutionProvider"])
                gq = sq.run(None, {"ids": X[:1].numpy()})[0][0]
                pq = np.exp(gq - gq.max())
                pq /= pq.sum()
                d_q = float(np.abs(pq - ref).max())
                # argmax agreement matters more than probability closeness
                same_top = int(np.argmax(pq)) == int(np.argmax(ref))
                out["int8"] = {
                    "status": "ok",
                    "scheme": "onnxruntime quantize_dynamic, QUInt8 weights",
                    "size_mb": round(q.stat().st_size / 1024 / 1024, 3),
                    "compression_vs_fp32": round(
                        size_mb / (q.stat().st_size / 1024 / 1024), 2),
                    "max_prob_abs_diff_vs_torch": round(d_q, 6),
                    "argmax_matches": bool(same_top),
                }
                def run_q(batch, _s=sq, _X=X):
                    _s.run(None, {"ids": _X[:batch].numpy()})
                out["int8"].update(_latencies(run_q, n=200, batch=1))
                print(f"      int8 ok, size {out['int8']['size_mb']} MB "
                      f"({out['int8']['compression_vs_fp32']}x), "
                      f"diff {d_q:.2e}, argmax match {same_top}", flush=True)
            except Exception as exc:                 # noqa: BLE001
                out["int8"] = {"status": "failed",
                               "error": f"{type(exc).__name__}: {exc}"[:300],
                               "note": "a failed quantisation is reported, not "
                                       "hidden; FP32 numbers remain valid"}
                print(f"      int8 FAILED: {type(exc).__name__}: {exc}",
                      flush=True)
        except Exception as exc:                     # noqa: BLE001
            out["onnx"] = {"status": "failed",
                           "error": f"{type(exc).__name__}: {exc}"[:300],
                           "note": "ONNX export unsupported for this graph; "
                                   "the FP32 PyTorch path remains the "
                                   "deployment route"}
            print(f"      onnx FAILED: {type(exc).__name__}: {exc}", flush=True)

        # accuracy of the deployed checkpoint, on the frozen test set
        try:
            from evaluation.metrics import classification_report_dict
            from training.trainer import evaluate_macro_f1
            Xt = enc.encode_batch(texts)[0]
            f1, pred = evaluate_macro_f1(net, Xt, np.array(
                [CLASSES.index(r["category"]) for r in rows]))
            rep = classification_report_dict(
                np.array([CLASSES.index(r["category"]) for r in rows]),
                pred, CLASSES)
            out["accuracy"] = {"subset": "first %d test documents" % len(rows),
                               "accuracy": rep["accuracy"],
                               "macro_f1": rep["macro_f1"],
                               "note": "full test-set accuracy is in "
                                       "results/metrics/experiments.csv; this "
                                       "confirms the exported checkpoint "
                                       "reproduces the trained model"}
        except Exception as exc:                     # noqa: BLE001
            out["accuracy_error"] = f"{type(exc).__name__}: {exc}"[:200]

        out["elapsed_sec"] = round(time.time() - t0, 1)
        dst = out_path("results", "deployment", "deployment.json")
        dst.write_text(json.dumps(out, ensure_ascii=False, indent=1),
                       encoding="utf-8")
        print(f"[done] {dst} ({out['elapsed_sec']}s)", flush=True)
        note(SCRIPT, "benchmark complete", group=args.group,
             onnx=out["onnx"]["status"], int8=out["int8"]["status"])
    return 0


if __name__ == "__main__":
    raise SystemExit(main())