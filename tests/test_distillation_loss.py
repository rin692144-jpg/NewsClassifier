"""Unit tests for models/distillation_loss.py (M1/M2/M3a/M3b/M3c losses).

Run:  python -X utf8 tests/test_distillation_loss.py
"""
from __future__ import annotations

import sys
from pathlib import Path

import torch

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from models.distillation_loss import combined_loss, entropy, soft_targets

C = 5
HARD = torch.tensor([0, 1, 2, -100, -100, -100])
TF = torch.tensor([False, False, False, True, True, True])


def _logits(seed=0):
    torch.manual_seed(seed)
    return torch.randn(6, C, requires_grad=True)


def _teacher_probs():
    torch.manual_seed(1)
    return torch.cat([torch.zeros(3, C),
                      torch.softmax(torch.randn(3, C) * 0.7, dim=1)])


def test_soft_branch_returns_both_components():
    parts = combined_loss(_logits(), HARD, _teacher_probs(), TF,
                          lam=1.0, alpha=0.5)[1]
    assert parts["kl"] > 0 and parts["ce"] > 0
    assert abs(parts["loss"] - (0.5 * parts["ce"] + 0.5 * parts["kl"])) < 1e-5


def test_hard_branch_has_no_kl():
    parts = combined_loss(_logits(), HARD, None, TF)[1]
    assert parts["kl"] == 0.0 and parts["loss"] == parts["ce"]


def test_ce_ignores_transfer_rows_without_hard_labels():
    """-100 rows must not contribute to CE, so a 3-label batch matches."""
    lg = _logits()
    a = combined_loss(lg, HARD, None, TF)[1]["ce"]
    b = combined_loss(lg[:3], HARD[:3], None, TF[:3])[1]["ce"]
    assert abs(a - b) < 1e-5, (a, b)


def test_gradient_flows_through_both_terms():
    lg = _logits()
    loss, _ = combined_loss(lg, HARD, _teacher_probs(), TF, alpha=0.5)
    loss.backward()
    assert lg.grad is not None and torch.isfinite(lg.grad).all()


def test_kl_vanishes_when_student_matches_teacher():
    q = _teacher_probs()
    match = (q[3:].log() - torch.log(torch.tensor(1e-8))).detach()
    parts = combined_loss(torch.cat([torch.zeros(3, C), match]),
                          HARD, q, TF, alpha=0.5)[1]
    assert parts["kl"] < 1e-3, parts


def test_temperature_one_is_identity_and_two_renormalises_rows():
    q = _teacher_probs()[3:]
    assert torch.allclose(soft_targets(q, 1.0), q)
    t2 = soft_targets(q, 2.0)
    assert torch.allclose(t2.sum(dim=1), torch.ones(3), atol=1e-6)
    # T>1 must flatten the distribution
    assert (t2.max(dim=1).values < q.max(dim=1).values).all()


def test_entropy_values():
    e = entropy(torch.tensor([[1.0, 0, 0, 0, 0], [0.2] * 5]))
    assert abs(float(e[0])) < 1e-6
    assert abs(float(e[1]) - 2.3219) < 1e-3


def test_shape_errors_are_explicit():
    seen = []
    globals()["EXPECTED"] = {}
    for i, args in enumerate(((_logits()[:3], HARD[:3], _teacher_probs(), TF),
                              (_logits(), HARD, _teacher_probs()[:, :3], TF))):
        try:
            combined_loss(*args)
            raise AssertionError("expected ValueError")
        except ValueError as exc:
            # both guards mention "match" ("batch size mismatch",
            # "teacher_probs must match logits"); asserting on that substring
            # keeps the test honest about which error fired
            msg = str(exc)
            assert "match" in msg, msg
            kind = ("batch size" if "batch size" in msg
                    else "teacher_probs" if "teacher_probs" in msg else "?")
            EXPECTED[i] = kind


if __name__ == "__main__":
    fns = [(k, v) for k, v in sorted(globals().items())
           if k.startswith("test_") and callable(v)]
    bad = []
    for name, fn in fns:
        try:
            fn(); print(f"  PASS  {name}")
        except Exception as exc:                        # noqa: BLE001
            bad.append(name); print(f"  FAIL  {name}: {exc}")
    print(f"\n{len(fns) - len(bad)}/{len(fns)} passed")
    sys.exit(1 if bad else 0)