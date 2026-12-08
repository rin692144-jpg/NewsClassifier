"""Era-consistency and fingerprint screening for generated news text.

Every decision here is driven by configs/era_lexicon.json, which is DERIVED
from the corpus (scripts/build_era_lexicon.py): the era boundary is the last
year the corpus actually talks about in the present tense (2012), and the
anachronic list contains only terms whose document frequency in 6,400 era
documents is zero or which are on the post-era brand/product override list.

Three tiers, deliberately asymmetric:
  reject  anachronic term present, or a mentioned year > boundary, or a media
          fingerprint present, or malformed / out-of-range length
  flag    a rare modern term (present but < 0.5% of documents) - counted so the
          report can quantify drift, never a rejection cause
  ok      period-valid modern vocabulary (微博, NBA, 4G, 世界杯 ...) which the
          lexicon explicitly protects from over-eager filtering

The detection method is plain substring search, identical to how the lexicon's
document frequencies were measured, so the threshold and the enforcement cannot
drift apart.
"""
from __future__ import annotations

import json
import re
from dataclasses import dataclass, field
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent

from utils.config import CFG, p                                # noqa: E402
from utils.textclean import CREDIT_ONLY_RE, SOURCE_MARKERS     # noqa: E402

YEAR_RE = re.compile(r"(19\d{2}|20\d{2})\s*年")
_FINGERPRINT_RES = [re.compile(m) for m in SOURCE_MARKERS]


@dataclass
class EraScan:
    anachronic: list[str] = field(default_factory=list)
    rare_modern: list[str] = field(default_factory=list)
    period_valid_modern: list[str] = field(default_factory=list)
    mentioned_years: list[int] = field(default_factory=list)
    future_years: list[int] = field(default_factory=list)
    fingerprints: list[str] = field(default_factory=list)

    def as_dict(self) -> dict:
        return {"anachronic": self.anachronic, "rare_modern": self.rare_modern,
                "period_valid_modern": self.period_valid_modern,
                "mentioned_years": self.mentioned_years,
                "future_years": self.future_years,
                "fingerprints": self.fingerprints}


class EraFilter:
    def __init__(self, lexicon_path=None):
        path = Path(lexicon_path) if lexicon_path else \
            p("configs") / CFG["augmentation"]["label"]
        self.lex = json.loads(path.read_text(encoding="utf-8"))
        self.boundary = int(self.lex["era_boundary_year"])
        self.reject_terms = list(self.lex["anachronic_terms_reject"])
        self.flag_terms = list(self.lex["rare_modern_terms_flag_only"])
        self.ok_terms = list(self.lex["period_valid_modern_terms"])
        self.signature = list(self.lex.get("era_signature_terms", []))
        self.version = self.lex.get("version", "?")

    # ------------------------------------------------------------------ scan
    def scan(self, text: str) -> EraScan:
        s = EraScan()
        if not text:
            return s
        s.anachronic = sorted({t for t in self.reject_terms if t in text})
        s.rare_modern = sorted({t for t in self.flag_terms if t in text})
        s.period_valid_modern = sorted({t for t in self.ok_terms if t in text})
        yrs = sorted({int(y) for y in YEAR_RE.findall(text)})
        s.mentioned_years = yrs
        s.future_years = [y for y in yrs if y > self.boundary]
        s.fingerprints = sorted({m.group(0) for rx in _FINGERPRINT_RES
                                 for m in [rx.search(text)] if m})
        # a standalone credit line is a fingerprint too
        for line in text.split("\n"):
            if len(line.strip()) <= 40 and CREDIT_ONLY_RE.match(line.strip()):
                if "byline" not in s.fingerprints:
                    s.fingerprints.append("byline")
        return s

    # ------------------------------------------------------------- evaluate
    def evaluate(self, title: str, lead: str, label: str, *,
                 valid_labels, title_range=(6, 40),
                 lead_range=(10, 170)) -> tuple[bool, list[str], dict]:
        """Return (accepted, reasons, scan stats)."""
        reasons: list[str] = []
        blob = (title or "") + "\n" + (lead or "")
        scan = self.scan(blob)

        if not title or not title.strip():
            reasons.append("empty_title")
        if not lead or not lead.strip():
            reasons.append("empty_lead")
        if label not in valid_labels:
            reasons.append(f"invalid_label:{label!r}")
        lo, hi = title_range
        if not lo <= len(title) <= hi:
            reasons.append(f"title_len_out_of_range:{len(title)}")
        lo, hi = lead_range
        if not lo <= len(lead) <= hi:
            reasons.append(f"lead_len_out_of_range:{len(lead)}")
        for t in scan.anachronic:
            reasons.append(f"anachronic:{t}")
        for y in scan.future_years:
            reasons.append(f"future_year:{y}")
        for f in scan.fingerprints:
            reasons.append(f"fingerprint:{f}")
        stats = scan.as_dict()
        stats["n_signature_hits"] = sum(1 for w in self.signature if w in blob)
        return (not reasons), reasons, stats


def get_era_filter(lexicon_path=None) -> EraFilter:
    return EraFilter(lexicon_path)