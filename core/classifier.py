import math
from typing import Any, Dict, List, Optional, Tuple
import numpy as np

try:
    from backend.raga_db import RAGA_DB_V3
except ImportError:
    from raga_db import RAGA_DB_V3

SWARA_NAMES = ["Sa", "re", "Re", "ga", "Ga", "Ma", "Ma'", "Pa", "dha", "Dha", "ni", "Ni"]
SWARA_TO_IDX = {name: idx for idx, name in enumerate(SWARA_NAMES)}

DAY_TIMES = {"dawn", "morning", "afternoon"}
NIGHT_TIMES = {"sunset", "evening", "night", "midnight"}


def cosine_similarity(v1, v2):
    if np.linalg.norm(v1) == 0 or np.linalg.norm(v2) == 0:
        return 0.0
    return float(np.dot(v1, v2) / (np.linalg.norm(v1) * np.linalg.norm(v2)))


def lcs_length(a, b):
    m, n = len(a), len(b)
    dp = [[0] * (n + 1) for _ in range(m + 1)]
    for i in range(1, m + 1):
        for j in range(1, n + 1):
            if a[i - 1] == b[j - 1]:
                dp[i][j] = dp[i - 1][j - 1] + 1
            else:
                dp[i][j] = max(dp[i - 1][j], dp[i][j - 1])
    return dp[m][n]


def get_transition_score(input_transitions, template_transitions):
    if not template_transitions:
        return 0.0
    inter = 0
    total = sum(input_transitions.values())
    for k, v in template_transitions.items():
        inter += min(v, input_transitions.get(k, 0))
    return float(np.sqrt(inter / (total + 1e-9)))


def _raga_time_bucket(time_str: str) -> Optional[str]:
    t = (time_str or "").strip().lower()
    if t in DAY_TIMES:
        return "Day"
    if t in NIGHT_TIMES:
        return "Night"
    return None


def _contains_subsequence(seq: List[int], pattern: List[int]) -> bool:
    if not pattern or len(seq) < len(pattern):
        return False
    plen = len(pattern)
    for i in range(len(seq) - plen + 1):
        if seq[i : i + plen] == pattern:
            return True
    return False


def _softmax_scores(raw_scores: List[float], temperature: float = 1.5) -> List[float]:
    if not raw_scores:
        return []
    m = max(raw_scores)
    exps = [math.exp((s - m) / temperature) for s in raw_scores]
    total = sum(exps) + 1e-9
    return [e / total for e in exps]


def classify_raga(
    features: Dict[str, Any],
    neural_mood: Optional[str] = None,
    clap_confidence: Optional[float] = None,
    template_path: Optional[str] = None,
) -> Dict[str, Any]:
    """
    Neuro-symbolic Raga classifier scoring all ragas in RAGA_DB_V3 using:
    1. Allowed Swara coverage (weighted by prominence & Vadi/Samvadi importance)
    2. Forbidden (Varjya) Swara penalties
    3. Vadi & Samvadi dominant-note match bonuses
    4. Pakad phrase subsequence matches
    5. Time-of-day alignment blended with CLAP neural mood
    """
    swara_dist = features.get("swara_distribution", {}) or {}
    swara_seq_names = features.get("swara_sequence", []) or []
    tempo = float(features.get("tempo", 100) or 100)
    pitch_range = features.get("pitch_range", [100, 200]) or [100, 200]
    range_hz = float(pitch_range[1] - pitch_range[0]) if len(pitch_range) >= 2 else 0.0

    # Acoustic vs CLAP time-of-day determination
    acoustic_time = "Day" if (tempo > 120 or range_hz > 45) else "Night"
    if neural_mood in ("Day", "Night"):
        clap_conf = float(clap_confidence if clap_confidence is not None else 0.6)
        time_of_day = neural_mood if clap_conf >= 0.52 else acoustic_time
    else:
        clap_conf = 0.5
        time_of_day = acoustic_time

    # Build 12-bin normalized histogram & pitch-class sequence
    hist = np.zeros(12, dtype=float)
    for swara, val in swara_dist.items():
        idx = SWARA_TO_IDX.get(swara)
        if idx is not None:
            hist[idx] += float(val)
    if hist.sum() > 0:
        hist = hist / hist.sum()

    seq_indices = [SWARA_TO_IDX[s] for s in swara_seq_names if s in SWARA_TO_IDX]
    sorted_notes = np.argsort(-hist)
    top1_idx = int(sorted_notes[0]) if hist.sum() > 0 else -1
    top2_idx = int(sorted_notes[1]) if hist.sum() > 0 else -1

    scored: List[Tuple[str, float, List[str]]] = []

    for raga_name, info in RAGA_DB_V3.items():
        allowed = set(info.get("notes", []))
        forbidden = info.get("forbidden", [])
        vadi = info.get("vadi")
        samvadi = info.get("samvadi")
        pakads = info.get("pakads", [])

        reasons: List[str] = []

        # 1. Allowed Swaras coverage (weighted)
        coverage_raw = float(sum(hist[n] for n in allowed))
        weighted_score = 0.0
        for n in allowed:
            w = 3.0 if n == vadi else (2.0 if n == samvadi else 1.2)
            weighted_score += float(hist[n]) * w
        reasons.append(f"Allowed swara coverage: {coverage_raw * 100:.1f}%")

        # 2. Forbidden Swaras penalty
        forbidden_energy = float(sum(hist[n] for n in forbidden))
        penalty = 0.0
        for n in forbidden:
            if hist[n] > 0.02:
                penalty += float(hist[n]) * 10.0
        if forbidden_energy <= 0.05:
            reasons.append("Clean varjya (forbidden) note adherence")
        else:
            reasons.append(f"Forbidden note leakage: {forbidden_energy * 100:.1f}%")

        # 3. Vadi & Samvadi match bonus
        vadi_bonus = 0.0
        if vadi is not None and vadi in (top1_idx, top2_idx):
            vadi_bonus += 0.45
            reasons.append(f"Vadi ({SWARA_NAMES[vadi]}) prominent")
        if samvadi is not None and samvadi in (top1_idx, top2_idx):
            vadi_bonus += 0.25
            reasons.append(f"Samvadi ({SWARA_NAMES[samvadi]}) prominent")

        # 4. Pakad phrase match bonus
        pakad_bonus = 0.0
        matched_pakads = []
        for pakad in pakads:
            if _contains_subsequence(seq_indices, pakad):
                pakad_bonus += 0.65
                matched_pakads.append("-".join(SWARA_NAMES[p] for p in pakad))
        if matched_pakads:
            reasons.append(f"Pakad match: {', '.join(matched_pakads[:2])}")

        # 5. Time-of-day alignment blended with CLAP mood
        raga_bucket = _raga_time_bucket(info.get("time", ""))
        time_bonus = 0.0
        if raga_bucket is not None:
            if raga_bucket == time_of_day:
                time_bonus = 0.25 * clap_conf
                reasons.append(f"Time-of-day aligned ({info.get('time')} / {time_of_day})")
            else:
                time_bonus = -0.10 * clap_conf

        total_score = weighted_score - penalty + vadi_bonus + pakad_bonus + time_bonus
        scored.append((raga_name, float(total_score), reasons))

    scored.sort(key=lambda x: x[1], reverse=True)
    probs = _softmax_scores([s[1] for s in scored], temperature=0.8)

    top_raga, top_raw, top_reasons = scored[0]
    top_conf = round(float(probs[0]), 4) if probs else 0.0

    top_candidates = [
        {
            "raga": name,
            "score": round(float(probs[idx]), 4),
            "reasons": reasons,
        }
        for idx, (name, _, reasons) in enumerate(scored[:3])
    ]

    return {
        "prediction": top_raga,
        "predicted_raga": top_raga,
        "raga_confidence": top_conf,
        "confidence": top_conf,
        "time_of_day": time_of_day,
        "top_candidates": top_candidates,
        "match_type": "Neuro-Symbolic Raga Match",
        "note": (
            f"Identified Raga {top_raga} ({time_of_day} profile) "
            f"with {top_conf * 100:.1f}% calibrated confidence."
        ),
        "analysis": {
            "dominant_features": top_reasons,
            "why_not_others": [
                f"{c['raga']} ({c['score'] * 100:.1f}%)" for c in top_candidates[1:]
            ],
        },
        "alternatives": [c["raga"] for c in top_candidates[1:]],
        "ranked": [(c["raga"], c["score"]) for c in top_candidates],
    }
