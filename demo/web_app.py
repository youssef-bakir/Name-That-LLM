"""Flagship Web UI Server for Name That LLM.

Supports:
  1. Remote Kaggle Week 09 (0.721 Public LB) GPU API Bridge when a tunnel URL is provided.
  2. Built-in Local CPU Hybrid Engine (222k Open-Pool LogReg 0.4231 OOF + 135-Feature Stylometry 0.3786 CV).

Run from repo root:
    python demo/web_app.py
Then open: http://127.0.0.1:7860
"""
import csv
import math
import os
import re
import sys
import time
from collections import Counter, defaultdict
from pathlib import Path
from typing import Optional

import joblib
import numpy as np
import requests
import uvicorn
from fastapi import FastAPI, HTTPException
from fastapi.responses import FileResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel
from scipy.sparse import hstack

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
from model import family_of  # noqa: E402,F401

stylo_model = joblib.load(HERE / "model.joblib")
POOL_BUNDLE_PATH = HERE / "logreg_222k_bundle.joblib"
pool_bundle = None
if POOL_BUNDLE_PATH.exists():
    try:
        pool_bundle = joblib.load(POOL_BUNDLE_PATH)
    except Exception as exc:
        print(f"[warn] Could not load {POOL_BUNDLE_PATH.name}: {exc}", file=sys.stderr)
CLASSES = [str(c) for c in stylo_model.classes_]

LAB_META = {
    "claude": {"lab": "Anthropic", "color": "#F97316"},
    "gpt": {"lab": "OpenAI", "color": "#10B981"},
    "gemini": {"lab": "Google", "color": "#3B82F6"},
    "glm": {"lab": "ZAI (GLM)", "color": "#8B5CF6"},
    "qwen": {"lab": "Alibaba (Qwen)", "color": "#06B6D4"},
    "kimi": {"lab": "Moonshot AI", "color": "#EC4899"},
}

SAMPLES = [
    {
        "title": "Claude Opus 5",
        "hint": "Planetary Formation",
        "text": (
            "In the solar system's violent infancy, Jupiter came rolling inward, a thousand Earths of "
            "hydrogen dragged sunward by the hissing gas of the young disk. Worlds half-formed stood "
            "in its path—rocky embryos gathering mass where Mercury and Venus would someday orbit—and "
            "it scattered them like pins, flinging some into the Sun's furnace, grinding others into "
            "rubble that rained back through the dark. Then Saturn caught it in gravitational resonance "
            "and hauled it out again, a cosmic reprieve, leaving the inner system swept clean, starved, "
            "and strangely small—and leaving Earth, in that wreckage, just room enough to be born."
        ),
    },
    {
        "title": "Gemini 3.1 Pro",
        "hint": "Explanatory Depth",
        "text": (
            "We navigate the modern world with an unearned arrogance, assuming we deeply comprehend the "
            "machinery of our daily lives. Because we can effortlessly zip a coat, flush a toilet, or "
            "ride a bicycle, we confuse mere familiarity with genuine knowledge. This cognitive blind "
            "spot is the illusion of explanatory depth. It takes only a single question about how a "
            "zipper actually works to brutally expose the vast, humbling emptiness of our true understanding."
        ),
    },
    {
        "title": "GPT-5.6 Sol",
        "hint": "Concept of Ma",
        "text": (
            "Ma is the breath between brushstrokes, the hush that lets a temple bell continue ringing "
            "within the heart. Neither emptiness nor absence, it is a luminous interval where form "
            "awakens to its own edges. In a quiet room, an unplayed note, or untouched paper, Ma "
            "gathers possibility, inviting attention to rest, deepen, and discover that silence itself "
            "is gently shaping what appears."
        ),
    },
    {
        "title": "GLM-5.3",
        "hint": "Arctic Permafrost",
        "text": (
            "Beneath the frozen Arctic sleeps a giant: permafrost holding perhaps 1,400 billion tons "
            "of carbon, nearly twice what today's atmosphere contains, the mummified remains of plants "
            "and animals accumulated over tens of thousands of years. As humanity warms the planet, "
            "this frozen vault is cracking open. Microbes awaken and devour the ancient organic matter, "
            "exhaling carbon dioxide and methane, a greenhouse gas more than eighty times stronger than "
            "CO2 over twenty years. Each extra ton of gas traps more heat, thaws more ground, and "
            "unlocks still more emissions, a self-reinforcing feedback loop that no treaty can switch off."
        ),
    },
]


def _norm_family(label: str) -> str:
    fam = family_of(label)
    return "qwen" if fam.startswith("qwen") else fam


DISCOURSE_WORDS = [
    "however", "furthermore", "moreover", "therefore", "thus", "consequently",
    "ultimately", "essentially", "notably", "specifically", "indeed", "meanwhile",
    "additionally", "alternatively", "particularly", "overall",
]
DISCOURSE_RE = re.compile(r"\b(" + "|".join(DISCOURSE_WORDS) + r")\b", re.IGNORECASE)
HYPHEN_RE = re.compile(r"\b[A-Za-z]+-[A-Za-z]+\b")


def extract_forensics(text: str) -> dict:
    words = text.split()
    n_words = len(words)
    n_chars = len(text)
    sents = [s.strip() for s in re.split(r"[.!?]+", text) if s.strip()]
    n_sents = max(1, len(sents))
    sent_lengths = [len(s.split()) for s in sents] or [n_words]
    avg_sent_words = round(sum(sent_lengths) / n_sents, 1)

    em_spaced = text.count(" \u2014 ")
    em_total = text.count("\u2014")
    em_unspaced = em_total - em_spaced
    curly_apos = text.count("\u2019") + text.count("\u2018")
    straight_apos = text.count("'")
    curly_q = text.count("\u201c") + text.count("\u201d")
    straight_q = text.count('"')
    semicolons = text.count(";")
    colons = text.count(":")

    clean_words = [w.lower().strip(".,;:!?\"'()\u2014\u2013\u2019\u2018\u201c\u201d") for w in words]
    clean_words = [w for w in clean_words if w]
    freq = Counter(clean_words)
    ttr = len(freq) / max(1, len(clean_words))
    hapax_ratio = sum(1 for c in freq.values() if c == 1) / max(1, len(freq))

    discourse_matches = [m.group(0).lower() for m in DISCOURSE_RE.finditer(text)]
    hyphen_matches = HYPHEN_RE.findall(text)

    clues = []
    if em_total == 0:
        clues.append("0 em-dashes (\u2014): strongly consistent with Gemini / Qwen / GPT-6 Astra")
    elif em_spaced > 0:
        clues.append(f"{em_spaced} spaced em-dash ( \u2014 ): strong signature of Claude Opus 4.6 / Opus 5 or GLM-5.3")
    elif em_unspaced > 0:
        clues.append(f"{em_unspaced} unspaced em-dash (\u2014): typical of Claude Fable/Sonnet/Opus 4.8 or GLM")

    if curly_apos > 0 and straight_apos == 0:
        clues.append(f"{curly_apos} curly apostrophe (\u2019) & 0 straight ('): strong GPT-5.6 / Kimi / Qwen signature")
    elif straight_apos > 0 and curly_apos == 0:
        clues.append(f"{straight_apos} straight apostrophe (') & 0 curly (\u2019): strongly favors Claude or GLM-5.3")

    if semicolons >= 1:
        clues.append(f"{semicolons} semicolon(s): elevated in GPT-5.5/5.6 Sol, Kimi-K3, and Claude Opus 5")
    if discourse_matches:
        unique_dm = ", ".join(sorted(set(discourse_matches))[:4])
        clues.append(f"{len(discourse_matches)} discourse marker(s) ({unique_dm}): structural transition fingerprint")
    if len(hyphen_matches) >= 2:
        clues.append(f"{len(hyphen_matches)} hyphenated compound(s): dense modifier style common in Claude & GPT-5.6")
    if not clues:
        clues.append("Neutral punctuation profile \u2014 relying on n-gram & lexical rhythm fingerprints")

    punct_total = em_total + semicolons + colons + text.count(",") + text.count("!") + text.count("?")
    radar = {
        "lexical_diversity": round(min(100.0, ttr * 125.0), 1),
        "sentence_complexity": round(min(100.0, avg_sent_words * 3.2), 1),
        "em_dash_signal": round(min(100.0, em_total * 28.0), 1),
        "curly_quote_signal": round(min(100.0, (curly_apos + curly_q) * 20.0), 1),
        "punctuation_density": round(min(100.0, (punct_total / max(1, n_words)) * 450.0), 1),
        "discourse_markers": round(min(100.0, (len(discourse_matches) + len(hyphen_matches)) * 22.0), 1),
    }

    return {
        "words": n_words,
        "chars": n_chars,
        "sentences": len(sents),
        "avg_sent_words": avg_sent_words,
        "ttr": round(ttr, 3),
        "hapax_ratio": round(hapax_ratio, 3),
        "em_spaced": em_spaced,
        "em_unspaced": em_unspaced,
        "curly_apos": curly_apos,
        "straight_apos": straight_apos,
        "curly_quotes": curly_q,
        "straight_quotes": straight_q,
        "semicolons": semicolons,
        "colons": colons,
        "hyphen_compounds": len(hyphen_matches),
        "discourse_count": len(discourse_matches),
        "discourse_words": sorted(set(discourse_matches)),
        "radar": radar,
        "clues": clues,
    }


def predict_local(text: str, mode: str) -> tuple[dict, str]:
    p_stylo = stylo_model.predict_proba([text])[0]
    if pool_bundle is not None and mode != "stylometry":
        vw, vc, clf = pool_bundle["vw"], pool_bundle["vc"], pool_bundle["model"]
        X = hstack([vw.transform([text]), vc.transform([text])]).tocsr()
        p_pool = clf.predict_proba(X)[0]
        p_classes = [str(c) for c in pool_bundle["classes"]]
        if p_classes != CLASSES:
            idx_map = {c: i for i, c in enumerate(p_classes)}
            p_pool = np.array([p_pool[idx_map[c]] for c in CLASSES], dtype=np.float64)
        if mode == "pool":
            probs = p_pool
            engine = "Local CPU · 222k Open-Pool LogReg (0.4231 OOF)"
        else:
            lp = 0.7 * np.log(np.clip(p_pool, 1e-12, 1.0)) + 0.3 * np.log(np.clip(p_stylo, 1e-12, 1.0))
            probs = np.exp(lp - lp.max())
            probs /= probs.sum()
            engine = "Local CPU · Hybrid 222k Pool + Stylometry (0.423+ OOF)"
    else:
        probs = p_stylo
        engine = "Local CPU · 135-Feature Stylometry (0.3786 CV)"
    return {c: float(p) for c, p in zip(CLASSES, probs)}, engine


app = FastAPI(title="Name That LLM", version="2.0")
app.mount("/static", StaticFiles(directory=str(HERE / "static")), name="static")


class PredictRequest(BaseModel):
    text: str
    mode: str = "hybrid"
    remote_url: Optional[str] = None


class CompareRequest(BaseModel):
    text_a: str
    text_b: str
    mode: str = "hybrid"
    remote_url: Optional[str] = None


def _build_taxonomy() -> list[dict]:
    grouped = defaultdict(list)
    for cls in CLASSES:
        grouped[_norm_family(cls)].append(cls)
    return [
        {
            "key": k,
            "lab": LAB_META.get(k, {}).get("lab", k.title()),
            "color": LAB_META.get(k, {}).get("color", "#06B6D4"),
            "models": sorted(v),
        }
        for k, v in grouped.items()
    ]


def _run_inference(text: str, mode: str, remote_url: Optional[str]) -> dict:
    t0 = time.perf_counter()
    clean = (text or "").strip()
    if len(clean.split()) < 20:
        raise HTTPException(status_code=400, detail="Please enter at least 20 words (models trained on 36\u2013274 words).")

    by_model = None
    engine = ""
    remote_err = None

    if remote_url and remote_url.strip():
        url = remote_url.strip().rstrip("/") + "/predict"
        try:
            resp = requests.post(url, json={"text": clean}, timeout=25)
            resp.raise_for_status()
            data = resp.json()
            if "by_model" in data and len(data["by_model"]) == 18:
                by_model = {str(k): float(v) for k, v in data["by_model"].items()}
                engine = "Kaggle 2xT4 GPU \u00b7 Week 09 Multi-Backbone (0.721 LB)"
        except Exception as exc:
            remote_err = str(exc)

    if by_model is None:
        by_model, engine = predict_local(clean, mode)
        if remote_err:
            engine += f" (Remote 0.721 fallback: {remote_err[:60]})"

    sorted_models = sorted(by_model.items(), key=lambda x: -x[1])
    by_family = defaultdict(float)
    for label, p in by_model.items():
        by_family[_norm_family(label)] += p
    sorted_labs = [
        {
            "key": k,
            "lab": LAB_META.get(k, {}).get("lab", k.title()),
            "color": LAB_META.get(k, {}).get("color", "#06B6D4"),
            "prob": float(v),
        }
        for k, v in sorted(by_family.items(), key=lambda x: -x[1])
    ]

    top_model, top_prob = sorted_models[0]
    second_model, second_prob = sorted_models[1]
    top_fam_key = _norm_family(top_model)
    second_fam_key = _norm_family(second_model)

    # Normalized Shannon entropy across 18 classes (0 = certain, 1 = uniform)
    probs_arr = np.array([max(1e-12, float(p)) for _, p in sorted_models], dtype=np.float64)
    probs_arr /= probs_arr.sum()
    entropy = float(-np.sum(probs_arr * np.log(probs_arr)) / math.log(len(probs_arr)))

    forensics = extract_forensics(clean)
    latency_ms = round((time.perf_counter() - t0) * 1000.0, 1)

    return {
        "engine": engine,
        "latency_ms": latency_ms,
        "top_model": top_model,
        "top_prob": top_prob,
        "top_family": LAB_META.get(top_fam_key, {}).get("lab", top_fam_key),
        "top_color": LAB_META.get(top_fam_key, {}).get("color", "#06B6D4"),
        "second_model": second_model,
        "second_prob": second_prob,
        "is_sibling_battle": top_fam_key == second_fam_key,
        "entropy": round(entropy, 3),
        "margin": round(top_prob - second_prob, 4),
        "models": [
            {
                "model": m,
                "prob": p,
                "lab": LAB_META.get(_norm_family(m), {}).get("lab", ""),
                "color": LAB_META.get(_norm_family(m), {}).get("color", "#06B6D4"),
            }
            for m, p in sorted_models
        ],
        "labs": sorted_labs,
        "forensics": forensics,
    }


@app.get("/")
def index():
    return FileResponse(HERE / "static" / "index.html")


@app.get("/api/health")
def health():
    return {
        "status": "ok",
        "has_pool_bundle": pool_bundle is not None,
        "classes": CLASSES,
        "labs_taxonomy": _build_taxonomy(),
        "samples": SAMPLES,
    }


@app.get("/api/experiments")
def api_experiments():
    csv_path = HERE.parent / "experiments.csv"
    rows = []
    if csv_path.exists():
        with csv_path.open("r", encoding="utf-8") as fh:
            for row in csv.DictReader(fh):
                if not row.get("id"):
                    continue
                cv_raw = (row.get("cv_balanced_acc") or "").strip()
                rt_raw = (row.get("runtime_sec") or "").strip()
                rows.append({
                    "id": row["id"],
                    "date": row.get("date", ""),
                    "description": row.get("description", ""),
                    "cv": float(cv_raw) if cv_raw else None,
                    "runtime_sec": float(rt_raw) if rt_raw else None,
                    "notes": row.get("notes", ""),
                })
    return {"experiments": rows}


@app.post("/api/predict")
def api_predict(req: PredictRequest):
    return _run_inference(req.text, req.mode, req.remote_url)


@app.post("/api/compare")
def api_compare(req: CompareRequest):
    res_a = _run_inference(req.text_a, req.mode, req.remote_url)
    res_b = _run_inference(req.text_b, req.mode, req.remote_url)
    labs_b = {item["key"]: item["prob"] for item in res_b["labs"]}
    lab_deltas = [
        {
            "key": item["key"],
            "lab": item["lab"],
            "color": item["color"],
            "prob_a": item["prob"],
            "prob_b": labs_b.get(item["key"], 0.0),
            "delta": round(item["prob"] - labs_b.get(item["key"], 0.0), 4),
        }
        for item in res_a["labs"]
    ]
    return {"a": res_a, "b": res_b, "lab_deltas": lab_deltas}


if __name__ == "__main__":
    port = int(os.environ.get("PORT", "7860"))
    uvicorn.run(app, host="0.0.0.0", port=port)
