"""Minimal Gradio Space entrypoint for Name That LLM.

Lazy-loads the bundled 135-feature stylometry + TF-IDF model (21.8 MB) and
222k Open-Pool LogReg bundle (16.6 MB) on first request so the Space boots fast.
"""
import sys
import threading
from pathlib import Path

import gradio as gr
import joblib
import numpy as np
import torch
from scipy.sparse import hstack

try:
    import spaces
    _gpu_decorator = spaces.GPU
except ImportError:
    def _gpu_decorator(fn):
        return fn

HERE = Path(__file__).resolve().parent
if str(HERE) not in sys.path:
    sys.path.insert(0, str(HERE))

from model import family_of  # noqa: E402,F401  (required by joblib unpickler)

DEVICE = "cuda" if torch.cuda.is_available() else "cpu"

_LOAD_LOCK = threading.Lock()
_STYLO_MODEL = None
_POOL_BUNDLE = None


def _ensure_models():
    """Load model weights lazily on first inference request."""
    global _STYLO_MODEL, _POOL_BUNDLE
    if _STYLO_MODEL is not None:
        return _STYLO_MODEL, _POOL_BUNDLE

    with _LOAD_LOCK:
        if _STYLO_MODEL is None:
            _STYLO_MODEL = joblib.load(HERE / "model.joblib")
            pool_path = HERE / "logreg_222k_bundle.joblib"
            if pool_path.exists():
                _POOL_BUNDLE = joblib.load(pool_path)
    return _STYLO_MODEL, _POOL_BUNDLE


@_gpu_decorator
def predict(text: str):
    """Predict top-k LLM probabilities for a passage (min 20 words)."""
    clean = (text or "").strip()
    if len(clean.split()) < 20:
        raise gr.Error("Please enter at least 20 words (models trained on 36-274 words).")

    stylo_model, pool_bundle = _ensure_models()
    p_stylo = stylo_model.predict_proba([clean])[0]
    classes = [str(c) for c in stylo_model.classes_]

    if pool_bundle is not None:
        vw, vc, clf = pool_bundle["vw"], pool_bundle["vc"], pool_bundle["model"]
        X = hstack([vw.transform([clean]), vc.transform([clean])]).tocsr()
        p_pool = clf.predict_proba(X)[0]
        pool_classes = [str(c) for c in pool_bundle["classes"]]
        if pool_classes != classes:
            idx_map = {c: i for i, c in enumerate(pool_classes)}
            p_pool = np.array([p_pool[idx_map[c]] for c in classes], dtype=np.float64)
        lp = 0.7 * np.log(np.clip(p_pool, 1e-12, 1.0)) + 0.3 * np.log(np.clip(p_stylo, 1e-12, 1.0))
        probs = np.exp(lp - lp.max())
        probs /= probs.sum()
    else:
        probs = p_stylo

    return {label: float(p) for label, p in zip(classes, probs)}


demo = gr.Interface(
    fn=predict,
    inputs=gr.Textbox(
        lines=10,
        label="Passage",
        placeholder="Paste 36-274 words of AI-generated text...",
    ),
    outputs=gr.Label(num_top_classes=5, label="Top-5 Predicted LLMs"),
    title="Name That LLM",
    description=(
        f"Identify which of 18 frontier LLMs wrote a short passage "
        f"(Hybrid 222k Open-Pool + 135-Feature Stylometry · device: {DEVICE})."
    ),
)

if __name__ == "__main__":
    demo.launch()
