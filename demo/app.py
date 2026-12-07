"""Gradio demo: paste a passage, see which LLM most likely wrote it.

    python demo/app.py
"""
import sys
from collections import defaultdict
from pathlib import Path

import gradio as gr
import joblib
import numpy as np
from scipy.sparse import hstack

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
from model import family_of  # noqa: E402,F401  (needed so joblib can load the model)

stylo_model = joblib.load(HERE / "model.joblib")
POOL_BUNDLE_PATH = HERE / "logreg_222k_bundle.joblib"
pool_bundle = joblib.load(POOL_BUNDLE_PATH) if POOL_BUNDLE_PATH.exists() else None


def _norm_family(label: str) -> str:
    fam = family_of(label)
    return "qwen" if fam.startswith("qwen") else fam


def _predict_pool_probs(text: str):
    vw, vc, clf = pool_bundle["vw"], pool_bundle["vc"], pool_bundle["model"]
    X = hstack([vw.transform([text]), vc.transform([text])]).tocsr()
    return clf.predict_proba(X)[0], [str(c) for c in pool_bundle["classes"]]


def predict(text: str, mode: str = "Hybrid (222k Open-Pool + Stylometry)"):
    text = (text or "").strip()
    if len(text.split()) < 20:
        raise gr.Error("Please paste at least 20 words. The model was trained on passages of 36-274 words.")

    p_stylo = stylo_model.predict_proba([text])[0]
    classes = [str(c) for c in stylo_model.classes_]

    if pool_bundle is not None and mode != "Stylometry Demo Only (0.379 CV)":
        p_pool, pool_classes = _predict_pool_probs(text)
        if pool_classes != classes:
            idx_map = {c: i for i, c in enumerate(pool_classes)}
            p_pool = np.array([p_pool[idx_map[c]] for c in classes], dtype=np.float64)
        if mode == "222k Open-Pool Only (0.423 CV)":
            probs = p_pool
        else:
            # Log-probability blend: 0.7 * 222k Open-Pool + 0.3 * Stylometry
            lp = 0.7 * np.log(np.clip(p_pool, 1e-12, 1.0)) + 0.3 * np.log(np.clip(p_stylo, 1e-12, 1.0))
            probs = np.exp(lp - lp.max())
            probs /= probs.sum()
    else:
        probs = p_stylo

    by_model = {label: float(p) for label, p in zip(classes, probs)}
    by_family = defaultdict(float)
    for label, p in by_model.items():
        by_family[_norm_family(label)] += p
    return by_model, dict(by_family)


with gr.Blocks(title="Name That LLM") as demo:
    gr.Markdown(
        "# Name That LLM\n"
        "Paste a passage written by an AI model and see which of 18 LLMs most likely wrote it.\n\n"
        "*Local CPU Ensemble: 222k Open-Pool LogReg (`0.4231` 5-fold OOF) + 135-Feature Stylometry Demo (`0.3786` CV). "
        "Note: Our `0.721` Kaggle model (`Week 09`) runs 100+ GB of 14B–27B LLMs on dual T4 GPUs and cannot run on a local laptop CPU.*"
    )
    with gr.Row():
        with gr.Column(scale=3):
            inp = gr.Textbox(lines=12, label="Passage", placeholder="Paste 36-274 words of AI-generated text...")
            mode = gr.Radio(
                choices=[
                    "Hybrid (222k Open-Pool + Stylometry)",
                    "222k Open-Pool Only (0.423 CV)",
                    "Stylometry Demo Only (0.379 CV)",
                ],
                value="Hybrid (222k Open-Pool + Stylometry)",
                label="Local Model Mode",
            )
            btn = gr.Button("Who wrote this?", variant="primary")
        with gr.Column(scale=2):
            out_family = gr.Label(num_top_classes=6, label="Provider / family")
            out_model = gr.Label(num_top_classes=5, label="Specific model")
    btn.click(predict, inputs=[inp, mode], outputs=[out_model, out_family])

if __name__ == "__main__":
    demo.launch()
