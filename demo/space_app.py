"""Hugging Face ZeroGPU app for Name That LLM."""
from __future__ import annotations

import sys
from collections import defaultdict
from pathlib import Path

import gradio as gr
import joblib
import numpy as np
import spaces
import torch
from scipy.sparse import hstack

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
from gpu_inference import GpuLinearPredictor  # noqa: E402
from model import family_of  # noqa: E402

STYLO_MODEL = joblib.load(HERE / "model.joblib")
POOL_BUNDLE = joblib.load(HERE / "logreg_222k_bundle.joblib")
CLASSES = [str(label) for label in STYLO_MODEL.classes_]
DEVICE = "cuda" if torch.cuda.is_available() else "cpu"
STYLO_GPU = GpuLinearPredictor(STYLO_MODEL.clf, DEVICE)
POOL_GPU = GpuLinearPredictor(POOL_BUNDLE["model"], DEVICE)


def _pool_features(text: str):
    word, char = POOL_BUNDLE["vw"], POOL_BUNDLE["vc"]
    return hstack([word.transform([text]), char.transform([text])]).tocsr()


def _family_name(label: str) -> str:
    family = family_of(label)
    return "qwen" if family.startswith("qwen") else family


@spaces.GPU(duration=20)
def predict(text: str, mode: str):
    text = (text or "").strip()
    if len(text.split()) < 20:
        raise gr.Error("Enter at least 20 words. The training passages contain 36–274 words.")

    style_features = STYLO_MODEL._features([text], fit=False)
    p_style = STYLO_GPU.predict_proba(style_features)[0]
    if mode == "Stylometry only":
        probabilities = p_style
        engine = "ZeroGPU · 135-feature stylometry · 0.3786 CV"
    else:
        pool_features = _pool_features(text)
        p_pool = POOL_GPU.predict_proba(pool_features)[0]
        pool_classes = [str(label) for label in POOL_BUNDLE["classes"]]
        if pool_classes != CLASSES:
            pool_by_class = dict(zip(pool_classes, p_pool))
            p_pool = np.asarray([pool_by_class[label] for label in CLASSES])
        if mode == "Open-Pool only":
            probabilities = p_pool
            engine = "ZeroGPU · 222k Open-Pool · 0.4231 OOF"
        else:
            log_probabilities = (
                0.7 * np.log(np.clip(p_pool, 1e-12, 1.0))
                + 0.3 * np.log(np.clip(p_style, 1e-12, 1.0))
            )
            probabilities = np.exp(log_probabilities - log_probabilities.max())
            probabilities /= probabilities.sum()
            engine = "ZeroGPU · Hybrid Open-Pool + stylometry"

    by_model = {
        label: float(probability)
        for label, probability in zip(CLASSES, probabilities)
    }
    by_family = defaultdict(float)
    for label, probability in by_model.items():
        by_family[_family_name(label)] += probability
    ranked = sorted(by_model.items(), key=lambda item: item[1], reverse=True)

    return (
        {label: probability for label, probability in ranked[:6]},
        {family: float(probability) for family, probability in sorted(
            by_family.items(), key=lambda item: item[1], reverse=True
        )},
        {
            "top_model": ranked[0][0],
            "top_probability": round(ranked[0][1], 4),
            "inference_device": torch.cuda.get_device_name() if DEVICE == "cuda" else "CPU fallback",
            "engine": engine,
        },
    )


CSS = """
body { background: #090b10; color: #f4f7fb; }
.gradio-container { max-width: 1180px !important; margin: auto !important; }
.hero { border: 1px solid #242b39; border-radius: 16px; padding: 26px; background: linear-gradient(120deg,#121923,#0f141c 65%,#10201f); }
.hero h1 { margin: 0 0 8px; font-size: 30px; letter-spacing: -.04em; }
.hero p { margin: 0; color: #9aa8b8; font-size: 13px; }
.pill { display: inline-block; margin-bottom: 12px; color: #58d6c7; font: 11px monospace; letter-spacing: .12em; text-transform: uppercase; }
.panel { border: 1px solid #242b39; border-radius: 13px; background: #10141c; padding: 16px; }
.panel h3 { margin-top: 0; }
footer { display: none !important; }
"""

with gr.Blocks(
    title="Name That LLM · ZeroGPU",
    theme=gr.themes.Soft(primary_hue="teal", neutral_hue="slate"),
    css=CSS,
) as demo:
    gr.HTML(
        '<header class="hero"><span class="pill">Authorship intelligence · free ZeroGPU</span>'
        "<h1>Name That LLM</h1>"
        "<p>Analyze writing signals and compare 18 model candidates. "
        "Sparse classifier projections run on an allocated GPU.</p></header>"
    )
    with gr.Row():
        with gr.Column(scale=6):
            with gr.Group(elem_classes="panel"):
                passage = gr.Textbox(
                    label="Passage",
                    placeholder="Paste an AI-generated passage (36–274 words)…",
                    lines=12,
                )
                mode = gr.Radio(
                    ["Hybrid", "Open-Pool only", "Stylometry only"],
                    value="Hybrid",
                    label="Inference mode",
                )
                submit = gr.Button("Analyze passage", variant="primary")
        with gr.Column(scale=5):
            with gr.Group(elem_classes="panel"):
                top_models = gr.Label(label="Most likely models", num_top_classes=6)
                families = gr.Label(label="Provider / family")
                details = gr.JSON(label="Inference details")
    submit.click(predict, inputs=[passage, mode], outputs=[top_models, families, details])
    passage.submit(predict, inputs=[passage, mode], outputs=[top_models, families, details])

if __name__ == "__main__":
    demo.launch()
