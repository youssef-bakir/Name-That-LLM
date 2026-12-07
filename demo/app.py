"""Gradio demo: paste a passage, see which LLM most likely wrote it.

    python demo/app.py
"""
import sys
from collections import defaultdict
from pathlib import Path

import gradio as gr
import joblib

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
from model import family_of  # noqa: E402,F401  (needed so joblib can load the model)

model = joblib.load(HERE / "model.joblib")


def predict(text: str):
    text = (text or "").strip()
    if len(text.split()) < 20:
        raise gr.Error("Please paste at least 20 words. The model was trained on passages of 36-274 words.")
    probs = model.predict_proba([text])[0]
    by_model = {str(label): float(p) for label, p in zip(model.classes_, probs)}
    by_family = defaultdict(float)
    for label, p in by_model.items():
        by_family[family_of(label)] += p
    return by_model, dict(by_family)


with gr.Blocks(title="Name That LLM") as demo:
    gr.Markdown(
        "# Name That LLM\n"
        "Paste a passage written by an AI model and see which of 18 LLMs most likely wrote it.\n\n"
        "*Demo model: TF-IDF + stylometry + logistic regression (~0.38 balanced accuracy on held-out "
        "prompts, against 0.056 for random guessing). Telling sibling versions of the same family apart "
        "is the hard part; the provider is right far more often.*"
    )
    with gr.Row():
        with gr.Column(scale=3):
            inp = gr.Textbox(lines=12, label="Passage", placeholder="Paste 36-274 words of AI-generated text...")
            btn = gr.Button("Who wrote this?", variant="primary")
        with gr.Column(scale=2):
            out_family = gr.Label(num_top_classes=6, label="Provider / family")
            out_model = gr.Label(num_top_classes=5, label="Specific model")
    btn.click(predict, inputs=inp, outputs=[out_model, out_family])

if __name__ == "__main__":
    demo.launch()
