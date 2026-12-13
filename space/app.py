"""Flagship Gradio Space UI for Name That LLM (ZeroGPU + Lazy Loading)."""
import html
import re
import sys
import threading
import time
from collections import defaultdict
from pathlib import Path

import gradio as gr
import joblib
import numpy as np
import requests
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

LAB_META = {
    "claude": {"lab": "Anthropic", "color": "#F97316"},
    "gpt": {"lab": "OpenAI", "color": "#10B981"},
    "gemini": {"lab": "Google", "color": "#3B82F6"},
    "glm": {"lab": "ZAI (GLM)", "color": "#8B5CF6"},
    "qwen": {"lab": "Alibaba (Qwen)", "color": "#06B6D4"},
    "kimi": {"lab": "Moonshot AI", "color": "#EC4899"},
}

EXAMPLES = [
    [
        "In the solar system's violent infancy, Jupiter came rolling inward, a thousand Earths of "
        "hydrogen dragged sunward by the hissing gas of the young disk. Worlds half-formed stood "
        "in its path—rocky embryos gathering mass where Mercury and Venus would someday orbit—and "
        "it scattered them like pins, flinging some into the Sun's furnace, grinding others into "
        "rubble that rained back through the dark. Then Saturn caught it in gravitational resonance "
        "and hauled it out again, a cosmic reprieve, leaving the inner system swept clean, starved, "
        "and strangely small—and leaving Earth, in that wreckage, just room enough to be born."
    ],
    [
        "We navigate the modern world with an unearned arrogance, assuming we deeply comprehend the "
        "machinery of our daily lives. Because we can effortlessly zip a coat, flush a toilet, or "
        "ride a bicycle, we confuse mere familiarity with genuine knowledge. This cognitive blind "
        "spot is the illusion of explanatory depth. It takes only a single question about how a "
        "zipper actually works to brutally expose the vast, humbling emptiness of our true understanding."
    ],
    [
        "Ma is the breath between brushstrokes, the hush that lets a temple bell continue ringing "
        "within the heart. Neither emptiness nor absence, it is a luminous interval where form "
        "awakens to its own edges. In a quiet room, an unplayed note, or untouched paper, Ma "
        "gathers possibility, inviting attention to rest, deepen, and discover that silence itself "
        "is gently shaping what appears."
    ],
    [
        "Beneath the frozen Arctic sleeps a giant: permafrost holding perhaps 1,400 billion tons "
        "of carbon, nearly twice what today's atmosphere contains, the mummified remains of plants "
        "and animals accumulated over tens of thousands of years. As humanity warms the planet, "
        "this frozen vault is cracking open. Microbes awaken and devour the ancient organic matter, "
        "exhaling carbon dioxide and methane, a greenhouse gas more than eighty times stronger than "
        "CO2 over twenty years. Each extra ton of gas traps more heat, thaws more ground, and "
        "unlocks still more emissions, a self-reinforcing feedback loop that no treaty can switch off."
    ],
]

CUSTOM_CSS = """
.gradio-container {
  background: radial-gradient(ellipse 75% 45% at 75% -10%, rgba(59,130,246,0.14), transparent 65%),
              radial-gradient(ellipse 60% 40% at 10% 100%, rgba(45,212,191,0.10), transparent 60%),
              #06080d !important;
  color: #f3f6fc !important;
  max-width: 1280px !important;
  margin: 0 auto !important;
}
.hero-banner {
  border: 1px solid rgba(148,163,184,0.16);
  border-radius: 16px;
  padding: 22px 26px;
  background: linear-gradient(135deg, rgba(14,19,29,0.95), rgba(18,26,42,0.9));
  margin-bottom: 12px;
}
.hero-title {
  font-size: 28px;
  font-weight: 800;
  letter-spacing: -0.03em;
  margin: 0 0 6px 0;
  background: linear-gradient(90deg, #f3f6fc, #2dd4bf);
  -webkit-background-clip: text;
  -webkit-text-fill-color: transparent;
}
.hero-sub { color: #b9c4d6; font-size: 13.5px; margin: 0 0 12px 0; }
.badge-row { display: flex; flex-wrap: wrap; gap: 8px; }
.kpi-badge {
  padding: 4px 10px;
  border-radius: 999px;
  font-size: 11px;
  font-weight: 700;
  border: 1px solid rgba(45,212,191,0.28);
  background: rgba(45,212,191,0.10);
  color: #2dd4bf;
}
.verdict-card {
  border: 1px solid rgba(148,163,184,0.18);
  border-radius: 14px;
  padding: 18px 20px;
  background: rgba(14,19,29,0.92);
}
.fx-grid {
  display: grid;
  grid-template-columns: repeat(3, 1fr);
  gap: 8px;
  margin-top: 12px;
}
.fx-box {
  border: 1px solid rgba(148,163,184,0.14);
  border-radius: 10px;
  padding: 10px;
  background: #080b12;
}
.fx-val { font-size: 18px; font-weight: 800; color: #f3f6fc; font-family: monospace; }
.fx-lbl { font-size: 10px; color: #7c8aa1; text-transform: uppercase; letter-spacing: 0.06em; margin-top: 2px; }
.fx-clue {
  margin-top: 8px;
  border-left: 3px solid #2dd4bf;
  padding: 8px 10px;
  background: rgba(45,212,191,0.06);
  border-radius: 0 8px 8px 0;
  font-size: 12px;
  color: #b9c4d6;
}
"""

_LOAD_LOCK = threading.Lock()
_STYLO_MODEL = None
_POOL_BUNDLE = None


def _norm_family(label: str) -> str:
    fam = family_of(label)
    return "qwen" if fam.startswith("qwen") else fam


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


def _forensics_html(text: str, top_model: str, top_prob: float, second_model: str, second_prob: float, latency_ms: float, engine_label: str) -> str:
    words = text.split()
    n_words = len(words)
    em_spaced = text.count(" \u2014 ")
    em_unspaced = text.count("\u2014") - em_spaced
    curly_apos = text.count("\u2019") + text.count("\u2018")
    straight_apos = text.count("'")
    semicolons = text.count(";")
    clean_words = [w.lower().strip(".,;:!?\"'()\u2014\u2013\u2019\u2018\u201c\u201d") for w in words]
    clean_words = [w for w in clean_words if w]
    ttr = len(set(clean_words)) / max(1, len(clean_words))

    fam_key = _norm_family(top_model)
    fam_info = LAB_META.get(fam_key, {"lab": fam_key.title(), "color": "#2dd4bf"})
    second_fam = _norm_family(second_model)
    margin = (top_prob - second_prob) * 100.0

    clues = []
    if em_spaced + em_unspaced == 0:
        clues.append("0 em-dashes: consistent with Gemini / Qwen / GPT-6 Astra.")
    elif em_spaced > 0:
        clues.append(f"{em_spaced} spaced em-dash ( — ): strong Claude Opus / GLM-5.3 signature.")
    else:
        clues.append(f"{em_unspaced} tight em-dash (—): typical of Claude Fable / Sonnet / GLM.")

    if curly_apos > 0 and straight_apos == 0:
        clues.append(f"{curly_apos} curly apostrophe(s) & 0 straight: strong GPT-5.6 / Kimi / Qwen signal.")
    elif straight_apos > 0 and curly_apos == 0:
        clues.append(f"{straight_apos} straight apostrophe(s) & 0 curly: favors Claude or GLM-5.3.")
    if semicolons > 0:
        clues.append(f"{semicolons} semicolon(s): elevated in GPT-5.5/5.6 Sol, Kimi-K3, and Claude Opus 5.")

    sibling_banner = ""
    if fam_key == second_fam:
        sibling_banner = (
            f"<div style='margin-top:10px;padding:8px 10px;border-radius:8px;border:1px solid rgba(251,191,36,0.35);"
            f"background:rgba(251,191,36,0.08);color:#fde68a;font-size:12px;'>"
            f"⚠️ <strong>Intra-family sibling battle:</strong> {html.escape(top_model)} ({top_prob*100:.1f}%) "
            f"vs {html.escape(second_model)} ({second_prob*100:.1f}%)</div>"
        )

    clues_html = "".join(f"<div class='fx-clue'>{html.escape(c)}</div>" for c in clues)

    return f"""
    <div class="verdict-card" style="border-color:{fam_info['color']}55">
      <div style="display:flex;justify-content:space-between;align-items:center;gap:12px;flex-wrap:wrap">
        <div>
          <div style="font-size:10px;font-weight:800;text-transform:uppercase;letter-spacing:.12em;color:{fam_info['color']}">Top Attribution · {html.escape(fam_info['lab'])}</div>
          <div style="font-size:28px;font-weight:800;letter-spacing:-0.03em;margin:4px 0">{html.escape(top_model)}</div>
          <div style="font-size:11px;color:#7c8aa1">Margin +{margin:.1f}% · {n_words} words · {latency_ms:.0f} ms</div>
          <div style="font-size:10.5px;color:#2dd4bf;margin-top:3px;font-family:monospace">{html.escape(engine_label)}</div>
        </div>
        <div style="text-align:right">
          <div style="font-size:34px;font-weight:800;color:{fam_info['color']};font-family:monospace">{top_prob*100:.1f}%</div>
          <div style="font-size:10px;color:#7c8aa1;text-transform:uppercase">Confidence</div>
        </div>
      </div>
      {sibling_banner}
      <div class="fx-grid">
        <div class="fx-box"><div class="fx-val">{em_spaced}</div><div class="fx-lbl">Spaced —</div></div>
        <div class="fx-box"><div class="fx-val">{em_unspaced}</div><div class="fx-lbl">Tight —</div></div>
        <div class="fx-box"><div class="fx-val">{curly_apos} / {straight_apos}</div><div class="fx-lbl">Curly / Straight '</div></div>
        <div class="fx-box"><div class="fx-val">{semicolons}</div><div class="fx-lbl">Semicolons</div></div>
        <div class="fx-box"><div class="fx-val">{ttr:.2f}</div><div class="fx-lbl">Lexical TTR</div></div>
        <div class="fx-box"><div class="fx-val">{n_words}</div><div class="fx-lbl">Word Count</div></div>
      </div>
      {clues_html}
    </div>
    """


@_gpu_decorator
def predict(text: str, remote_url: str = ""):
    """Predict top-k LLM & lab probabilities + typography forensics."""
    t0 = time.perf_counter()
    clean = (text or "").strip()
    if len(clean.split()) < 20:
        raise gr.Error("Please enter at least 20 words (models trained on 36-274 words).")

    by_model = None
    engine_label = "Local Hybrid · 222k Pool + Stylometry (0.423+ OOF)"

    if remote_url and remote_url.strip():
        url = remote_url.strip().rstrip("/") + "/predict"
        try:
            resp = requests.post(url, json={"text": clean}, timeout=25)
            resp.raise_for_status()
            data = resp.json()
            if "by_model" in data and len(data["by_model"]) == 18:
                by_model = {str(k): float(v) for k, v in data["by_model"].items()}
                engine_label = "Kaggle 2xT4 GPU · Week 09 Multi-Backbone (0.721 Public LB)"
        except Exception as exc:
            engine_label = f"Local Fallback (Remote 0.721 offline: {str(exc)[:45]})"

    if by_model is None:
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

        by_model = {label: float(p) for label, p in zip(classes, probs)}

    sorted_models = sorted(by_model.items(), key=lambda x: -x[1])
    by_family = defaultdict(float)
    for label, p in by_model.items():
        fam_info = LAB_META.get(_norm_family(label), {"lab": _norm_family(label).title()})
        by_family[fam_info["lab"]] += p

    latency_ms = (time.perf_counter() - t0) * 1000.0
    verdict = _forensics_html(
        clean,
        sorted_models[0][0],
        sorted_models[0][1],
        sorted_models[1][0],
        sorted_models[1][1],
        latency_ms,
        engine_label,
    )
    return verdict, dict(by_family), by_model


with gr.Blocks(title="Name That LLM · Forensic Studio", theme=gr.themes.Soft(primary_hue="teal", neutral_hue="slate"), css=CUSTOM_CSS) as demo:
    gr.HTML(
        f"""
        <div class="hero-banner">
          <div class="hero-title">Name That LLM — Forensic Authorship Studio</div>
          <p class="hero-sub">Identify which of 18 frontier language models wrote a short passage using 222k Open-Pool n-grams &amp; 135-feature typography forensics.</p>
          <div class="badge-row">
            <span class="kpi-badge">18 Frontier LLMs</span>
            <span class="kpi-badge">6 AI Labs</span>
            <span class="kpi-badge">0.4231 OOF Local Ensemble</span>
            <span class="kpi-badge">Runtime: {DEVICE.upper()}</span>
          </div>
        </div>
        """
    )

    with gr.Row():
        with gr.Column(scale=5):
            inp = gr.Textbox(
                lines=11,
                label="Passage Inspector (Raw Text — Preserve Punctuation)",
                placeholder="Paste 36–274 words of AI-generated text...",
                value=EXAMPLES[0][0],
            )
            with gr.Row():
                btn = gr.Button("Identify Model", variant="primary", scale=3)
                clr = gr.Button("Clear", variant="secondary", scale=1)
            remote_url_inp = gr.Textbox(
                lines=1,
                label="Optional · Kaggle 0.721 GPU Bridge URL",
                placeholder="https://example.ngrok-free.app (leave blank for built-in 0.423+ ensemble)",
            )
            gr.Examples(
                examples=EXAMPLES,
                inputs=[inp],
                label="Competition Sample Passages (1-Click Load)",
            )

        with gr.Column(scale=6):
            verdict_html = gr.HTML(label="Attribution Verdict & Forensics")
            with gr.Row():
                out_family = gr.Label(num_top_classes=6, label="AI Lab Probability")
                out_model = gr.Label(num_top_classes=6, label="Top-6 Candidate Models")

    btn.click(predict, inputs=[inp, remote_url_inp], outputs=[verdict_html, out_family, out_model])
    clr.click(lambda: ("", "", {}, {}), outputs=[inp, verdict_html, out_family, out_model])

if __name__ == "__main__":
    demo.launch()
