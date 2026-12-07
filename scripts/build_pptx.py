import os
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from pptx import Presentation
from pptx.util import Inches, Pt
from pptx.dml.color import RGBColor
from pptx.enum.text import PP_ALIGN, MSO_ANCHOR
from pptx.enum.shapes import MSO_SHAPE

# Palette: Restraint, Swiss Editorial (No AI neon)
BG_COLOR = RGBColor(0xF6, 0xF7, 0xF9)
CARD_BG = RGBColor(0xFF, 0xFF, 0xFF)
SUBTLE_BG = RGBColor(0xF9, 0xFA, 0xFB)
BORDER_COLOR = RGBColor(0xE5, 0xE7, 0xEB)
INK = RGBColor(0x11, 0x18, 0x27)
MUTED = RGBColor(0x4B, 0x55, 0x63)
SUBTLE = RGBColor(0x6B, 0x72, 0x80)
ACCENT = RGBColor(0x1E, 0x40, 0xAF)
ACCENT_SOFT = RGBColor(0xEF, 0xF6, 0xFF)
GREEN = RGBColor(0x16, 0x65, 0x34)
GREEN_SOFT = RGBColor(0xF0, 0xFD, 0xF4)
RED = RGBColor(0x99, 0x1B, 0x1B)
RED_SOFT = RGBColor(0xFE, 0xF2, 0xF2)
AMBER = RGBColor(0x92, 0x40, 0x0E)
AMBER_SOFT = RGBColor(0xFF, 0xFB, 0xEB)

FONT_MAIN = "Segoe UI"
FONT_MONO = "Consolas"


def generate_chart(out_path):
    weeks = ["W0", "W2", "W3", "W4", "W5", "W6", "W7"]
    cv_scores = [0.3504, 0.3882, 0.4034, 0.4212, 0.4205, 0.5594, 0.4416]
    lb_x = [3, 4]
    lb_y = [0.400, 0.412]
    lb_bad_x = [4, 5]
    lb_bad_y = [0.412, 0.292]

    fig, ax = plt.subplots(figsize=(5.4, 3.6), dpi=240)
    fig.patch.set_facecolor("#FFFFFF")
    ax.set_facecolor("#FFFFFF")

    ax.plot(range(len(weeks)), cv_scores, marker="o", linewidth=2.4, markersize=6, color="#1E40AF", label="5-Fold CV")
    ax.plot(lb_x, lb_y, marker="s", linestyle="--", linewidth=2.0, markersize=6, color="#166534", label="Public LB (Row-Independent)")
    ax.plot(lb_bad_x, lb_bad_y, marker="X", linestyle="--", linewidth=2.0, markersize=7, color="#991B1B", label="W6 Batch Mismatch (LB 0.292)")

    for i, val in enumerate(cv_scores):
        offset = 0.012 if i != 4 else -0.022
        ax.text(i, val + offset, f"{val:.4f}", ha="center", fontsize=8, fontweight="bold", color="#1E40AF")
    ax.text(3, 0.376, "LB 0.400", ha="center", fontsize=8, fontweight="bold", color="#166534")
    ax.text(4, 0.432, "LB 0.412", ha="center", fontsize=8, fontweight="bold", color="#166534")
    ax.text(5, 0.268, "LB 0.292", ha="center", fontsize=8, fontweight="bold", color="#991B1B")

    ax.set_xticks(range(len(weeks)))
    ax.set_xticklabels(weeks, fontsize=9, color="#374151")
    ax.set_ylim(0.24, 0.60)
    ax.yaxis.grid(True, linestyle="-", linewidth=0.6, color="#E5E7EB")
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.spines["left"].set_color("#D1D5DB")
    ax.spines["bottom"].set_color("#D1D5DB")
    ax.tick_params(axis="y", labelsize=8.5, colors="#6B7280")
    ax.legend(frameon=False, fontsize=8, loc="upper left")
    plt.tight_layout()
    plt.savefig(out_path, dpi=240)
    plt.close(fig)


def setup_slide(prs, kicker, slide_num, title, footer_left, footer_right):
    slide = prs.slides.add_slide(prs.slide_layouts[6])
    bg = slide.background
    fill = bg.fill
    fill.solid()
    fill.fore_color.rgb = BG_COLOR

    # Main white canvas card
    canvas = slide.shapes.add_shape(MSO_SHAPE.RECTANGLE, Inches(0.35), Inches(0.30), Inches(12.63), Inches(6.90))
    canvas.fill.solid()
    canvas.fill.fore_color.rgb = CARD_BG
    canvas.line.color.rgb = BORDER_COLOR
    canvas.line.width = Pt(1)

    # Kicker
    tb_k = slide.shapes.add_textbox(Inches(0.75), Inches(0.48), Inches(9.5), Inches(0.3))
    p = tb_k.text_frame.paragraphs[0]
    p.text = kicker.upper()
    p.font.name = FONT_MAIN
    p.font.size = Pt(10)
    p.font.bold = True
    p.font.color.rgb = ACCENT

    # Slide number
    tb_n = slide.shapes.add_textbox(Inches(11.2), Inches(0.48), Inches(1.4), Inches(0.3))
    pn = tb_n.text_frame.paragraphs[0]
    pn.alignment = PP_ALIGN.RIGHT
    pn.text = f"{slide_num:02d} / 10"
    pn.font.name = FONT_MONO
    pn.font.size = Pt(10.5)
    pn.font.color.rgb = SUBTLE

    # Header divider line
    line = slide.shapes.add_shape(MSO_SHAPE.RECTANGLE, Inches(0.75), Inches(0.84), Inches(11.83), Inches(0.015))
    line.fill.solid()
    line.fill.fore_color.rgb = BORDER_COLOR
    line.line.fill.background()

    # Slide Title
    if title:
        tb_t = slide.shapes.add_textbox(Inches(0.75), Inches(0.98), Inches(11.83), Inches(0.55))
        pt = tb_t.text_frame.paragraphs[0]
        pt.text = title
        pt.font.name = FONT_MAIN
        pt.font.size = Pt(22)
        pt.font.bold = True
        pt.font.color.rgb = INK

    # Footer divider + text
    fline = slide.shapes.add_shape(MSO_SHAPE.RECTANGLE, Inches(0.75), Inches(6.72), Inches(11.83), Inches(0.015))
    fline.fill.solid()
    fline.fill.fore_color.rgb = BORDER_COLOR
    fline.line.fill.background()

    tb_fl = slide.shapes.add_textbox(Inches(0.75), Inches(6.80), Inches(6.5), Inches(0.3))
    pfl = tb_fl.text_frame.paragraphs[0]
    pfl.text = footer_left
    pfl.font.name = FONT_MAIN
    pfl.font.size = Pt(9.5)
    pfl.font.color.rgb = SUBTLE

    tb_fr = slide.shapes.add_textbox(Inches(7.3), Inches(6.80), Inches(5.28), Inches(0.3))
    pfr = tb_fr.text_frame.paragraphs[0]
    pfr.alignment = PP_ALIGN.RIGHT
    pfr.text = footer_right
    pfr.font.name = FONT_MAIN
    pfr.font.size = Pt(9.5)
    pfr.font.color.rgb = SUBTLE

    return slide


def add_card(slide, left, top, width, height, bg_rgb=SUBTLE_BG, accent_rgb=None):
    card = slide.shapes.add_shape(MSO_SHAPE.RECTANGLE, Inches(left), Inches(top), Inches(width), Inches(height))
    card.fill.solid()
    card.fill.fore_color.rgb = bg_rgb
    card.line.color.rgb = BORDER_COLOR
    card.line.width = Pt(1)
    if accent_rgb is not None:
        bar = slide.shapes.add_shape(MSO_SHAPE.RECTANGLE, Inches(left), Inches(top), Inches(0.06), Inches(height))
        bar.fill.solid()
        bar.fill.fore_color.rgb = accent_rgb
        bar.line.fill.background()
    return card


def add_bullets(slide, left, top, width, height, heading, items, heading_color=MUTED, body_size=12.5):
    tb = slide.shapes.add_textbox(Inches(left), Inches(top), Inches(width), Inches(height))
    tf = tb.text_frame
    tf.word_wrap = True
    tf.margin_left = Inches(0.05)
    tf.margin_right = Inches(0.05)
    tf.margin_top = Inches(0.04)

    if heading:
        p0 = tf.paragraphs[0]
        p0.text = heading.upper()
        p0.font.name = FONT_MAIN
        p0.font.size = Pt(10.5)
        p0.font.bold = True
        p0.font.color.rgb = heading_color
        p0.space_after = Pt(8)
        first = False
    else:
        first = True

    for title_part, body_part in items:
        p = tf.paragraphs[0] if first else tf.add_paragraph()
        first = False
        p.space_after = Pt(7)
        p.line_spacing = 1.2
        if title_part:
            r1 = p.add_run()
            r1.text = f"▪  {title_part}: "
            r1.font.name = FONT_MAIN
            r1.font.size = Pt(body_size)
            r1.font.bold = True
            r1.font.color.rgb = INK
            r2 = p.add_run()
            r2.text = body_part
            r2.font.name = FONT_MAIN
            r2.font.size = Pt(body_size)
            r2.font.color.rgb = MUTED
        else:
            r1 = p.add_run()
            r1.text = body_part
            r1.font.name = FONT_MAIN
            r1.font.size = Pt(body_size)
            r1.font.color.rgb = MUTED


def add_metric_card(slide, left, top, width, height, val, label, sub, accent_rgb=None, bg_rgb=SUBTLE_BG):
    add_card(slide, left, top, width, height, bg_rgb=bg_rgb, accent_rgb=accent_rgb)
    tb = slide.shapes.add_textbox(Inches(left + 0.18), Inches(top + 0.18), Inches(width - 0.30), Inches(height - 0.30))
    tf = tb.text_frame
    tf.word_wrap = True
    p1 = tf.paragraphs[0]
    p1.text = val
    p1.font.name = FONT_MONO
    p1.font.size = Pt(28)
    p1.font.bold = True
    p1.font.color.rgb = INK
    p2 = tf.add_paragraph()
    p2.text = label.upper()
    p2.font.name = FONT_MAIN
    p2.font.size = Pt(10)
    p2.font.bold = True
    p2.font.color.rgb = SUBTLE
    p2.space_before = Pt(6)
    p3 = tf.add_paragraph()
    p3.text = sub
    p3.font.name = FONT_MAIN
    p3.font.size = Pt(11)
    p3.font.color.rgb = MUTED
    p3.space_before = Pt(4)


def add_table(slide, left, top, width, height, headers, rows, col_widths=None, highlight_row=None, warn_row=None):
    table_shape = slide.shapes.add_table(len(rows) + 1, len(headers), Inches(left), Inches(top), Inches(width), Inches(height))
    tbl = table_shape.table
    if col_widths:
        for i, w in enumerate(col_widths):
            tbl.columns[i].width = Inches(w)

    for j, h in enumerate(headers):
        cell = tbl.cell(0, j)
        cell.fill.solid()
        cell.fill.fore_color.rgb = SUBTLE_BG
        cell.vertical_anchor = MSO_ANCHOR.MIDDLE
        p = cell.text_frame.paragraphs[0]
        p.text = h.upper()
        p.font.name = FONT_MAIN
        p.font.size = Pt(9.5)
        p.font.bold = True
        p.font.color.rgb = SUBTLE

    for i, row in enumerate(rows):
        for j, val in enumerate(row):
            cell = tbl.cell(i + 1, j)
            cell.fill.solid()
            if highlight_row is not None and i == highlight_row:
                cell.fill.fore_color.rgb = GREEN_SOFT
            elif warn_row is not None and i == warn_row:
                cell.fill.fore_color.rgb = RED_SOFT
            else:
                cell.fill.fore_color.rgb = CARD_BG
            cell.vertical_anchor = MSO_ANCHOR.MIDDLE
            p = cell.text_frame.paragraphs[0]
            p.text = str(val)
            p.font.name = FONT_MONO if (val.replace(".", "").isdigit() or val == "—") else FONT_MAIN
            p.font.size = Pt(11)
            p.font.bold = (j == 0 or (highlight_row is not None and i == highlight_row and j >= 2))
            if warn_row is not None and i == warn_row and j == 3:
                p.font.color.rgb = RED
            elif highlight_row is not None and i == highlight_row and j == 3:
                p.font.color.rgb = GREEN
            else:
                p.font.color.rgb = INK if j == 0 else MUTED


def main():
    os.makedirs("artifacts/tmp_charts", exist_ok=True)
    chart_path = "artifacts/tmp_charts/cv_lb_chart.png"
    generate_chart(chart_path)

    prs = Presentation()
    prs.slide_width = Inches(13.333)
    prs.slide_height = Inches(7.5)

    # SLIDE 1: TITLE
    s1 = setup_slide(prs, "Kaggle Code Competition  |  Technical & Business Review", 1, "", "Name That LLM — Engineering Review", "Evaluation Metric: Balanced Accuracy (Macro Recall)")
    tb = s1.shapes.add_textbox(Inches(0.75), Inches(1.45), Inches(11.5), Inches(1.8))
    tf = tb.text_frame
    tf.word_wrap = True
    p1 = tf.paragraphs[0]
    p1.text = "Name That LLM"
    p1.font.name = FONT_MAIN
    p1.font.size = Pt(42)
    p1.font.bold = True
    p1.font.color.rgb = INK
    p2 = tf.add_paragraph()
    p2.text = "Stylometric, Hierarchical, and Cross-Perplexity Authorship Attribution across 18 Commercial & Open-Frontier Language Models"
    p2.font.name = FONT_MAIN
    p2.font.size = Pt(17)
    p2.font.color.rgb = MUTED
    p2.space_before = Pt(12)

    add_metric_card(s1, 0.75, 3.65, 2.75, 1.85, "18", "Target Models", "6 provider families, 117-word avg passages", accent_rgb=ACCENT, bg_rgb=ACCENT_SOFT)
    add_metric_card(s1, 3.75, 3.65, 2.75, 1.85, "0.3504", "Week 0 Baseline", "Leak-free TF-IDF + Logistic Regression")
    add_metric_card(s1, 6.75, 3.65, 2.75, 1.85, "0.4416", "Best Validated CV", "Week 7 row-independent ensemble (+9.12 pts)", accent_rgb=GREEN, bg_rgb=GREEN_SOFT)
    add_metric_card(s1, 9.75, 3.65, 2.83, 1.85, "0.412", "Best Public LB", "Week 5 Dual-LLM Cross-PPL (Offline T4)", accent_rgb=GREEN, bg_rgb=GREEN_SOFT)

    tb_meta = s1.shapes.add_textbox(Inches(0.75), Inches(5.95), Inches(11.8), Inches(0.4))
    pm = tb_meta.text_frame.paragraphs[0]
    pm.text = "Repository: github.com/youssef-bakir/Name-That-LLM   |   Runtime: 100% Offline Kaggle T4 GPU (enable_internet: false)"
    pm.font.name = FONT_MAIN
    pm.font.size = Pt(11.5)
    pm.font.color.rgb = SUBTLE

    # SLIDE 2: PROBLEM & BUSINESS CONTEXT
    s2 = setup_slide(prs, "01  |  Problem & Business Context", 2, "What Problem Are We Solving — and Why Does It Matter?", "Problem & Business Framing", "From Binary AI Detection to 18-Way Model Fingerprinting")
    add_card(s2, 0.75, 1.75, 5.75, 3.45)
    add_bullets(s2, 0.95, 1.90, 5.35, 3.15, "Business & Governance Need", [
        ("AI Provenance & Compliance", "Enterprises and regulators need to audit which specific model generated a text, not merely whether it was AI-written."),
        ("IP & Distillation Auditing", "Detecting unauthorized API distillation, licensing violations, or synthetic disinformation sources down to the exact model version."),
        ("Production Monitoring", "Catching silent model swaps or version regressions in third-party LLM endpoints from output text alone.")
    ])
    add_card(s2, 6.80, 1.75, 5.78, 3.45)
    add_bullets(s2, 7.00, 1.90, 5.38, 3.15, "Why This Is Technically Hard", [
        ("18 Fine-Grained Classes", "Random chance is 5.56%. Many targets are sibling checkpoints of the same architecture (gpt-5.6-luna vs sol vs terra)."),
        ("Short Passages", "Texts are only 36–274 words long, leaving very few tokens to establish statistical fingerprints."),
        ("Zero Prompt Overlap", "Test prompts are completely unseen during training; any model relying on topic keywords fails immediately.")
    ])
    add_card(s2, 0.75, 5.42, 11.83, 1.05, bg_rgb=ACCENT_SOFT, accent_rgb=ACCENT)
    add_bullets(s2, 1.00, 5.56, 11.40, 0.85, "", [
        ("Core Thesis", "Because test topics are unseen, semantic meaning is a distractor. Authorship signal lives in surface stylometry (punctuation, cadence, function words) and cross-model token likelihood.")
    ])

    # SLIDE 3: DATASET & CONSTRAINTS
    s3 = setup_slide(prs, "02  |  Data Profile & Competition Constraints", 3, "Dataset Structure & Production Constraints", "Data Audit (train.csv)", "Verified 18/18 Label Integrity")
    add_table(s3, 0.75, 1.75, 7.45, 4.65,
              ["Family", "Count", "Target Checkpoints"],
              [
                  ["OpenAI", "5", "gpt-5.5, gpt-5.6-luna, gpt-5.6-sol, gpt-5.6-terra, gpt-6-astra"],
                  ["Anthropic", "5", "claude-fable-5, claude-opus-4-6, claude-opus-4-8, claude-opus-5, claude-sonnet-5"],
                  ["Google", "4", "gemini-3.1-pro-preview, gemini-3.6-flash, gemini-3.7-flash, gemini-3.8-flash"],
                  ["Zhipu", "2", "glm-5.3, glm-5.3-flash"],
                  ["Alibaba / Moonshot", "2", "qwen3.8-max, kimi-k3"]
              ], col_widths=[1.75, 0.8, 4.9])
    add_card(s3, 8.48, 1.75, 4.10, 2.22)
    add_bullets(s3, 8.68, 1.88, 3.70, 1.95, "Training Corpus Facts", [
        ("Rows", "2,699 passages (149–150 per class)."),
        ("Prompts", "150 unique prompt_ids."),
        ("Length", "Avg 755 chars / 116.7 words / 4.9 sentences.")
    ], body_size=12)
    add_card(s3, 8.48, 4.18, 4.10, 2.22)
    add_bullets(s3, 8.68, 4.31, 3.70, 1.95, "Runtime & Metric Rules", [
        ("Metric", "Balanced Accuracy (Macro Recall)."),
        ("Offline Only", "No internet during scoring; all weights mounted locally."),
        ("Output", "Schema-validated submission.parquet.")
    ], body_size=12)

    # SLIDE 4: VALIDATION STRATEGY
    s4 = setup_slide(prs, "03  |  Validation Architecture", 4, "Leak-Free Validation: Grouping Strictly on prompt_id", "Validation Integrity", "Artifacts: folds_seed42.csv & folds_seed7.csv")
    add_card(s4, 0.75, 1.75, 5.75, 3.10, bg_rgb=RED_SOFT, accent_rgb=RED)
    add_bullets(s4, 0.98, 1.90, 5.30, 2.80, "Why Standard Stratified K-Fold Fails", [
        ("Prompt Leakage", "In train.csv, 18 models answer the same 150 prompts. Random splitting places passages from the same prompt in both train and validation."),
        ("False Confidence", "Models memorize topic nouns ('photosynthesis', 'Byzantine') rather than writing habits, inflating CV while failing on unseen test prompts.")
    ], heading_color=RED)
    add_card(s4, 6.80, 1.75, 5.78, 3.10, bg_rgb=GREEN_SOFT, accent_rgb=GREEN)
    add_bullets(s4, 7.03, 1.90, 5.35, 2.80, "Our Solution: Frozen StratifiedGroupKFold", [
        ("Primary Split", "5-fold StratifiedGroupKFold on prompt_id (folds_seed42.csv)."),
        ("Noise Bound", "Secondary split (folds_seed7.csv) measured partition variance at -0.0070."),
        ("Zero Leakage", "All TF-IDF vocabularies, scalers, and Stage 1 models fit strictly inside each fold.")
    ], heading_color=GREEN)
    add_card(s4, 0.75, 5.10, 11.83, 1.30)
    add_bullets(s4, 0.98, 5.25, 11.40, 1.00, "Out-of-Fold (OOF) Stacking Discipline", [
        ("", "Stage 2 tree models (CatBoost, LightGBM, XGBoost) never see in-sample Stage 1 predictions. They train exclusively on out-of-fold Stage 1 probability distributions aligned to the exact same 5-fold partition.")
    ])

    # SLIDE 5: WEEKS 0 & 1
    s5 = setup_slide(prs, "04  |  Early Baselines & Empirical Findings", 5, "Weeks 0–1: Establishing What Actually Carries Signal", "Weeks 0 & 1 Ablation", "Key Rule: Never lowercase or strip punctuation")
    add_card(s5, 0.75, 1.75, 5.75, 4.65)
    add_bullets(s5, 0.98, 1.92, 5.30, 4.30, "Week 0: Punctuation-Preserving TF-IDF", [
        ("Config", "lowercase=False, custom token pattern preserving ! ? , : ; - ., Word (1–2) + Char (1–5, 300k features)."),
        ("LinearSVC (C=0.5)", "0.3374 Balanced Accuracy (68.03% family accuracy)."),
        ("LogisticRegression (C=30)", "0.3504 Balanced Accuracy (70.54% family accuracy)."),
        ("Error Analysis", "Provider families are cleanly separable; main confusions occur between sibling versions (e.g. gemini-3.8-flash vs 3.7-flash).")
    ])
    add_card(s5, 6.80, 1.75, 5.78, 4.65, bg_rgb=AMBER_SOFT, accent_rgb=AMBER)
    add_bullets(s5, 7.03, 1.92, 5.35, 4.30, "Week 1: DeBERTa-v3-base GPU Ablation", [
        ("Experiment", "End-to-end fine-tuning of microsoft/deberta-v3-base on Kaggle T4 GPU (7 epochs, dynamic padding)."),
        ("Observed Result", "Validation loss remained pinned at uniform entropy ln(18) = 2.8904 (0.0556 Balanced Accuracy)."),
        ("Root Diagnosis", "Unfreezing a full transformer on 2,159 short passages with FP16 caused gradient/optimization collapse."),
        ("Later Fix (Week 6)", "Freezing lower layers + FP32 top-6 layer tuning on Qwen2.5-0.5B recovered 0.3678 standalone CV.")
    ], heading_color=AMBER)

    # SLIDE 6: WEEKS 2 & 3
    s6 = setup_slide(prs, "05  |  Feature Engineering & Hierarchical Modeling", 6, "Weeks 2–3: Breaking 0.40+ CV with Stylometry & Hierarchy", "Weeks 2 & 3 Architecture", "CV Progression: 0.3504 -> 0.3882 -> 0.4034")
    add_card(s6, 0.75, 1.75, 3.75, 4.65)
    add_bullets(s6, 0.93, 1.92, 3.40, 4.30, "135 Stylometric Features", [
        ("Punctuation", "Em-dash (—), semicolon, colon, quotes, parens, Oxford comma, ellipsis per word/char."),
        ("Cadence", "Sentence length mean/std/min/max/range, short/long sentence ratios, markdown."),
        ("Lexical Richness", "TTR, Hapax & Dis Legomena ratios, Guiraud's R, Yule's K."),
        ("Burrows' Delta", "75 English function words + 28 discourse markers.")
    ], body_size=11.5)
    add_card(s6, 4.78, 1.75, 3.75, 4.65)
    add_bullets(s6, 4.96, 1.92, 3.40, 4.30, "Multi-View Separation", [
        ("Problem Solved", "Concatenating 300k char n-grams with 135 dense features causes char norms to dominate L2 regularization."),
        ("Dedicated Experts", "Separate linear models tuned per view: Word (1–3), Char (1–5) + Char-WB (2–5), Sentence Openers/Closers, Punctuation Sequences, and L2-normalized Stylometry.")
    ], body_size=11.5)
    add_card(s6, 8.81, 1.75, 3.77, 4.65)
    add_bullets(s6, 8.99, 1.92, 3.42, 4.30, "Hierarchical Specialists", [
        ("Decomposition", "P(model|x) = P(family|x) * P(model|x, family)."),
        ("Intra-Family Models", "Dedicated classifiers trained strictly on samples within OpenAI (5), Anthropic (5), Google (4), and Zhipu (2)."),
        ("Impact", "Week 2 reached 0.3882; Week 2 + Week 3 Hybrid reached 0.4034 CV.")
    ], body_size=11.5)

    # SLIDE 7: WEEKS 4 & 5
    s7 = setup_slide(prs, "06  |  Offline Neural Signal & Multi-GBDT Stacking", 7, "Weeks 4–5: Dual-LLM Cross-Perplexity (Best Public LB: 0.412)", "Weeks 4 & 5 Neural + GBDT Pipeline", "Verified Offline Execution & Scoring on Kaggle")
    add_card(s7, 0.75, 1.75, 7.20, 2.90)
    add_bullets(s7, 0.95, 1.88, 6.80, 2.65, "Binoculars-Style Cross-Perplexity (Offline T4 GPU)", [
        ("Dual Reference LMs", "Passed all passages through Qwen2.5-0.5B-Base and Qwen2.5-1.5B-Instruct (Apache 2.0, mounted offline)."),
        ("66 Likelihood & GLTR Features", "Token NLL percentiles (10th–90th), Shannon entropy, burstiness, top-k rank fractions (rank=0, <5, <10, <50, >=100), plus Instruct-vs-Base ratios."),
        ("3072-Dim Embeddings", "Concatenated mean-pooled + last-token hidden states from Qwen2.5-1.5B-Instruct.")
    ], body_size=11.8)
    add_card(s7, 0.75, 4.82, 7.20, 1.58, bg_rgb=GREEN_SOFT, accent_rgb=GREEN)
    add_bullets(s7, 0.98, 4.94, 6.80, 1.35, "Stage 2 3-GBDT Meta-Stacker", [
        ("", "Combining CatBoost (0.4142), LightGBM (0.4130), and XGBoost (0.4112) over stylometry, Cross-PPL, and Stage 1 OOFs achieved 0.4212 CV (Week 4) and 0.412 Public LB (Week 5).")
    ], heading_color=GREEN, body_size=12)

    add_card(s7, 8.20, 1.75, 4.38, 4.65)
    add_bullets(s7, 8.40, 1.90, 3.98, 1.65, "Why Cross-PPL Works", [
        ("", "TF-IDF only sees surface tokens. Cross-Perplexity measures how aligned a passage is with RLHF post-trained distributions vs raw pre-training distributions.")
    ], body_size=11.8)
    add_table(s7, 8.40, 3.65, 3.98, 2.40,
              ["Stage 2 Model", "Week 3 CV", "Week 5 CV"],
              [
                  ["LightGBM", "0.3752", "0.4130"],
                  ["XGBoost", "0.3760", "0.4112"],
                  ["CatBoost", "—", "0.4142"]
              ], col_widths=[1.48, 1.25, 1.25], highlight_row=2)

    # SLIDE 8: RESULTS PROGRESSION
    s8 = setup_slide(prs, "07  |  Quantitative Results", 8, "Validated Progression Across All Iterations", "Experiment Tracking (experiments.csv)", "Row-Independent Models Generalized Cleanly (0.4205 CV -> 0.412 LB)")
    add_table(s8, 0.75, 1.75, 6.60, 4.65,
              ["Phase", "Core Method", "5-Fold CV", "Public LB"],
              [
                  ["Week 0", "TF-IDF (Word + Char) + LogReg", "0.3504", "—"],
                  ["Week 1", "DeBERTa-v3-base (Collapsed)", "0.0556", "—"],
                  ["Week 2", "126 Stylometrics + LightGBM", "0.3882", "—"],
                  ["Week 3", "Multi-View + Hier + W2/W3", "0.4034", "—"],
                  ["Week 4", "+ Qwen2.5-0.5B PPL & Emb", "0.4212", "0.400"],
                  ["Week 5", "Dual-LLM Cross-PPL + 3-GBDT", "0.4205", "0.412"],
                  ["Week 6", "Prompt Cluster + Hungarian", "0.5594", "0.292"],
                  ["Week 7", "+ DeBERTa-v3-large (Row-Indep.)", "0.4416", "—"]
              ], col_widths=[1.05, 3.25, 1.15, 1.15], highlight_row=5, warn_row=6)
    add_card(s8, 7.60, 1.75, 4.98, 4.65)
    tb_c = s8.shapes.add_textbox(Inches(7.78), Inches(1.88), Inches(4.5), Inches(0.35))
    pc = tb_c.text_frame.paragraphs[0]
    pc.text = "CV VS. PUBLIC LB TRAJECTORY"
    pc.font.name = FONT_MAIN
    pc.font.size = Pt(10.5)
    pc.font.bold = True
    pc.font.color.rgb = MUTED
    s8.shapes.add_picture(chart_path, Inches(7.70), Inches(2.25), width=Inches(4.78))

    # SLIDE 9: DIAGNOSTIC CASE STUDY
    s9 = setup_slide(prs, "08  |  Engineering Diagnostic & Lesson Learned", 9, "Catching a Hidden Test-Distribution Mismatch (Week 6)", "Scientific Rigor & LB Verification", "Never Ship Unverified Batch Assumptions")
    add_card(s9, 0.75, 1.75, 5.75, 3.25)
    add_bullets(s9, 0.98, 1.90, 5.30, 2.95, "What Happened in Week 6", [
        ("Training Observation", "149/150 prompts in train.csv contain exactly 1 passage from each of the 18 LLMs."),
        ("Hypothesis", "Reconstruct prompt groups from text similarity (ARI = 0.9387), Z-score features within group, and apply Hungarian assignment."),
        ("CV vs LB", "CV jumped from 0.4779 to 0.5594, but Public LB dropped sharply to 0.292.")
    ])
    add_card(s9, 6.80, 1.75, 5.78, 3.25, bg_rgb=RED_SOFT, accent_rgb=RED)
    add_bullets(s9, 7.03, 1.90, 5.35, 2.95, "Root Cause & Engineering Takeaway", [
        ("Distribution Mismatch", "Kaggle's hidden test.csv does not preserve train.csv's balanced 18-passages-per-prompt batching."),
        ("Failure Mechanism", "Forcing size-18 clusters grouped unrelated test passages together, corrupting Within-Prompt Z-Scores and forcing wrong assignments."),
        ("Decision", "Rejected batch-dependent post-processing and locked row-independent inference (Week 5: 0.412 LB) as production baseline.")
    ], heading_color=RED)
    add_card(s9, 0.75, 5.20, 11.83, 1.20, bg_rgb=ACCENT_SOFT, accent_rgb=ACCENT)
    add_bullets(s9, 1.00, 5.35, 11.40, 0.95, "", [
        ("Positive Signal from Week 6", "Even without Hungarian matching, FP32 top-layer fine-tuning of Qwen2.5-0.5B achieved 0.3678 standalone CV (vs 0.0556 in Week 1), proving fine-tuned neural backbones add genuine diversity when used per-row.")
    ])

    # SLIDE 10: STATUS, KNOWN ISSUES & NEXT STEPS
    s10 = setup_slide(prs, "09  |  Status, Known Issues & Next Steps", 10, "Project Status, Known Issues & Next Steps", "End of Presentation", "github.com/youssef-bakir/Name-That-LLM")
    add_card(s10, 0.75, 1.75, 4.35, 3.35, bg_rgb=GREEN_SOFT, accent_rgb=GREEN)
    add_bullets(s10, 0.95, 1.88, 3.95, 3.10, "Completed Foundation (LB: 0.412)", [
        ("Leak-Free CV", "Frozen StratifiedGroupKFold (seed=42, seed=7)."),
        ("Stylometry + TF-IDF", "135+ features, multi-view linear & hierarchical models."),
        ("Dual-LLM Cross-PPL", "Qwen2.5-1.5B-Inst + 0.5B-Base + 3-GBDT (0.412 LB)."),
        ("Week 7", "Row-independent DeBERTa-v3-large ensemble: 0.442 CV; Week 6 batch assumption removed.")
    ], heading_color=GREEN, body_size=11.5)

    add_table(s10, 5.35, 1.75, 7.23, 3.35,
              ["Next Step", "Technical Action", "Why", "Status"],
              [
                  ["1. Fix Week 8 LoRA", "Non-reentrant gradient checkpointing, dynamic padding, fp16 autocast", "LoRA layers get no gradient on transformers 4.x", "Ready"],
                  ["2. Honest CV", "Fixed epochs / iterations, per-fold scores over 2 seeds", "Early stopping on val folds inflates CV", "Planned"],
                  ["3. Split Train / Inference", "Train LoRA offline, load adapters at inference (check rules)", "Fits larger models in the 9-hour limit", "Planned"]
              ], col_widths=[1.55, 2.55, 2.13, 1.00], highlight_row=0)

    add_card(s10, 0.75, 5.30, 11.83, 1.10, bg_rgb=ACCENT_SOFT, accent_rgb=ACCENT)
    add_bullets(s10, 0.98, 5.42, 11.40, 0.88, "Realistic Outlook", [
        ("", "Fixing the Week 8 LoRA should give a moderate gain over 0.442 CV (not yet measured). The Kaggle top-10 range (0.794–0.820) is far higher, so closing that gap likely needs a different core approach; reviewing public competition discussions is the next research step.")
    ], heading_color=ACCENT, body_size=12)

    out_pptx = "Name_That_LLM_Presentation_v4.pptx"
    prs.save(out_pptx)
    print(f"Saved 10-slide presentation to {out_pptx}")


if __name__ == "__main__":
    main()
