# Name That LLM

Which of 18 large language models wrote this passage?

This repository is our entry for the Kaggle code competition [`name-that-llm`](https://www.kaggle.com/competitions/name-that-llm). Given a short passage (36–274 words), the model must predict which of 18 LLMs generated it. The metric is **balanced accuracy** (macro recall); random guessing scores 0.056.

**Best results so far**

| | Score |
|---|---|
| Best confirmed Kaggle public leaderboard | **0.412** (Week 5) |
| Best cross-validation score (row-independent) | **0.442** (Week 7) |
| Best current Kaggle public leaderboard | **0.721** (Weeks 9–10) |
| CPU-only 222k Open-Pool Logistic Regression | **0.4231** (5-fold OOF) |

---

## The problem

- **Data:** 2,699 training passages answering 150 prompts. Nearly every prompt was answered by all 18 models.
- **Classes:** 18 models from several providers. Many are sibling releases of the same family, such as `gemini-3.6/3.7/3.8-flash`, `gpt-5.6-luna/sol/terra`, and `claude-opus-4-6/4-8/5`.
- **The core difficulty:** the provider is recognised correctly about 70% of the time. Almost all errors are between siblings of the same family.
- **Constraints:** submissions run as Kaggle notebooks with internet off and a 9-hour limit.

## Approach

The final pipeline is a two-stage stack.

```
text ─┬─> Qwen LLMs: perplexity, GLTR ranks, cross-model PPL, embeddings ─┐
      ├─> ~135 stylometric features (punctuation, sentence shape, ...) ───┤
      ├─> fine-tuned transformer (DeBERTa-v3-large / Qwen-3B LoRA) ───────┼─> out-of-fold ─> LightGBM ─┐
      └─> TF-IDF word + char n-grams ─> LR / SVM / Ridge ─────────────────┤     probabilities  XGBoost    ├─> blend ─> label
                                     └─> hierarchical: family ─> sibling ┘                    CatBoost ─┘
```

1. **Stylometry.** Text is kept strictly raw, with no lowercasing or cleaning, because casing and punctuation habits are the signal.
2. **LLM features.** Each passage is scored by small Qwen models. How "surprising" a text is to one LLM, and the difference between two LLMs, is a useful fingerprint of the generator.
3. **Hierarchical classification.** One model predicts the family, and a specialist within each family separates the siblings.
4. **Stacking.** Stage-1 out-of-fold probabilities plus the raw features feed three gradient-boosted tree models, which are then blended.

**Validation:** 5-fold `StratifiedGroupKFold` grouped on `prompt_id`, so no prompt appears in both train and validation. The folds are frozen in `artifacts/week_00/`.

The latest experiments extend this stack rather than replacing it:

- **Week 9** combines five L24 LoRA backbones, native Q8 and GSQ-27B models, PB115 features, Sinkhorn alignment and residual sibling gating on dual Kaggle T4 GPUs. It reached **0.721 public LB**.
- **Week 10** adds a 222k-passages Open-Pool hashing-vectorizer + Logistic Regression model. Its row-independent 5-fold OOF score is **0.4231** (pool-only 0.4023). A 90/10 log-probability blend with Week 9 retained the **0.721** public leaderboard score.

The Week 9 model is too large for a normal local laptop. The repository therefore ships a CPU fallback and an optional remote GPU bridge for interactive inference.

## Progress by week

| Week | What was added | CV | Public LB |
|---|---|---|---|
| 0 | TF-IDF + logistic regression baseline | 0.350 | – |
| 1 | DeBERTa-v3-base fine-tune (exploratory) | – | – |
| 2 | Stylometric features + first stack | 0.388 | – |
| 3 | Hierarchical family → sibling models, multi-view stack | 0.394 | – |
| 4 | Qwen2.5-0.5B perplexity / GLTR features | 0.421 | 0.400 |
| 5 | Cross-perplexity between two Qwen models + CatBoost | 0.421 | **0.412** |
| 6 | Prompt clustering + Hungarian assignment | 0.559* | 0.292 |
| 7 | DeBERTa-v3-large, back to row-independent inference | **0.442** | not submitted |
| 8 | Qwen2.5-3B-Instruct LoRA | not run | – |
| 9 | 2xT4 multi-backbone ensemble, LoRA, native Q8, GSQ-27B, PB115 and sibling gating | – | **0.721** |
| 10 | 222k Open-Pool linear baseline; hybrid blend with the Week 9 model | **0.4231** OOF (local pool model) | **0.721** (hybrid) |

\* Week 6 assumed each test prompt contains exactly one passage from each of the 18 models. The training folds satisfy that by construction, so CV was inflated. The public leaderboard showed the test set does not follow that structure. Week 7 dropped this assumption.

## Lessons learned

- **The biggest gains came from LLM-based features** (Week 4) and fine-tuned transformers (Week 7). Hand-crafted features and extra stacking layers added only small improvements.
- **Validation must mirror the test set, not just the training set.** Week 6 is the clearest example.
- **Some reported gains are within noise.** Changing the fold seed moves CV by about ±0.008, and per-fold scores vary by about ±0.02.

## Known issues

- **Week 8 LoRA does not train on transformers 4.x.** `gradient_checkpointing_enable()` uses reentrant checkpointing by default, so with a fully frozen backbone no gradient reaches the LoRA layers and only the classification head learns. Fix: `gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})`. Week 7's DeBERTa is not affected.
- **CV is somewhat optimistic.** Early stopping, best-epoch selection and blend weights are all tuned on the validation folds.
- **The Week 9 remote bridge is a scaffold.** `kaggle_week09_api/week09_remote_bridge.py` requires the Week 9 Stage-1/2/3 pipeline objects to be attached in an interactive Kaggle session; it does not ship those 100+ GB weights locally.
- **The 222k Open-Pool model is external-data dependent.** Reproducing it requires the Open-Pool and related Kaggle datasets described in the Week 10 notebook metadata.

## Repository structure

```
NOTES.md            competition rules, data facts, fixed decisions, open questions
experiments.csv     log of every experiment with CV and runtime
notebooks/          one self-contained Kaggle notebook per week
scripts/            generators that build the weekly notebooks + local experiment scripts
kaggle_weekXX/      Kaggle kernel metadata for pushing each notebook
artifacts/          frozen folds, CV results, sample submissions
presentation_deck.html, *.pptx   project presentation
demo/               FastAPI/Gradio demo, bundled CPU models and web assets
kaggle_week09/      2xT4 multi-backbone Week 9 notebook and metadata
kaggle_week09_api/  optional FastAPI endpoint for a remote Kaggle GPU bridge
kaggle_week10*/     Week 10 pilot, hybrid, stacking and diagnostic notebooks
```

> **Note:** the notebooks from Week 4 onward are *generated* by `scripts/build_weekXX_notebook.py`. Edit the build script, not the notebook. The stylometry code is taken from `scripts/run_week03_experiment.py`.

## How to run

**On Kaggle (recommended):** open a notebook from `notebooks/` (Week 5 or Week 7), attach the competition data and the Qwen / DeBERTa models listed in the matching `kaggle_weekXX/kernel-metadata.json`, enable a T4 GPU, and run all cells. It writes `submission.parquet`.

**Locally:** put `train.csv` and `test.csv` in `data/` (not tracked by git), then:

```bash
pip install pandas numpy scikit-learn lightgbm xgboost catboost torch transformers
python scripts/run_week03_experiment.py   # classical pipeline, CPU only
```

## Demo app

`demo/` contains two interfaces:

- **FastAPI flagship UI:** a polished web app with family/model probabilities, typography forensics and an optional 0.721 Kaggle GPU bridge.
- **Gradio demo:** a lightweight local interface for quick experiments.

The local engines use either the 135-feature stylometry model (0.3786 CV), the 222k Open-Pool Logistic Regression model (0.4231 OOF), or a log-probability hybrid of both. They run on CPU and do not require Kaggle/GPU access.

```bash
pip install -r demo/requirements.txt
python demo/train_demo_model.py --cv   # needs data/train.csv; saves demo/model.joblib
python demo/web_app.py                # FastAPI UI at http://127.0.0.1:7860
```

The Gradio interface remains available with:

```bash
python demo/app.py
```

To use the optional Kaggle Week 9 GPU bridge, launch `kaggle_week09_api/week09_remote_bridge.py` in an interactive Kaggle session, attach the Week 9 pipeline objects and expose the `/predict` endpoint through a public tunnel. Paste the tunnel URL into the FastAPI UI's **Connect 0.721 GPU** dialog. The app automatically falls back to the local CPU ensemble if the remote endpoint is unavailable.

### Free GPU deployment

The Gradio app in `demo/space_app.py` runs its sparse classifier projections on Hugging Face ZeroGPU; feature extraction remains on CPU. The free ZeroGPU tier is quota-limited and requires an eligible Hugging Face account (verified email and account at least 30 days old; see the [ZeroGPU requirements and quota](https://huggingface.co/docs/hub/spaces-zerogpu)).

To publish it, add the following in the GitHub repository settings:

- Repository variable `HF_SPACE_ID`, for example `your-hf-name/name-that-llm-gpu`
- Repository secret `HF_TOKEN` with permission to create and write Hugging Face Spaces

Then run **Deploy free Hugging Face ZeroGPU Space** under GitHub Actions. The workflow creates the public ZeroGPU Space and uploads the bundled models. Future changes to the Space app will deploy automatically. No GPU credit card billing is configured.

The Space uses the bundled local models (Open-Pool 0.4231 OOF); the separate 0.721 Kaggle leaderboard result is not the deployed model.

## Competition timeline

- Entry and team merger deadline: 6 January 2027
- Final submission deadline: 13 January 2027
