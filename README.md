# Name That LLM

Which of 18 large language models wrote this passage?

This repository is our entry for the Kaggle code competition [`name-that-llm`](https://www.kaggle.com/competitions/name-that-llm). Given a short passage (36–274 words), the model must predict which of 18 LLMs generated it. The metric is **balanced accuracy** (macro recall); random guessing scores 0.056.

**Best results so far**

| | Score |
|---|---|
| Best confirmed Kaggle public leaderboard | **0.412** (Week 5) |
| Best cross-validation score (row-independent) | **0.442** (Week 7) |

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

\* Week 6 assumed each test prompt contains exactly one passage from each of the 18 models. The training folds satisfy that by construction, so CV was inflated. The public leaderboard showed the test set does not follow that structure. Week 7 dropped this assumption.

## Lessons learned

- **The biggest gains came from LLM-based features** (Week 4) and fine-tuned transformers (Week 7). Hand-crafted features and extra stacking layers added only small improvements.
- **Validation must mirror the test set, not just the training set.** Week 6 is the clearest example.
- **Some reported gains are within noise.** Changing the fold seed moves CV by about ±0.008, and per-fold scores vary by about ±0.02.

## Known issues

- **Week 8 LoRA does not train on transformers 4.x.** `gradient_checkpointing_enable()` uses reentrant checkpointing by default, so with a fully frozen backbone no gradient reaches the LoRA layers and only the classification head learns. Fix: `gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})`. Week 7's DeBERTa is not affected.
- **CV is somewhat optimistic.** Early stopping, best-epoch selection and blend weights are all tuned on the validation folds.

## Repository structure

```
NOTES.md            competition rules, data facts, fixed decisions, open questions
experiments.csv     log of every experiment with CV and runtime
notebooks/          one self-contained Kaggle notebook per week
scripts/            generators that build the weekly notebooks + local experiment scripts
kaggle_weekXX/      Kaggle kernel metadata for pushing each notebook
artifacts/          frozen folds, CV results, sample submissions
presentation_deck.html, *.pptx   project presentation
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

`demo/` has a small web app: paste a passage and it shows the most likely provider and model. It uses a lightweight CPU model (TF-IDF + stylometry + logistic regression, similar to Weeks 2–3) so it runs on any laptop.

```bash
pip install -r demo/requirements.txt
python demo/train_demo_model.py --cv   # needs data/train.csv; saves demo/model.joblib
python demo/app.py                     # opens http://127.0.0.1:7860
```

To share it, upload the contents of `demo/` (including `model.joblib`) to a Hugging Face Space with the Gradio SDK.

## Competition timeline

- Entry and team merger deadline: 6 January 2027
- Final submission deadline: 13 January 2027
