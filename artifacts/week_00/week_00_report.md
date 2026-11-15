# Week 0 Delivery Report — Kaggle `name-that-llm`

---

## 1. Files Created & Deliverables Summary
| File Path | Description |
| :--- | :--- |
| `notebooks/week_00.ipynb` | Complete, self-contained Week 0 notebook running from Section 0 through Section 7. |
| `artifacts/week_00/folds_seed42.csv` | Frozen 5-fold StratifiedGroupKFold split (`seed=42`) grouped on `prompt_id` and stratified on `model`. |
| `artifacts/week_00/folds_seed7.csv` | Frozen 5-fold StratifiedGroupKFold split (`seed=7`) for validation variance/noise estimation. |
| `artifacts/week_00/oof_tfidf_svc.npy` | Out-of-fold decision margin scores from LinearSVC baseline (shape `(2699, 18)`). |
| `artifacts/week_00/oof_tfidf_lr.npy` | Out-of-fold decision scores from LogisticRegression baseline (shape `(2699, 18)`). |
| `artifacts/week_00/submission.parquet` | Validated local test submission file (`id`, `model`). |
| `experiments.csv` | Experiment tracking log at project root recording baseline CV, runtime, and model configurations. |
| `NOTES.md` | Comprehensive project notes covering competition rules, data facts, decisions, and next steps. |
| `.gitignore` | Project gitignore rules ensuring `data/` and large `.npy` artifacts are excluded while keeping folds and logs tracked. |

---

## 2. Folds Validation Results
Both `folds_seed42.csv` and `folds_seed7.csv` passed all rigorous integrity checks:
- **Group Isolation**: Exactly 0 `prompt_id`s appear in more than one fold (no leakage between train and val).
- **Row & ID Alignment**: Exactly 2,699 rows; every ID appears exactly once; IDs and row order match `train.csv` identically.
- **Class Representation**: All 18 target classes appear in every fold (30 samples per class per fold, with fold 0 having 29 for `claude-fable-5` due to total count 149).
- **Split Determinism**: Splits re-generated in memory from `StratifiedGroupKFold` reproduce the saved files bit-for-bit.

---

## 3. Measured CV Scores
- **LinearSVC (C=0.5, seed 42)**:
  - Macro Balanced Accuracy: **0.3374** (33.74%)
  - Family-Level Accuracy: **0.6803** (68.03%)
- **LogisticRegression (C=30, max_iter=300, seed 42)**:
  - Macro Balanced Accuracy: **0.3504** (35.04%)
  - Family-Level Accuracy: **0.7054** (70.54%)
- **LogisticRegression (C=30, max_iter=300, seed 7)**:
  - Macro Balanced Accuracy: **0.3426** (34.26%)
  - Seed-to-Seed Noise Delta: **-0.0078** (~0.78% delta across prompt partitionings)

*Sanity check passed*: Both models meet the expected ~0.33–0.34 benchmark established in preliminary runs.

---

## 4. Top Confusions (5 Key Observations)
1. **Intra-family flash confusion**: `gemini-3.8-flash` is heavily mispredicted as `gemini-3.7-flash` (52 samples) and `gemini-3.6-flash` (28 samples).
2. **GPT variant clustering**: `gpt-5.6-sol` is most often confused with `gpt-5.6-luna` (37 samples) and `gpt-5.6-terra` (25 samples).
3. **Claude sibling blending**: `claude-opus-4-8` is most frequently confused with `claude-sonnet-5` (26 samples) and `claude-opus-5` (17 samples).
4. **GLM cross-family leak**: `glm-5.3` is mispredicted as `claude-opus-5` (35 samples) more often than as `glm-5.3-flash` (25 samples).
5. **Family attribution is strong**: Overall family-level accuracy exceeds 70.5%, proving the primary error mode is differentiating sibling releases within the same provider rather than cross-provider confusion.

---

## 5. Kaggle Setup: What You Must Edit Before Pasting Section 7
In Section 7 of `notebooks/week_00.ipynb` (or when pasting into a new Kaggle notebook):
1. **`TRAIN_PATH`**:
   - In Kaggle, if you uploaded `train.csv` as a private Kaggle dataset (e.g. `name-that-llm-train`), change line:
     `TRAIN_PATH = "/kaggle/input/name-that-llm-train/train.csv"`
   - If the competition dataset itself mounts training data under `/kaggle/input/competitions/name-that-llm/train.csv`, set it to that path.
2. **Test Path Auto-fallback**:
   - The cell automatically looks for `/kaggle/input/competitions/name-that-llm/test.csv`, and falls back to `../data/test.csv` locally. No change required.
3. **Internet & Accelerator**:
   - In the Kaggle notebook sidebar, verify **Internet** is set to **OFF**.
   - Accelerator can be **None (CPU)** or **GPU** (CPU is plenty fast; entire fit and predict takes ~30–75s).

---

## 6. Open Issues & Notes
- **Hidden Test Distribution**: The local placeholder test set contains only 3 sample rows. We do not yet know if the hidden evaluation rerun (~4,000 rows) contains all 18 models for every unseen test prompt, or if test prompts have variable/single-model answers.
- **Memory Footprint**: On memory-constrained local systems, LIBLINEAR coordinate descent is recommended for logistic regression over L-BFGS, requiring <50 MB RAM vs >1.2 GB for multinomial L-BFGS.

