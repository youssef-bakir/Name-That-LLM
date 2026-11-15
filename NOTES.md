# Name That LLM — Project Notes & Reference

---

## 1. Competition Summary
- **Competition**: Kaggle Code Competition — `name-that-llm`
- **Goal**: Predict which of 18 distinct Large Language Models (LLMs) generated a given short text passage (36–274 words).
- **Target Output**: ONE class label per id (hard prediction, not probabilities).
- **Metric**: Balanced Accuracy (`macro recall`, average of recall across all 18 classes).
- **Timeline**:
  - **Entry & Team Merger Deadline**: January 6, 2027
  - **Final Submission Deadline**: January 13, 2027
- **Submission Limits**: 5 submissions per day, 2 final selections for evaluation.
- **Team Size**: Up to 5 members per team.
- **Compute / Environment Constraints**:
  - Kaggle Notebook rerun environment with Internet **OFF**.
  - Maximum 9 hours runtime on Kaggle hardware.
  - Test input path: `/kaggle/input/competitions/name-that-llm/test.csv`.
  - Output artifact: `submission.parquet` in working directory with columns `id` and `model`.

---

## 2. Rules Highlights
- **External Data**: Allowed only if publicly available and equally accessible to all participants at no cost or minimal cost (Reasonableness standard). Must be declared on the official competition forum at least 7 days prior to the entry deadline.
- **API Generated Data**: Generating synthetic training passages using paid commercial APIs is a sensitive grey area; must seek explicit clarification/permission on the Kaggle forum before use.
- **Open Source Requirement**: Top winning solutions must open-source their complete code and models under an OSI-approved open-source license.
- **Private Sharing**: No private sharing of code, data, or predictions outside of official teams.
- **Hand Labeling**: Manual human inspection / hand labeling of test data is strictly prohibited.

---

## 3. Data Facts
- **Row count**: 2,699 training passages.
- **Unique prompts**: 150 unique `prompt_id`s.
- **Models per prompt**:
  - 149 prompts have all 18 models present.
  - 1 prompt has 17 models present (missing `claude-fable-5`).
- **Class Distribution**:
  - 17 models have exactly 150 samples.
  - 1 model (`claude-fable-5`) has 149 samples.
  - Total: 2,699 samples.
- **Passage Length (Word Count)**:
  - Overall: Mean = 114.66 words, Std = 58.28, Median = 101 words, Min = 36 words, Max = 274 words (25% = 64, 75% = 157).
  - Shortest mean length: `gemini-3.8-flash` (100.68 words).
  - Longest mean length: `claude-opus-4-8` (123.59 words).
  - Length ranges across models are heavily overlapping, confirming passage length alone is insufficient for discrimination.

---

## 4. Fixed Decisions
- **Validation Strategy**: 5-fold `StratifiedGroupKFold(n_splits=5, shuffle=True, random_state=42)` grouped strictly on `prompt_id` and stratified on `model`. Frozen and stored in `artifacts/week_00/folds_seed42.csv`.
- **Text Preservation**: The `text` column is kept **strictly raw**. No lowercasing, no stripping, no token stripping or regex normalization that discards authorial casing or punctuation quirks.
- **Reproducibility**: All random seeds are fixed (`random_state=42`, with secondary noise check on `seed=7` in `artifacts/week_00/folds_seed7.csv`).

---

## 5. Open Questions
- **Test Set Prompt Distribution**: Is the hidden test set (~4,000 samples) grouped by prompt in the same uniform manner as train (all 18 models answering each prompt)? Or are prompt assignments unbalanced or single-model?
- **External Data Legitimacy**: Does generating synthetic passages from current API versions of these 18 models qualify as valid under the reasonableness standard if publicly shared?
- **Domain Distribution**: Train data spans 6 broad prompt domains (creative writing, technical, factual, conversational, code explanation, reasoning). What is the domain shift between train and hidden test?

---

## 6. Experiment Log
All structured experiments are tracked in [experiments.csv](file:///e:/name-that-llm/experiments.csv).

---

## 7. Next Step
1. Compute detailed stylometry statistics per model (punctuation frequencies, special token usage, vocabulary richness, sentence structure).
2. Perform fine-grained error analysis by passage length and prompt domain to identify where the linear baselines confuse sibling model variants.

