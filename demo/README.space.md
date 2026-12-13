---
title: Name That LLM · ZeroGPU
emoji: 🔎
colorFrom: blue
colorTo: indigo
sdk: gradio
app_file: app.py
python_version: 3.12
---

# Name That LLM · Free ZeroGPU

This Space runs the repository's sparse linear classifiers with PyTorch on Hugging Face ZeroGPU. Feature extraction is CPU-side; classifier projections execute on the allocated GPU. GPU access is quota-limited on free accounts.

The public leaderboard score of 0.721 belongs to the separate Week 09–10 Kaggle competition pipeline. This demo uses the bundled local models (0.4231 OOF for Open-Pool); it does not claim that leaderboard result.
