---
title: Name That LLM
emoji: 🔍
colorFrom: green
colorTo: gray
sdk: gradio
sdk_version: latest
app_file: app.py
python_version: 3.11
short_description: 18-class LLM authorship attribution from short passages
---

# Name That LLM

Paste a short passage (36–274 words) to identify which of 18 frontier LLMs most likely wrote it.
Uses a lazy-loaded hybrid ensemble combining a 222k Open-Pool Hashing LogReg model (0.4231 OOF) and a 135-feature Stylometry + TF-IDF classifier (0.3786 CV).
