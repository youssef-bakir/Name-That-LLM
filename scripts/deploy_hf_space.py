"""Create/update the public Hugging Face ZeroGPU Space from repository assets."""
from __future__ import annotations

import os
import shutil
import tempfile
from pathlib import Path

from huggingface_hub import HfApi, SpaceHardware

ROOT = Path(__file__).resolve().parents[1]
DEMO = ROOT / "demo"
SPACE_ID = os.environ.get("HF_SPACE_ID", "").strip()
TOKEN = os.environ.get("HF_TOKEN", "").strip()

if not SPACE_ID or not TOKEN:
    raise SystemExit("Set HF_SPACE_ID and HF_TOKEN before deploying the Space.")

api = HfApi(token=TOKEN)
api.create_repo(
    repo_id=SPACE_ID,
    repo_type="space",
    space_sdk="gradio",
    space_hardware=SpaceHardware.ZERO_A10G,
    private=False,
    exist_ok=True,
)

with tempfile.TemporaryDirectory(prefix="name-that-llm-space-") as temp_dir:
    stage = Path(temp_dir)
    for filename in (
        "space_app.py",
        "gpu_inference.py",
        "model.py",
        "stylometry.py",
        "model.joblib",
        "logreg_222k_bundle.joblib",
    ):
        shutil.copy2(DEMO / filename, stage / ("app.py" if filename == "space_app.py" else filename))
    shutil.copy2(DEMO / "requirements-space.txt", stage / "requirements.txt")
    shutil.copy2(DEMO / "README.space.md", stage / "README.md")
    api.upload_folder(
        folder_path=str(stage),
        repo_id=SPACE_ID,
        repo_type="space",
        commit_message="Deploy Name That LLM on free ZeroGPU",
    )

print(f"Deployed public ZeroGPU Space: https://huggingface.co/spaces/{SPACE_ID}")
