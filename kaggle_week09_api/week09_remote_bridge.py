"""Optional Kaggle 2xT4 Remote API Bridge for Week 09 (0.721 LB).

Run inside a Kaggle Notebook (with Week 09's 44 datasets/models attached and internet ON for interactive session)
to expose a /predict endpoint that the local/deployed Web UI (`demo/web_app.py`) can connect to.
"""
from fastapi import FastAPI
from pydantic import BaseModel
import uvicorn

app = FastAPI(title="Name That LLM — Week 09 (0.721) Remote GPU Bridge")

class TextIn(BaseModel):
    text: str

# NOTE: In an interactive Kaggle session, replace `predict_fn` with the loaded Week 09 Stage-1/2/3 pipeline
# returning {model_name: probability} for all 18 classes.
@app.post("/predict")
def predict(req: TextIn):
    raise NotImplementedError("Attach Week 09 Stage-1/2/3 pipeline objects in interactive Kaggle session.")

if __name__ == "__main__":
    uvicorn.run(app, host="0.0.0.0", port=8000)
