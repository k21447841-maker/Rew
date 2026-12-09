import time
from fastapi import FastAPI, HTTPException
from pydantic import BaseModel
import torch

with open("test_mobile.py", "r", encoding="utf-8") as f:
    src = f.read().split("while True:")[0]

ns = {}
exec(src, ns)
model = ns["model"]
inv_labels = ns["inv_labels"]

app = FastAPI(title="Bit24CyberAgent Triage API", version="1.0")

class TriageRequest(BaseModel):
    text: str
    top_k: int = 3

@app.get("/")
def root():
    return {
        "service": "Bit24CyberAgent Triage API",
        "endpoints": ["/health", "/triage", "/docs"],
    }

@app.get("/health")
def health():
    return {"status": "ok", "model": "cyber_agent_mobile.pt"}

@app.post("/triage")
def triage(req: TriageRequest):
    content = req.text.strip()
    if not content:
        raise HTTPException(status_code=400, detail="text field khali nahi hona chahiye")

    idx = model.encode_24bit_indices(content)
    t0 = time.perf_counter()
    with torch.inference_mode():
        cwe_logits, epss_score = model.forward_from_indices(idx)
    dt_ms = (time.perf_counter() - t0) * 1000.0

    probs = torch.softmax(cwe_logits[0], dim=-1)
    k = max(1, min(req.top_k, probs.numel()))
    top_vals, top_idxs = torch.topk(probs, k=k)

    predictions = []
    for i in range(k):
        c_idx = int(top_idxs[i].item())
        predictions.append({
            "class": inv_labels.get(c_idx, f"Class_{c_idx}"),
            "confidence_pct": round(float(top_vals[i].item()) * 100.0, 2),
        })

    epss_val = round(float(epss_score[0].item()), 4)
    return {
        "epss_score": epss_val,
        "predictions": predictions,
        "latency_ms": round(dt_ms, 2),
    }
