import sys
import time
import torch
import torch.nn as nn
import torch.nn.functional as F
import math

# test_mobile se class aur weights helper lene ke liye bina loop chalaye:
with open("test_mobile.py", "r", encoding="utf-8") as f:
    src = f.read().split("while True:")[0]

ns = {}
exec(src, ns)
model = ns["model"]
inv_labels = ns["inv_labels"]

if len(sys.argv) < 2:
    print("Usage: python ask_file.py <file_path>")
    raise SystemExit(1)

file_path = sys.argv[1]
with open(file_path, "r", encoding="utf-8", errors="ignore") as f:
    doc_text = f.read().strip()

idx = model.encode_24bit_indices(doc_text)
t0 = time.perf_counter()
with torch.inference_mode():
    cwe_logits, epss_score = model.forward_from_indices(idx)
dt_ms = (time.perf_counter() - t0) * 1000.0

probs = torch.softmax(cwe_logits[0], dim=-1)
top_idx = int(torch.argmax(probs).item())
conf = float(probs[top_idx].item()) * 100.0
epss = float(epss_score[0].item())
pred_class = inv_labels.get(top_idx, f"Class_{top_idx}")

print(f"\n=== FILE REVIEWED: {file_path} ===")
print(f"Length          : {len(doc_text)} chars")
print(f"Predicted Class : {pred_class} ({conf:.2f}%)")
print(f"EPSS Risk Score : {epss:.4f}")
print(f"Inference Time  : {dt_ms:.2f} ms")

def answer_bug_hunt_question(q: str, text: str, cwe: str, risk: float):
    ql = q.lower()
    tl = text.lower()
    if "risk" in ql or "epss" in ql or "priority" in ql:
        level = "HIGH" if risk >= 0.7 else ("MEDIUM" if risk >= 0.35 else "LOW")
        return f"Priority {level} (EPSS={risk:.4f}). Pehle input validation, auth boundary, aur data exposure check karein."
    if "fix" in ql or "patch" in ql or "remediat" in ql:
        if "sql" in tl or "query" in tl:
            return "Parameterized queries / prepared statements use karein aur raw DB error messages client ko expose na karein."
        if "auth" in tl or "token" in tl or "admin" in tl:
            return "Server-side authorization check har endpoint par enforce karein aur session/token validation verify karein."
        return "Untrusted input ko strictly validate/sanitize karein, least privilege rakhein, aur detailed stack/DB errors hide karein."
    if "cwe" in ql or "class" in ql or "type" in ql:
        return f"Model class: {cwe}. Note: agar model zyada tar CWE-OTHER de raha hai, toh Colab mein class-balanced retraining se accuracy aur sudhregi."
    # Default keyword summary from file
    lines = [ln.strip() for ln in text.splitlines() if ln.strip()]
    preview = " | ".join(lines[:2])[:180]
    return f"File context ({cwe}, EPSS={risk:.4f}): {preview}"

while True:
    q = input("\nIs file ke baare mein question puchein (ya 'exit'): ").strip()
    if q.lower() == "exit":
        break
    print("Answer:", answer_bug_hunt_question(q, doc_text, pred_class, epss))
