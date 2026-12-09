import sys
import time
import torch
from test_mobile import model, inv_labels

if len(sys.argv) < 2:
    print("Usage: python triage_file.py <path_to_finding.txt>")
    raise SystemExit(1)

with open(sys.argv[1], "r", encoding="utf-8", errors="ignore") as f:
    content = f.read().strip()

idx = model.encode_24bit_indices(content)
t0 = time.perf_counter()
with torch.inference_mode():
    cwe_logits, epss_score = model.forward_from_indices(idx)
dt_ms = (time.perf_counter() - t0) * 1000.0

probs = torch.softmax(cwe_logits[0], dim=-1)
top_idx = int(torch.argmax(probs).item())
conf = float(probs[top_idx].item()) * 100.0
epss = float(epss_score[0].item())

print("=== DEFENSIVE TRIAGE RESULT ===")
print(f"Predicted Class : {inv_labels.get(top_idx, f'Class_{top_idx}')} ({conf:.2f}%)")
print(f"EPSS Risk Score : {epss:.4f}")
print(f"Latency         : {dt_ms:.2f} ms")
