import time
import torch
from test_mobile import model

samples = [
    ("RCE Test", "Remote code execution via buffer overflow in network service"),
    ("SQLi Test", "SQL injection vulnerability in user authentication query"),
    ("XSS Test", "Reflected cross-site scripting in profile comment field"),
    ("Auth Test", "Broken access control allows privilege escalation to admin"),
    ("Info Test", "Directory listing enabled on static assets folder"),
]

latencies = []
print("=== MOBILE AI BENCHMARK ===")
for name, text in samples:
    idx = model.encode_24bit_indices(text)
    t0 = time.perf_counter()
    with torch.inference_mode():
        logits, epss = model.forward_from_indices(idx)
    dt = (time.perf_counter() - t0) * 1000.0
    latencies.append(dt)
    probs = torch.softmax(logits[0], dim=-1)
    top_c = int(torch.argmax(probs).item())
    print(f"{name:10s} | Class_{top_c} ({float(probs[top_c])*100:5.1f}%) | EPSS: {float(epss[0]):.4f} | {dt:6.2f} ms")

print(f"\nAverage Latency (excluding warmup): {sum(latencies[1:])/len(latencies[1:]):.2f} ms")
