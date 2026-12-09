import sys
import time
import re
import torch

with open("test_mobile.py", "r", encoding="utf-8") as f:
    src = f.read().split("while True:")[0]

ns = {}
exec(src, ns)
model = ns["model"]
inv_labels = ns["inv_labels"]

if len(sys.argv) < 2:
    print("Usage: python review_file.py <file_path>")
    raise SystemExit(1)

file_path = sys.argv[1]
with open(file_path, "r", encoding="utf-8", errors="ignore") as f:
    raw_text = f.read().strip()

if not raw_text:
    print("File khali hai.")
    raise SystemExit(1)

idx = model.encode_24bit_indices(raw_text)
t0 = time.perf_counter()
with torch.inference_mode():
    cwe_logits, epss_score = model.forward_from_indices(idx)
dt_ms = (time.perf_counter() - t0) * 1000.0

probs = torch.softmax(cwe_logits[0], dim=-1)
top_vals, top_idxs = torch.topk(probs, k=min(3, probs.numel()))
epss = float(epss_score[0].item())

print("\n" + "=" * 45)
print(f"FILE   : {file_path} ({len(raw_text)} chars)")
print(f"EPSS   : {epss:.4f} | Latency: {dt_ms:.2f} ms")
print("TOP CLASSES:")
for rank in range(top_vals.numel()):
    c_idx = int(top_idxs[rank].item())
    c_pct = float(top_vals[rank].item()) * 100.0
    c_name = inv_labels.get(c_idx, f"Class_{c_idx}")
    print(f"  {rank+1}. {c_name} -> {c_pct:.2f}%")
print("=" * 45)

lines = [ln.strip() for ln in raw_text.splitlines() if ln.strip()]

def find_relevant_lines(question: str, all_lines: list[str]) -> list[str]:
    words = [w.lower() for w in re.findall(r"[a-zA-Z0-9_]{3,}", question)]
    stop = {"kya", "hai", "hain", "iska", "iski", "iske", "kaise", "karu", "aur", "par", "mein", "what", "how", "why", "this", "file"}
    keywords = [w for w in words if w not in stop]
    scored = []
    for ln in all_lines:
        low = ln.lower()
        score = sum(1 for kw in keywords if kw in low)
        if score > 0:
            scored.append((score, ln))
    scored.sort(key=lambda x: x[0], reverse=True)
    return [ln for _, ln in scored[:3]] if scored else all_lines[:2]

def answer_question(q: str) -> str:
    matched = find_relevant_lines(q, lines)
    joined_ctx = " | ".join(matched)[:240]
    ql = q.lower()
    combined = (q + " " + raw_text).lower()

    out = [f"Relevant Context: {joined_ctx}"]

    if any(k in ql for k in ["risk", "priority", "epss", "khatra", "serious"]):
        tier = "HIGH" if epss >= 0.70 else ("MEDIUM" if epss >= 0.35 else "LOW")
        out.append(f"Risk Assessment : {tier} (EPSS={epss:.4f}). High EPSS ka matlab hai wild mein exploit hone ki probability zyada hai—authorized scope mein is finding ko pehle manual verify karein.")

    if any(k in ql for k in ["fix", "patch", "remediat", "rok", "bachav", "secure"]):
        if "sql" in combined or "query" in combined:
            out.append("Defensive Fix   : User input ko directly string concatenation se query mein na jodein; parameterized/prepared statements aur strict input validation use karein.")
        elif "auth" in combined or "token" in combined or "session" in combined or "idor" in combined or "access" in combined:
            out.append("Defensive Fix   : Har protected endpoint par server-side role/ownership check aur token expiry/signature verification enforce karein.")
        elif "xss" in combined or "script" in combined:
            out.append("Defensive Fix   : Output context ke hisaab se encoding/escaping karein aur strict Content-Security-Policy (CSP) apply karein.")
        else:
            out.append("Defensive Fix   : Untrusted inputs ko validate karein, least privilege apply karein, aur sensitive internal errors/stack traces hide karein.")

    if any(k in ql for k in ["cwe", "class", "model", "kyun", "why"]):
        top_name = inv_labels.get(int(top_idxs[0].item()), f"Class_{int(top_idxs[0].item())}")
        out.append(f"Model Note      : Primary prediction '{top_name}' hai. Agar result generic lag raha hai, toh Colab par CWE labels balanced karke extra training epochs chalane se classification aur sharp hogi.")

    if len(out) == 1:
        out.append(f"Triage Summary  : EPSS={epss:.4f}. Authorized lab/scope mein is snippet ke input parameters, auth checks, aur error responses ko manually verify karein.")

    return "\n".join(out)

while True:
    q = input("\nQuestion puchein (ya 'exit'): ").strip()
    if q.lower() == "exit":
        break
    if not q:
        continue
    print("\n" + answer_question(q))
