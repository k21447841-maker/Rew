import os
import sys
import time
import torch

with open("test_mobile.py", "r", encoding="utf-8") as f:
    src = f.read().split("while True:")[0]

ns = {}
exec(src, ns)
model = ns["model"]
inv_labels = ns["inv_labels"]

target_file = sys.argv[1] if len(sys.argv) > 1 else "live_notes.txt"
open(target_file, "a", encoding="utf-8").close()

print(f"=== REAL-TIME TRIAGE WATCHER ON: {target_file} ===")
print("Nayi lines add hote hi model score karega. Rokne ke liye CTRL+C dabayein.\n")

last_size = os.path.getsize(target_file)
buffer = []

try:
    while True:
        cur_size = os.path.getsize(target_file)
        if cur_size < last_size:
            last_size = 0

        if cur_size > last_size:
            with open(target_file, "r", encoding="utf-8", errors="ignore") as f:
                f.seek(last_size)
                chunk = f.read()
            last_size = cur_size

            for line in chunk.splitlines():
                line = line.strip()
                if not line:
                    continue
                idx = model.encode_24bit_indices(line)
                t0 = time.perf_counter()
                with torch.inference_mode():
                    logits, epss = model.forward_from_indices(idx)
                dt_ms = (time.perf_counter() - t0) * 1000.0

                probs = torch.softmax(logits[0], dim=-1)
                top_vals, top_idxs = torch.topk(probs, k=min(2, probs.numel()))
                epss_val = float(epss[0].item())

                c1_name = inv_labels.get(int(top_idxs[0].item()), f"Class_{int(top_idxs[0].item())}")
                c1_pct = float(top_vals[0].item()) * 100.0
                c2_name = inv_labels.get(int(top_idxs[1].item()), f"Class_{int(top_idxs[1].item())}")
                c2_pct = float(top_vals[1].item()) * 100.0

                flag = "HIGH-EPSS" if epss_val >= 0.70 else ("MED-EPSS" if epss_val >= 0.35 else "LOW-EPSS")
                print(f"[{flag} | EPSS {epss_val:.4f} | {dt_ms:.1f}ms] {c1_name} ({c1_pct:.1f}%), {c2_name} ({c2_pct:.1f}%)")
                print(f"   -> {line[:120]}")

        time.sleep(0.5)
except KeyboardInterrupt:
    print("\nWatcher stopped.")
