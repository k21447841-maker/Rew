import math
import time
import torch
import torch.nn as nn
import torch.nn.functional as F

CKPT_FILE = "cyber_agent_mobile.pt"
D_MODEL = 384
MAX_LEN = 256
N_HEADS = 6
HEAD_DIM = D_MODEL // N_HEADS
TABLE_SIZES = [64, 32, 32, 32, 8]

class Block(nn.Module):
    def __init__(self, d_model=384, n_heads=6):
        super().__init__()
        self.n_heads = n_heads
        self.head_dim = d_model // n_heads
        self.ln1 = nn.LayerNorm(d_model)
        self.qkv = nn.Linear(d_model, 3 * d_model, bias=False)
        self.proj = nn.Linear(d_model, d_model, bias=False)
        self.ln2 = nn.LayerNorm(d_model)
        self.fc = nn.Linear(d_model, 4 * d_model, bias=False)
        self.out = nn.Linear(4 * d_model, d_model, bias=False)

    def forward(self, x):
        B, T, C = x.shape
        h = self.ln1(x)
        qkv = self.qkv(h).view(B, T, 3, self.n_heads, self.head_dim).permute(2, 0, 3, 1, 4)
        q, k, v = qkv[0], qkv[1], qkv[2]
        att = F.softmax((q @ k.transpose(-2, -1)) / math.sqrt(self.head_dim), dim=-1)
        y = (att @ v).transpose(1, 2).contiguous().view(B, T, C)
        x = x + self.proj(y)
        x = x + self.out(F.gelu(self.fc(self.ln2(x))))
        return x

class Bit24CyberAgent(nn.Module):
    def __init__(self):
        super().__init__()
        self.emb = nn.Module()
        self.emb.tables = nn.ModuleList([nn.Embedding(sz, D_MODEL) for sz in TABLE_SIZES])
        self.pos = nn.Embedding(MAX_LEN, D_MODEL)
        self.blocks = nn.ModuleList([Block(D_MODEL, N_HEADS) for _ in range(6)])
        self.lnf = nn.LayerNorm(D_MODEL)
        self.heads = nn.ModuleList([nn.Linear(D_MODEL, sz, bias=False) for sz in TABLE_SIZES])
        self.cwe_projection = nn.Linear(TABLE_SIZES[0], 9, bias=True)
        self.epss_projection = nn.Linear(TABLE_SIZES[1], 1, bias=True)

    def encode_24bit_indices(self, text: str):
        raw = list(text.encode("utf-8", errors="ignore"))[:MAX_LEN] or [0]
        T = len(raw)
        idx_list = []
        for i in range(T):
            b0 = raw[i]
            b1 = raw[i + 1] if i + 1 < T else 0
            b2 = raw[i + 2] if i + 2 < T else 0
            val24 = (b0 << 16) | (b1 << 8) | b2
            idx_list.append([
                (val24 >> 18) & 0x3F,
                (val24 >> 13) & 0x1F,
                (val24 >> 8) & 0x1F,
                (val24 >> 3) & 0x1F,
                val24 & 0x07,
            ])
        return torch.tensor(idx_list, dtype=torch.long).T.unsqueeze(1)

    def forward_from_indices(self, table_idx):
        _, B, T = table_idx.shape
        x = sum(emb_tbl(table_idx[i]) for i, emb_tbl in enumerate(self.emb.tables))
        pos_ids = torch.arange(T, device=x.device).unsqueeze(0).expand(B, T)
        x = x + self.pos(pos_ids)
        for blk in self.blocks:
            x = blk(x)
        x = self.lnf(x)
        pooled = x.mean(dim=1)
        head_outs = [h(pooled) for h in self.heads]
        cwe_logits = self.cwe_projection(head_outs[0])
        epss_score = torch.sigmoid(self.epss_projection(head_outs[1])).squeeze(-1)
        return cwe_logits, epss_score

ckpt = torch.load(CKPT_FILE, map_location="cpu")
state = ckpt["model"] if isinstance(ckpt, dict) and "model" in ckpt else ckpt
label_map = ckpt.get("label_map", {}) if isinstance(ckpt, dict) else {}
inv_labels = {v: k for k, v in label_map.items()}

model = Bit24CyberAgent().float().eval()
missing, unexpected = model.load_state_dict(state, strict=False)
print(f"Missing keys: {len(missing)} | Unexpected keys: {len(unexpected)}")

while True:
    text = input("\nCVE / Scan / Log paste karein (ya 'exit'): ").strip()
    if text.lower() == "exit":
        break
    idx = model.encode_24bit_indices(text)
    t0 = time.perf_counter()
    with torch.inference_mode():
        cwe_logits, epss_score = model.forward_from_indices(idx)
    dt_ms = (time.perf_counter() - t0) * 1000.0
    probs = torch.softmax(cwe_logits[0], dim=-1)
    top_idx = int(torch.argmax(probs).item())
    print(f"CWE/Class: {inv_labels.get(top_idx, f'Class_{top_idx}')} ({float(probs[top_idx])*100:.2f}%)")
    print(f"EPSS Score: {float(epss_score[0]):.4f} | Latency: {dt_ms:.2f} ms")
