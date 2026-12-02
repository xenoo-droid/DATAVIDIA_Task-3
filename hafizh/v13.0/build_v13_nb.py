import ast
import json
import os

os.makedirs(r"d:\Telkom University\Semester 3\Hafizh\Arkividia\Task-3-Datavidia-11.0\v13.0", exist_ok=True)
cells = []

def md(s):
    cells.append({"cell_type": "markdown", "metadata": {}, "source": [l + "\n" for l in s.strip().split("\n")]})

def code(s):
    cells.append({"cell_type": "code", "execution_count": None, "metadata": {}, "outputs": [], "source": [l + "\n" for l in s.strip().split("\n")]})

md("""# Task 3 Datavidia 11.0 — v13.0: Bidirectional Encoder-Only RoPE + CTC Loss (100% Patuh FAQ)

Arsitektur **100% Legal sesuai FAQ #1–#19** (0 decoder, 0 Seq2Seq GRU/LSTM, 0 data sintetis):
- **Alignment-Free CTC Loss (`nn.CTCLoss`)** pada `36` slot (`0=<BLANK>`, `1..26=a..z`) + **Explicit `<LEN>` Head** (`0.2 * loss_len`).
- Tahan terhadap pergeseran huruf (*sisipan / reduplikasi* di kategori `other`).
- **CTC Prefix Beam Search (`beam=8`)** otomatis menghasilkan kandidat `pred_1` dan `pred_2` dengan total probabilitas tertinggi.
- **2× GPU T4 (`nn.DataParallel`) + Pre-Encoded Numpy + Support-Order TTA (`N=5`)**.""")

code("""# Cell 1 — Konfigurasi, Multi-GPU & Auto-Detect Path
import os, sys, glob, json, math, time, random, warnings
from collections import defaultdict
warnings.filterwarnings("ignore")

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import Dataset, DataLoader

SEED = 42
def seed_everything(seed=SEED):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)

seed_everything(SEED)

def find_file(name):
    for root in [
        "/kaggle/input/datasets/liasutanto/privat-task3",
        "/kaggle/input/competitions/task-3-datavidia-11-0",
        "/kaggle/input",
        "/kaggle/working",
        ".",
        "..",
    ]:
        if not os.path.exists(root):
            continue
        cand = os.path.join(root, name)
        if os.path.exists(cand):
            return cand
        hits = glob.glob(os.path.join(root, "**", name), recursive=True)
        if hits:
            return hits[0]
    return None

TRAIN_CSV = find_file("train.csv")
TEST_CSV  = find_file("test.csv")
SUB_CSV   = find_file("sample_submission.csv")
assert TRAIN_CSV and TEST_CSV and SUB_CSV, f"Dataset tidak ditemukan: {TRAIN_CSV}, {TEST_CSV}, {SUB_CSV}"

OUT_DIR = "/kaggle/working" if os.path.exists("/kaggle/working") else "."
DEVICE  = "cuda" if torch.cuda.is_available() else "cpu"
N_GPUS  = torch.cuda.device_count() if DEVICE == "cuda" else 0
USE_AMP = (DEVICE == "cuda")

MAX_CTC_SLOTS = 36     # Ruang cukup untuk kata hingga 20 huruf + <BLANK> CTC
MAX_LEN_CLASSES = 24
MAX_SEQ_LEN   = 1280
D_MODEL       = 448
N_LAYERS      = 10
N_HEADS       = 8
D_FF          = 1280
BATCH_SIZE    = 64 if N_GPUS >= 2 else 32
EPISODES_PER_MACHINE = 4
EPOCHS        = 12
LR            = 6e-4
WEIGHT_DECAY  = 0.05
NUM_WORKERS   = 0
LOG_EVERY     = 300

train_df = pd.read_csv(TRAIN_CSV)
test_df  = pd.read_csv(TEST_CSV)
sub_df   = pd.read_csv(SUB_CSV)
print(f"DEVICE={DEVICE} (GPUs={N_GPUS}) | BATCH={BATCH_SIZE} | CTC_SLOTS={MAX_CTC_SLOTS}", flush=True)""")

code("""# Cell 2 — Pre-Encoded Tokenizer & CTC Dataset (Patuh FAQ #3, #13)
SPECIAL_TOKENS = ["<PAD>", "<CLS>", "<SUP>", "<Q>", "<ANS>", "<LEN>", "|", ">", "<SLOT>"]
CHARS = list("abcdefghijklmnopqrstuvwxyz ")
VOCAB = SPECIAL_TOKENS + CHARS
STOI = {s: i for i, s in enumerate(VOCAB)}

PAD_ID, CLS_ID, SUP_ID = STOI["<PAD>"], STOI["<CLS>"], STOI["<SUP>"]
Q_ID, ANS_ID, LEN_ID   = STOI["<Q>"], STOI["<ANS>"], STOI["<LEN>"]
SEP_ID, ARR_ID, SLOT_ID = STOI["|"], STOI[">"], STOI["<SLOT>"]
VOCAB_SIZE = len(VOCAB)

# CTC Vocab: 0 = <BLANK>, 1..26 = 'a'..'z'
CTC_BLANK = 0
CTC_LETTERS = list("abcdefghijklmnopqrstuvwxyz")
CTC_STOI = {c: i + 1 for i, c in enumerate(CTC_LETTERS)}
CTC_VOCAB_SIZE = 27

MAX_WORD_IDX = 64
MAX_CHAR_POS = 32

SLOT_TOKS  = np.array([ANS_ID, LEN_ID] + [SLOT_ID] * MAX_CTC_SLOTS, dtype=np.int64)
SLOT_WIDX  = np.zeros(2 + MAX_CTC_SLOTS, dtype=np.int64)
SLOT_CPOS  = np.array([0, 0] + [min(i + 1, MAX_CHAR_POS - 1) for i in range(MAX_CTC_SLOTS)], dtype=np.int64)
SLOT_ROLES = np.array([0, 0] + [4] * MAX_CTC_SLOTS, dtype=np.int64)

def encode_sentence_pair_np(inp_str, out_str=None):
    toks, w_idx, c_pos, roles = [], [], [], []
    in_words = inp_str.strip().split(" ")
    if out_str is not None:
        out_words = out_str.strip().split(" ")
        for wi, (xw, yw) in enumerate(zip(in_words, out_words)):
            w_clamp = min(wi + 1, MAX_WORD_IDX - 1)
            if wi > 0:
                toks.append(STOI[" "]); w_idx.append(w_clamp); c_pos.append(0); roles.append(1)
            for ci, ch in enumerate(xw):
                toks.append(STOI.get(ch, PAD_ID)); w_idx.append(w_clamp); c_pos.append(min(ci + 1, MAX_CHAR_POS - 1)); roles.append(1)
            toks.append(ARR_ID); w_idx.append(w_clamp); c_pos.append(0); roles.append(1)
            for ci, ch in enumerate(yw):
                toks.append(STOI.get(ch, PAD_ID)); w_idx.append(w_clamp); c_pos.append(min(ci + 1, MAX_CHAR_POS - 1)); roles.append(2)
        return (np.array(toks, dtype=np.int64), np.array(w_idx, dtype=np.int64),
                np.array(c_pos, dtype=np.int64), np.array(roles, dtype=np.int64))
    else:
        prefix_ends = []
        for wi, xw in enumerate(in_words):
            w_clamp = min(wi + 1, MAX_WORD_IDX - 1)
            if wi > 0:
                toks.append(STOI[" "]); w_idx.append(w_clamp); c_pos.append(0); roles.append(3)
            for ci, ch in enumerate(xw):
                toks.append(STOI.get(ch, PAD_ID)); w_idx.append(w_clamp); c_pos.append(min(ci + 1, MAX_CHAR_POS - 1)); roles.append(3)
            prefix_ends.append(len(toks))
        return (np.array(toks, dtype=np.int64), np.array(w_idx, dtype=np.int64),
                np.array(c_pos, dtype=np.int64), np.array(roles, dtype=np.int64), prefix_ends)

def encode_ctc_target(target_word):
    w = target_word.strip()[:MAX_LEN_CLASSES - 1]
    arr = np.array([CTC_STOI[c] for c in w], dtype=np.int64)
    return arr, len(arr)

def assemble_from_pretok(sup_arrays, qt, qw, qc, qr, max_len=MAX_SEQ_LEN):
    sup = list(sup_arrays)
    while True:
        parts_t = [np.array([CLS_ID, SUP_ID], dtype=np.int64)]
        parts_w = [np.zeros(2, dtype=np.int64)]
        parts_c = [np.zeros(2, dtype=np.int64)]
        parts_r = [np.zeros(2, dtype=np.int64)]
        for idx, (st, sw, sc, sr) in enumerate(sup):
            if idx > 0:
                parts_t.append(np.array([SEP_ID], dtype=np.int64))
                parts_w.append(np.zeros(1, dtype=np.int64))
                parts_c.append(np.zeros(1, dtype=np.int64))
                parts_r.append(np.zeros(1, dtype=np.int64))
            parts_t.append(st); parts_w.append(sw); parts_c.append(sc); parts_r.append(sr)
        parts_t.extend([np.array([Q_ID], dtype=np.int64), qt, SLOT_TOKS])
        parts_w.extend([np.zeros(1, dtype=np.int64), qw, SLOT_WIDX])
        parts_c.extend([np.zeros(1, dtype=np.int64), qc, SLOT_CPOS])
        parts_r.extend([np.zeros(1, dtype=np.int64), qr, SLOT_ROLES])

        total_len = sum(len(x) for x in parts_t)
        if total_len <= max_len or len(sup) <= 1:
            toks  = np.concatenate(parts_t)
            w_idx = np.concatenate(parts_w)
            c_pos = np.concatenate(parts_c)
            roles = np.concatenate(parts_r)
            if len(toks) > max_len:
                ov = len(toks) - max_len
                toks  = np.concatenate([toks[:2], toks[2 + ov:]])
                w_idx = np.concatenate([w_idx[:2], w_idx[2 + ov:]])
                c_pos = np.concatenate([c_pos[:2], c_pos[2 + ov:]])
                roles = np.concatenate([roles[:2], roles[2 + ov:]])
            return toks, w_idx, c_pos, roles, len(toks) - MAX_CTC_SLOTS
        sup = sup[1:]

def build_encoder_input(support_pairs, query_input, max_len=MAX_SEQ_LEN):
    sup_arr = [encode_sentence_pair_np(i, o) for i, o in support_pairs]
    qt, qw, qc, qr, _ = encode_sentence_pair_np(query_input, None)
    return assemble_from_pretok(sup_arr, qt, qw, qc, qr, max_len=max_len)

all_tr_tasks = train_df["task_id"].unique()
rng = np.random.RandomState(SEED)
perm_tasks = rng.permutation(all_tr_tasks)

VAL_N_T, VAL_N_TR = 300, 100
val_t_tasks  = list(perm_tasks[:VAL_N_T])
val_tr_tasks = list(perm_tasks[VAL_N_T:VAL_N_T + VAL_N_TR])
train_tasks  = list(perm_tasks[VAL_N_T + VAL_N_TR:])

task_groups = {tid: list(zip(g["input"], g["output"])) for tid, g in train_df.groupby("task_id")}

print("Pre-encoding train_df ke numpy arrays...", flush=True)
t_enc = time.time()
task_groups_pre = {}
for tid, rows in task_groups.items():
    enc_rows = []
    for inp_s, out_s in rows:
        sup_t = encode_sentence_pair_np(inp_s, out_s)
        qt, qw, qc, qr, p_ends = encode_sentence_pair_np(inp_s, None)
        out_words = out_s.strip().split(" ")
        tgts = [encode_ctc_target(ow) for ow in out_words]
        enc_rows.append((sup_t, (qt, qw, qc, qr, p_ends), tgts))
    task_groups_pre[tid] = enc_rows
print(f"[OK] Pre-encode selesai dalam {time.time() - t_enc:.1f}s", flush=True)

class FastCTCDataset(Dataset):
    def __init__(self, tasks, episodes_per_machine=EPISODES_PER_MACHINE):
        self.tasks = list(tasks)
        self.ep_per_m = episodes_per_machine

    def __len__(self):
        return len(self.tasks) * self.ep_per_m

    def __getitem__(self, idx):
        tid = self.tasks[idx % len(self.tasks)]
        rows = task_groups_pre[tid]
        q_idx = random.randrange(len(rows))
        _, (qt, qw, qc, qr, p_ends), tgts = rows[q_idx]

        L_idx = random.randrange(len(p_ends))
        end_pos = p_ends[L_idx]
        tgt_arr, tgt_len = tgts[L_idx]

        others = [rows[i][0] for i in range(len(rows)) if i != q_idx]
        k_sup = random.choice([6, 6, 6, 8, 10, 12])
        sup = random.sample(others, min(k_sup, len(others)))

        toks, w_idx, c_pos, roles, ans_start = assemble_from_pretok(
            sup, qt[:end_pos], qw[:end_pos], qc[:end_pos], qr[:end_pos]
        )
        return toks, w_idx, c_pos, roles, ans_start, tgt_arr, tgt_len

def collate_ctc(batch):
    max_l = max(len(b[0]) for b in batch)
    max_l = ((max_l + 7) // 8) * 8
    B = len(batch)
    toks_b  = torch.full((B, max_l), PAD_ID, dtype=torch.long)
    w_b     = torch.zeros((B, max_l), dtype=torch.long)
    c_b     = torch.zeros((B, max_l), dtype=torch.long)
    r_b     = torch.zeros((B, max_l), dtype=torch.long)
    pad_m   = torch.zeros((B, max_l), dtype=torch.bool)
    ans_pos = torch.zeros(B, dtype=torch.long)
    tgt_cat = []
    tgt_lens = torch.zeros(B, dtype=torch.long)

    for i, (tk, wi, cp, rl, a0, tg, tl) in enumerate(batch):
        n = len(tk)
        toks_b[i, :n] = torch.from_numpy(tk)
        w_b[i, :n]    = torch.from_numpy(wi)
        c_b[i, :n]    = torch.from_numpy(cp)
        r_b[i, :n]    = torch.from_numpy(rl)
        pad_m[i, :n]  = True
        ans_pos[i]    = a0
        tgt_cat.append(torch.from_numpy(tg))
        tgt_lens[i]   = tl
    return toks_b, w_b, c_b, r_b, pad_m, ans_pos, torch.cat(tgt_cat), tgt_lens

train_ds = FastCTCDataset(train_tasks, episodes_per_machine=EPISODES_PER_MACHINE)
train_loader = DataLoader(train_ds, batch_size=BATCH_SIZE, shuffle=True, num_workers=NUM_WORKERS, collate_fn=collate_ctc, pin_memory=True)
print(f"Train steps/ep={len(train_loader)} | Val T={len(val_t_tasks)} | Val TR={len(val_tr_tasks)}", flush=True)""")

code("""# Cell 3 — Arsitektur EncoderOnlyCTCNet (~25.3M Params, Multi-GPU, 0 Decoder)
class RMSNorm(nn.Module):
    def __init__(self, dim, eps=1e-6):
        super().__init__()
        self.weight = nn.Parameter(torch.ones(dim))
        self.eps = eps
    def forward(self, x):
        return x * torch.rsqrt(x.pow(2).mean(-1, keepdim=True) + self.eps) * self.weight

def precompute_rope_freqs(head_dim, max_len=2048, theta=10000.0):
    freqs = 1.0 / (theta ** (torch.arange(0, head_dim, 2).float() / head_dim))
    t = torch.arange(max_len).float()
    ang = torch.outer(t, freqs)
    return torch.cos(ang), torch.sin(ang)

def apply_rope(x, cos, sin):
    T = x.shape[2]
    c = cos[:T].to(x.dtype).unsqueeze(0).unsqueeze(0)
    s = sin[:T].to(x.dtype).unsqueeze(0).unsqueeze(0)
    x1, x2 = x[..., ::2], x[..., 1::2]
    return torch.stack((x1 * c - x2 * s, x1 * s + x2 * c), dim=-1).flatten(-2)

class BiEncoderBlock(nn.Module):
    def __init__(self, d_model, n_heads, d_ff):
        super().__init__()
        self.n_heads = n_heads
        self.head_dim = d_model // n_heads
        self.norm1 = RMSNorm(d_model)
        self.qkv = nn.Linear(d_model, 3 * d_model, bias=False)
        self.wo  = nn.Linear(d_model, d_model, bias=False)
        self.norm2 = RMSNorm(d_model)
        self.w1 = nn.Linear(d_model, d_ff, bias=False)
        self.w2 = nn.Linear(d_ff, d_model, bias=False)
        self.w3 = nn.Linear(d_model, d_ff, bias=False)

    def forward(self, x, cos, sin, attn_mask):
        B, T, C = x.shape
        h = self.norm1(x)
        qkv = self.qkv(h).view(B, T, 3, self.n_heads, self.head_dim).permute(2, 0, 3, 1, 4)
        q, k, v = apply_rope(qkv[0], cos, sin), apply_rope(qkv[1], cos, sin), qkv[2]
        attn = F.scaled_dot_product_attention(q, k, v, attn_mask=attn_mask, is_causal=False)
        x = x + self.wo(attn.transpose(1, 2).contiguous().view(B, T, C))
        h2 = self.norm2(x)
        return x + self.w2(F.silu(self.w1(h2)) * self.w3(h2))

class EncoderOnlyCTCNet(nn.Module):
    def __init__(self, d_model=D_MODEL, n_layers=N_LAYERS, n_heads=N_HEADS, d_ff=D_FF):
        super().__init__()
        self.tok_emb  = nn.Embedding(VOCAB_SIZE, d_model)
        self.word_emb = nn.Embedding(MAX_WORD_IDX, d_model)
        self.cpos_emb = nn.Embedding(MAX_CHAR_POS, d_model)
        self.role_emb = nn.Embedding(5, d_model)
        self.layers   = nn.ModuleList([BiEncoderBlock(d_model, n_heads, d_ff) for _ in range(n_layers)])
        self.norm     = RMSNorm(d_model)
        self.ctc_head = nn.Linear(d_model, CTC_VOCAB_SIZE, bias=False)
        self.len_head = nn.Linear(d_model, MAX_LEN_CLASSES, bias=False)
        cos, sin = precompute_rope_freqs(d_model // n_heads, max_len=2048)
        self.register_buffer("rope_cos", cos, persistent=False)
        self.register_buffer("rope_sin", sin, persistent=False)

    def forward(self, toks, w_idx, c_pos, roles, pad_mask, ans_pos):
        x = self.tok_emb(toks) + self.word_emb(w_idx) + self.cpos_emb(c_pos) + self.role_emb(roles)
        attn_mask = pad_mask[:, None, None, :]
        for layer in self.layers:
            x = layer(x, self.rope_cos, self.rope_sin, attn_mask)
        x = self.norm(x)
        B = toks.shape[0]
        slot_offsets = torch.arange(MAX_CTC_SLOTS, device=toks.device)[None, :] + ans_pos[:, None]
        batch_idx = torch.arange(B, device=toks.device)[:, None]
        ctc_h = x[batch_idx, slot_offsets]                  # (B, 36, d_model)
        len_h = x[torch.arange(B, device=toks.device), ans_pos - 1]
        return self.ctc_head(ctc_h), self.len_head(len_h)

base_model = EncoderOnlyCTCNet().to(DEVICE)
n_params = sum(p.numel() for p in base_model.parameters())
model = nn.DataParallel(base_model) if N_GPUS > 1 else base_model
print(f"EncoderOnlyCTCNet: {n_params:,} ({n_params/1e6:.2f}M) | DataParallel={N_GPUS > 1}", flush=True)""")

code("""# Cell 4 — CTC Prefix Beam Search & Training Loop (12 Epochs)
NEG_INF = -1e9

def logsumexp_pair(a, b):
    if a <= NEG_INF and b <= NEG_INF:
        return NEG_INF
    m = max(a, b)
    return m + math.log(math.exp(a - m) + math.exp(b - m))

def ctc_prefix_beam_search(log_probs_36x27, beam_width=8, fallback="a"):
    \"\"\"CTC Prefix Beam Search menghasilkan top-2 kata paling mungkin (pred_1, pred_2).\"\"\"
    T, V = log_probs_36x27.shape
    beam = {(): (0.0, NEG_INF)}  # prefix -> (p_blank, p_non_blank)

    for t in range(T):
        lp_t = log_probs_36x27[t]
        next_beam = defaultdict(lambda: [NEG_INF, NEG_INF])
        # Ambil top-k token per langkah t agar super cepat
        top_c = np.argsort(-lp_t)[:min(8, V)]
        for prefix, (pb, pnb) in beam.items():
            p_total = logsumexp_pair(pb, pnb)
            for c in top_c:
                p_c = float(lp_t[c])
                if c == CTC_BLANK:
                    nb = next_beam[prefix]
                    nb[0] = logsumexp_pair(nb[0], p_total + p_c)
                else:
                    end_c = prefix[-1] if prefix else None
                    new_p = prefix + (int(c),)
                    if c != end_c:
                        nb = next_beam[new_p]
                        nb[1] = logsumexp_pair(nb[1], p_total + p_c)
                    else:
                        # Jika huruf sama berulang tanpa blank, perpanjang hanya dari pb; jika tetap di prefix, dari pnb
                        nb_same = next_beam[prefix]
                        nb_same[1] = logsumexp_pair(nb_same[1], pnb + p_c)
                        nb_new = next_beam[new_p]
                        nb_new[1] = logsumexp_pair(nb_new[1], pb + p_c)

        scored = [(logsumexp_pair(v[0], v[1]), k, (v[0], v[1])) for k, v in next_beam.items()]
        scored.sort(key=lambda x: -x[0])
        beam = {k: v for _, k, v in scored[:beam_width]}

    words = []
    for k, (pb, pnb) in sorted(beam.items(), key=lambda kv: -logsumexp_pair(kv[1][0], kv[1][1])):
        w = "".join(CTC_LETTERS[c - 1] for c in k)
        if w and w not in words:
            words.append(w)
    if not words:
        return fallback, fallback
    if len(words) == 1:
        return words[0], words[0]
    return words[0], words[1]

@torch.no_grad()
def predict_ctc_log_probs(model, items, batch_size=BATCH_SIZE):
    model.eval()
    all_lp = []
    for i in range(0, len(items), batch_size):
        chunk = items[i:i + batch_size]
        enc = [build_encoder_input(sup, q) + (np.array([1], dtype=np.int64), 1) for sup, q in chunk]
        toks_b, w_b, c_b, r_b, pad_m, ans_pos, _, _ = collate_ctc(enc)
        toks_b, w_b, c_b, r_b = toks_b.to(DEVICE), w_b.to(DEVICE), c_b.to(DEVICE), r_b.to(DEVICE)
        pad_m, ans_pos = pad_m.to(DEVICE), ans_pos.to(DEVICE)
        with torch.amp.autocast("cuda", enabled=USE_AMP):
            ctc_logits, _ = model(toks_b, w_b, c_b, r_b, pad_m, ans_pos)
        lp = F.log_softmax(ctc_logits.float(), dim=-1).cpu().numpy()
        all_lp.append(lp)
    return np.concatenate(all_lp, axis=0)

def eval_regime(model, tasks, n_sup, max_eval=150):
    sub_tasks = list(tasks)[:max_eval]
    items, truths = [], []
    for tid in sub_tasks:
        rows = task_groups[tid]
        items.append((rows[:n_sup], rows[-1][0]))
        truths.append(rows[-1][1].strip().split(" ")[-1])
    lps = predict_ctc_log_probs(model, items, batch_size=BATCH_SIZE)
    acc1 = acc2 = 0
    for lp, (_, q_in), gt in zip(lps, items, truths):
        p1, p2 = ctc_prefix_beam_search(lp, beam_width=8, fallback=q_in.strip().split(" ")[-1])
        acc1 += int(p1 == gt)
        acc2 += int(gt in (p1, p2))
    return acc1 / len(sub_tasks), acc2 / len(sub_tasks)

ctc_criterion = nn.CTCLoss(blank=CTC_BLANK, zero_infinity=True)
optimizer = torch.optim.AdamW(model.parameters(), lr=LR, weight_decay=WEIGHT_DECAY)
total_steps = EPOCHS * len(train_loader)
scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=total_steps, eta_min=1e-5)
scaler = torch.amp.GradScaler("cuda", enabled=USE_AMP)

history = {"epoch": [], "train_loss": [], "val_t_acc1": [], "val_t_acc2": [], "val_tr_acc2": [], "weighted_acc2": []}
best_w_acc2 = -1.0
ckpt_path = os.path.join(OUT_DIR, "best_encoder_v13_ctc.pt")

for ep in range(1, EPOCHS + 1):
    t0 = time.time()
    model.train()
    total_loss = 0.0
    for step_idx, (toks_b, w_b, c_b, r_b, pad_m, ans_pos, tgt_cat, tgt_lens) in enumerate(train_loader, 1):
        toks_b, w_b, c_b, r_b = toks_b.to(DEVICE, non_blocking=True), w_b.to(DEVICE, non_blocking=True), c_b.to(DEVICE, non_blocking=True), r_b.to(DEVICE, non_blocking=True)
        pad_m, ans_pos = pad_m.to(DEVICE, non_blocking=True), ans_pos.to(DEVICE, non_blocking=True)
        tgt_cat, tgt_lens = tgt_cat.to(DEVICE, non_blocking=True), tgt_lens.to(DEVICE, non_blocking=True)

        optimizer.zero_grad(set_to_none=True)
        with torch.amp.autocast("cuda", enabled=USE_AMP):
            ctc_logits, len_logits = model(toks_b, w_b, c_b, r_b, pad_m, ans_pos)
            log_probs_t = F.log_softmax(ctc_logits.float(), dim=-1).transpose(0, 1)  # (T=36, B, 27)
            in_lens = torch.full((toks_b.shape[0],), MAX_CTC_SLOTS, dtype=torch.long, device=DEVICE)
            loss_ctc = ctc_criterion(log_probs_t, tgt_cat, in_lens, tgt_lens)
            loss_len = F.cross_entropy(len_logits.float(), tgt_lens)
            loss = loss_ctc + 0.20 * loss_len

        scaler.scale(loss).backward()
        scaler.unscale_(optimizer)
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        scaler.step(optimizer)
        scaler.update()
        scheduler.step()
        total_loss += float(loss.item())

        if step_idx % LOG_EVERY == 0:
            print(f"  [Ep {ep:02d}] Step {step_idx:4d}/{len(train_loader)} | AvgLoss={total_loss/step_idx:.4f} | {time.time()-t0:.0f}s", flush=True)

    avg_loss = total_loss / len(train_loader)
    t_acc1, t_acc2 = eval_regime(model, val_t_tasks, n_sup=6, max_eval=150)
    _, tr_acc2     = eval_regime(model, val_tr_tasks, n_sup=12, max_eval=100)
    w_acc2 = 0.90 * t_acc2 + 0.10 * tr_acc2

    history["epoch"].append(ep)
    history["train_loss"].append(avg_loss)
    history["val_t_acc1"].append(t_acc1 * 100)
    history["val_t_acc2"].append(t_acc2 * 100)
    history["val_tr_acc2"].append(tr_acc2 * 100)
    history["weighted_acc2"].append(w_acc2 * 100)

    mark = ""
    if w_acc2 > best_w_acc2:
        best_w_acc2 = w_acc2
        raw_state = model.module.state_dict() if isinstance(model, nn.DataParallel) else model.state_dict()
        torch.save(raw_state, ckpt_path)
        mark = " [BEST SAVED]"
    print(f"Ep {ep:02d} | Loss={avg_loss:.4f} | Val T Acc@1={t_acc1*100:.2f}% Acc@2={t_acc2*100:.2f}% | Val TR Acc@2={tr_acc2*100:.2f}% | Weighted={w_acc2*100:.2f}% ({time.time()-t0:.0f}s){mark}", flush=True)""")

code("""# Cell 5 — Grafik Kurva Training & Akurasi Validasi CTC
fig, axes = plt.subplots(1, 2, figsize=(13, 4.5))
axes[0].plot(history["epoch"], history["train_loss"], marker="o", linewidth=2, color="#d62728", label="CTC + Len Loss")
axes[0].set_title("Train Loss — v13.0 (25.3M Encoder-Only + CTC)")
axes[0].set_xlabel("Epoch"); axes[0].set_ylabel("Loss"); axes[0].grid(True, linestyle="--", alpha=0.5); axes[0].legend()

axes[1].plot(history["epoch"], history["val_t_acc1"], marker="s", linestyle="--", label="Val T Acc@1")
axes[1].plot(history["epoch"], history["val_t_acc2"], marker="o", label="Val T Acc@2")
axes[1].plot(history["epoch"], history["val_tr_acc2"], marker="^", label="Val TR Acc@2")
axes[1].plot(history["epoch"], history["weighted_acc2"], marker="D", linewidth=2.5, color="#2ca02c", label="Weighted Acc@2")
best_ep = history["epoch"][int(np.argmax(history["weighted_acc2"]))]
axes[1].axvline(best_ep, color="gray", linestyle=":", label=f"Best Ep {best_ep} ({max(history['weighted_acc2']):.2f}%)")
axes[1].set_title("Akurasi Validasi (%) — CTC Beam=8")
axes[1].set_xlabel("Epoch"); axes[1].set_ylabel("Accuracy (%)"); axes[1].grid(True, linestyle="--", alpha=0.5); axes[1].legend()

plt.tight_layout()
plt.savefig(os.path.join(OUT_DIR, "training_curve_v13_ctc.png"), dpi=150)
plt.show()""")

code("""# Cell 6 — Inferensi Test (TTA N=5 + CTC Prefix Beam Search) & Export submission_v13_0_ctc.csv
base_model.load_state_dict(torch.load(ckpt_path, map_location=DEVICE))
model.eval()

sup_map = {tid: list(zip(g["input"], g["output"])) for tid, g in test_df[test_df["role"] == "support"].groupby("task_id")}
for tid in test_df["task_id"].unique():
    if tid not in sup_map and tid in task_groups:
        sup_map[tid] = task_groups[tid]

queries = test_df[test_df["role"] == "query"].reset_index(drop=True)
row_ids = queries["row_id"].astype(str).tolist()
base_items = [(sup_map[r["task_id"]], r["input"]) for _, r in queries.iterrows()]

N_TTA = 5
acc_probs = np.zeros((len(base_items), MAX_CTC_SLOTS, CTC_VOCAB_SIZE), dtype=np.float32)

for r in range(N_TTA):
    rng_tta = random.Random(SEED + r)
    perm_items = []
    for sup, q in base_items:
        s_r = list(sup)
        if r > 0:
            rng_tta.shuffle(s_r)
        perm_items.append((s_r, q))
    lp_r = predict_ctc_log_probs(model, perm_items, batch_size=BATCH_SIZE)
    acc_probs += np.exp(lp_r) / N_TTA
    print(f"[TTA {r+1}/{N_TTA}] selesai.", flush=True)

avg_lps = np.log(np.clip(acc_probs, 1e-9, 1.0))
preds_1, preds_2 = [], []
for lp, (_, q_in) in zip(avg_lps, base_items):
    p1, p2 = ctc_prefix_beam_search(lp, beam_width=8, fallback=q_in.strip().split(" ")[-1])
    preds_1.append(p1); preds_2.append(p2)

sub_out = sub_df[["row_id"]].merge(pd.DataFrame({"row_id": row_ids, "pred_1": preds_1, "pred_2": preds_2}), on="row_id", how="left")
assert len(sub_out) == 4700 and sub_out.isna().sum().sum() == 0

out_csv = os.path.join(OUT_DIR, "submission_v13_0_ctc.csv")
sub_out.to_csv(out_csv, index=False)
np.save(os.path.join(OUT_DIR, "probs_v13_0_ctc_test.npy"), acc_probs)
print(f"[OK] Tersimpan: {out_csv} ({len(sub_out)} baris) & probs_v13_0_ctc_test.npy", flush=True)""")

nb = {"cells": cells, "metadata": {"kernelspec": {"display_name": "Python 3", "language": "python", "name": "python3"}, "language_info": {"name": "python", "version": "3.10.0"}}, "nbformat": 4, "nbformat_minor": 4}
out_nb = r"d:\Telkom University\Semester 3\Hafizh\Arkividia\Task-3-Datavidia-11.0\v13.0\Task3_v13_0_EncoderOnly_CTC.ipynb"
with open(out_nb, "w", encoding="utf-8") as f:
    json.dump(nb, f, indent=2, ensure_ascii=False)
for c in nb["cells"]:
    if c["cell_type"] == "code":
        ast.parse("".join(c["source"]))
print("[PASS] v13.0 CTC notebook created & syntax-checked:", out_nb)
