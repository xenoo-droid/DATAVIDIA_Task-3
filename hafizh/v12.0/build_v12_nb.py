import ast
import json
import os

os.makedirs(r"d:\Telkom University\Semester 3\Hafizh\Arkividia\Task-3-Datavidia-11.0\v12.0", exist_ok=True)
cells = []

def md(s):
    cells.append({"cell_type": "markdown", "metadata": {}, "source": [l + "\n" for l in s.strip().split("\n")]})

def code(s):
    cells.append({"cell_type": "code", "execution_count": None, "metadata": {}, "outputs": [], "source": [l + "\n" for l in s.strip().split("\n")]})

md("""# Task 3 Datavidia 11.0 — v12.0: Resume Training 25.32M + 3-Pass Mask-Predict (100% Patuh FAQ)

Melanjutkan training dari checkpoint terbaik `best_encoder_v11_5.pt` (`44,20%` Val):
- **2× GPU T4 (`nn.DataParallel`) + Pre-Encoded Numpy Arrays** (`1.888` step/epoch).
- **Resume 8 Epoch (`LR = 2.5e-4 → 1e-5`)** dengan `REVEAL_PROB = 0.60`.
- **3-Pass Mask-Predict Inference** (Pass 1 kunci `P>=0.85` → Pass 2 kunci `P>=0.65` → Pass 3 final) + **Support-Order TTA (`N=5`)**.""")

code("""# Cell 1 — Konfigurasi, Multi-GPU & Auto-Detect Path
import os, sys, glob, json, math, time, random, warnings
warnings.filterwarnings("ignore")

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import Dataset, DataLoader

SEED = 123  # Seed baru agar variasi episode & urutan support berbeda dari v11.5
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
        "../v11.5",
        "../v11.0",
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
CKPT_V115 = find_file("best_encoder_v11_5.pt")
PROBS_110 = find_file("probs_v11_0_test.npy")
PROBS_115 = find_file("probs_v11_5_test.npy")

assert TRAIN_CSV and TEST_CSV and SUB_CSV, f"Dataset tidak ditemukan: {TRAIN_CSV}, {TEST_CSV}, {SUB_CSV}"
assert CKPT_V115, "Checkpoint best_encoder_v11_5.pt tidak ditemukan! Upload/attach dulu ke Input Kaggle."

OUT_DIR = "/kaggle/working" if os.path.exists("/kaggle/working") else "."
DEVICE  = "cuda" if torch.cuda.is_available() else "cpu"
N_GPUS  = torch.cuda.device_count() if DEVICE == "cuda" else 0
USE_AMP = (DEVICE == "cuda")

MAX_ANS_SLOTS = 24
MAX_SEQ_LEN   = 1280
D_MODEL       = 448
N_LAYERS      = 10
N_HEADS       = 8
D_FF          = 1280
BATCH_SIZE    = 64 if N_GPUS >= 2 else 32
EPISODES_PER_MACHINE = 4
EPOCHS        = 8
LR            = 2.5e-4
WEIGHT_DECAY  = 0.05
REVEAL_PROB   = 0.60
NUM_WORKERS   = 0
LOG_EVERY     = 300

train_df = pd.read_csv(TRAIN_CSV)
test_df  = pd.read_csv(TEST_CSV)
sub_df   = pd.read_csv(SUB_CSV)
print(f"DEVICE={DEVICE} (GPUs={N_GPUS}) | BATCH={BATCH_SIZE} | CKPT={CKPT_V115}", flush=True)""")

code("""# Cell 2 — Pre-Encoded Tokenizer & Mask-Predict Dataset (Patuh FAQ #3, #13)
SPECIAL_TOKENS = ["<PAD>", "<CLS>", "<SUP>", "<Q>", "<ANS>", "<LEN>", "|", ">", "<SLOT>"]
CHARS = list("abcdefghijklmnopqrstuvwxyz ")
VOCAB = SPECIAL_TOKENS + CHARS
STOI = {s: i for i, s in enumerate(VOCAB)}

PAD_ID  = STOI["<PAD>"]
CLS_ID  = STOI["<CLS>"]
SUP_ID  = STOI["<SUP>"]
Q_ID    = STOI["<Q>"]
ANS_ID  = STOI["<ANS>"]
LEN_ID  = STOI["<LEN>"]
SEP_ID  = STOI["|"]
ARR_ID  = STOI[">"]
SLOT_ID = STOI["<SLOT>"]
VOCAB_SIZE = len(VOCAB)

ANS_LETTERS = list("abcdefghijklmnopqrstuvwxyz")
ANS_STOI = {c: i for i, c in enumerate(ANS_LETTERS)}
ANS_TO_TOK = [STOI[c] for c in ANS_LETTERS]
ANS_END_ID = 26
ANS_VOCAB_SIZE = 27

MAX_WORD_IDX = 64
MAX_CHAR_POS = 32

SLOT_TOKS  = np.array([ANS_ID, LEN_ID] + [SLOT_ID] * MAX_ANS_SLOTS, dtype=np.int64)
SLOT_WIDX  = np.zeros(2 + MAX_ANS_SLOTS, dtype=np.int64)
SLOT_CPOS  = np.array([0, 0] + [min(i + 1, MAX_CHAR_POS - 1) for i in range(MAX_ANS_SLOTS)], dtype=np.int64)
SLOT_ROLES = np.array([0, 0] + [4] * MAX_ANS_SLOTS, dtype=np.int64)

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

def encode_target_slots(target_word):
    tgt = np.full(MAX_ANS_SLOTS, -100, dtype=np.int64)
    w = target_word.strip()[:MAX_ANS_SLOTS - 1]
    for i, ch in enumerate(w):
        tgt[i] = ANS_STOI[ch]
    tgt[len(w)] = ANS_END_ID
    return tgt, len(w)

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
            return toks, w_idx, c_pos, roles, len(toks) - MAX_ANS_SLOTS
        sup = sup[1:]

def build_encoder_input(support_pairs, query_input, max_len=MAX_SEQ_LEN):
    sup_arr = [encode_sentence_pair_np(i, o) for i, o in support_pairs]
    qt, qw, qc, qr, _ = encode_sentence_pair_np(query_input, None)
    return assemble_from_pretok(sup_arr, qt, qw, qc, qr, max_len=max_len)

# Wajib gunakan split seed=42 yang SAMA dengan v11.5 agar tidak ada kebocoran ke Val!
all_tr_tasks = train_df["task_id"].unique()
rng_split = np.random.RandomState(42)
perm_tasks = rng_split.permutation(all_tr_tasks)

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
        tgts = [encode_target_slots(ow) for ow in out_words]
        enc_rows.append((sup_t, (qt, qw, qc, qr, p_ends), tgts))
    task_groups_pre[tid] = enc_rows
print(f"[OK] Pre-encode selesai dalam {time.time() - t_enc:.1f}s", flush=True)

class FastMaskPredictDataset(Dataset):
    def __init__(self, tasks, episodes_per_machine=EPISODES_PER_MACHINE, is_train=True):
        self.tasks = list(tasks)
        self.ep_per_m = episodes_per_machine
        self.is_train = is_train

    def __len__(self):
        return len(self.tasks) * self.ep_per_m

    def __getitem__(self, idx):
        tid = self.tasks[idx % len(self.tasks)]
        rows = task_groups_pre[tid]
        q_idx = random.randrange(len(rows))
        _, (qt, qw, qc, qr, p_ends), tgts = rows[q_idx]

        L_idx = random.randrange(len(p_ends))
        end_pos = p_ends[L_idx]
        tgt_orig, word_len = tgts[L_idx]
        tgt = tgt_orig.copy()

        others = [rows[i][0] for i in range(len(rows)) if i != q_idx]
        k_sup = random.choice([6, 6, 6, 8, 10, 12])
        sup = random.sample(others, min(k_sup, len(others)))

        toks, w_idx, c_pos, roles, ans_start = assemble_from_pretok(
            sup, qt[:end_pos], qw[:end_pos], qc[:end_pos], qr[:end_pos]
        )

        if self.is_train and word_len > 1 and random.random() < REVEAL_PROB:
            n_reveal = random.randint(1, max(1, int(0.75 * word_len)))
            for p in random.sample(range(word_len), n_reveal):
                toks[ans_start + p] = ANS_TO_TOK[tgt[p]]
                tgt[p] = -100

        return toks, w_idx, c_pos, roles, ans_start, tgt, word_len

def collate_encoder(batch):
    max_l = max(len(b[0]) for b in batch)
    max_l = ((max_l + 7) // 8) * 8
    B = len(batch)
    toks_b  = torch.full((B, max_l), PAD_ID, dtype=torch.long)
    w_b     = torch.zeros((B, max_l), dtype=torch.long)
    c_b     = torch.zeros((B, max_l), dtype=torch.long)
    r_b     = torch.zeros((B, max_l), dtype=torch.long)
    pad_m   = torch.zeros((B, max_l), dtype=torch.bool)
    ans_pos = torch.zeros(B, dtype=torch.long)
    tgt_b   = torch.full((B, MAX_ANS_SLOTS), -100, dtype=torch.long)
    len_b   = torch.zeros(B, dtype=torch.long)

    for i, (tk, wi, cp, rl, a0, tg, wl) in enumerate(batch):
        n = len(tk)
        toks_b[i, :n] = torch.from_numpy(tk)
        w_b[i, :n]    = torch.from_numpy(wi)
        c_b[i, :n]    = torch.from_numpy(cp)
        r_b[i, :n]    = torch.from_numpy(rl)
        pad_m[i, :n]  = True
        ans_pos[i]    = a0
        tgt_b[i]      = torch.from_numpy(tg)
        len_b[i]      = wl
    return toks_b, w_b, c_b, r_b, pad_m, ans_pos, tgt_b, len_b

train_ds = FastMaskPredictDataset(train_tasks, episodes_per_machine=EPISODES_PER_MACHINE, is_train=True)
train_loader = DataLoader(train_ds, batch_size=BATCH_SIZE, shuffle=True, num_workers=NUM_WORKERS, collate_fn=collate_encoder, pin_memory=True)
print(f"Train steps/ep={len(train_loader)} | Val T={len(val_t_tasks)} | Val TR={len(val_tr_tasks)}", flush=True)""")

code("""# Cell 3 — Muat Checkpoint v11.5 (25.32M Params, Multi-GPU)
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

class EncoderOnlyCipherNet(nn.Module):
    def __init__(self, d_model=D_MODEL, n_layers=N_LAYERS, n_heads=N_HEADS, d_ff=D_FF):
        super().__init__()
        self.tok_emb  = nn.Embedding(VOCAB_SIZE, d_model)
        self.word_emb = nn.Embedding(MAX_WORD_IDX, d_model)
        self.cpos_emb = nn.Embedding(MAX_CHAR_POS, d_model)
        self.role_emb = nn.Embedding(5, d_model)
        self.layers   = nn.ModuleList([BiEncoderBlock(d_model, n_heads, d_ff) for _ in range(n_layers)])
        self.norm     = RMSNorm(d_model)
        self.ans_head = nn.Linear(d_model, ANS_VOCAB_SIZE, bias=False)
        self.len_head = nn.Linear(d_model, MAX_ANS_SLOTS, bias=False)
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
        slot_offsets = torch.arange(MAX_ANS_SLOTS, device=toks.device)[None, :] + ans_pos[:, None]
        batch_idx = torch.arange(B, device=toks.device)[:, None]
        ans_h = x[batch_idx, slot_offsets]
        len_h = x[torch.arange(B, device=toks.device), ans_pos - 1]
        return self.ans_head(ans_h), self.len_head(len_h)

base_model = EncoderOnlyCipherNet().to(DEVICE)
base_model.load_state_dict(torch.load(CKPT_V115, map_location=DEVICE))
n_params = sum(p.numel() for p in base_model.parameters())
model = nn.DataParallel(base_model) if N_GPUS > 1 else base_model
print(f"[OK] Loaded v11.5 checkpoint ({n_params:,} params) | DataParallel={N_GPUS > 1}", flush=True)""")

code("""# Cell 4 — 3-Pass Mask-Predict Inference & Resume Training Loop (8 Epochs)
ANS_TO_TOK_TENSOR = torch.tensor(ANS_TO_TOK, dtype=torch.long)

def decode_top2_from_slot_probs(probs_24x27, len_probs_24=None, fallback="a"):
    order = np.argsort(-probs_24x27, axis=-1)
    best_ids = order[:, 0].copy()
    sec_ids  = order[:, 1].copy()

    def ids_to_word(seq_ids):
        chars = []
        for idx in seq_ids:
            if idx == ANS_END_ID:
                break
            chars.append(ANS_LETTERS[idx])
        return "".join(chars)

    pred_1 = ids_to_word(best_ids)
    if not pred_1:
        best_ids[0] = int(np.argmax(probs_24x27[0, :26]))
        pred_1 = ids_to_word(best_ids) or fallback

    log_p = np.log(np.clip(probs_24x27, 1e-9, 1.0))
    end_pos = int(np.where(best_ids == ANS_END_ID)[0][0]) if (best_ids == ANS_END_ID).any() else MAX_ANS_SLOTS
    candidates = []
    for pos in range(min(end_pos + 1, MAX_ANS_SLOTS)):
        alt_id = int(sec_ids[pos])
        delta = float(log_p[pos, alt_id] - log_p[pos, best_ids[pos]])
        cand_ids = best_ids.copy()
        cand_ids[pos] = alt_id
        w2 = ids_to_word(cand_ids)
        if w2 and w2 != pred_1:
            bonus = 0.0
            if len_probs_24 is not None and len(w2) < MAX_ANS_SLOTS:
                bonus = 0.25 * float(np.log(max(len_probs_24[len(w2)], 1e-9)))
            candidates.append((delta + bonus, w2))

    if len_probs_24 is not None:
        top_len = int(np.argmax(len_probs_24[1:]) + 1)
        if top_len != len(pred_1) and 1 <= top_len < MAX_ANS_SLOTS:
            w_len = "".join(ANS_LETTERS[int(np.argmax(probs_24x27[k, :26]))] for k in range(top_len))
            if w_len and w_len != pred_1:
                candidates.append((-0.5, w_len))

    candidates.sort(key=lambda x: -x[0])
    pred_2 = candidates[0][1] if candidates else pred_1
    return pred_1, pred_2

@torch.no_grad()
def predict_batch_probs_3pass(model, items, batch_size=BATCH_SIZE, lock_thrs=(0.85, 0.65)):
    model.eval()
    all_probs, all_lens = [], []
    ans_tok_dev = ANS_TO_TOK_TENSOR.to(DEVICE)

    for i in range(0, len(items), batch_size):
        chunk = items[i:i + batch_size]
        enc = [build_encoder_input(sup, q) + (np.zeros(MAX_ANS_SLOTS, dtype=np.int64), 0) for sup, q in chunk]
        toks_b, w_b, c_b, r_b, pad_m, ans_pos, _, _ = collate_encoder(enc)
        toks_b, w_b, c_b, r_b = toks_b.to(DEVICE), w_b.to(DEVICE), c_b.to(DEVICE), r_b.to(DEVICE)
        pad_m, ans_pos = pad_m.to(DEVICE), ans_pos.to(DEVICE)

        cur_toks = toks_b.clone()
        for thr in lock_thrs:
            with torch.amp.autocast("cuda", enabled=USE_AMP):
                logits_p, _ = model(cur_toks, w_b, c_b, r_b, pad_m, ans_pos)
            probs_p = F.softmax(logits_p.float(), dim=-1)
            best_val, best_idx = probs_p[:, :, :26].max(dim=-1)
            end_prob = probs_p[:, :, ANS_END_ID]
            lock_mask = (best_val >= thr) & (best_val > end_prob)
            for b in range(cur_toks.shape[0]):
                a0 = int(ans_pos[b].item())
                for s in range(MAX_ANS_SLOTS):
                    if lock_mask[b, s]:
                        cur_toks[b, a0 + s] = ans_tok_dev[best_idx[b, s]]

        # Pass 3 (final)
        with torch.amp.autocast("cuda", enabled=USE_AMP):
            logits_f, len_logits_f = model(cur_toks, w_b, c_b, r_b, pad_m, ans_pos)
        all_probs.append(F.softmax(logits_f.float(), dim=-1).cpu().numpy())
        all_lens.append(F.softmax(len_logits_f.float(), dim=-1).cpu().numpy())

    return np.concatenate(all_probs, axis=0), np.concatenate(all_lens, axis=0)

def eval_regime(model, tasks, n_sup, max_eval=150):
    sub_tasks = list(tasks)[:max_eval]
    items, truths = [], []
    for tid in sub_tasks:
        rows = task_groups[tid]
        items.append((rows[:n_sup], rows[-1][0]))
        truths.append(rows[-1][1].strip().split(" ")[-1])
    probs, lprobs = predict_batch_probs_3pass(model, items, batch_size=BATCH_SIZE)
    acc1 = acc2 = 0
    for pr, lp, (_, q_in), gt in zip(probs, lprobs, items, truths):
        p1, p2 = decode_top2_from_slot_probs(pr, lp, fallback=q_in.strip().split(" ")[-1])
        acc1 += int(p1 == gt)
        acc2 += int(gt in (p1, p2))
    return acc1 / len(sub_tasks), acc2 / len(sub_tasks)

# Cek baseline awal Ep 0 (dengan 3-Pass Mask-Predict)
t_acc1_0, t_acc2_0 = eval_regime(model, val_t_tasks, n_sup=6, max_eval=150)
_, tr_acc2_0       = eval_regime(model, val_tr_tasks, n_sup=12, max_eval=100)
best_w_acc2        = 0.90 * t_acc2_0 + 0.10 * tr_acc2_0
ckpt_path          = os.path.join(OUT_DIR, "best_encoder_v12_0.pt")
torch.save(base_model.state_dict(), ckpt_path)
print(f"Ep 00 (Baseline 3-Pass) | Val T Acc@1={t_acc1_0*100:.2f}% Acc@2={t_acc2_0*100:.2f}% | Val TR Acc@2={tr_acc2_0*100:.2f}% | Weighted={best_w_acc2*100:.2f}%", flush=True)

optimizer = torch.optim.AdamW(model.parameters(), lr=LR, weight_decay=WEIGHT_DECAY)
total_steps = EPOCHS * len(train_loader)
scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=total_steps, eta_min=1e-5)
scaler = torch.amp.GradScaler("cuda", enabled=USE_AMP)

history = {"epoch": [], "train_loss": [], "val_t_acc1": [], "val_t_acc2": [], "val_tr_acc2": [], "weighted_acc2": []}

for ep in range(1, EPOCHS + 1):
    t0 = time.time()
    model.train()
    total_loss = 0.0
    for step_idx, (toks_b, w_b, c_b, r_b, pad_m, ans_pos, tgt_b, len_b) in enumerate(train_loader, 1):
        toks_b, w_b, c_b, r_b = toks_b.to(DEVICE, non_blocking=True), w_b.to(DEVICE, non_blocking=True), c_b.to(DEVICE, non_blocking=True), r_b.to(DEVICE, non_blocking=True)
        pad_m, ans_pos, tgt_b, len_b = pad_m.to(DEVICE, non_blocking=True), ans_pos.to(DEVICE, non_blocking=True), tgt_b.to(DEVICE, non_blocking=True), len_b.to(DEVICE, non_blocking=True)

        optimizer.zero_grad(set_to_none=True)
        with torch.amp.autocast("cuda", enabled=USE_AMP):
            slot_logits, len_logits = model(toks_b, w_b, c_b, r_b, pad_m, ans_pos)
            loss_slot = F.cross_entropy(slot_logits.float().reshape(-1, ANS_VOCAB_SIZE), tgt_b.reshape(-1), ignore_index=-100)
            loss_len  = F.cross_entropy(len_logits.float(), len_b)
            loss = loss_slot + 0.30 * loss_len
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

code("""# Cell 5 — Grafik Kurva Resume Training
fig, axes = plt.subplots(1, 2, figsize=(13, 4.5))
axes[0].plot(history["epoch"], history["train_loss"], marker="o", linewidth=2, color="#d62728", label="Train Loss")
axes[0].set_title("Resume Train Loss — v12.0 (25.32M, 2x GPU)")
axes[0].set_xlabel("Epoch"); axes[0].set_ylabel("Loss"); axes[0].grid(True, linestyle="--", alpha=0.5); axes[0].legend()

axes[1].plot(history["epoch"], history["val_t_acc1"], marker="s", linestyle="--", label="Val T Acc@1")
axes[1].plot(history["epoch"], history["val_t_acc2"], marker="o", label="Val T Acc@2")
axes[1].plot(history["epoch"], history["val_tr_acc2"], marker="^", label="Val TR Acc@2")
axes[1].plot(history["epoch"], history["weighted_acc2"], marker="D", linewidth=2.5, color="#2ca02c", label="Weighted Acc@2")
best_ep = history["epoch"][int(np.argmax(history["weighted_acc2"]))]
axes[1].axvline(best_ep, color="gray", linestyle=":", label=f"Best Ep {best_ep} ({max(history['weighted_acc2']):.2f}%)")
axes[1].set_title("Akurasi Validasi (%) — Resume v12.0")
axes[1].set_xlabel("Epoch"); axes[1].set_ylabel("Accuracy (%)"); axes[1].grid(True, linestyle="--", alpha=0.5); axes[1].legend()

plt.tight_layout()
plt.savefig(os.path.join(OUT_DIR, "training_curve_v12_0.png"), dpi=150)
plt.show()""")

code("""# Cell 6 — Inferensi Test (3-Pass + TTA N=5) & Export submission_v12_0.csv (+ Auto-Ensemble jika tersedia)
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
acc_probs = np.zeros((len(base_items), MAX_ANS_SLOTS, ANS_VOCAB_SIZE), dtype=np.float32)
acc_lens  = np.zeros((len(base_items), MAX_ANS_SLOTS), dtype=np.float32)

for r in range(N_TTA):
    rng_tta = random.Random(SEED + r)
    perm_items = []
    for sup, q in base_items:
        s_r = list(sup)
        if r > 0:
            rng_tta.shuffle(s_r)
        perm_items.append((s_r, q))
    p_r, l_r = predict_batch_probs_3pass(model, perm_items, batch_size=BATCH_SIZE)
    acc_probs += p_r / N_TTA
    acc_lens  += l_r / N_TTA
    print(f"[TTA {r+1}/{N_TTA}] selesai.", flush=True)

preds_1, preds_2 = [], []
for pr, lp, (_, q_in) in zip(acc_probs, acc_lens, base_items):
    p1, p2 = decode_top2_from_slot_probs(pr, lp, fallback=q_in.strip().split(" ")[-1])
    preds_1.append(p1)
    preds_2.append(p2)

sub_out = pd.DataFrame({"row_id": row_ids, "pred_1": preds_1, "pred_2": preds_2})
sub_out = sub_df[["row_id"]].merge(sub_out, on="row_id", how="left")
assert len(sub_out) == 4700 and sub_out.isna().sum().sum() == 0

out_csv = os.path.join(OUT_DIR, "submission_v12_0.csv")
sub_out.to_csv(out_csv, index=False)
np.save(os.path.join(OUT_DIR, "probs_v12_0_test.npy"), acc_probs)
print(f"[OK] Tersimpan: {out_csv} & probs_v12_0_test.npy", flush=True)

# Auto-ensemble sesama 25.32M (v11.5 + v12.0) jika probs_v11_5_test.npy tersedia
if PROBS_115:
    p115 = np.load(PROBS_115)
    p_ens = 0.35 * p115 + 0.65 * acc_probs
    e1, e2 = [], []
    for pr, (_, q_in) in zip(p_ens, base_items):
        a, b = decode_top2_from_slot_probs(pr, fallback=q_in.strip().split(" ")[-1])
        e1.append(a); e2.append(b)
    sub_ens = sub_df[["row_id"]].merge(pd.DataFrame({"row_id": row_ids, "pred_1": e1, "pred_2": e2}), on="row_id", how="left")
    ens_csv = os.path.join(OUT_DIR, "submission_ensemble_v12.csv")
    sub_ens.to_csv(ens_csv, index=False)
    print(f"[OK] Auto-Ensemble 25.32M (0.35*v11.5 + 0.65*v12.0) tersimpan: {ens_csv}", flush=True)""")

nb = {"cells": cells, "metadata": {"kernelspec": {"display_name": "Python 3", "language": "python", "name": "python3"}, "language_info": {"name": "python", "version": "3.10.0"}}, "nbformat": 4, "nbformat_minor": 4}
out_nb = r"d:\Telkom University\Semester 3\Hafizh\Arkividia\Task-3-Datavidia-11.0\v12.0\Task3_v12_0_Resume_25M.ipynb"
with open(out_nb, "w", encoding="utf-8") as f:
    json.dump(nb, f, indent=2, ensure_ascii=False)
for c in nb["cells"]:
    if c["cell_type"] == "code":
        ast.parse("".join(c["source"]))
print("[PASS] v12.0 notebook created & syntax-checked:", out_nb)
