"""enc_model.py - kode bersama NB3 dan NB4 (Arkavidia Task3, Mesin Sandi), pendekatan ENCODER-ONLY.

Langkah 1 : kosakata, encode_episode (format + fitur sejajar), generator episode, pack_batch, Acc@2, cek submission.
Langkah 2a: multi-query (M query tertutup per urutan), kepala CTC dengan frame per huruf input,
            fitur sejajar monoton (align_monotone -> al_x, al_r, al_pos, al_back).
Langkah 2b: model encoder DUA ARAH (CipherEncoder, attention tanpa mask kausal), enc_loss (CTC / slot + Δ),
            EMA, decode top-2 (ctc: greedy, beam, flip; slot: a, b, c), predict_batch, score_word.
Langkah 3 : perbaikan kepatuhan: LEN_W ctc = 0 (kepala Δ CTC mati, aturan 9); pengisi jawaban kosong = huruf a-z
            berprobabilitas tertinggi dari model (model_letters, aturan 8), bukan salinan kata input; greedy_raw.

Urutan token satu episode (satu karakter = satu token):
    [CLS] sup1 | ... | supK  [Q] qA_kata1 ␣ qA_kata2 ... [ANS] [LEN] blok1 [LEN] blok2 ...  [Q] qB ... [ANS] ...
    sup = x1 > y1 ␣ x2 > y2 ...   (kata input, panah, kata output)
    blok ctc  = untuk tiap huruf input j: R_FRAMES token FRAME (sub-indeks 0..R-1), lalu E_FRAMES frame akhir
                -> R*n + E token (n = panjang kata input)
    blok slot = MAX_SLOTS token SLOT (Desain v1, Langkah 1)
Perilaku Langkah 1 = encode_episode(sup, query_str, output_str, head='slot').

Fitur per token (semua bilangan bulat >= 0; 0 = tidak berlaku untuk token itu):
  tok        id token (kosakata di bawah)
  role       R_PAD/R_CLS/R_SEP/R_SUP_IN/R_SUP_OUT/R_QUERY/R_LEN/R_SLOT/R_FRAME
  word_idx   urutan kata dalam kalimat (1..). Spasi, '|', CLS, Q, ANS = 0
  pos_front  posisi huruf dari depan dalam katanya (1-based). Slot ke-k: k+1. Frame ke-t dalam blok: t+1.
             Token [LEN]: panjang input kata itu.
  pos_back   posisi huruf dari belakang (1-based). Slot/frame: 0
  pair_xf, pair_xb, pair_shift, pair_dlen, slot_x, slot_back : seperti Langkah 1 (lihat Desain v1 plan.md)
  --- baru Langkah 2a (tabel embedding dipakai BERSAMA support dan query) ---
  al_x       huruf input sumber (1..26), AL_NONE=27 = tidak ada sumber
             huruf output support: x[j] dari align_monotone; frame: huruf input j (frame akhir: NONE);
             slot ke-k: x[k] bila k<n, selain itu NONE
  al_r       sub-indeks: support = r dari align_monotone (clip 0..AL_R_SIZE-1);
             frame = 0..R-1, frame akhir R..R+E-1 (2,3); slot = 0
  al_pos     posisi sumber dari depan (1-based): support j+1; frame j+1 (frame akhir n+1); slot k+1
  al_back    posisi sumber dari belakang (1-based): support n-j; frame n-j (frame akhir 0); slot max(n-k,0)
  Huruf input support dan token lain: al_* = 0.
Huruf pada fitur: a=1 .. z=26, FEAT_NONE=27.
Semua fitur dihitung otomatis dengan cara yang sama untuk semua data (FAQ 18), bukan label/prediksi.
align_monotone TIDAK dipakai untuk target: target CTC = huruf output apa adanya, penjajaran laten dipelajari
oleh F.ctc_loss.
"""
import os
import copy
import glob
import math
import random
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

# ---------------- Konstanta ----------------
HEAD = 'ctc'                     # 'ctc' (utama, run A) atau 'slot' (Desain v1, run B)
R_FRAMES = 2                     # frame per huruf input (CTC)
E_FRAMES = 2                     # frame tambahan di akhir kata (CTC)
M_CHOICES = (1, 1, 2, 3, 4)      # jumlah query tertutup per urutan latihan
LAST_W = 2.0                     # bobot loss kata terakhir tiap query
USE_ALIGN_FEAT = True            # fitur al_* pada huruf output support (frame/slot selalu punya al_*)

MAX_SLOTS = 22                   # slot jawaban per kata query (kata output maks 21 huruf + END)
DLEN_MIN, DLEN_MAX = -4, 12      # Δpanjang = len(output) - len(input), di-clip
N_DLEN = DLEN_MAX - DLEN_MIN + 1 # 17 kelas
N_ANS = 27                       # kelas huruf slot: a-z (0..25) + END (26)
END_CLASS = 26
N_CTC = 27                       # kelas CTC: 0 = blank, 1..26 = a..z
CTC_BLANK = 0
CTC_MAX_TGT = MAX_SLOTS - 1      # target CTC maks 21 huruf (train maks 20)
IGNORE = -100
MAX_LEN = 1024                   # batas panjang urutan
K_CHOICES = (6, 6, 6, 8, 12)     # jumlah support episode latihan
QUERY_LAST_NOT_IN_SUP = True     # kata terakhir query tidak ada di input support (meniru test & val)

# ---------------- Kosakata ----------------
LETTERS = 'abcdefghijklmnopqrstuvwxyz'
PAD, CLS, QTOK, ANS, LEN, SLOT, FRAME = '<pad>', '<cls>', '<q>', '<ans>', '<len>', '<slot>', '<frame>'
itos = [PAD] + list(LETTERS) + [' ', '>', '|', CLS, QTOK, ANS, LEN, SLOT, FRAME]
stoi = {s: i for i, s in enumerate(itos)}
VOCAB_SIZE = len(itos)           # 36 (id lama Langkah 1 tidak berubah, FRAME = 35)
PAD_ID = stoi[PAD]               # 0

# role
R_PAD, R_CLS, R_SEP, R_SUP_IN, R_SUP_OUT, R_QUERY, R_LEN, R_SLOT, R_FRAME = range(9)
N_ROLE = 9

# ukuran tabel embedding fitur (dipakai Langkah 2b)
MAX_WORDS = 16                   # word_idx 0..15 (kalimat maks 8 kata)
POS_SIZE = 32                    # pos_front / pos_back 0..31
FEAT_NONE = 27
FEAT_SIZE = 28                   # 0 = n/a, 1..26 huruf/geseran, 27 = tidak ada
DLEN_FEAT_SIZE = N_DLEN + 1      # 0 = n/a, 1..17
SLOT_BACK_OFF = MAX_SLOTS
SLOT_BACK_SIZE = 2 * MAX_SLOTS + 16
AL_NONE = 27
AL_X_SIZE = 28                   # 0 = n/a, 1..26, 27 = tidak ada sumber
AL_R_SIZE = R_FRAMES + E_FRAMES  # 4 (0..3)
AL_POS_SIZE = 32                 # al_pos / al_back 0..31

FIELDS = ['tok', 'role', 'word_idx', 'pos_front', 'pos_back',
          'pair_xf', 'pair_xb', 'pair_shift', 'pair_dlen', 'slot_x', 'slot_back',
          'al_x', 'al_r', 'al_pos', 'al_back']


def dlen_class(d):
    """Δpanjang -> kelas 0..16 (clip ke DLEN_MIN..DLEN_MAX)."""
    return min(max(d, DLEN_MIN), DLEN_MAX) - DLEN_MIN


def align_monotone(x, y):
    """Penjajaran monoton kata input x dengan kata output y (FITUR input, bukan label).
    Untuk tiap huruf y[k] -> (j, r): j = indeks huruf input sumber, r = 0 keluaran pertama, 1.. sisipan.
    1) Jangkar = LCS huruf identik; tie-break jangkar paling depan (greedy dari depan atas tabel LCS akhiran:
       ambil huruf sama bila ada, kalau tidak, lewati huruf x selama LCS tidak turun, baru huruf y).
    2) Di tiap celah antara dua jangkar: pasangkan huruf y dan x dari depan (r=0).
    3) Kelebihan huruf y menempel ke huruf x terakhir di celah (atau jangkar sebelumnya; kalau tidak ada,
       huruf pertama x) dengan r = 1, 2, ...  Kelebihan huruf x tidak punya output."""
    n, m = len(x), len(y)
    L = [[0] * (m + 1) for _ in range(n + 1)]                # L[i][k] = LCS(x[i:], y[k:])
    for i in range(n - 1, -1, -1):
        for k in range(m - 1, -1, -1):
            L[i][k] = L[i + 1][k + 1] + 1 if x[i] == y[k] else max(L[i + 1][k], L[i][k + 1])
    anchors = []
    i = k = 0
    while i < n and k < m:
        if x[i] == y[k]:
            anchors.append((i, k))
            i += 1
            k += 1
        elif L[i + 1][k] == L[i][k]:
            i += 1
        else:
            k += 1
    res = [None] * m
    n_ins = [0] * n                                          # jumlah sisipan per huruf input (r unik per j)
    prev_i, prev_k = -1, -1                                  # jangkar sebelumnya (-1 = belum ada)
    for ai, ak in anchors + [(n, m)]:                        # (n, m) = penutup celah terakhir
        xs, ys = list(range(prev_i + 1, ai)), list(range(prev_k + 1, ak))
        for t, kk in enumerate(ys):
            if t < len(xs):
                res[kk] = (xs[t], 0)
            else:
                src = xs[-1] if xs else (prev_i if prev_i >= 0 else 0)
                n_ins[src] += 1
                res[kk] = (src, n_ins[src])
        if ai < n:
            res[ak] = (ai, 0)
        prev_i, prev_k = ai, ak
    return res


def query_n_tok(text, head):
    """Jumlah token satu query: [Q] teks [ANS] + per kata ([LEN] + blok)."""
    xs = text.split(' ')
    blk = sum(R_FRAMES * len(x) + E_FRAMES for x in xs) if head == 'ctc' else len(xs) * MAX_SLOTS
    return 1 + len(text) + 1 + len(xs) + blk


def encode_episode(supports, queries, query_outputs=None, head=HEAD, max_len=MAX_LEN):
    """Ubah satu episode menjadi dict array numpy.

    supports      : daftar (input, output) kalimat contoh.
    queries       : daftar M kalimat input query (atau satu string = M=1). Semua kata tiap query punya blok jawaban.
    query_outputs : daftar sandi query (untuk target), atau None.
    head          : 'ctc' atau 'slot'.
    Jika panjang > max_len: query dibuang dari belakang dulu (sampai 1), lalu support dari belakang (sisa >= 1).

    Hasil: tiap FIELDS -> array [T]. Per kata query (semua query digabung, Nw baris):
      lens [Nw] posisi token LEN, in_len [Nw], w_q [Nw] indeks query, is_last [Nw] kata terakhir query-nya,
      ctc : frames [Nw, Fw] posisi frame (padding 0), n_frames [Nw]
      slot: slots [Nw, MAX_SLOTS]
    Target (jika query_outputs ada): tgt_dlen [Nw]; ctc: tgt_ctc [Nw, CTC_MAX_TGT] (1..26, padding 0) + tgt_ctc_len [Nw];
      slot: tgt_char [Nw, MAX_SLOTS] (-100 diabaikan).
    Juga head, n_tok, k (support terpakai), m (query terpakai), n_words (= Nw)."""
    assert head in ('ctc', 'slot'), head
    if isinstance(queries, str):
        queries = [queries]
    if isinstance(query_outputs, str):
        query_outputs = [query_outputs]
    qs = list(queries)
    qos = list(query_outputs) if query_outputs is not None else None
    sup = list(supports)
    total = 1 + sum(len(a) + len(b) + 1 for a, b in sup) + max(len(sup) - 1, 0) + sum(query_n_tok(q, head) for q in qs)
    while max_len is not None and total > max_len and len(qs) > 1:
        total -= query_n_tok(qs.pop(), head)
        if qos is not None:
            qos.pop()
    while max_len is not None and total > max_len and len(sup) > 1:
        a, b = sup.pop()
        total -= len(a) + len(b) + 2                                # kalimat + pemisah '|'

    Z4 = (0, 0, 0, 0)                                               # al_* kosong
    rows = []                                                       # satu baris = nilai FIELDS
    rows.append((stoi[CLS], R_CLS, 0, 0, 0, 0, 0, 0, 0, 0, 0) + Z4)

    # ---- support ----
    for s_i, (a, b) in enumerate(sup):
        if s_i > 0:
            rows.append((stoi['|'], R_SEP, 0, 0, 0, 0, 0, 0, 0, 0, 0) + Z4)
        xs, ys = a.split(' '), b.split(' ')
        assert len(xs) == len(ys), f'jumlah kata beda: {a!r} / {b!r}'
        for w, (x, y) in enumerate(zip(xs, ys), start=1):
            if w > 1:
                rows.append((stoi[' '], R_SEP, 0, 0, 0, 0, 0, 0, 0, 0, 0) + Z4)
            lx, ly = len(x), len(y)
            d = ly - lx
            dcl = dlen_class(d) + 1
            for k, ch in enumerate(x):
                rows.append((stoi[ch], R_SUP_IN, w, k + 1, lx - k, 0, 0, 0, dcl, 0, 0) + Z4)
            rows.append((stoi['>'], R_SEP, w, 0, 0, 0, 0, 0, 0, 0, 0) + Z4)
            al = align_monotone(x, y) if USE_ALIGN_FEAT else None
            for k, ch in enumerate(y):
                if k < lx:
                    xf = stoi[x[k]]
                    sh = (ord(ch) - ord(x[k])) % 26 + 1
                else:
                    xf, sh = FEAT_NONE, FEAT_NONE
                kb = k - d                                          # indeks sejajar belakang
                xb = stoi[x[kb]] if 0 <= kb < lx else FEAT_NONE
                if al is not None:
                    j, r = al[k]
                    a4 = (stoi[x[j]], min(r, AL_R_SIZE - 1), j + 1, lx - j)
                else:
                    a4 = Z4
                rows.append((stoi[ch], R_SUP_OUT, w, k + 1, ly - k, xf, xb, sh, dcl, 0, 0) + a4)

    # ---- query (M kali): [Q] teks [ANS] [LEN] blok [LEN] blok ... ----
    lens, in_len, w_q, is_last, frames, slots = [], [], [], [], [], []
    for qi, text in enumerate(qs):
        qx = text.split(' ')
        rows.append((stoi[QTOK], R_SEP, 0, 0, 0, 0, 0, 0, 0, 0, 0) + Z4)
        for w, x in enumerate(qx, start=1):
            if w > 1:
                rows.append((stoi[' '], R_SEP, 0, 0, 0, 0, 0, 0, 0, 0, 0) + Z4)
            for k, ch in enumerate(x):
                rows.append((stoi[ch], R_QUERY, w, k + 1, len(x) - k, 0, 0, 0, 0, 0, 0) + Z4)
        rows.append((stoi[ANS], R_SEP, 0, 0, 0, 0, 0, 0, 0, 0, 0) + Z4)

        for w, x in enumerate(qx, start=1):
            n = len(x)
            lens.append(len(rows))
            in_len.append(n)
            w_q.append(qi)
            is_last.append(w == len(qx))
            rows.append((stoi[LEN], R_LEN, w, n, 0, 0, 0, 0, 0, 0, 0) + Z4)
            if head == 'ctc':
                fp = []
                t = 0
                for j in range(n):
                    for r in range(R_FRAMES):
                        fp.append(len(rows))
                        rows.append((stoi[FRAME], R_FRAME, w, t + 1, 0, 0, 0, 0, 0, 0, 0,
                                     stoi[x[j]], r, j + 1, n - j))
                        t += 1
                for e in range(E_FRAMES):
                    fp.append(len(rows))
                    rows.append((stoi[FRAME], R_FRAME, w, t + 1, 0, 0, 0, 0, 0, 0, 0,
                                 AL_NONE, R_FRAMES + e, n + 1, 0))
                    t += 1
                frames.append(fp)
            else:
                sp = []
                for k in range(MAX_SLOTS):
                    sp.append(len(rows))
                    sx = stoi[x[k]] if k < n else FEAT_NONE
                    rows.append((stoi[SLOT], R_SLOT, w, k + 1, 0, 0, 0, 0, 0, sx, n - 1 - k + SLOT_BACK_OFF,
                                 sx, 0, k + 1, max(n - k, 0)))
                slots.append(sp)

    arr = np.array(rows, dtype=np.int16).T
    out = {f: arr[i] for i, f in enumerate(FIELDS)}
    Nw = len(lens)
    out['lens'] = np.array(lens, dtype=np.int64)
    out['in_len'] = np.array(in_len, dtype=np.int64)
    out['w_q'] = np.array(w_q, dtype=np.int64)
    out['is_last'] = np.array(is_last, dtype=bool)
    if head == 'ctc':
        Fw = max(len(f) for f in frames)
        fr = np.zeros((Nw, Fw), dtype=np.int64)
        for i, f in enumerate(frames):
            fr[i, :len(f)] = f
        out['frames'] = fr
        out['n_frames'] = np.array([len(f) for f in frames], dtype=np.int64)
    else:
        out['slots'] = np.array(slots, dtype=np.int64).reshape(Nw, MAX_SLOTS)
    out['head'] = head
    out['n_tok'] = arr.shape[1]
    out['k'] = len(sup)
    out['m'] = len(qs)
    out['n_words'] = Nw

    if qos is not None:
        qy = []
        for text, o in zip(qs, qos):
            ox = o.split(' ')
            assert len(ox) == len(text.split(' ')), f'jumlah kata query beda: {text!r} / {o!r}'
            qy += ox
        qx_all = [x for text in qs for x in text.split(' ')]
        out['tgt_dlen'] = np.array([dlen_class(len(y) - len(x)) for x, y in zip(qx_all, qy)], dtype=np.int64)
        if head == 'ctc':
            tg = np.zeros((Nw, CTC_MAX_TGT), dtype=np.int64)
            tl = np.zeros(Nw, dtype=np.int64)
            for i, y in enumerate(qy):
                yy = y[:CTC_MAX_TGT]
                tg[i, :len(yy)] = [ord(c) - 96 for c in yy]
                tl[i] = len(yy)
            out['tgt_ctc'] = tg
            out['tgt_ctc_len'] = tl
        else:
            tgt_char = np.full((Nw, MAX_SLOTS), IGNORE, dtype=np.int64)
            for i, y in enumerate(qy):
                mm = min(len(y), MAX_SLOTS)
                tgt_char[i, :mm] = [ord(c) - 97 for c in y[:mm]]
                if len(y) < MAX_SLOTS:
                    tgt_char[i, len(y)] = END_CLASS
            out['tgt_char'] = tgt_char
    return out


def decode_episode(enc):
    """Kebalikan encode_episode (untuk cek): -> (supports, queries [M teks], targets [M teks] atau None)."""
    toks = enc['tok']
    q_ats = np.where(toks == stoi[QTOK])[0]
    a_ats = np.where(toks == stoi[ANS])[0]
    sup_text = ''.join(itos[t] for t in toks[1:q_ats[0]])
    supports = []
    if sup_text:
        for s in sup_text.split('|'):
            pairs = [p.split('>') for p in s.split(' ')]
            supports.append((' '.join(p[0] for p in pairs), ' '.join(p[1] for p in pairs)))
    queries = [''.join(itos[t] for t in toks[q + 1:a]) for q, a in zip(q_ats, a_ats)]
    targets = None
    if 'tgt_dlen' in enc:
        words = []
        if enc['head'] == 'ctc':
            for row, ln in zip(enc['tgt_ctc'], enc['tgt_ctc_len']):
                words.append(''.join(LETTERS[c - 1] for c in row[:ln]))
        else:
            for row in enc['tgt_char']:
                word = ''
                for c in row:
                    if c == END_CLASS or c == IGNORE:
                        break
                    word += LETTERS[c]
                words.append(word)
        targets = [' '.join(w for w, q in zip(words, enc['w_q']) if q == qi) for qi in range(enc['m'])]
    return supports, queries, targets


# ---------------- Episode latihan ----------------
def sample_train_episode(sents, rng, k=None, m=None):
    """Satu episode latihan dari kalimat SATU mesin.
    sents: daftar (input, output). rng: random.Random. k / m: paksa jumlah support / query (None = acak).
    K support acak (urutan acak) dari K_CHOICES, M query dari M_CHOICES (M <= sisa kalimat).
    Tiap query = kalimat lain (bukan support, tidak dipakai dua kali) dipotong di batas kata acak.
    Jika QUERY_LAST_NOT_IN_SUP: hanya potongan yang kata terakhirnya tidak ada di input support; kalimat yang
    tidak punya potongan sah dilewati. Kalau tidak ada satu pun, syarat dilepas untuk 1 query.
    Mengembalikan (supports, [query_input], [query_output])."""
    n = len(sents)
    K = k if k is not None else rng.choice(K_CHOICES)
    K = min(K, n - 1)
    M = m if m is not None else rng.choice(M_CHOICES)
    M = max(1, min(M, n - K))
    order = list(range(n))
    rng.shuffle(order)
    sup = [sents[i] for i in order[:K]]
    cand = order[K:]
    vocab = set()
    if QUERY_LAST_NOT_IN_SUP:
        for a, _ in sup:
            vocab.update(a.split(' '))
    q_in, q_out = [], []
    for qi in cand:
        xs = sents[qi][0].split(' ')
        cuts = [c for c in range(1, len(xs) + 1) if xs[c - 1] not in vocab]
        if not cuts:
            continue
        c = rng.choice(cuts)
        q_in.append(' '.join(xs[:c]))
        q_out.append(' '.join(sents[qi][1].split(' ')[:c]))
        if len(q_in) == M:
            break
    if not q_in:                                  # syarat dilepas
        xs = sents[cand[0]][0].split(' ')
        c = rng.randint(1, len(xs))
        q_in.append(' '.join(xs[:c]))
        q_out.append(' '.join(sents[cand[0]][1].split(' ')[:c]))
    return sup, q_in, q_out


def pack_batch(encs, device=None):
    """Gabungkan daftar hasil encode_episode (head sama) menjadi tensor ber-padding.
    Hasil: tiap FIELDS -> LongTensor [B, T] (padding 0), attn_mask BoolTensor [B, T]
    (True = token asli; mask padding dua arah, TIDAK kausal). Per kata query (semua kata, Nw baris):
      w_b [Nw] indeks episode, w_q [Nw] indeks query dalam episode, w_len_pos [Nw] posisi token LEN,
      w_is_last [Nw] bool, w_in_len [Nw], w_weight [Nw] float (LAST_W kata terakhir, 1 lainnya)
      ctc : w_frame_pos [Nw, Fmax] (padding 0), w_n_frames [Nw]; target tgt_ctc [Nw, Lmax] (padding 0), tgt_ctc_len [Nw]
      slot: w_slot_pos [Nw, MAX_SLOTS]; target tgt_char [Nw, MAX_SLOTS]
      target Δ: tgt_dlen [Nw] (jika ada target)."""
    head = encs[0]['head']
    assert all(e['head'] == head for e in encs)
    B = len(encs)
    T = max(e['n_tok'] for e in encs)
    out = {}
    for f in FIELDS:
        a = np.zeros((B, T), dtype=np.int64)
        for i, e in enumerate(encs):
            a[i, :e['n_tok']] = e[f]
        out[f] = a
    mask = np.zeros((B, T), dtype=bool)
    for i, e in enumerate(encs):
        mask[i, :e['n_tok']] = True
    out['attn_mask'] = mask
    out['w_b'] = np.concatenate([np.full(e['n_words'], i, dtype=np.int64) for i, e in enumerate(encs)])
    out['w_q'] = np.concatenate([e['w_q'] for e in encs])
    out['w_len_pos'] = np.concatenate([e['lens'] for e in encs])
    out['w_is_last'] = np.concatenate([e['is_last'] for e in encs])
    out['w_in_len'] = np.concatenate([e['in_len'] for e in encs])
    out['w_weight'] = np.where(out['w_is_last'], LAST_W, 1.0).astype(np.float32)
    has_tgt = all('tgt_dlen' in e for e in encs)
    if head == 'ctc':
        Fm = max(e['frames'].shape[1] for e in encs)
        out['w_frame_pos'] = np.concatenate([np.pad(e['frames'], ((0, 0), (0, Fm - e['frames'].shape[1]))) for e in encs])
        out['w_n_frames'] = np.concatenate([e['n_frames'] for e in encs])
        if has_tgt:
            tl = np.concatenate([e['tgt_ctc_len'] for e in encs])
            Lm = max(int(tl.max()), 1)
            out['tgt_ctc'] = np.concatenate([e['tgt_ctc'][:, :Lm] for e in encs])
            out['tgt_ctc_len'] = tl
    else:
        out['w_slot_pos'] = np.concatenate([e['slots'] for e in encs])
        if has_tgt:
            out['tgt_char'] = np.concatenate([e['tgt_char'] for e in encs])
    if has_tgt:
        out['tgt_dlen'] = np.concatenate([e['tgt_dlen'] for e in encs])
    return {k: torch.from_numpy(v).to(device) if device is not None else torch.from_numpy(v)
            for k, v in out.items()}


# ---------------- Metrik dan cek submission (disalin dari fahmi/model.py) ----------------
def accuracy_at_2(preds, truths):
    """preds: daftar (pred_1, pred_2). truths: daftar jawaban benar.
    Benar jika salah satu prediksi sama persis dengan jawaban (spasi tepi diabaikan,
    huruf besar/kecil dibedakan). Prediksi kosong selalu salah."""
    assert len(preds) == len(truths)
    if len(truths) == 0:
        return 0.0
    hit = 0
    for (p1, p2), t in zip(preds, truths):
        t = str(t).strip()
        ok = False
        for p in (p1, p2):
            if p is None or (isinstance(p, float) and np.isnan(p)):
                continue
            p = str(p).strip()
            if p != '' and p == t:
                ok = True
        hit += ok
    return hit / len(truths)


def check_submission(df, test_df):
    """Cek format submission. Mengembalikan daftar masalah (kosong = lolos)."""
    problems = []
    cols = ['row_id', 'pred_1', 'pred_2']
    if list(df.columns) != cols:
        problems.append(f'kolom harus {cols}, ditemukan {list(df.columns)}')
        if not set(cols) <= set(df.columns):
            return problems

    query_ids = set(test_df.loc[test_df['role'] == 'query', 'row_id'])
    support_ids = set(test_df.loc[test_df['role'] == 'support', 'row_id'])
    if len(df) != len(query_ids):
        problems.append(f'jumlah baris {len(df)}, harus {len(query_ids)}')

    rid = df['row_id'].astype(str)
    n_dup = int(rid.duplicated().sum())
    if n_dup:
        problems.append(f'{n_dup} row_id ganda')
    sub_ids = set(rid)
    missing = query_ids - sub_ids
    if missing:
        problems.append(f'{len(missing)} row_id query hilang (contoh: {sorted(missing)[:3]})')
    n_sup = len(sub_ids & support_ids)
    if n_sup:
        problems.append(f'{n_sup} baris support ikut masuk')
    extra = sub_ids - query_ids - support_ids
    if extra:
        problems.append(f'{len(extra)} row_id tidak dikenal (contoh: {sorted(extra)[:3]})')

    for c in ['pred_1', 'pred_2']:
        empty = df[c].isna() | (df[c].astype(str).str.strip() == '')
        if int(empty.sum()):
            problems.append(f'{int(empty.sum())} prediksi kosong di {c}')
    return problems


# ---------------- Data: cari file, mesin, validasi ----------------
def find_file(name, roots=('/kaggle/input', '.', '..', '../..', '../../..')):
    """Cari file secara rekursif: /kaggle/input dulu, lalu folder kerja dan induknya.
    Mengembalikan path pertama (terpendek) yang ditemukan, atau None."""
    for r in roots:
        if not os.path.isdir(r):
            continue
        hits = glob.glob(os.path.join(r, '**', name), recursive=True)
        hits = [h for h in hits if '_to_delete' not in h]
        if hits:
            return sorted(hits, key=len)[0]
    return None


def prepare_machines(df, task_ids=None):
    """df train -> {task_id: [(input, output), ...]} (urut row_id)."""
    sub = df if task_ids is None else df[df['task_id'].isin(set(task_ids))]
    sub = sub.sort_values('row_id')
    return {t: list(zip(g['input'], g['output'])) for t, g in sub.groupby('task_id', sort=True)}


def val_items(val_eps):
    """Episode val (val_T.pkl / val_TR.pkl: dict task_id, supports, queries) -> daftar item
    (task_id, supports, query_input, query_output), satu item per query."""
    items = []
    for e in val_eps:
        for qi, qo in e['queries']:
            items.append((e['task_id'], list(e['supports']), qi, qo))
    return items


# =====================================================================================================
# Langkah 2b - Model encoder DUA ARAH, loss, EMA, decode
# =====================================================================================================
LEN_W = {'ctc': 0.0, 'slot': 0.3}      # bobot loss Δpanjang per head. ctc = 0: DIMATIKAN (plan aturan 9, FAQ 16)
USE_EMA = True
EMA_DECAY = 0.999
USE_DATAPARALLEL = torch.cuda.device_count() > 1   # Kaggle T4 x2 -> True
BEAM_WIDTH = 8                         # lebar prefix beam search CTC
BEAM_PRUNE = 8                         # kelas per frame yang dicoba beam (top-k per frame; 27 = tanpa pangkas)
TOPK_WORDS = 8                         # kata kandidat per query dari predict_batch
SLOT_TOP_D = 3                         # cara c slot: jumlah Δ teratas yang dicoba

EMB_SIZES = {'tok': VOCAB_SIZE, 'role': N_ROLE, 'word_idx': MAX_WORDS, 'pos_front': POS_SIZE, 'pos_back': POS_SIZE,
             'pair_xf': FEAT_SIZE, 'pair_xb': FEAT_SIZE, 'pair_shift': FEAT_SIZE, 'pair_dlen': DLEN_FEAT_SIZE,
             'slot_x': FEAT_SIZE, 'slot_back': SLOT_BACK_SIZE,
             'al_x': AL_X_SIZE, 'al_r': AL_R_SIZE, 'al_pos': AL_POS_SIZE, 'al_back': AL_POS_SIZE}


# ---------------- Blok transformer (disalin dari fahmi/model.py, attention diubah jadi DUA ARAH) ----------------
class RMSNorm(nn.Module):
    """RMSNorm ditulis manual (nn.RMSNorm baru ada di torch 2.4; aman untuk versi torch Kaggle). Dihitung float32."""

    def __init__(self, d, eps=1e-6):
        super().__init__()
        self.eps = eps
        self.weight = nn.Parameter(torch.ones(d))

    def forward(self, x):
        xf = x.float()
        return (xf * torch.rsqrt(xf.pow(2).mean(-1, keepdim=True) + self.eps)).to(x.dtype) * self.weight


def rope_cos_sin(T, head_dim, base=10000.0, device=None):
    """Tabel cos/sin RoPE untuk posisi 0..T-1. Bentuk (T, head_dim/2), float32."""
    inv_freq = 1.0 / (base ** (torch.arange(0, head_dim, 2, device=device, dtype=torch.float32) / head_dim))
    ang = torch.outer(torch.arange(T, device=device, dtype=torch.float32), inv_freq)
    return ang.cos(), ang.sin()


def apply_rope(x, cos, sin):
    """x: (B, H, T, Dh). Putar pasangan (paruh pertama, paruh kedua) dimensi head."""
    d = x.shape[-1] // 2
    x1, x2 = x[..., :d], x[..., d:]
    cos, sin = cos.to(x.dtype), sin.to(x.dtype)
    return torch.cat([x1 * cos - x2 * sin, x1 * sin + x2 * cos], dim=-1)


class Block(nn.Module):
    """Blok pre-norm: x + Attn(RMSNorm(x)), lalu x + FFN(RMSNorm(x)).
    Attention DUA ARAH: scaled_dot_product_attention(attn_mask = mask padding, is_causal=False), tanpa mask kausal."""

    def __init__(self, d_model, n_head, d_ff, dropout=0.0, attn_dropout=0.0):
        super().__init__()
        self.n_head = n_head
        self.attn_dropout = attn_dropout
        self.norm1 = RMSNorm(d_model)
        self.qkv = nn.Linear(d_model, 3 * d_model, bias=False)
        self.proj = nn.Linear(d_model, d_model, bias=False)
        self.norm2 = RMSNorm(d_model)
        self.fc1 = nn.Linear(d_model, d_ff, bias=False)
        self.fc2 = nn.Linear(d_ff, d_model, bias=False)
        self.drop = nn.Dropout(dropout)

    def forward(self, x, cos, sin, attn_mask):
        """attn_mask: (B, 1, 1, T) bool, True = kunci boleh dilihat (token asli). Semua query melihat semua kunci asli."""
        B, T, D = x.shape
        q, k, v = self.qkv(self.norm1(x)).split(D, dim=-1)
        q = q.view(B, T, self.n_head, -1).transpose(1, 2)        # (B, H, T, Dh)
        k = k.view(B, T, self.n_head, -1).transpose(1, 2)
        v = v.view(B, T, self.n_head, -1).transpose(1, 2)
        q, k = apply_rope(q, cos, sin), apply_rope(k, cos, sin)
        a = F.scaled_dot_product_attention(q, k, v, attn_mask=attn_mask,
                                           dropout_p=self.attn_dropout if self.training else 0.0, is_causal=False)
        x = x + self.drop(self.proj(a.transpose(1, 2).reshape(B, T, D)))
        x = x + self.drop(self.fc2(F.gelu(self.fc1(self.norm2(x)))))
        return x


class CipherEncoder(nn.Module):
    """Encoder dua arah tingkat karakter.
    Embedding = jumlah embedding semua FIELDS (satu tabel per field, dipakai bersama support & query, termasuk al_*)
    -> n_layer Block (RoPE, attention dua arah + mask padding) -> RMSNorm akhir -> dua kepala linear PER TOKEN:
      head_out : ctc = 27 kelas (0 = blank, 1..26 = a..z), dibaca di token FRAME
                 slot = 27 kelas (a..z = 0..25, END = 26), dibaca di token SLOT
      head_dlen: 17 kelas Δpanjang, dibaca di token LEN
    forward(x, mask) -> (logit_out (B, T, 27), logit_dlen (B, T, 17)). Logit dihitung untuk SEMUA token supaya
    forward hanya menerima tensor berdimensi batch (aman untuk nn.DataParallel); pengambilan posisi frame/slot/LEN
    dilakukan di luar (gather_words).
    dropout = dropout embedding + residual; attn_dropout = dropout di dalam SDPA (bawaan 0: varian kernel
    ber-dropout membuat backward attention jauh lebih lambat, uji Langkah 2b)."""

    def __init__(self, head=HEAD, n_layer=10, d_model=448, n_head=8, d_ff=1280, dropout=0.1, attn_dropout=0.0,
                 max_len=2048, rope_base=10000.0, grad_ckpt=False):
        super().__init__()
        assert head in ('ctc', 'slot'), head
        assert d_model % n_head == 0 and (d_model // n_head) % 2 == 0
        self.cfg = dict(head=head, n_layer=n_layer, d_model=d_model, n_head=n_head, d_ff=d_ff, dropout=dropout,
                        attn_dropout=attn_dropout,
                        max_len=max_len, rope_base=rope_base)
        self.head = head
        self.grad_ckpt = grad_ckpt
        self.max_len = max_len
        self.emb = nn.ModuleDict({f: nn.Embedding(EMB_SIZES[f], d_model) for f in FIELDS})
        self.register_buffer('emb_max', torch.tensor([EMB_SIZES[f] - 1 for f in FIELDS]), persistent=False)
        self.emb_drop = nn.Dropout(dropout)
        self.blocks = nn.ModuleList([Block(d_model, n_head, d_ff, dropout, attn_dropout) for _ in range(n_layer)])
        self.norm_f = RMSNorm(d_model)
        self.head_out = nn.Linear(d_model, N_CTC if head == 'ctc' else N_ANS)
        self.head_dlen = nn.Linear(d_model, N_DLEN)
        cos, sin = rope_cos_sin(max_len, d_model // n_head, rope_base)
        self.register_buffer('rope_cos', cos, persistent=False)
        self.register_buffer('rope_sin', sin, persistent=False)
        # inisialisasi: normal(0, 0.02); proyeksi keluaran residual diperkecil 1/sqrt(2 n_layer); bias 0
        for name, p in self.named_parameters():
            if p.dim() == 2:
                std = 0.02 / math.sqrt(2 * n_layer) if name.endswith(('proj.weight', 'fc2.weight')) else 0.02
                nn.init.normal_(p, mean=0.0, std=std)
            elif name.endswith('.bias'):
                nn.init.zeros_(p)

    def n_params(self):
        return sum(p.numel() for p in self.parameters())

    def forward(self, x, mask):
        """x: (B, T, len(FIELDS)) long (urutan FIELDS), mask: (B, T) bool True = token asli."""
        B, T, _ = x.shape
        pad = (-T) % 8                                           # T kelipatan 8: kernel SDPA ber-mask lebih efisien
        if pad:
            x = F.pad(x, (0, 0, 0, pad))
            mask = F.pad(mask, (0, pad))
        Tp = T + pad
        assert Tp <= self.max_len, f'panjang {Tp} > max_len {self.max_len}'
        x = torch.minimum(x.clamp(min=0), self.emb_max)          # jaga indeks dalam tabel
        h = self.emb[FIELDS[0]](x[..., 0])
        for i in range(1, len(FIELDS)):
            h = h + self.emb[FIELDS[i]](x[..., i])
        h = self.emb_drop(h)
        cos, sin = self.rope_cos[:Tp], self.rope_sin[:Tp]
        am = mask[:, None, None, :]                              # (B, 1, 1, T): mask padding saja, BUKAN kausal
        for blk in self.blocks:
            if self.grad_ckpt and self.training:
                h = torch.utils.checkpoint.checkpoint(blk, h, cos, sin, am, use_reentrant=False)
            else:
                h = blk(h, cos, sin, am)
        h = self.norm_f(h)[:, :T]
        return self.head_out(h), self.head_dlen(h)


def unwrap(model):
    """Model asli di balik nn.DataParallel (untuk state_dict / EMA)."""
    return model.module if isinstance(model, nn.DataParallel) else model


def build_model(head, device, **cfg):
    """CipherEncoder ke device, dibungkus nn.DataParallel bila USE_DATAPARALLEL dan device cuda."""
    model = CipherEncoder(head=head, **cfg).to(device)
    if USE_DATAPARALLEL and str(device).startswith('cuda'):
        model = nn.DataParallel(model)
    return model


def model_inputs(batch):
    """Batch dari pack_batch -> (x (B, T, len(FIELDS)), mask (B, T))."""
    return torch.stack([batch[f] for f in FIELDS], dim=-1), batch['attn_mask']


class EMA:
    """Rata-rata eksponensial bobot (dipakai untuk evaluasi dan checkpoint).
    decay efektif = min(EMA_DECAY, (1+n)/(10+n)) supaya awal latihan EMA tidak tertinggal jauh."""

    def __init__(self, model, decay=EMA_DECAY):
        self.decay = decay
        self.n = 0
        self.shadow = copy.deepcopy(unwrap(model)).eval()
        for p in self.shadow.parameters():
            p.requires_grad_(False)

    @torch.no_grad()
    def update(self, model):
        self.n += 1
        d = min(self.decay, (1 + self.n) / (10 + self.n))
        for pe, p in zip(self.shadow.parameters(), unwrap(model).parameters()):
            pe.lerp_(p.detach(), 1.0 - d)
        for be, b in zip(self.shadow.buffers(), unwrap(model).buffers()):
            be.copy_(b)

    def state_dict(self):
        return {'n': self.n, 'decay': self.decay, 'shadow': self.shadow.state_dict()}

    def load_state_dict(self, sd):
        self.n, self.decay = sd['n'], sd['decay']
        self.shadow.load_state_dict(sd['shadow'])


def batch_by_tokens(encs, tokens_per_batch):
    """Kelompokkan episode (urutan tetap) menjadi batch: B * T_maks <= tokens_per_batch (minimal 1 episode)."""
    batches, cur, tmax = [], [], 0
    for e in encs:
        t2 = max(tmax, e['n_tok'])
        if cur and t2 * (len(cur) + 1) > tokens_per_batch:
            batches.append(cur)
            cur, t2 = [], e['n_tok']
        cur.append(e)
        tmax = t2
    if cur:
        batches.append(cur)
    return batches


# ---------------- Loss ----------------
def gather_words(out, batch, head):
    """Ambil logit per kata query (float32).
    Hasil: lg (Nw, F, 27) logit frame (ctc) atau slot (slot); dl (Nw, 17) logit Δ di token LEN.
    Untuk ctc, frame ke-t >= w_n_frames adalah padding (diabaikan oleh ctc_loss / decode)."""
    tok_logits, dlen_logits = out
    wb = batch['w_b']
    dl = dlen_logits[wb, batch['w_len_pos']].float()
    pos = batch['w_frame_pos'] if head == 'ctc' else batch['w_slot_pos']
    lg = tok_logits[wb[:, None], pos].float()
    return lg, dl


def greedy_words(lg, dl, batch, head):
    """Decode greedy semua kata di batch (tanpa fallback) -> daftar string.
    ctc : argmax per frame, gabungkan berulang, buang blank.
    slot: cara P1, L = len(input) + argmax Δ (clip 0..MAX_SLOTS-1), huruf = argmax a..z di slot 0..L-1."""
    words = []
    if head == 'ctc':
        a = lg.argmax(-1).cpu().numpy()
        nf = batch['w_n_frames'].cpu().numpy()
        for i in range(a.shape[0]):
            s, prev = [], -1
            for c in a[i, :nf[i]]:
                if c != prev and c != CTC_BLANK:
                    s.append(LETTERS[c - 1])
                prev = c
            words.append(''.join(s))
    else:
        al = lg[..., :26].argmax(-1).cpu().numpy()
        L = np.clip(batch['w_in_len'].cpu().numpy() + dl.argmax(-1).cpu().numpy() + DLEN_MIN, 0, MAX_SLOTS - 1)
        for i in range(al.shape[0]):
            words.append(''.join(LETTERS[c] for c in al[i, :L[i]]))
    return words


def target_words(batch, head):
    """Kata target per kata query (string) dari batch."""
    words = []
    if head == 'ctc':
        tg, tl = batch['tgt_ctc'].cpu().numpy(), batch['tgt_ctc_len'].cpu().numpy()
        for i in range(tg.shape[0]):
            words.append(''.join(LETTERS[c - 1] for c in tg[i, :tl[i]]))
    else:
        tc = batch['tgt_char'].cpu().numpy()
        for row in tc:
            s = []
            for c in row:
                if c == END_CLASS or c == IGNORE:
                    break
                s.append(LETTERS[c])
            words.append(''.join(s))
    return words


def enc_loss(out, batch, head, with_metrics=True):
    """Loss satu batch.
    ctc : log_softmax float32, F.ctc_loss(blank=0, reduction='none', zero_infinity=True) / panjang target.
    slot: rata-rata CE per kata atas slot berlabel (huruf + END; slot lain -100 diabaikan).
    Keduanya dibobot per kata (w_weight: LAST_W kata terakhir), lalu + LEN_W[head] x CE Δ (dibobot sama).
    Mengembalikan (loss, info) dengan info = loss_main, loss_dlen, dan jika with_metrics: acc_last (greedy,
    kata terakhir), acc_all (greedy, semua kata), acc_dlen (semua kata), n_words, n_last."""
    lg, dl = gather_words(out, batch, head)
    w = batch['w_weight'].float()
    if head == 'ctc':
        lp = F.log_softmax(lg, dim=-1)
        nll = F.ctc_loss(lp.transpose(0, 1), batch['tgt_ctc'], batch['w_n_frames'], batch['tgt_ctc_len'],
                         blank=CTC_BLANK, reduction='none', zero_infinity=True)
        main = nll / batch['tgt_ctc_len'].clamp(min=1).float()
    else:
        tc = batch['tgt_char']
        ce = F.cross_entropy(lg.reshape(-1, lg.shape[-1]), tc.reshape(-1), ignore_index=IGNORE,
                             reduction='none').view(tc.shape)
        valid = (tc != IGNORE).float()
        main = (ce * valid).sum(1) / valid.sum(1).clamp(min=1.0)
    ld = F.cross_entropy(dl, batch['tgt_dlen'], reduction='none')
    loss_main = (main * w).sum() / w.sum()
    loss_dlen = (ld * w).sum() / w.sum()
    # LEN_W = 0 (ctc): kepala Δ tidak ikut loss sama sekali (bukan 0 x loss), jadi tidak ada gradien dari label Δ
    loss = loss_main + LEN_W[head] * loss_dlen if LEN_W[head] > 0 else loss_main
    info = {'loss_main': float(loss_main.detach()), 'loss_dlen': float(loss_dlen.detach())}
    if with_metrics:
        with torch.no_grad():
            pred = greedy_words(lg.detach(), dl.detach(), batch, head)
            tgt = target_words(batch, head)
            last = batch['w_is_last'].cpu().numpy()
            ok = np.array([p == t for p, t in zip(pred, tgt)])
            info['acc_last'] = float(ok[last].mean()) if last.any() else 0.0
            info['acc_all'] = float(ok.mean())
            info['acc_dlen'] = float((dl.argmax(-1) == batch['tgt_dlen']).float().mean())
            info['n_words'] = int(len(ok))
            info['n_last'] = int(last.sum())
    return loss, info


# ---------------- Decode (semua dari SATU forward pass; numpy, per kata) ----------------
NEG_INF = -1e30


def _lse(a, b):
    """log(exp(a) + exp(b)) untuk float Python."""
    if a < b:
        a, b = b, a
    if b <= NEG_INF:
        return a
    return a + math.log1p(math.exp(b - a))


def _collapse(path):
    """Jalur kelas CTC -> kata (gabungkan berulang, buang blank)."""
    s, prev = [], -1
    for c in path:
        if c != prev and c != CTC_BLANK:
            s.append(LETTERS[c - 1])
        prev = c
    return ''.join(s)


def ctc_greedy(lp):
    """lp: (nf, 27) log-peluang frame SAH satu kata -> kata greedy (bisa kosong)."""
    return _collapse(np.asarray(lp).argmax(-1))


def ctc_beam(lp, width=BEAM_WIDTH, prune=BEAM_PRUNE):
    """Prefix beam search CTC. lp: (nf, 27) log-peluang. Mengembalikan daftar (kata, log-peluang) urut menurun.
    Skor kata = log jumlah peluang semua jalur yang terlihat beam (= -ctc_loss jika width & prune tidak memangkas).
    prune: hanya kelas top-`prune` per frame yang dicoba (27 = semua)."""
    lp = np.asarray(lp, dtype=np.float64)
    beams = {(): (0.0, NEG_INF)}                             # prefix -> (log p berakhir blank, log p berakhir huruf)
    for t in range(lp.shape[0]):
        row = lp[t]
        cand = np.argsort(-row)[:prune] if prune < row.shape[0] else range(row.shape[0])
        nb = {}
        for prefix, (pb, pnb) in beams.items():
            ptot = _lse(pb, pnb)
            last = prefix[-1] if prefix else -1
            for c in cand:
                c = int(c)
                p = float(row[c])
                if c == CTC_BLANK:
                    e = nb.get(prefix, (NEG_INF, NEG_INF))
                    nb[prefix] = (_lse(e[0], ptot + p), e[1])
                elif c == last:
                    e = nb.get(prefix, (NEG_INF, NEG_INF))          # huruf sama tanpa blank -> digabung
                    nb[prefix] = (e[0], _lse(e[1], pnb + p))
                    np_ = prefix + (c,)                             # huruf sama setelah blank -> huruf baru
                    e = nb.get(np_, (NEG_INF, NEG_INF))
                    nb[np_] = (e[0], _lse(e[1], pb + p))
                else:
                    np_ = prefix + (c,)
                    e = nb.get(np_, (NEG_INF, NEG_INF))
                    nb[np_] = (e[0], _lse(e[1], ptot + p))
        beams = dict(sorted(nb.items(), key=lambda kv: -_lse(*kv[1]))[:width])
    res = [(''.join(LETTERS[c - 1] for c in pre), _lse(pb, pnb)) for pre, (pb, pnb) in beams.items()]
    return sorted(res, key=lambda r: -r[1])


def ctc_flip_words(lp):
    """Kandidat 'flip': ganti satu frame (urut dari yang paling ragu: selisih log-p top1-top2 terkecil) ke kelas
    kedua, lalu gabungkan/buang blank. Mengembalikan daftar kata (urut dari frame paling ragu)."""
    lp = np.asarray(lp)
    a = lp.argmax(-1)
    srt = np.sort(lp, axis=-1)
    second = np.argsort(-lp, axis=-1)[:, 1]
    words = []
    for t in np.argsort(srt[:, -1] - srt[:, -2]):
        b = a.copy()
        b[t] = second[t]
        words.append(_collapse(b))
    return words


def model_letters(lp, head):
    """Pengisi cadangan dari KELUARAN MODEL (plan aturan 8), bukan salinan kata input:
    dua huruf a-z berbeda dengan log-peluang tertinggi di frame (ctc) / slot (slot) mana pun -> (huruf1, huruf2)."""
    lp = np.asarray(lp)
    la = lp[:, 1:] if head == 'ctc' else lp[:, :26]
    best = la.max(0)
    o = np.argsort(-best)
    return LETTERS[o[0]], LETTERS[o[1]]


def ctc_top2(lp, cara='beam', fallback=None):
    """(pred_1, pred_2, n_fallback). pred_1 = greedy. pred_2: 'beam' = kata beam teratas yang beda dari pred_1,
    'flip' = ganti satu frame paling ragu (yang menghasilkan kata berbeda).
    Kata kosong diganti huruf dari model_letters (fallback; None = dihitung dari lp), dihitung di n_fallback."""
    p1 = ctc_greedy(lp)
    if cara == 'beam':
        cands = [w for w, _ in ctc_beam(lp)]
    elif cara == 'flip':
        cands = ctc_flip_words(lp)
    else:
        raise ValueError(cara)
    return _finish_top2(p1, cands, fallback if fallback is not None else model_letters(lp, 'ctc'))


def _finish_top2(p1, cands, fallback):
    """fallback = (huruf1, huruf2) dari model_letters (dua huruf berbeda), jadi pred_2 selalu berbeda dari pred_1."""
    nfb = 0
    if p1 == '':
        p1 = next((w for w in cands if w != ''), '')
        if p1 == '':
            p1, nfb = fallback[0], nfb + 1
    p2 = next((w for w in cands if w != '' and w != p1), '')
    if p2 == '':
        p2, nfb = next(c for c in fallback if c != p1), nfb + 1
    return p1, p2, nfb


def greedy_raw(pred):
    """pred_1 mentah TANPA pengisi cadangan dari dict predict_batch ('' = keluaran kosong). Untuk metrik % kosong."""
    if pred['head'] == 'ctc':
        return ctc_greedy(pred['lp'])
    L = int(np.clip(pred['in_len'] + int(np.argmax(pred['lp_dlen'])) + DLEN_MIN, 0, MAX_SLOTS - 1))
    return _slot_word(np.asarray(pred['lp'])[:, :26].argmax(-1), L)


def _slot_word(letters, L):
    return ''.join(LETTERS[c] for c in letters[:L])


def slot_candidates(lp, lp_dlen, in_len, top_d=SLOT_TOP_D):
    """Cara c: kandidat {Δ top-`top_d`} x {argmax, ganti 1 huruf di tiap posisi ke huruf kedua};
    skor = log P(Δ) + Σ log P(huruf) (slot 0..L-1). Mengembalikan daftar (kata, skor) unik, urut menurun."""
    lp = np.asarray(lp)
    la = lp[:, :26]
    a = la.argmax(-1)
    second = np.argsort(-la, axis=-1)[:, 1]
    best = {}
    for d in np.argsort(-np.asarray(lp_dlen))[:top_d]:
        L = int(np.clip(in_len + d + DLEN_MIN, 0, MAX_SLOTS - 1))
        if L == 0:
            continue
        base = float(lp_dlen[d]) + float(la[np.arange(L), a[:L]].sum())
        w = _slot_word(a, L)
        best[w] = max(best.get(w, NEG_INF), base)
        for k in range(L):
            b = a.copy()
            b[k] = second[k]
            w = _slot_word(b, L)
            s = base - float(la[k, a[k]]) + float(la[k, second[k]])
            best[w] = max(best.get(w, NEG_INF), s)
    return sorted(best.items(), key=lambda r: -r[1])


def decode_top2(lp, lp_dlen, in_len, cara='a', fallback=None):
    """Slot -> (pred_1, pred_2, n_fallback). lp: (MAX_SLOTS, 27) log-peluang slot, lp_dlen: (17,) log-peluang Δ.
    pred_1 (cara a/b) = P1: L = in_len + argmax Δ, huruf argmax a..z.
      a: pred_2 = Δ kedua (L berbeda) dengan huruf argmax
      b: pred_2 = ganti satu huruf di slot paling ragu (0..L-1)
      c: pred_1, pred_2 = dua kandidat teratas slot_candidates (skor gabungan Δ + huruf)
    Kata kosong diganti huruf dari model_letters (fallback; None = dihitung dari lp), dihitung di n_fallback."""
    lp, lp_dlen = np.asarray(lp), np.asarray(lp_dlen)
    if fallback is None:
        fallback = model_letters(lp, 'slot')
    la = lp[:, :26]
    a = la.argmax(-1)
    order_d = np.argsort(-lp_dlen)
    L1 = int(np.clip(in_len + order_d[0] + DLEN_MIN, 0, MAX_SLOTS - 1))
    p1 = _slot_word(a, L1)
    cands = []
    if cara == 'a':
        for d in order_d[1:]:
            L = int(np.clip(in_len + d + DLEN_MIN, 0, MAX_SLOTS - 1))
            if L != L1:
                cands.append(_slot_word(a, L))
    elif cara == 'b':
        if L1 > 0:
            srt = np.sort(la[:L1], axis=-1)
            second = np.argsort(-la[:L1], axis=-1)[:, 1]
            for k in np.argsort(srt[:, -1] - srt[:, -2]):
                b = a.copy()
                b[k] = second[k]
                cands.append(_slot_word(b, L1))
    elif cara == 'c':
        cw = [w for w, _ in slot_candidates(lp, lp_dlen, in_len)]
        if cw:
            p1, cands = cw[0], cw[1:]
    else:
        raise ValueError(cara)
    return _finish_top2(p1, cands, fallback)


def score_word(pred, word):
    """Log-peluang `word` di bawah keluaran model untuk SATU kata (dict dari predict_batch).
    ctc : -ctc_loss (jumlah semua jalur, tanpa normalisasi panjang); -inf jika mustahil.
    slot: Σ log p(huruf_k di slot k) + log p(END di slot len) + log p(Δ = len - len(input))."""
    if pred['head'] == 'ctc':
        lp = torch.as_tensor(np.asarray(pred['lp']), dtype=torch.float32)[:, None, :]
        tgt = torch.tensor([[ord(c) - 96 for c in word] if word else [1]], dtype=torch.long)
        nll = F.ctc_loss(lp, tgt, torch.tensor([lp.shape[0]]), torch.tensor([len(word)]),
                         blank=CTC_BLANK, reduction='sum', zero_infinity=False)
        return -float(nll)
    L = len(word)
    if L > MAX_SLOTS - 1 or L == 0:
        return float('-inf')
    lp = pred['lp']
    s = float(sum(lp[k, ord(c) - 97] for k, c in enumerate(word)))
    s += float(lp[L, END_CLASS])
    return s + float(pred['lp_dlen'][dlen_class(L - pred['in_len'])])


@torch.no_grad()
def predict_batch(model, items, head, device, amp_dtype=None, tokens_per_batch=16384, topk=TOPK_WORDS,
                  max_len=MAX_LEN):
    """Prediksi kata terakhir untuk daftar item (supports, query_input) dengan M=1, SATU forward pass per item.
    Mengembalikan daftar dict (urutan sama dengan items):
      head, lp (ctc: (nf, 27) log-peluang frame sah; slot: (MAX_SLOTS, 27) log-peluang slot) float32 numpy,
      lp_dlen (17,), in_len, last_in (kata terakhir input, hanya untuk analisis),
      fallback (2 huruf dari model_letters: pengisi cadangan aturan 8), k (support terpakai),
      topk: daftar (kata, skor) - ctc: prefix beam (lebar max(BEAM_WIDTH, topk)); slot: slot_candidates (cara c).
    model: model biasa / DataParallel / EMA.shadow. Mode eval diatur di sini dan dikembalikan sesudahnya."""
    was_training = model.training
    model.eval()
    encs = [encode_episode(sup, [q], None, head=head, max_len=max_len) for sup, q in items]
    order = sorted(range(len(encs)), key=lambda i: encs[i]['n_tok'])
    res = [None] * len(encs)
    pos = 0
    for b in batch_by_tokens([encs[i] for i in order], tokens_per_batch):
        idx = order[pos:pos + len(b)]
        pos += len(b)
        batch = pack_batch(b, device)
        x, mask = model_inputs(batch)
        if amp_dtype is not None and str(device).startswith('cuda'):
            with torch.autocast('cuda', dtype=amp_dtype):
                out = model(x, mask)
        else:
            out = model(x, mask)
        lg, dl = gather_words(out, batch, head)
        last = torch.nonzero(batch['w_is_last']).flatten()
        lp = F.log_softmax(lg[last], dim=-1).cpu().numpy()
        lpd = F.log_softmax(dl[last], dim=-1).cpu().numpy()
        nf = batch['w_n_frames'][last].cpu().numpy() if head == 'ctc' else None
        for j, i in enumerate(idx):
            sup, q = items[i]
            lw = q.split(' ')[-1]
            d = {'head': head, 'lp_dlen': lpd[j], 'in_len': len(lw), 'last_in': lw, 'k': encs[i]['k']}
            if head == 'ctc':
                d['lp'] = lp[j, :nf[j]]
                d['topk'] = ctc_beam(d['lp'], width=max(BEAM_WIDTH, topk))[:topk] if topk else []
            else:
                d['lp'] = lp[j]
                d['topk'] = slot_candidates(d['lp'], d['lp_dlen'], d['in_len'])[:topk] if topk else []
            d['fallback'] = model_letters(d['lp'], head)
            res[i] = d
    model.train(was_training)
    return res


def top2_from_pred(pred, cara):
    """(pred_1, pred_2, n_fallback) dari satu dict predict_batch dengan cara pred_2 tertentu."""
    if pred['head'] == 'ctc':
        return ctc_top2(pred['lp'], cara, pred['fallback'])
    return decode_top2(pred['lp'], pred['lp_dlen'], pred['in_len'], cara, pred['fallback'])
