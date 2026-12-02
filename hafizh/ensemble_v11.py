import os
import numpy as np
import pandas as pd

BASE = r"d:\Telkom University\Semester 3\Hafizh\Arkividia\Task-3-Datavidia-11.0"
TEST_CSV = os.path.join(BASE, "test.csv")
SUB_CSV = os.path.join(BASE, "sample_submission.csv")
FAHMI_CSV = os.path.join(BASE, "Fahmi", "submission_fahmi_best_b4_test.csv")

p0 = np.load(os.path.join(BASE, "v11.0", "probs_v11_0_test.npy"))
p5 = np.load(os.path.join(BASE, "v11.5", "probs_v11_5_test.npy"))

ANS_LETTERS = list("abcdefghijklmnopqrstuvwxyz")
ANS_END_ID = 26
MAX_ANS_SLOTS = 24

def decode_top2(probs_24x27, fallback="a"):
    order = np.argsort(-probs_24x27, axis=-1)
    best_ids = order[:, 0].copy()
    sec_ids = order[:, 1].copy()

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
    cands = []
    for pos in range(min(end_pos + 1, MAX_ANS_SLOTS)):
        alt_id = int(sec_ids[pos])
        delta = float(log_p[pos, alt_id] - log_p[pos, best_ids[pos]])
        cand_ids = best_ids.copy()
        cand_ids[pos] = alt_id
        w2 = ids_to_word(cand_ids)
        if w2 and w2 != pred_1:
            cands.append((delta, w2))
    cands.sort(key=lambda x: -x[0])
    pred_2 = cands[0][1] if cands else pred_1
    return pred_1, pred_2

test_df = pd.read_csv(TEST_CSV)
sub_df = pd.read_csv(SUB_CSV)
queries = test_df[test_df["role"] == "query"].reset_index(drop=True)
row_ids = queries["row_id"].astype(str).tolist()
fallbacks = [q.strip().split(" ")[-1] for q in queries["input"]]
n_words = queries["input"].str.split().str.len().values

# Weighted probability blend: 0.35 * v11.0 (38.0%) + 0.65 * v11.5 (44.2%)
p_ens = 0.35 * p0 + 0.65 * p5
p1_ens, p2_ens = [], []
for pr, fb in zip(p_ens, fallbacks):
    a, b = decode_top2(pr, fallback=fb)
    p1_ens.append(a)
    p2_ens.append(b)

out_df = pd.DataFrame({"row_id": row_ids, "pred_1": p1_ens, "pred_2": p2_ens})
out_df = sub_df[["row_id"]].merge(out_df, on="row_id", how="left")
assert len(out_df) == 4700 and out_df.isna().sum().sum() == 0
assert not (out_df["pred_1"].str.strip() == "").any()
assert not (out_df["pred_2"].str.strip() == "").any()

out_csv = os.path.join(BASE, "submission_ensemble_v11.csv")
out_df.to_csv(out_csv, index=False)
print(f"[OK] Saved {out_csv} ({len(out_df)} rows)")

# Analisis per jumlah kata dibanding Fahmi (sebagai patokan)
s0 = pd.read_csv(os.path.join(BASE, "v11.0", "submission_v11_0.csv"))
s5 = pd.read_csv(os.path.join(BASE, "v11.5", "submission_v11_5.csv"))
sf = pd.read_csv(FAHMI_CSV)

m = out_df.merge(s0, on="row_id", suffixes=("_ens", "_110")) \
          .merge(s5, on="row_id") \
          .merge(sf, on="row_id", suffixes=("_115", "_fahmi"))
m["nw"] = n_words
m["conf_110"] = p0[:, :6, :].max(axis=-1).mean(axis=-1)
m["conf_115"] = p5[:, :6, :].max(axis=-1).mean(axis=-1)

print("\n=== Perbandingan per Jumlah Kata (Patokan Kecocokan Pred_1 vs Fahmi & Confidence) ===")
print(f"{'Kata':>4} | {'N':>4} | {'v11.0==F':>8} | {'v11.5==F':>8} | {'Ens==F':>8} | {'Ens Any(p1/p2)':>14} | {'Conf110':>7} | {'Conf115':>7}")
for k, g in m.groupby("nw"):
    c10 = (g["pred_1_110"] == g["pred_1_fahmi"]).mean() * 100
    c15 = (g["pred_1_115"] == g["pred_1_fahmi"]).mean() * 100
    ce  = (g["pred_1_ens"] == g["pred_1_fahmi"]).mean() * 100
    any_e = ((g["pred_1_ens"] == g["pred_1_fahmi"]) | (g["pred_1_ens"] == g["pred_2_fahmi"]) |
             (g["pred_2_ens"] == g["pred_1_fahmi"]) | (g["pred_2_ens"] == g["pred_2_fahmi"])).mean() * 100
    print(f"{k:4d} | {len(g):4d} | {c10:7.1f}% | {c15:7.1f}% | {ce:7.1f}% | {any_e:13.1f}% | {g['conf_110'].mean():7.3f} | {g['conf_115'].mean():7.3f}")

print("\n=== Total Keseluruhan ===")
print(f"v11.0 pred_1 == Fahmi: {(m['pred_1_110'] == m['pred_1_fahmi']).mean()*100:.2f}%")
print(f"v11.5 pred_1 == Fahmi: {(m['pred_1_115'] == m['pred_1_fahmi']).mean()*100:.2f}%")
print(f"Ens   pred_1 == Fahmi: {(m['pred_1_ens'] == m['pred_1_fahmi']).mean()*100:.2f}%")
any_all = ((m["pred_1_ens"] == m["pred_1_fahmi"]) | (m["pred_1_ens"] == m["pred_2_fahmi"]) |
           (m["pred_2_ens"] == m["pred_1_fahmi"]) | (m["pred_2_ens"] == m["pred_2_fahmi"])).mean() * 100
print(f"Ens   any match (p1/p2) Fahmi: {any_all:.2f}%")
