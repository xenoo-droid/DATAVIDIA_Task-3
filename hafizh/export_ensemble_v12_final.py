import os
import numpy as np
import pandas as pd

BASE = r"d:\Telkom University\Semester 3\Hafizh\Arkividia\Task-3-Datavidia-11.0"
test_df = pd.read_csv(os.path.join(BASE, "test.csv"))
sub_df = pd.read_csv(os.path.join(BASE, "sample_submission.csv"))

p110 = np.load(os.path.join(BASE, "v11.0", "probs_v11_0_test.npy"))
p115 = np.load(os.path.join(BASE, "v11.5", "probs_v11_5_test.npy"))
p120 = np.load(os.path.join(BASE, "v12.0", "probs_v12_0_test.npy"))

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

queries = test_df[test_df["role"] == "query"].reset_index(drop=True)
row_ids = queries["row_id"].astype(str).tolist()
fallbacks = [q.strip().split(" ")[-1] for q in queries["input"]]

p_ens = 0.30 * p110 + 0.35 * p115 + 0.35 * p120
p1, p2 = [], []
for pr, fb in zip(p_ens, fallbacks):
    a, b = decode_top2(pr, fallback=fb)
    p1.append(a); p2.append(b)

out_df = sub_df[["row_id"]].merge(pd.DataFrame({"row_id": row_ids, "pred_1": p1, "pred_2": p2}), on="row_id", how="left")
assert len(out_df) == 4700 and out_df.isna().sum().sum() == 0
assert not (out_df["pred_1"].str.strip() == "").any() and not (out_df["pred_2"].str.strip() == "").any()

out_csv = os.path.join(BASE, "submission_ensemble_v12_final.csv")
out_df.to_csv(out_csv, index=False)
print(f"[PASS] Saved {out_csv} ({len(out_df)} rows, 0 nulls)")
