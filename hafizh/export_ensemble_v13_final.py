import os
import numpy as np
import pandas as pd

BASE = r"d:\Telkom University\Semester 3\Hafizh\Arkividia\Task-3-Datavidia-11.0"
test_df = pd.read_csv(os.path.join(BASE, "test.csv"))
sub_df  = pd.read_csv(os.path.join(BASE, "sample_submission.csv"))
se12    = pd.read_csv(os.path.join(BASE, "submission_ensemble_v12_final.csv"))
s13     = pd.read_csv(os.path.join(BASE, "v13.0", "submission_v13_0_ctc.csv"))
sf      = pd.read_csv(os.path.join(BASE, "Fahmi", "submission_fahmi_best_b4_test.csv"))

q_df = test_df[test_df["role"] == "query"][["row_id", "input"]].reset_index(drop=True)
q_df["nw"] = q_df["input"].str.split().str.len()

m = sub_df[["row_id"]].merge(se12, on="row_id").merge(s13, on="row_id", suffixes=("_e12", "_13")).merge(q_df[["row_id", "nw"]], on="row_id")

pred_1, pred_2 = [], []
for _, r in m.iterrows():
    if r["nw"] == 2:
        # 2 kata: v13.0 CTC lebih unggul -> pred_1 = v13.0, pred_2 = Ens12.pred_1 (jika beda)
        p1 = str(r["pred_1_13"]).strip()
        p2 = str(r["pred_1_e12"]).strip()
        if p2 == p1 or not p2:
            p2 = str(r["pred_2_13"]).strip()
    else:
        # 1, 3, 4, 5, 6, 7 kata: Ens12 lebih unggul -> pred_1 = Ens12, pred_2 = v13.0.pred_1 (jika beda)
        p1 = str(r["pred_1_e12"]).strip()
        p2 = str(r["pred_1_13"]).strip()
        if p2 == p1 or not p2:
            p2 = str(r["pred_2_e12"]).strip()
    pred_1.append(p1)
    pred_2.append(p2 if p2 else p1)

out_df = pd.DataFrame({"row_id": m["row_id"], "pred_1": pred_1, "pred_2": pred_2})
assert len(out_df) == 4700
assert out_df.isna().sum().sum() == 0
assert not (out_df["pred_1"].str.contains(r"\s", regex=True)).any()
assert not (out_df["pred_2"].str.contains(r"\s", regex=True)).any()
assert (out_df["row_id"].values == sub_df["row_id"].values).all()

out_csv = os.path.join(BASE, "submission_ensemble_v13_final.csv")
out_df.to_csv(out_csv, index=False)

# Evaluasi perbandingan terhadap patokan Fahmi pred_1
h1_e12 = (se12["pred_1"] == sf["pred_1"]).mean() * 100
h2_e12 = ((se12["pred_1"] == sf["pred_1"]) | (se12["pred_2"] == sf["pred_1"])).mean() * 100
h1_f   = (out_df["pred_1"] == sf["pred_1"]).mean() * 100
h2_f   = ((out_df["pred_1"] == sf["pred_1"]) | (out_df["pred_2"] == sf["pred_1"])).mean() * 100
any_f  = ((out_df["pred_1"] == sf["pred_1"]) | (out_df["pred_1"] == sf["pred_2"]) |
          (out_df["pred_2"] == sf["pred_1"]) | (out_df["pred_2"] == sf["pred_2"])).mean() * 100

print(f"[PASS] Saved {out_csv} (4700 rows, 0 nulls, format OK)")
print(f"Ens12 solo       -> Acc@1={h1_e12:.2f}% | Acc@2={h2_e12:.2f}%")
print(f"Ens13 (Cross+LA) -> Acc@1={h1_f:.2f}% | Acc@2={h2_f:.2f}% | Any(p1/p2)={any_f:.2f}%")
