# Penjelasan Ensembel Final (`submission_ensemble_v13_final.csv`) — Tim Perintis

Dokumen ini menjelaskan alasan pemilihan model, bobot, dan aturan *Length-Aware* pada **`submission_ensemble_v13_final.csv`** (100% Encoder-Only, patuh FAQ #1–#19).

---

## 1. Komponen yang Diambil & Alasannya

1. **`Ens12` (`0,30 × v11.0` + `0,35 × v11.5` + `0,35 × v12.0` — Fixed-Slot Mask-Predict):**
   - **`v11.0` (`9,97M`, 2-Pass, Val `38,00%`)** & **`v11.5` (`25,32M`, 2-Pass, Val `44,20%`)**: Dua model berkapasitas berbeda yang dilatih terpisah (kesamaan `pred_1` hanya `42,11%`). Ensembel keduanya terbukti menembus **`0,48156` Public LB**.
   - **`v12.0` (`25,32M`, 3-Pass, Ep 00 = `44,40%`)**: Menambahkan *3-Pass Mask-Predict* dengan seed TTA berbeda (`5×` lagi). Menggabungkan ketiganya (`15×` TTA total) menaikkan kecocokan `pred_1` vs patokan Fahmi dari `42,57%` → **`43,26%`** (`Acc@2 = 51,45%`).
   - *Kenapa `v12.5` tidak dimasukkan?* Karena skor `v12.5` identik `86,02%` dengan `v12.0` (keduanya bertahan di bobot `Ep 00`) dan memasukkannya sedikit menurunkan `Acc@1` (`43,26%` → `43,15%`).

2. **`v13.0` (`25,32M`, Alignment-Free CTC Loss + Beam=8, Val `35,90%`):**
   - Dilatih dengan **`nn.CTCLoss`** sehingga bebas dari *alignment shift* akibat sisipan/reduplikasi huruf.
   - Meskipun skor validasinya lebih rendah (`35,90%`), prediksinya **sangat berbeda** dari `v11.5` (kesamaan `pred_1` hanya `41,47%`) dan menangkap **`+7,23%` jawaban benar baru** yang terlewat oleh `Ens12` (*Union* `58,68%` vs `51,45%`).

---

## 2. Alasan Aturan *Length-Aware* ("Siapa Fokus Siapa")

Hasil pengukuran per jumlah kata (`test.csv`, `4.700` query vs patokan `pred_1` Fahmi):

| Panjang Kata | `N` | `Ens12` (`Acc@1 / Acc@2`) | `v13.0 CTC` (`Acc@1 / Acc@2`) | Keputusan Ensembel |
| :---: | :---: | :---: | :---: | :--- |
| **`2 kata`** | `670` | `37,9% / 45,1%` | **`39,1% / 47,8%`** | **`pred_1` = `v13.0 CTC`**, `pred_2` = `Ens12.pred_1` |
| **`1, 3, 4, 5, 6, 7 kata`** | `4.030` | **`41,4%–47,5%` / `48,0%–56,9%`** | `35,6%–45,1% / 43,2%–54,2%` | **`pred_1` = `Ens12`**, `pred_2` = `v13.0.pred_1` *(fallback `Ens12.pred_2`)* |

- **Mengapa `2 kata` diserahkan ke `v13.0 CTC`?** Karena `2 kata` (`670` query) adalah titik terlemah `Ens12` (`37,9%`), sedangkan `v13.0 CTC` justru unggul **`+2,7%` pada `Acc@2`** (`47,8%` vs `45,1%`) di panjang ini.
- **Mengapa `1, 3, 4, 5, 6, 7 kata` dipegang `Ens12` sebagai `pred_1`?** Karena `Ens12` menang konsisten di seluruh `6` panjang kata tersebut, sementara `v13.0.pred_1` ditempatkan di `pred_2` untuk memaksimalkan keragaman *Accuracy@2* lintas paradigma (*Fixed-Slot* + *CTC*).

---

## 3. Hasil Akhir (`submission_ensemble_v13_final.csv`)
- **`Ens12 solo`:** `Acc@1 = 43,26%` | `Acc@2 = 51,45%`
- **`Ens13 Final`:** **`Acc@1 = 43,43%`** | **`Acc@2 = 52,60%`** (**+1,15%** di atas `Ens12`, `Any(p1/p2) = 61,60%`)
