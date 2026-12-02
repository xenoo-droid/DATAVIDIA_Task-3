# Laporan Analisis Eksperimen Task 3 (`v11.0 – v12.5`) — Tim Perintis

Dokumen ini merangkum seluruh eksperimen **100% Legal (Encoder-Only, Nol Decoder, Nol Seq2Seq)** sesuai aturan FAQ #1–#19 pada kompetisi **Task 3 Datavidia 11.0**.

---

## 1. Ringkasan Performa Model & Ensembel

| Versi | Arsitektur & Parameter | Strategi Training & Inferensi | Skor Validasi (`Weighted Acc@2`) | Public LB / Patokan |
| :--- | :--- | :--- | :---: | :---: |
| **`v11.0`** | Bidirectional RoPE Encoder (`9,97M` + `<LEN>` Head) | 10 epoch (`1.416` step/ep), 2-Pass Mask-Predict, TTA `5×` | **`38,00%`** *(Best Ep 7, Loss `0,81`)* | `33,40%` `pred_1` == Fahmi |
| **`v11.5`** | Bidirectional RoPE Encoder (`25,32M` + `<LEN>` Head) | 10 epoch (`1.888` step/ep), 2-Pass Mask-Predict, TTA `5×` | **`44,20%`** *(Best Ep 9, Loss `0,75`)* | `41,09%` `pred_1` == Fahmi |
| **Ensembel `v11`** | `0,35 × v11.0 + 0,65 × v11.5` | Weighted Probability Blend + Top-2 Slot Decoding | — | **`0,48156` Public LB** (`42,57%` == Fahmi) |
| **`v12.0`** | Resume `v11.5` (`25,32M`) | 8 epoch (`LR=2,5e-4`), **3-Pass Mask-Predict**, TTA `5×` | `Ep 00 = 44,40%` *(Best Ep 2 = `41,10%`)* | `40,28%` `pred_1` == Fahmi |
| **`v12.5`** | Resume `v11.5` (`25,32M`, Spesialis `2,3,7` kata) | 8 epoch (`75%` sampel `2,3,7` kata, `85%` `6-support`), 3-Pass | `Ep 00 = 44,40%` *(Best Ep 5 = `39,40%`)* | `40,28%` `pred_1` == Fahmi |
| **Ensembel `v12_final`** | `0,30 × v11.0 + 0,35 × v11.5 + 0,35 × v12.0` | Gabungan `9,97M` (2-Pass) + `25,32M` (2-Pass & 3-Pass, `15×` TTA) | — | **`43,26%` `pred_1` == Fahmi** *(+0,69% di atas `0,48156`)* |

---

## 2. Analisis Kekuatan per Panjang Kata (`test.csv`, 4.700 Query)

Perbandingan kecocokan `pred_1` terhadap patokan `submission_fahmi_best_b4_test.csv` (`0.70851` LB):

| Panjang Kata | Jumlah Query (`test.csv`) | `v11.0` (`9,97M`) | `v11.5` (`25,32M`) | Ensembel `v11` (`0.48156`) |
| :---: | :---: | :---: | :---: | :---: |
| **`1 kata`** | `1.045` (`22,2%`) | `34,4%` | `45,6%` | **`47,2%`** |
| **`2 kata`** | `670` (`14,3%`) | `29,3%` | `36,3%` | **`36,4%`** |
| **`3 kata`** | `644` (`13,7%`) | `32,9%` | `39,8%` | **`40,4%`** |
| **`4 kata`** | `681` (`14,5%`) | `34,5%` | `42,0%` | **`43,5%`** |
| **`5 kata`** | `619` (`13,2%`) | `37,0%` | `41,7%` | **`44,3%`** |
| **`6 kata`** | `539` (`11,5%`) | `33,4%` | `40,4%` | **`42,3%`** |
| **`7 kata`** | `502` (`10,7%`) | `31,5%` | `38,4%` | **`41,0%`** |

---

## 3. Temuan Diagnostik Utama

1. **Kapasitas model sangat berpengaruh:** Menaikkan parameter dari `9,97M` (`v11.0`) ke `25,32M` (`v11.5`) langsung menaikkan skor validasi **+6,20%** (`38,00% → 44,20%`).
2. **Stabilitas Encoder-Only di kalimat panjang (`4–7` kata):** Tidak seperti model decoder yang akurasinya turun tajam di kalimat panjang, ensembel Encoder-Only tetap stabil di **`41,0%–44,3%`** pada `4–7` kata karena perhatian *bidirectional* tidak terkena *error propagation* kata ke-1 ke kata ke-7.
3. **Keragaman Ensembel mengalahkan 1 model besar:** Menggabungkan `v11.0` (`9,97M`) + `v11.5` (`25,32M`) mendongkrak skor menjadi **`0,48156` Public LB**, karena kedua model dilatih terpisah dengan kesamaan `pred_1` hanya `42,11%`.
4. **Mengapa `v12.0` & `v12.5` tidak melampaui `Ep 00` (`44,40%`):**
   - `3-Pass Mask-Predict` pada `Ep 00` langsung menaikkan baseline `v11.5` dari `44,20%` → **`44,40%`**.
   - Namun saat *resume training*, menaikkan kembali *learning rate* ke `2,5e-4` (setelah `v11.5` selesai *cosine decay* di `1e-5`) mengguncang bobot yang sudah stabil, sehingga validasi turun (`41,10%` di `v12.0`, `39,40%` di `v12.5`).
   - Selain itu, pada `v12.5`, pemilihan *checkpoint* masih memakai rata-rata semua panjang kata (`1..7`), sehingga bobot spesialis tidak tersimpan.
5. **Akar Masalah Slot Paralel (*Cross-Entropy*):** Pada sandi kategori `other` (sisipan/reduplikasi huruf), pergeseran 1 posisi huruf membuat seluruh slot di belakangnya ikut tergeser dan dihukum keras oleh *Cross-Entropy* berbasis indeks tetap. Solusi berikutnya (`v13.0`) beralih ke **Encoder-Only + CTC Loss + CTC Prefix Beam Search** agar bebas dari *alignment shift*.

---

## 4. Ringkasan Pendekatan yang Sudah Dilakukan vs Saran Pendekatan Berikutnya

### Pendekatan yang Sudah Dilakukan (100% Patuh FAQ #1–#19)
1. **Bidirectional Encoder-Only RoPE Transformer (`0` decoder, `0` Seq2Seq):** Memprediksi 24 slot jawaban secara paralel dengan *Word-Index + Char-in-Word + Role Embedding* serta *Explicit `<LEN>` Head*.
2. **2-Pass / 3-Pass Mask-Predict Refinement:** Mengunci huruf berkeyakinan tinggi (`P >= 0.80`) lalu menyempurnakan slot yang masih ragu secara bidirectional tanpa melanggar aturan non-decoder.
3. **Teknik Training Legal (FAQ #13):** Pemotongan kalimat di batas kata (*prefix-cutting*) dan pengacakan urutan `support` (*Support-Order TTA `N=5`*).
4. **Ensembel Lintas Kapasitas (`0,48156` LB → `submission_ensemble_v12_final.csv`):** Menggabungkan probabilitas `v11.0` (`9,97M`), `v11.5` (`25,32M`, 2-Pass), dan `v12.0` (`25,32M`, 3-Pass).

### Saran Pendekatan yang Belum Dicoba (Rekomendasi untuk Tim)
1. **Encoder-Only + CTC Loss + CTC Prefix Beam Search (`v13.0`):**
   - Mengganti *Fixed-Slot Cross-Entropy* dengan **`nn.CTCLoss`** pada `36` slot (`a–z` + `<BLANK>`) sehingga kebal terhadap pergeseran huruf akibat sisipan/reduplikasi, sekaligus menghasilkan kandidat `pred_1` & `pred_2` secara alami lewat *CTC Prefix Beam Search*.
   - Sangat cocok di-ensembel dengan `v11.5` karena fungsi loss dan mekanisme alignment-nya berbeda total.
2. **Pretrained Character-Level Encoder (`google/canine-c`, 132M):**
   - Satu-satunya pretrained encoder murni berbasis karakter (bukan subword Inggris seperti MiniLM/ELECTRA) yang tetap legal menurut FAQ #5, cocok jika tersedia GPU dengan budget waktu lebih longgar (~5–6 jam).
3. **Model Tabular / GBDT (LightGBM / CatBoost) + Feature Engineering EDA (FAQ #18):**
   - Memanfaatkan fitur statistik otomatis (frekuensi huruf, rasio panjang `out/in` di support, pergeseran huruf sejajar) sebagai *reranker* atau penopang kandidat `pred_2` pada kasus *same-length* (`~33,5%` data).
