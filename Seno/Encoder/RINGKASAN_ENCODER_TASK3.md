# Task-3 Encoder-only: Ringkasan Keputusan

Model: Transformer **encoder murni**, dilatih dari nol, level karakter, 1 forward pass per query.
File: `task3_encoder_train.ipynb` (training), `task3_encoder_submission.ipynb` (inferensi tanpa training ulang).

## 1. Kepatuhan aturan baru

| Aturan | Cara dipenuhi |
|---|---|
| Hanya encoder, tanpa decoder | Encoder bidirectional; output 20 slot `[MASK]` diklasifikasi paralel |
| Tanpa data sintetis / augmentasi permutasi | Episode hanya dari kalimat asli `train.csv` (pilih support + potong prefix) |
| Tanpa distilasi, kNN, lookup, aturan tangan | Prediksi 100% dari logits model; tidak ada fallback |
| Tanpa test-time training | Support test hanya dipakai sebagai konteks input |
| Prediksi = argmax per posisi | `pred_1` = argmax per slot; `pred_2` = 1 slot diganti ke kandidat ke-2 dari distribusi yang sama |
| Tidak bergantung pada task_id tertentu | task_id hanya untuk mengelompokkan baris; tidak ada ID yang di-hardcode |
| Bobot dikirim, tanpa training ulang | `encoder_task3.pt` (state_dict + config + checksum SHA-256) |

## 2. Split validasi

| Set | Isi | Fungsi |
|---|---|---|
| **T-val** | 1.000 mesin unseen (dibuang dari training) × 5 query = 5.000 query | Metrik utama (Acc@2) |
| **TR-val** | 300 mesin; 1 kalimat ditahan, 12 sisanya tetap ikut training | Sanity check konteks panjang / mesin seen, **bukan** untuk seleksi |
| Train | 29.600 mesin + 12 kalimat dari tiap mesin TR-val | |

- Mesin TR yang muncul di test tidak masuk validasi. Baris support test tidak dipakai untuk training/seleksi.
- Support val/train: kalimat 5-8 kata, dibobot meniru distribusi test (5: 2,5%, 6: 7,7%, 7: 25,5%, 8: 64,2%).
- Query: prefix kalimat lain di mesin yang sama, panjang 1-7 kata meniru test (1 kata 22%, ..., 7 kata 10%). **Kata terakhir prefix tidak ada di input support** (sama seperti 100% query test).
- Seed tetap; spesifikasi split disimpan ke `val_split.csv`.

## 3. Format episode

| Keputusan | Pilihan |
|---|---|
| Token | Karakter. Huruf input (1-26) dan output (27-52) dipisah, `MASK` = 53, `PAD` = 0 |
| Tata letak support | Selang-seling per kata: `x1 y1 x2 y2 ...` (tanpa token pemisah, lebih pendek) |
| Posisi | **Terfaktor**: tipe token + indeks kata + indeks huruf + tag kalimat. Tag diacak 0-15 tiap episode saat training, jadi model tak bergantung urutan support |
| Urutan token | `[query][20 MASK][support...]`; query tidak pernah terpotong |
| Panjang maks | 1.024 token, maks 8 support. Support berlebih dibuang dari belakang |
| Test T | 6 support dari test |
| Test TR | 8 dari 13 baris train, deterministik: kalimat terpanjang dulu (sama dengan TR-val) |
| Label | 20 slot: huruf kata target lalu `<end>` di sisa slot (27 kelas) |

## 4. Model

| Parameter | Nilai |
|---|---|
| Arsitektur | Pre-LN Transformer encoder, GELU |
| d_model / layer / head / FFN | 384 / 8 / 6 / 1.536 |
| Dropout | 0,1 |
| Parameter | 14,25 juta |
| Embedding | 5 tabel digabung, lookup via multi-hot × matriks (backward deterministik di GPU) |
| Attention | Manual (matmul + softmax fp16), deterministik |
| Head | LayerNorm + Linear(384 → 27) hanya di posisi slot |

Alasan dari nol (bukan pretrained): tokenizer subword BERT/sejenisnya tidak cocok untuk cipher per huruf, encoder karakter pretrained besar dan lambat, sedangkan pola cipher tidak ada hubungannya dengan bahasa alami.

## 5. Training

| Parameter | Nilai |
|---|---|
| Hardware | Kaggle GPU T4 × 2 (`nn.DataParallel`), fp16 AMP + GradScaler |
| Batch | 64 episode/step (32 per GPU) |
| Step | 60.000 (tanpa epoch; tiap step episode baru dari sampler). Terukur ~0,88 s/step di T4 x2 → ~14,7 jam, dipecah ke 2 commit |
| Batas per commit | `SESSION_HOURS = 10,5` jam, lalu berhenti rapi dan simpan `train_state.pt` |
| Jumlah support per episode | 4 / 5 / 6 / 7 / 8 dengan peluang 5 / 10 / 50 / 10 / 25% |
| Optimizer | AdamW, β = (0,9; 0,98), weight decay 0,05 (tanpa decay untuk embedding/bias/LN) |
| LR | 6e-4, warmup 2.000 step, cosine turun ke 5% |
| Grad clip | 1,0 |
| Loss | Cross-entropy rata-rata per slot |
| Eval | T-val subset 1.000 query tiap 2.000 step; full T-val + TR-val di akhir |
| Checkpoint final | Step terakhir (tidak dipilih manual) |
| Resume | `train_state.pt` (tiap 2.000 step + saat batas sesi). Dicari di `/kaggle/working` dan `/kaggle/input`. Teruji: run dipotong lalu dilanjutkan = checksum identik dengan run tanpa putus |

## 6. Reproducibility

- `CUBLAS_WORKSPACE_CONFIG=:4096:8`, `use_deterministic_algorithms(True)`, cuDNN deterministic, TF32 off.
- Batch ke-s = fungsi dari (SEED, s); dropout di-seed per step.
- Sel cek otomatis: 2 run pendek dari awal harus menghasilkan loss dan checksum bobot **identik**; kalau beda, notebook berhenti.
- Checkpoint menyimpan `param_sha256`; notebook submission memverifikasinya sebelum prediksi.
- Identik bit per bit hanya pada hardware dan versi library yang sama (dicatat di `ENV_INFO`).

## 7. Langkah di Kaggle

1. **Commit 1**: tambahkan dataset kompetisi, pilih **GPU T4 x2**, *Save Version → Save & Run All*. Sel 5 harus `IDENTIK`. Sesi berhenti di ±10,5 jam (±step 42.000) dan menyimpan `train_state.pt`.
2. **Commit 2**: di notebook yang sama, *Add Input → Your Work →* output commit 1, lalu *Save & Run All* lagi. Log harus menampilkan `resume dari step ...`. Sisa ±18.000 step ≈ 4,5 jam, lalu evaluasi akhir dan `encoder_task3.pt` tersimpan.
3. Cek `val_report.json` (Acc@2 T-val dan TR-val).
4. Notebook submission: tambahkan dataset kompetisi + output commit 2, *Run All* → `submission.csv`.

## 8. Yang sudah diverifikasi (smoke test CPU, model mini, 40 step)

- Pipeline jalan dari data sampai `submission.csv` (4.700 baris, format sama dengan sample).
- Determinisme: 2 run identik.
- Slot mask menunjuk token MASK; kata terakhir query val tidak ada di support; indeks embedding dalam batas.
- Sampler: ±0,017 detik/batch 64 (bukan bottleneck).
- Kecepatan T4 x2 (run Kaggle pertama): ~0,85-0,88 s/step. Akurasi belum diukur.

## 9. Risiko

- Waktu: 60.000 step ≈ 14,7 jam > batas 12 jam per commit, jadi dipecah ke 2 commit (±15 jam kuota GPU). Jangan menyambung state dari run dengan `TOTAL_STEPS` berbeda (jadwal LR beda).
- Output lebih panjang dari input (48% kata) diprediksi paralel tanpa decoder, jadi kata panjang paling rawan salah. Lihat `val_t_acc2_by_prefix_len` dan analisis error setelah run pertama.
