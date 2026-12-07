## Desain v2 (rujukan utama mulai Langkah 2a)
Tiga perubahan dari Desain v1, semuanya dari bukti data atau pelajaran model Hafizh:

1. **Kepala CTC per huruf input (`HEAD="ctc"`, utama).** Tiap huruf input kata query mendapat `R_FRAMES=2` token frame, ditambah `E_FRAMES=2` frame di akhir kata. Setiap frame mengeluarkan blank atau satu huruf a-z. Loss = `F.ctc_loss` (penjajaran laten, **bukan label buatan**). Alasan: 47% kata bertambah panjang dan sisipannya sering di tengah (Langkah 0b); slot tetap salah sejajar setelah titik sisipan, frame per huruf tidak. Target mustahil 0,15% (`zero_infinity=True`).
2. **Supervisi padat (multi-query).** Satu urutan = K support terlihat + **M query tertutup** (`M_CHOICES=(1,1,2,3,4)`), **semua kata** tiap query dilatih, kata terakhir diberi bobot `LAST_W=2`. Model Hafizh hanya melatih 1 kata per urutan ±1.000 token; ini memberi ±10-20 kata berlabel per urutan. Inferensi tetap M=1 (satu query per urutan).
3. **Fitur sejajar monoton (FAQ 18, `USE_ALIGN_FEAT`).** Untuk tiap huruf output support, `align_monotone(x, y)` menghitung huruf input sumbernya (LCS huruf sama sebagai jangkar, celah dipasangkan dari depan, kelebihan huruf output menempel sebagai sisipan). Field `al_x` (huruf sumber), `al_r` (0 = keluaran pertama huruf itu, 1.. = sisipan), `al_pos`, `al_back`. **Frame query memakai field dan tabel embedding yang sama** (al_x = huruf input frame, al_r = sub-indeks frame), sehingga attention bisa langsung mencocokkan "huruf input `e` di support menghasilkan apa" dengan frame `e` di query. Ini fitur input yang dihitung otomatis untuk semua data, bukan label atau prediksi.

Tambahan:
- `HEAD="slot"` (Desain v1: 22 slot + kepala Δ) tetap ada sebagai **run B** dan cadangan. Kepala Δ di token `[LEN]` untuk CTC **dimatikan** (`LEN_W_CTC=0`, aturan 9).
- **EMA bobot** (`EMA_DECAY=0,999`) dipakai untuk evaluasi dan checkpoint.
- Kelas CTC: 0 = blank, 1..26 = a..z. Log-softmax dan CTC loss selalu float32.
- Decode CTC (satu forward pass): pred_1 = greedy (argmax per frame, gabungkan berulang, buang blank). pred_2 dibandingkan di validasi: (a) prefix beam search lebar 8 atas peluang frame, ambil kata kedua; (b) ganti satu frame paling ragu. Kosong -> huruf a-z berprobabilitas tertinggi di frame mana pun (keluaran model, aturan 8; dihitung).
- `score_word(...)`: log-peluang sembarang kata di bawah model (CTC: -ctc_loss; slot: jumlah log-peluang) untuk ensembel tingkat kata di Langkah 6.

**Urutan token:**
```
[CLS] sup1 | ... | supK  [Q] qA kata1 ␣ kata2 ... [ANS] [LEN] blok1 [LEN] blok2 ...  [Q] qB ... [ANS] ...
blok (ctc)  = untuk tiap huruf input j: 2 frame (sub-indeks 0,1), lalu 2 frame akhir  -> 2n+2 token
blok (slot) = 22 slot (Desain v1)
```
**Model:** ±25M (d 448, 10 layer, 8 head, ff 1280), dropout 0,1, AdamW wd 0,05, LR puncak 5e-4, warmup 2.000, cosine berbasis waktu sampai `MAX_MINUTES`. Lebih besar (512/12) hanya jika uji kecepatan Kaggle cukup.
**Run:** A = Kaggle T4x2, CTC, 11 jam (malam). B = laptop, slot, semalam. C (opsional) = Kaggle Kamis siang, pemenang A/B dengan seed/ukuran lain.

## Desain v1 (format Langkah 1; masih berlaku untuk HEAD="slot" dan field lama)
Folder kerja baru: `DATAVIDIA_Task-3/fahmi_encoder/`. Jangan mengubah `model.py`, NB1, NB2 lama (arsip). Komponen yang sudah teruji di `model.py` lama (RoPE, RMSNorm, Block, packing batch, loop latih, checkpoint) **disalin** ke `enc_model.py` lalu diubah.

**Urutan token satu episode** (satu karakter = satu token):
```
[CLS] sup1 | sup2 | ... | supK [Q] q1 q2 ... qn [ANS] [LEN_1] s s ... s [LEN_2] s ... s ... [LEN_n] s ... s
sup  = x1 > y1 ␣ x2 > y2 ...          (kata input, panah, kata output)
s    = slot jawaban, MAX_SLOTS = 22 slot per kata query
```
**Embedding per token** (dijumlahkan):
- `tok` (huruf/simbol), `role` (CLS/sup-in/sup-out/query/len/slot/sep), `word_idx` (urutan kata dalam kalimat, 1..), `pos_front` (posisi huruf dari depan dalam katanya), `pos_back` (posisi dari belakang).
- **Fitur pasangan support (FAQ 18, saklar `USE_PAIR_FEATS`)**: pada huruf output y ke-k: huruf input sejajar depan x[k] dan sejajar belakang x[-1-k] (atau "tidak ada"), geseran `(y[k]-x[k]) mod 26` (atau "tidak ada"), dan kelas Δpanjang pasangan itu (clip -4..+12). Huruf input diberi Δpanjang pasangannya.
- **Fitur slot**: slot ke-k kata query i diberi huruf input sejajar q_i[k] (atau "tidak ada"), `pos_front = k`, dan jarak ke ujung input `len(q_i)-1-k` (bisa negatif, digeser supaya ≥ 0). Token `[LEN_i]` diberi `word_idx = i` dan panjang input q_i.
- Posisi urutan: RoPE seperti model lama.

**Kepala output**:
- Kepala Δpanjang di token `[LEN_i]`: 17 kelas (Δ = -4..+12, di-clip).
- Kepala huruf di slot: 27 kelas (a-z + END). Target: huruf output, END di posisi `len(y)`, sisanya diabaikan (-100).
- Loss = CE slot + `LEN_W` x CE Δpanjang, dihitung untuk **semua kata query**; kata terakhir diberi bobot `LAST_W` (awal 2,0).

**Decode (satu forward pass, tanpa mask-predict)**:
- Cara P1: L = len(input) + argmax Δ; huruf = argmax a-z di slot 0..L-1.
- Kandidat pred_2 (dipilih dengan validasi di Langkah 5): (a) Δ kedua dengan huruf argmax; (b) ganti satu huruf di slot paling ragu; (c) skor gabungan = log P(Δ) + Σ log P(huruf) atas kandidat {Δ top-3} x {argmax, ganti 1 huruf}, ambil 2 kata berbeda teratas.
- Kalau kata kosong: ambil huruf a-z berprobabilitas tertinggi di frame/slot mana pun (keluaran model, aturan 8); catat berapa kali terjadi.

**Ukuran awal (run A)**: d_model 448, 10 layer, 8 head, d_ff 1280 (±25M), dropout 0,1, AdamW wd 0,05, LR puncak 5e-4, warmup 2.000, cosine ke 1e-5, **tanpa resume dengan LR naik**. Episode: K support dipilih acak dari {6,6,6,8,12} kalimat mesin yang sama, query = 1 kalimat lain yang dipotong di batas kata acak (FAQ 13), urutan support diacak. Batch dikemas per jumlah token (`TOKENS_PER_BATCH`), urutan dibatasi `MAX_LEN` (support terakhir dibuang kalau terlalu panjang).

**Validasi**: pakai ulang `fahmi/artifacts/split.json`, `val_T.pkl` (1.530 episode, 6 support + 5 query = 7.650 query) dan `val_TR.pkl` (1.530 episode, 12 support + 1 query). Skor gabungan = 0,9 x T + 0,1 x TR (sesuai porsi query test). Selama latihan: subset tetap 2.000 query T + 300 TR. Patokan pembanding: model decoder lama 64,05% di set yang sama (tidak sah, hanya acuan), dan baseline salin kata terakhir.

