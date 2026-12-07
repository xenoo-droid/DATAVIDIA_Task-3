# Model Fahmi (encoder-only, CTC) - versi submission

Model yang menghasilkan `submission/sub_final_20261203_1235.csv` (Datavidia 11.0 / Arkavidia Task-3).
Folder ini hanya berisi versi submission, supaya mudah dibaca dan diubah. Bukan seluruh riwayat kerja.

## Ringkas model
- Encoder Transformer dua arah (tanpa decoder, tanpa mask kausal): 10 layer, d_model 512, 8 head, d_ff 1408, ±25,15 juta parameter, RoPE, RMSNorm.
- Satu urutan = kalimat support + kalimat query (kata terakhir disembunyikan). Fitur input tambahan (huruf sejajar, geseran, selisih panjang pasangan support) dihitung otomatis untuk semua data.
- Kepala CTC: 2 frame per huruf input + 2 frame akhir (blank=0, a-z=1..26). pred_1 = greedy CTC, pred_2 = "flip" (kata terbaik kedua dari frame paling tidak yakin). Satu forward pass.
- Bobot: `bobot/A_best.pt` (EMA langkah 57.000 dari run Kaggle T4 x2, 67.075 langkah, 660 menit, fp16).
- Validasi penuh (val_T 7.650, val_TR 1.530): Acc@2 T 53,99%, TR 55,36%, skor 0,9T + 0,1TR = 0,5412 (SE ±0,0053).
- Rincian desain: `DESAIN_MODEL.md`. Aturan lomba yang berlaku: `ATURAN_WAJIB.md` (baca dulu sebelum mengubah apa pun).

## Isi folder
| Berkas | Fungsi |
|---|---|
| `kode/enc_model.py` | Seluruh kode model: format input, fitur, generator episode, model, loss CTC, decode |
| `kode/cek_nb4.py` | Pemeriksa kepatuhan notebook (tanpa decoder, tanpa is_causal=True, dll.) |
| `notebook/03_encoder_training_kaggle.ipynb` | Notebook latihan (versi Kaggle, mandiri, konfigurasi di sel ke-4) |
| `notebook/04_encoder_submission.ipynb` | Notebook validasi + prediksi test + pembangkit submission |
| `bobot/A_best.pt` | Bobot EMA terbaik (100 MB) |
| `data/` | `split.json` (pembagian mesin latih/val), `val_T.pkl`, `val_TR.pkl` (turunan dari `train.csv`; data lomba, jangan dibagikan ke luar tim) |
| `log/` | Log latihan (`train_log_A.csv`, `kaggle_log_A.txt`, kurva), tabel validasi Langkah 5 dan 6 |
| `submission/` | Berkas yang di-submit |

Tidak disertakan: `train.csv`, `test.csv`, `sample_submission.csv` (pakai salinan sendiri dari `Task3/dataset/`), `A_last.pt` (402 MB, state optimizer untuk lanjut latih; minta bila perlu), checkpoint lain, notebook uji.

## Cara menjalankan ulang
1. Taruh `train.csv`, `test.csv`, `sample_submission.csv` di tempat yang bisa ditemukan notebook (notebook mencari berkas menurut NAMA di folder ini dan di atasnya, dan di `/kaggle/input`).
2. Buka `notebook/04_encoder_submission.ipynb`. Di sel konfigurasi (sel ke-4): `RUN_VALIDATION=False`, `RUN_TEST=True`, `RUN_FINAL_SUBMISSION=True`, `FINAL_SOURCE='model'` (forward pass ulang). Cukup kandidat `A_best`; baris kandidat lain boleh dihapus.
3. Keluaran: berkas di folder `submissions/` (dibuat otomatis) dan md5 dari dua kali prediksi (harus sama).
4. Latih ulang (bila ingin): `notebook/03_encoder_training_kaggle.ipynb` di Kaggle T4 x2, input dataset privat (`split.json`, `val_T.pkl`, `val_TR.pkl`) + data kompetisi. Satu run 11 jam. Jangan ubah `enc_model.py` tanpa menjalankan ulang pemeriksaan.

CATATAN JUJUR: struktur folder ini berbeda dari folder kerja asli, dan jalur jalankan ulang di atas belum diuji dari folder ini (pencarian berkas bergantung pada fungsi `find_file` rekursif di `enc_model.py`). Kalau ada yang tidak ketemu, taruh `enc_model.py`, `A_best.pt`, dan data satu folder dengan notebook.

## Aturan yang harus dijaga saat mengubah
- Tidak ada komponen decoder, tidak ada data sintetis atau eksternal, tidak ada latihan di waktu inferensi (TTT), support test tidak boleh dipakai memperbarui bobot.
- Prediksi harus keluar langsung dari forward pass model. Beam search, TTA, dan ensembel adalah area abu-abu (belum ada jawaban panitia); model ini sengaja tidak memakainya.
- Jangan menyetel model dari skor leaderboard (GT tidak boleh diperkirakan dari skor).
- Kuota submission 3 per hari untuk seluruh tim.
- Dataset lomba yang diunggah ke Kaggle harus privat.
