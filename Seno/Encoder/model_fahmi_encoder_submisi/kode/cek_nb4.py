"""cek_nb4.py - cek statis kepatuhan NB4 (04_encoder_submission.ipynb) + enc_model.py.

Jalankan dari fahmi_encoder/:  python cek_nb4.py [notebook]
Gagal (exit 1) bila ditemukan: path absolut Windows/laptop, pip install, torch.compile, is_causal=True, mask kausal,
modul decoder, kode latihan (optimizer, backward, step optimizer, GradScaler, train()), daftar task_id tertulis tangan,
atau keluaran tersimpan di notebook sumber.
"""
import json
import os
import re
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
NB = os.path.join(HERE, sys.argv[1] if len(sys.argv) > 1 else '04_encoder_submission.ipynb')

nb = json.load(open(NB, encoding='utf-8'))
nb_src = '\n'.join(''.join(c['source']) for c in nb['cells'] if c['cell_type'] == 'code')
enc_src = open(os.path.join(HERE, 'enc_model.py'), encoding='utf-8').read()

COMMON = {
    'path absolut Windows/laptop': re.compile(r'(?<![A-Za-z])[A-Za-z]:[\\/]{1,2}[A-Za-z_]|/Users/|AcerPredator'),
    'pip install': re.compile(r'pip\s+install'),
    'torch.compile': re.compile(r'torch\.compile'),
    'is_causal=True': re.compile(r'is_causal\s*=\s*True'),
    'mask kausal': re.compile(r'\btril\b|\btriu\b|causal_mask|generate_square_subsequent_mask'),
    'modul decoder (GRU/LSTM/RNN/TransformerDecoder)': re.compile(r'nn\.(GRU|LSTM|RNN|TransformerDecoder)\b'),
}
NB_ONLY = {
    'kode latihan (optim/backward/GradScaler/.train())': re.compile(
        r'torch\.optim|\.backward\(|GradScaler|\bopt\.step|\.train\(\s*\)|enc_loss|sample_train_episode'),
    'task_id tertulis tangan': re.compile(r"""['"](TR?\d{3,}[^'"]*)['"]"""),
}

fails = []
for fname, src, pats in (('04_encoder_submission.ipynb', nb_src, {**COMMON, **NB_ONLY}), ('enc_model.py', enc_src, COMMON)):
    for name, pat in pats.items():
        hits = [(i + 1, ln.strip()[:90]) for i, ln in enumerate(src.splitlines()) if pat.search(ln) and 're.search(' not in ln]   # baris pola regex cek = bukan pemakaian
        print(f'{fname:<30s} {name:<52s} {"OK" if not hits else "GAGAL " + str(hits[:3])}')
        if hits:
            fails.append((fname, name))
ok = 'is_causal=False' in enc_src
print(f'{"enc_model.py":<30s} {"SDPA is_causal=False dipakai":<52s} {"OK" if ok else "GAGAL"}')
if not ok:
    fails.append(('enc_model.py', 'is_causal=False'))
n_out = sum(len(c.get('outputs', [])) for c in nb['cells'] if c['cell_type'] == 'code')
print(f'{"04_encoder_submission.ipynb":<30s} {"tanpa keluaran tersimpan (notebook sumber)":<52s} '
      f'{"OK" if n_out == 0 else f"GAGAL ({n_out})"}')
if n_out:
    fails.append(('nb', 'outputs'))
print('\nHASIL:', 'SEMUA LULUS' if not fails else f'{len(fails)} GAGAL {fails}')
sys.exit(1 if fails else 0)
