#!/bin/bash
# Dentro il container neuman, prima dei passi 5-10: le nostre correzioni a NeuMan (vedi NOTE.md, 18 novembre).
#  - export_alignment.py: piano del pavimento = piano orizzontale piu' basso, una persona per fotogramma;
#  - models/smpl.py: SMPL 1.1.0 ha 300 componenti di forma, si tengono le prime 10 (come smpl.diff).
set -e
cp /data/correzioni/export_alignment.py /neuman/preprocess/export_alignment.py
F=$(find /neuman -path "*models/smpl.py" | head -1)
python - "$F" <<'PY'
import sys
f = sys.argv[1]; s = open(f).read()
vecchio = "to_tensor(to_np(data_struct.shapedirs), dtype=dtype, device=device))"
nuovo = "to_tensor(to_np(data_struct.shapedirs)[:, :, :10], dtype=dtype, device=device))"
if nuovo not in s:
    assert s.count(vecchio) == 1, "riga di shapedirs non trovata"
    open(f, "w").write(s.replace(vecchio, nuovo))
print("correzioni applicate:", f)
PY
