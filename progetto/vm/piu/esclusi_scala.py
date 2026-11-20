"""Fotogrammi da non usare per HUGS: scala di SMPL oltre +/- SOGLIA dalla mediana (persona coperta dal tavolo o
tagliata, come i 74-84 della prima versione). Scrive 4d_humans/excluded_frames.txt. Uso: python esclusi_scala.py CARTELLA"""
import sys
import numpy as np
SOGLIA = 0.08
d = sys.argv[1]
s = np.load(f"{d}/4d_humans/smpl_optimized_aligned_scale.npz")["scale"]
dev = s / np.median(s) - 1
esclusi = [int(i) for i in np.nonzero(np.abs(dev) > SOGLIA)[0]]
np.savetxt(f"{d}/4d_humans/excluded_frames.txt", np.array(esclusi, int), fmt="%d")
print(f"scala mediana {np.median(s):.3f} su {len(s)} fotogrammi; esclusi {len(esclusi)}: {esclusi}")
