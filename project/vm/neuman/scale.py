"""Scala del passo 9 per ogni fotogramma, accanto a dove finisce in basso la maschera della persona:
'bordo' se tocca il fondo dell'immagine, altrimenti la quota sotto le telecamere del punto sotto il piede
(circa 3,1 = pavimento, circa 1,4 = bordo del tavolo che copre le gambe)."""
import torch  # prima di open3d (libstdc++ di conda)
import imageio
import numpy as np
import sys
sys.path.insert(0, "/data")
from piano import leggi_telecamere, leggi_profondita, O

al = np.load(f"{O}/alignments.npy", allow_pickle=True).item()
(fx, fy, cx, cy), pose = leggi_telecamere()
giu = np.mean([R.T @ np.array([0, 1, 0]) for R, t in pose.values()], axis=0)
giu /= np.linalg.norm(giu)
quota_tel = np.median([(-R.T @ t) @ giu for R, t in pose.values()])
righe = []
for nome in sorted(al):
    s = np.linalg.norm(al[nome][:3, :3], axis=1).mean()
    m = imageio.imread(f"{O}/segmentations/{nome}.png") == 0
    v = np.where(m.any(1))[0].max()
    piede = "bordo"
    if v < m.shape[0] - 15:
        u = np.where(m[v])[0]
        d = leggi_profondita(nome)
        f = d[v + 3:v + 12, max(u.min() - 5, 0):u.max() + 5]
        if (f > 0).any():
            z = np.median(f[f > 0]); R, t = pose[nome]
            X = R.T @ (np.array([((u.min() + u.max()) / 2 - cx) / fx * z, (v + 7 - cy) / fy * z, z]) - t)
            piede = f"{X @ giu - quota_tel:.2f}"
    righe.append((nome[:5], s, piede))
med = np.median([r[1] for r in righe])
for n, s, p in righe:
    print(f"{n} scala {s:.3f} ({100 * (s / med - 1):+5.1f}%) piede {p}")
