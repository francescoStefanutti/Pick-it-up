"""Seguito di piano.py: quali piani sono orizzontali. Il "giu'" della scena e' la media, sulle telecamere, della
direzione verso il basso dell'immagine (telefono tenuto dritto). Si estraggono 8 piani uno dopo l'altro con la
stessa chiamata di NeuMan, togliendo ogni volta i punti del piano trovato; per ogni piano: angolo con il giu',
punti, quota lungo il giu' rispetto alle telecamere. Poi i piedi, con la mediana della profondita' in una finestra."""
import torch  # prima di open3d, come in export_alignment.py
import imageio
import numpy as np
import sys
sys.path.insert(0, "/data")
from piano import leggi_punti, leggi_telecamere, leggi_profondita, piano, O

np.random.seed(0)
punti = leggi_punti()
(fx, fy, cx, cy), pose = leggi_telecamere()
centri = np.array([-R.T @ t for R, t in pose.values()])
giu = np.mean([R.T @ np.array([0, 1, 0]) for R, t in pose.values()], axis=0)
print(f"giu' medio {np.round(giu / np.linalg.norm(giu), 3)}, coerenza {np.linalg.norm(giu):.3f} (1 = tutte uguali)")
giu /= np.linalg.norm(giu)
quota_tel = np.median(centri @ giu)
resto = np.arange(len(punti))
for k in range(8):
    m, inl = piano(punti[resto])
    sel = punti[resto][inl]
    ang = np.degrees(np.arccos(abs(m[:3] @ giu)))
    print(f"piano {k + 1}: {len(sel)} punti, {ang:5.1f} gradi dall'orizzontale, "
          f"quota sotto le telecamere {np.median(sel @ giu) - quota_tel:+.3f}")
    resto = np.delete(resto, inl)

print("piedi: quota sotto le telecamere (mediana della profondita' 3-12 px sotto il piede)")
for i in range(0, 124, 6):
    nome = f"{i:05d}.png"
    maschera = imageio.imread(f"{O}/segmentations/{nome}.png") == 0
    v = np.where(maschera.any(1))[0].max()
    if v >= maschera.shape[0] - 15:
        continue
    u = np.where(maschera[v])[0]
    d = leggi_profondita(nome)
    fin = d[v + 3:v + 12, max(u.min() - 5, 0):u.max() + 5]
    z = np.median(fin[fin > 0]) if (fin > 0).any() else 0
    if z <= 0:
        continue
    R, t = pose[nome]
    uu = (u.min() + u.max()) / 2
    X = R.T @ (np.array([(uu - cx) / fx * z, (v + 7 - cy) / fy * z, z]) - t)
    print(f"  {nome}: {X @ giu - quota_tel:+.3f}")
