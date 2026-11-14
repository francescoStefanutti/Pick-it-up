"""
localizza.py - dove sta l'oggetto selezionato, com'e' orientato, su cosa poggia e dove prenderlo.

Parte dall'idea di localizzazione.py di Ludovica (pulizia con la mediana, centro, assi con la PCA,
disegno di controllo) e la porta dai punti di COLMAP alle gaussiane. Una gaussiana ha due cose in
piu' di un punto: l'opacita' (quanto si vede) e la forma Sigma_i (e' una piccola nuvola).

Passi:
  A. pulizia; centro e covarianza pesati con l'opacita', con la forma di ogni gaussiana
  B. piano d'appoggio (il tavolo) con RANSAC: la sua normale e' il "su"
  C. assi dritti: verticale = normale del tavolo, i due orizzontali con la PCA sul piano
  D. punto di presa sul lato rivolto alla persona, a meta' altezza

Uso (ambiente cv, dalla cartella ml-hugs):
    python -m progetto.localizzazione.localizza
"""
import glob
import os

import matplotlib.pyplot as plt
import numpy as np
import torch

from progetto.comune.render_gsplat import camera_from_npz, covariances

SEQ = "lab"
CM_PER_UNITA = 12          # scala di lab: circa 12 cm per unita'
FOTO = 56                  # fotogramma per la posizione della persona e per il disegno di controllo

scena = np.load(f"export/{SEQ}_scena.npz")
scelti = np.load(f"export/{SEQ}_selezione_scatola.npy")   # una voce vero/falso per ogni gaussiana della scena

# gaussiane dell'oggetto: centro, opacita', dimensioni e rotazione
xyz = scena["scene_xyz"][scelti]
opacita = scena["scene_opacity"][scelti, 0]
scale = np.abs(scena["scene_scales"][scelti])
rotq = scena["scene_rotq"][scelti]

# ---------------------------------------------------------------------------------------------
# A1. pulizia: via le quasi trasparenti, poi (come Ludovica) quelle lontane dalla mediana
tieni = opacita >= 0.1
mediano = np.median(xyz[tieni], axis=0)
d = np.linalg.norm(xyz - mediano, axis=1)
tieni &= d < 3 * np.median(d[tieni])

# ---------------------------------------------------------------------------------------------
# B. il tavolo
# B1. "su" approssimativo dalle telecamere: chi filma tiene il telefono dritto. L'asse y della
#     telecamera punta in basso nell'immagine, quindi il suo "su" nel mondo e' -(riga 1 di R).
su_tel = np.mean([-camera_from_npz(np.load(f))["viewmat"][1, :3].cpu().numpy()
                  for f in glob.glob(f"export/{SEQ}_fotogrammi/*.npz")], axis=0)
su_tel /= np.linalg.norm(su_tel)

# B2. candidati: gaussiane solide della scena, non dell'oggetto, attorno alla base dell'oggetto
h_ogg = (xyz[tieni] - mediano) @ su_tel                                    # altezza delle gaussiane dell'oggetto
fondo, cima = np.percentile(h_ogg, [2, 98])
r_ogg = np.percentile(np.linalg.norm(xyz[tieni] - mediano - np.outer(h_ogg, su_tel), axis=1), 98)
tutte = scena["scene_xyz"] - mediano
h = tutte @ su_tel                                                          # altezza di ogni gaussiana
r = np.linalg.norm(tutte - np.outer(h, su_tel), axis=1)                     # distanza orizzontale
cand = scena["scene_xyz"][~scelti & (scena["scene_opacity"][:, 0] > 0.5)
                          & (np.abs(h - fondo) < 0.5 * (cima - fondo)) & (r < 2 * r_ogg)]

# B3. RANSAC: tanti piani per 3 punti a caso; tra quelli quasi orizzontali vince quello con piu' candidati vicini
tol = 0.03 * max(cima - fondo, 2 * r_ogg)                                   # "vicino al piano"
rng = np.random.default_rng(0)
migliori = None
for _ in range(300):
    a, b, c = cand[rng.choice(len(cand), 3, replace=False)]
    n = np.cross(b - a, c - a)                                              # normale del piano per a, b, c
    if np.linalg.norm(n) == 0:
        continue
    n /= np.linalg.norm(n)
    if abs(n @ su_tel) < np.cos(np.radians(30)):                            # troppo inclinato: muro o tenda
        continue
    vicini = np.abs((cand - a) @ n) < tol
    if migliori is None or vicini.sum() > migliori.sum():
        migliori = vicini
assert migliori is not None, "nessun piano d'appoggio trovato"
# piano rifinito con tutti i punti vicini: passa per la loro media, normale = direzione di minima dispersione
p_tavolo = cand[migliori].mean(axis=0)
normale = np.linalg.svd(cand[migliori] - p_tavolo, full_matrices=False)[2][-1]
if normale @ su_tel < 0:
    normale = -normale

# B4. via le gaussiane dell'oggetto che stanno sul tavolo o sotto
tieni &= (xyz - p_tavolo) @ normale > 2 * tol
xyz, opacita, scale, rotq = xyz[tieni], opacita[tieni], scale[tieni], rotq[tieni]
print(f"{scelti.sum()} gaussiane scelte, {len(xyz)} dopo la pulizia; "
      f"tavolo: {migliori.sum()} gaussiane, {np.degrees(np.arccos(normale @ su_tel)):.1f} gradi dal 'su' delle telecamere")

# ---------------------------------------------------------------------------------------------
# A2. centro pesato con l'opacita': le gaussiane che si vedono di piu' contano di piu'
w = opacita / opacita.sum()
centro = w @ xyz

# covarianza dell'oggetto = sparsita' dei centri + forma di ogni gaussiana (Sigma_i = R S^2 R^T)
sigma = covariances(torch.from_numpy(scale), torch.from_numpy(rotq)).numpy()
dist = xyz - centro
C = (w[:, None] * dist).T @ dist + (w[:, None, None] * sigma).sum(axis=0)

# ---------------------------------------------------------------------------------------------
# C. assi dritti: il verticale e' la normale del tavolo; i due orizzontali escono dalla PCA
#    della covarianza schiacciata sul piano orizzontale
P = np.eye(3) - np.outer(normale, normale)                                  # toglie la componente verticale
_, vettori = np.linalg.eigh(P @ C @ P)
asse1 = vettori[:, -1] - (vettori[:, -1] @ normale) * normale               # orizzontale piu' lungo
asse1 /= np.linalg.norm(asse1)
asse2 = np.cross(normale, asse1)                                            # orizzontale perpendicolare
assi = np.stack([asse1, asse2, normale], axis=1)                            # colonne: lungo, corto, su

# dimensioni lungo ogni asse: dal 2% al 98% delle posizioni; in verticale si parte dal tavolo
coord = dist @ assi
lo, hi = np.percentile(coord, [2, 98], axis=0)
lo[2] = (p_tavolo - centro) @ normale
dimensioni = hi - lo
centro_scatola = centro + assi @ ((lo + hi) / 2)                            # a meta' altezza sopra il tavolo

# ---------------------------------------------------------------------------------------------
# D. punto di presa: sul lato rivolto alla persona, a meta' altezza (l'altezza del centro della scatola)
f = np.load(f"export/{SEQ}_fotogrammi/{FOTO:05d}.npz")
verso = f["human_xyz"].mean(axis=0) - centro_scatola                        # dall'oggetto alla persona
verso -= (verso @ normale) * normale                                        # solo la parte orizzontale
verso /= np.linalg.norm(verso)
if min(dimensioni[:2]) > 0.85 * max(dimensioni[:2]):
    t = dimensioni[:2].mean() / 2                                           # oggetto tondo: un raggio
else:
    l = np.abs(assi[:, :2].T @ verso)                                       # scatola: primo lato incontrato
    t = min(dimensioni[0] / 2 / max(l[0], 1e-9), dimensioni[1] / 2 / max(l[1], 1e-9))
punto_presa = centro_scatola + t * verso
avvicinamento = -verso                                                      # la mano si muove verso l'oggetto

print("centro:", np.round(centro_scatola, 2), " dimensioni (cm):", np.round(dimensioni * CM_PER_UNITA),
      " punto di presa:", np.round(punto_presa, 2))
np.savez(f"export/{SEQ}_localizzazione.npz", centro=centro, centro_scatola=centro_scatola, assi=assi,
         dimensioni=dimensioni, normale_tavolo=normale, punto_tavolo=p_tavolo,
         punto_presa=punto_presa, avvicinamento=avvicinamento)

# ---------------------------------------------------------------------------------------------
# controllo: assi (rosso, verde = orizzontali; blu = su) e presa (magenta) disegnati su una foto
cam = camera_from_npz(f)
V, K = cam["viewmat"].cpu().numpy(), cam["K"].cpu().numpy()
lungo = max(dimensioni)
estremi = np.vstack([centro_scatola, centro_scatola + (assi * dimensioni / 2).T,
                     punto_presa + verso * 0.5 * lungo, punto_presa])
p = estremi @ V[:3, :3].T + V[:3, 3]                                        # mondo -> telecamera
u = K[0, 0] * p[:, 0] / p[:, 2] + K[0, 2]                                   # telecamera -> pixel
v = K[1, 1] * p[:, 1] / p[:, 2] + K[1, 2]
plt.imshow(f["image"])
for k, colore in enumerate(["red", "lime", "blue"]):
    plt.plot([u[0], u[k + 1]], [v[0], v[k + 1]], c=colore, lw=2)
plt.plot([u[4], u[5]], [v[4], v[5]], c="magenta", lw=2)
plt.scatter(u[5], v[5], s=120, c="magenta", marker="*")
os.makedirs("output/progetto/localizzazione", exist_ok=True)
plt.savefig(f"output/progetto/localizzazione/localizzazione_{SEQ}.png")