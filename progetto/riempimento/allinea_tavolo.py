"""
allinea_tavolo.py - porta le telecamere del video del tavolo vuoto nel sistema di riferimento della scena (NeuMan).

Il modello COLMAP congiunto (data/neuman/dataset/stanza_congiunto/raddrizzate/sparse, telecamere PINHOLE) contiene
sia i 124 fotogrammi del video principale (principale/NNNNN.png) sia i 114 del tavolo vuoto (tavolo/NNNNN.png), ma in
un sistema di riferimento suo. I fotogrammi del video principale ci sono anche nel modello di NeuMan
(data/neuman/dataset/<SEQ>/sparse), che e' quello della scena: i loro centri di telecamera danno la similitudine
(Umeyama) x_scena = s R x_congiunto + t.
Con quella si portano nella scena le telecamere del tavolo vuoto (posa mondo -> telecamera) e i punti sparsi.
Controlli: scarto dei centri delle telecamere in cm e, dopo l'allineamento, piano del tavolo dei punti del modello
congiunto contro il piano del tavolo di localizza.py (angolo e distanza).

Uso (ambiente cv, dalla cartella ml-hugs), dopo localizza.py:
    python -m progetto.riempimento.allinea_tavolo
"""
import os

import matplotlib.pyplot as plt
import numpy as np

SEQ = "stanza"
CONGIUNTO = f"data/neuman/dataset/{SEQ}_congiunto/raddrizzate/sparse"
SCENA = f"data/neuman/dataset/{SEQ}/sparse"
RAGGIO_TAVOLO_CM = 60          # per il controllo del piano: punti entro questa distanza dal centro dell'oggetto


def leggi_immagini(cartella):
    """images.txt di COLMAP -> {nome: (R mondo->telecamera, t, id della telecamera)}."""
    righe = [l.split() for l in open(f"{cartella}/images.txt") if not l.startswith("#")][::2]
    pose = {}
    for r in righe:
        qw, qx, qy, qz = map(float, r[1:5])
        R = np.array([[1 - 2 * (qy * qy + qz * qz), 2 * (qx * qy - qz * qw), 2 * (qx * qz + qy * qw)],
                      [2 * (qx * qy + qz * qw), 1 - 2 * (qx * qx + qz * qz), 2 * (qy * qz - qx * qw)],
                      [2 * (qx * qz - qy * qw), 2 * (qy * qz + qx * qw), 1 - 2 * (qx * qx + qy * qy)]])
        pose[r[9]] = (R, np.array(list(map(float, r[5:8]))), int(r[8]))
    return pose


congiunto, scena = leggi_immagini(CONGIUNTO), leggi_immagini(SCENA)
centro = lambda p: -p[0].T @ p[1]                                      # centro della telecamera nel mondo: -R^T t

# 1. similitudine dai fotogrammi del video principale presenti in tutti e due i modelli
nomi = sorted(n for n in scena if f"principale/{n}" in congiunto)
A = np.array([centro(congiunto[f"principale/{n}"]) for n in nomi])     # nel modello congiunto
B = np.array([centro(scena[n]) for n in nomi])                          # nella scena
ma, mb = A.mean(0), B.mean(0)
U, S, Vt = np.linalg.svd((B - mb).T @ (A - ma) / len(A))
D = np.eye(3); D[2, 2] = np.sign(np.linalg.det(U @ Vt))               # niente riflessioni
Ru = U @ D @ Vt
s = np.trace(np.diag(S) @ D) / ((A - ma) ** 2).sum(1).mean()
tu = mb - s * Ru @ ma
loc = np.load(f"export/{SEQ}_localizzazione.npz")
cm = float(loc["cm_per_unita"])
scarti = np.linalg.norm(s * A @ Ru.T + tu - B, axis=1) * cm
print(f"Umeyama su {len(nomi)} telecamere: scala {s:.4f}; scarto dei centri medio {scarti.mean():.2f} cm, "
      f"massimo {scarti.max():.2f} cm")

# 2. telecamere del tavolo vuoto nella scena: x_cam = R x_congiunto + t con x_congiunto = R_u^T (x - t_u) / s;
#    moltiplicando la telecamera per s (la proiezione non cambia): R' = R R_u^T, t' = s t - R' t_u
nomi_tavolo = sorted(n for n in congiunto if n.startswith("tavolo/"))
viste = []
for n in nomi_tavolo:
    R, t, _ = congiunto[n]
    V = np.eye(4); V[:3, :3] = R @ Ru.T; V[:3, 3] = s * t - V[:3, :3] @ tu
    viste.append(V)
viste = np.array(viste)
cam = [l.split() for l in open(f"{CONGIUNTO}/cameras.txt") if not l.startswith("#")]
cam = {int(c[0]): c for c in cam}[congiunto[nomi_tavolo[0]][2]]        # telecamera del tavolo vuoto
L, H = int(cam[2]), int(cam[3]); fx, fy, cx, cy = map(float, cam[4:8])
K = np.array([[fx, 0, cx], [0, fy, cy], [0, 0, 1]])

# punti sparsi del modello congiunto, nella scena
p = [l.split() for l in open(f"{CONGIUNTO}/points3D.txt") if not l.startswith("#")]
xyz = np.array([[float(v) for v in r[1:4]] for r in p]) @ (s * Ru).T + tu
rgb = np.array([[float(v) for v in r[4:7]] for r in p]) / 255

# 3. controllo del piano: punti del modello congiunto vicini al piano del tavolo di localizza.py, attorno all'oggetto
n, p0, c0 = loc["normale_tavolo"], loc["punto_tavolo"], loc["centro_scatola"]
h = (xyz - p0) @ n
r = np.linalg.norm((xyz - c0) - np.outer((xyz - c0) @ n, n), axis=1)
vicini = xyz[(np.abs(h) < 3 / cm) & (r < RAGGIO_TAVOLO_CM / cm)]
for _ in range(3):                                                     # piano ai minimi quadrati, via i punti lontani
    q0 = vicini.mean(0)
    nq = np.linalg.svd(vicini - q0, full_matrices=False)[2][-1]
    d = (vicini - q0) @ nq
    vicini = vicini[np.abs(d) < 2.5 * d.std()]
nq = nq if nq @ n > 0 else -nq
print(f"piano del tavolo dal modello congiunto ({len(vicini)} punti): {np.degrees(np.arccos(nq @ n)):.2f} gradi "
      f"dal piano di localizza.py, a {(q0 - p0) @ n * cm * 10:+.1f} mm in altezza")

np.savez(f"export/{SEQ}_tavolo_vuoto_camere.npz", nomi=np.array(nomi_tavolo), viste=viste, K=K, larghezza=L,
         altezza=H, punti=xyz, colori=rgb, scala=s, rotazione=Ru, traslazione=tu)
print(f"salvato export/{SEQ}_tavolo_vuoto_camere.npz: {len(nomi_tavolo)} telecamere, {len(xyz)} punti")

# immagine di controllo, vista dall'alto: telecamere del video principale (scena e congiunto allineato),
# telecamere del tavolo vuoto, punti vicini al tavolo
e1 = np.cross(n, [1, 0, 0]); e1 /= np.linalg.norm(e1); e2 = np.cross(n, e1)
alto = lambda X: ((X - c0) @ e1 * cm, (X - c0) @ e2 * cm)
plt.figure(figsize=(8, 8))
plt.scatter(*alto(xyz[(np.abs(h) < 3 / cm) & (r < 150 / cm)]), s=1, c="gray", label="punti vicini al piano del tavolo")
plt.scatter(*alto(B), s=25, c="blue", label="video principale (NeuMan)")
plt.scatter(*alto(s * A @ Ru.T + tu), s=8, c="cyan", label="video principale (congiunto, allineato)")
plt.scatter(*alto(np.array([-V[:3, :3].T @ V[:3, 3] for V in viste])), s=12, c="red", label="tavolo vuoto")
plt.scatter(0, 0, s=150, c="magenta", marker="*", label="oggetto")
plt.gca().set_aspect("equal"); plt.legend(fontsize=8); plt.xlabel("cm"); plt.ylabel("cm")
os.makedirs("output/progetto/riempimento", exist_ok=True)
plt.savefig("output/progetto/riempimento/allineamento.png", bbox_inches="tight", dpi=80)
print("immagine: output/progetto/riempimento/allineamento.png")
