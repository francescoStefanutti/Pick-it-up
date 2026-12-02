"""
metro.py - porta il modello COLMAP di stanza2 in metri, nel riferimento delle misure prese col metro.

Riferimento (guardando il tavolo come nel primo fotogramma di A): origine nell'angolo del piano in basso a destra (AD,
avanti-destra), asse x lungo il lato corto l1 verso il fondo, asse y lungo il lato lungo l2 verso sinistra, z in su
(x, y, z destrorso). Piano del tavolo a z = 0, pavimento a z = -ALTEZZA. Unita': metri, come SMPL.
Angoli: AD (0, 0), FD (l1, 0), AS (0, l2), FS (l1, l2)  (A/F = avanti/fondo, S/D = sinistra/destra).

Passi:
  1. ogni angolo del tavolo, cliccato in piu' viste (CLIC, pixel delle immagini raddrizzate), si triangola con la DLT;
     scarto di riproiezione per vista;
  2. similitudine di Umeyama dagli angoli triangolati (unita' di COLMAP) agli angoli misurati: x_m = s R x_c + t;
     controlli: scarto di ogni angolo in cm, lati e diagonali, rapporto l2/l1 (non dipende dalla scala);
  3. controlli con i punti sparsi: piano del tavolo (angolo con z, altezza), pavimento (altezza contro -ALTEZZA),
     posizione degli oggetti (centro dei punti sopra il tavolo attorno alla posizione misurata);
  4. modello COLMAP in metri (cameras.txt, images.txt, points3D.txt) e export/<SEQ>_riferimento.npz;
     immagine di controllo con angoli e oggetti misurati proiettati in due viste.

Uso (ambiente cv, dalla cartella ml-hugs), dopo progetto.colmap.congiunto:
    python -m progetto.riferimento.metro
"""
import os
import shutil

import imageio.v2 as imageio
import matplotlib.pyplot as plt
import numpy as np

SEQ = "stanza2"
MODELLO = f"data/{SEQ}/colmap/raddrizzate/sparse"
IMMAGINI = f"data/{SEQ}/colmap/raddrizzate/images"
USCITA = f"data/{SEQ}/colmap/metrico"

# misure col metro, in cm (fogli A4 21,0 x 29,7 e A3 29,7 x 42,0)
L1 = 42.0 + 7.3                 # lato corto: lunghezza dell'A3 + 7,3
L2 = 3 * 42.0 + 3.0             # lato lungo: tre volte la lunghezza dell'A3 + 3
ALTEZZA = 42.0 + 32.0           # dal pavimento alla superficie del piano
# oggetti: centro della base (x lungo l1 dal bordo davanti, y lungo l2 dal bordo destro) e dimensioni
# (lungo x, lungo y, altezza); la scatola e il flacone hanno il lato lungo parallelo a l2
OGGETTI = {"scatola":   {"centro": (21.0, 29.7),       "dimensioni": (9.0, 10.6, 8.6)},
           "borraccia": {"centro": (21.0, L2 / 2),     "dimensioni": (7.0, 7.0, 26.4)},
           "flacone":   {"centro": (21.0, L2 - 29.7),  "dimensioni": (5.8, 9.5, 22.3)}}
ANGOLI = {"AD": (0, 0), "FD": (L1, 0), "AS": (0, L2), "FS": (L1, L2)}

# angoli del piano del tavolo cliccati (u, v) nelle immagini raddrizzate di A
CLIC = {"AS": {"A/00000.png": (62, 1010), "A/02983.png": (130, 951), "A/02880.png": (4, 893),
               "A/00449.png": (45, 718), "A/03120.png": (482, 841)},
        "AD": {"A/00000.png": (1053, 1016), "A/02983.png": (832, 1388), "A/02880.png": (944, 1138),
               "A/00449.png": (456, 1475), "A/03120.png": (210, 1557)},
        "FS": {"A/00000.png": (178, 903), "A/02983.png": (445, 887), "A/00604.png": (1012, 700),
               "A/03120.png": (867, 835)},
        "FD": {"A/00000.png": (985, 903), "A/00604.png": (727, 1505), "A/00693.png": (368, 1305)}}
VISTE_CONTROLLO = ["A/00000.png", "A/00604.png"]


def rotazione(q):
    """Quaternione (w, x, y, z) di COLMAP -> matrice di rotazione."""
    w, x, y, z = q
    return np.array([[1 - 2 * (y * y + z * z), 2 * (x * y - z * w), 2 * (x * z + y * w)],
                     [2 * (x * y + z * w), 1 - 2 * (x * x + z * z), 2 * (y * z - x * w)],
                     [2 * (x * z - y * w), 2 * (y * z + x * w), 1 - 2 * (x * x + y * y)]])


def quaternione(R):
    """Matrice di rotazione -> quaternione (w, x, y, z) con w >= 0."""
    w = np.sqrt(max(1 + np.trace(R), 1e-12)) / 2
    q = np.array([w, (R[2, 1] - R[1, 2]) / (4 * w), (R[0, 2] - R[2, 0]) / (4 * w), (R[1, 0] - R[0, 1]) / (4 * w)])
    return q / np.linalg.norm(q)


# ---------- lettura del modello (in testo) ----------
camere = {}
for r in [l.split() for l in open(f"{MODELLO}/cameras.txt") if not l.startswith("#")]:
    fx, fy, cx, cy = map(float, r[4:8])
    camere[int(r[0])] = np.array([[fx, 0, cx], [0, fy, cy], [0, 0, 1]])
righe = [l.rstrip("\n") for l in open(f"{MODELLO}/images.txt") if not l.startswith("#")]
teste, punti2d = righe[::2], righe[1::2]
viste = {}                                                         # nome -> (K, R, t): x_cam = R x + t
for r in teste:
    r = r.split()
    viste[r[9]] = (camere[int(r[8])], rotazione(list(map(float, r[1:5]))), np.array(list(map(float, r[5:8]))))
p3 = [l.split() for l in open(f"{MODELLO}/points3D.txt") if not l.startswith("#")]
xyz = np.array([[float(v) for v in r[1:4]] for r in p3])


def proietta(nome, X):
    K, R, t = viste[nome]
    q = (X @ R.T + t) @ K.T
    return q[:, :2] / q[:, 2:]


# ---------- 1. triangolazione DLT degli angoli ----------
angoli_c = {}
print("1. angoli triangolati (scarto di riproiezione per vista, px)")
for nome_angolo, clic in CLIC.items():
    A = []
    for nome, (u, v) in clic.items():
        K, R, t = viste[nome]
        P = K @ np.hstack([R, t[:, None]])                            # matrice di proiezione 3x4
        A += [u * P[2] - P[0], v * P[2] - P[1]]                       # u = P0 X / P2 X, v = P1 X / P2 X
    X = np.linalg.svd(np.array(A))[2][-1]
    angoli_c[nome_angolo] = X[:3] / X[3]
    scarti = [np.linalg.norm(proietta(n, angoli_c[nome_angolo][None])[0] - np.array(uv)) for n, uv in clic.items()]
    print(f"   {nome_angolo}: {len(clic)} viste, scarti {np.round(scarti, 1)}")

# ---------- 2. Umeyama verso le misure ----------
nomi_angoli = list(ANGOLI)
A = np.array([angoli_c[n] for n in nomi_angoli])                                       # COLMAP
B = np.array([[ANGOLI[n][0], ANGOLI[n][1], 0.0] for n in nomi_angoli]) / 100            # metri
ma, mb = A.mean(0), B.mean(0)
U, S, Vt = np.linalg.svd((B - mb).T @ (A - ma) / len(A))
D = np.eye(3); D[2, 2] = np.sign(np.linalg.det(U @ Vt))                                # niente riflessioni
Ru = U @ D @ Vt
s = np.trace(np.diag(S) @ D) / ((A - ma) ** 2).sum(1).mean()
tu = mb - s * Ru @ ma
metri = lambda X: s * X @ Ru.T + tu
angoli_m = metri(A)
print(f"2. similitudine: 1 unita' di COLMAP = {100 * s:.2f} cm")
for n, a, b in zip(nomi_angoli, angoli_m, B):
    print(f"   {n}: triangolato {np.round(a * 100, 1)} cm, misurato {np.round(b * 100, 1)} cm, "
          f"scarto {np.linalg.norm(a - b) * 100:.1f} cm")
lato = lambda p, q: np.linalg.norm(angoli_c[p] - angoli_c[q]) * s * 100
print(f"   lati (cm): l1 davanti {lato('AD', 'FD'):.1f} e a sinistra {lato('AS', 'FS'):.1f} (misurato {L1:.1f}); "
      f"l2 davanti {lato('AD', 'AS'):.1f} e dietro {lato('FD', 'FS'):.1f} (misurato {L2:.1f})")
print(f"   diagonali (cm): {lato('AD', 'FS'):.1f} e {lato('FD', 'AS'):.1f} (rettangolo misurato: {np.hypot(L1, L2):.1f})")
print(f"   rapporto l2/l1 (senza scala): {(lato('AD', 'AS') + lato('FD', 'FS')) / (lato('AD', 'FD') + lato('AS', 'FS')):.3f} "
      f"(misurato {L2 / L1:.3f})")

# ---------- 3. controlli con i punti sparsi ----------
P = metri(xyz)
sul_tavolo = ((P[:, 0] > 0.02) & (P[:, 0] < L1 / 100 - 0.02) & (P[:, 1] > 0.02) & (P[:, 1] < L2 / 100 - 0.02)
              & (np.abs(P[:, 2]) < 0.03))
vicini = P[sul_tavolo]
for _ in range(3):                                                   # piano ai minimi quadrati, via i punti lontani
    c = vicini.mean(0)
    n = np.linalg.svd(vicini - c, full_matrices=False)[2][-1]
    n = n if n[2] > 0 else -n
    d = (vicini - c) @ n
    vicini = vicini[np.abs(d) < 2.5 * d.std() + 1e-9]
print(f"3. piano del tavolo dai punti sparsi ({len(vicini)} punti): {np.degrees(np.arccos(n[2])):.2f} gradi da z, "
      f"altezza al centro {c[2] * 1000:+.1f} mm")
sotto = P[(P[:, 2] < -ALTEZZA / 100 + 0.10) & (P[:, 2] > -ALTEZZA / 100 - 0.10)
          & (np.linalg.norm(P[:, :2] - [L1 / 200, L2 / 200], axis=1) < 2.0)]
print(f"   pavimento: mediana delle altezze dei punti entro 10 cm da -{ALTEZZA:.0f} cm ({len(sotto)} punti): "
      f"{np.median(sotto[:, 2]) * 100:.1f} cm")
for nome, o in OGGETTI.items():
    cx, cy = o["centro"]; dx, dy, h = o["dimensioni"]
    # solo il centro: l'altezza dai punti sparsi non e' affidabile (punti spuri sopra gli oggetti), la misura localizza.py
    attorno = P[(np.linalg.norm(P[:, :2] - [cx / 100, cy / 100], axis=1) < 0.12) & (P[:, 2] > 0.01) & (P[:, 2] < h / 100)]
    if len(attorno):
        m = np.median(attorno, 0)
        print(f"   {nome}: {len(attorno)} punti sopra il tavolo entro 12 cm e sotto la sua altezza; centro (mediana) "
              f"x {m[0] * 100:.1f}, y {m[1] * 100:.1f} cm (misurato {cx:.1f}, {cy:.1f})")

# ---------- 4. uscite ----------
# telecamere: x_cam = R x_c + t, con x_c = Ru^T (x_m - tu) / s; moltiplicando la telecamera per s (la proiezione non
# cambia): R' = R Ru^T, t' = s t - R' tu
os.makedirs(USCITA, exist_ok=True)
shutil.copy(f"{MODELLO}/cameras.txt", f"{USCITA}/cameras.txt")
with open(f"{USCITA}/images.txt", "w") as f:
    f.write(f"# Immagini di {MODELLO} portate in metri da progetto/riferimento/metro.py\n")
    for testa, pt in zip(teste, punti2d):
        r = testa.split()
        _, R, t = viste[r[9]]
        R2 = R @ Ru.T
        t2 = s * t - R2 @ tu
        f.write(" ".join([r[0], *[str(float(v)) for v in quaternione(R2)], *[str(float(v)) for v in t2], r[8], r[9]]) + "\n" + pt + "\n")
with open(f"{USCITA}/points3D.txt", "w") as f:
    f.write(f"# Punti di {MODELLO} portati in metri da progetto/riferimento/metro.py\n")
    for r, X in zip(p3, P):
        f.write(" ".join([r[0], *[str(float(v)) for v in X], *r[4:]]) + "\n")
np.savez(f"export/{SEQ}_riferimento.npz", scala=s, rotazione=Ru, traslazione=tu, cm_per_unita=100.0,
         cm_per_unita_colmap=100 * s, angoli=angoli_m, nomi_angoli=np.array(nomi_angoli),
         normale_tavolo=np.array([0, 0, 1.0]), punto_tavolo=np.zeros(3), quota_pavimento=-ALTEZZA / 100,
         lato_corto=L1 / 100, lato_lungo=L2 / 100,
         oggetti=np.array(list(OGGETTI)),
         centri_oggetti=np.array([[o["centro"][0] / 100, o["centro"][1] / 100, 0] for o in OGGETTI.values()]),
         dimensioni_oggetti=np.array([o["dimensioni"] for o in OGGETTI.values()]) / 100)
print(f"4. modello in metri in {USCITA}/, riferimento in export/{SEQ}_riferimento.npz")

# immagine di controllo: angoli misurati (rettangolo) e oggetti misurati (scatole) proiettati
fig, riquadri = plt.subplots(1, len(VISTE_CONTROLLO), figsize=(8 * len(VISTE_CONTROLLO), 14))
for riquadro, nome in zip(riquadri, VISTE_CONTROLLO):
    K, R, t = viste[nome]
    R2, t2 = R @ Ru.T, s * t - R @ Ru.T @ tu                          # telecamera in metri
    pr = lambda X: (lambda q: q[:, :2] / q[:, 2:])((X @ R2.T + t2) @ K.T)
    riquadro.imshow(imageio.imread(f"{IMMAGINI}/{nome}"))
    giro = B[[0, 1, 3, 2, 0]]                                         # AD, FD, FS, AS, AD
    riquadro.plot(*pr(giro).T, c="magenta", lw=1.5)
    for nome_angolo, clic in CLIC.items():
        if nome in clic:
            riquadro.scatter(*clic[nome], s=60, facecolors="none", edgecolors="cyan")
    for o in OGGETTI.values():
        (cx, cy), (dx, dy, h) = o["centro"], o["dimensioni"]
        base = np.array([[cx + a * dx / 2, cy + b * dy / 2, z] for z in (0, h) for a, b in [(1, 1), (1, -1), (-1, -1), (-1, 1)]]) / 100
        for i, j in [(0, 1), (1, 2), (2, 3), (3, 0), (4, 5), (5, 6), (6, 7), (7, 4), (0, 4), (1, 5), (2, 6), (3, 7)]:
            riquadro.plot(*pr(base[[i, j]]).T, c="yellow", lw=1)
    riquadro.set_title(f"{nome}: tavolo misurato (magenta), clic (ciano), oggetti misurati (giallo)")
    riquadro.axis("off")
os.makedirs("output/progetto/riferimento", exist_ok=True)
plt.savefig("output/progetto/riferimento/metro.png", bbox_inches="tight", dpi=60)
print("immagine: output/progetto/riferimento/metro.png")
