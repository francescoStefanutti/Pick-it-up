"""
confronta_metro.py - errore di posizione dell'oggetto localizzato rispetto alle misure prese con il metro.

Le misure (NOTE.md, 17 novembre) sono distanze dal centro dell'oggetto a due bordi del tavolo:
  x = dal bordo corto vicino alla telecamera finale (il "destro" visto dalla persona), verso l'altro bordo corto;
  y = dal bordo lungo dal lato della persona, verso l'interno.
Passi:
  1. piano del tavolo da localizza.py (punto e normale); gaussiane solide entro lo strato del tavolo;
  2. griglia sul piano (celle di 1 cm), componente connessa che contiene il centro dell'oggetto = il piano del tavolo;
     rettangolo di area minima -> quattro bordi;
  3. bordo corto "destro" = quello piu' vicino alla telecamera del fotogramma FOTO; bordo lungo della persona =
     quello piu' vicino alla persona nello stesso fotogramma;
  4. distanze del centro dell'oggetto dai due bordi, in cm, e confronto con il metro.

Uso (ambiente cv, dalla cartella ml-hugs), dopo localizza.py:
    python -m progetto.localizzazione.confronta_metro
"""
import numpy as np
import torch
import torch.nn.functional as F

from progetto.comune.render_gsplat import camera_from_npz

SEQ = "stanza"
FOTO = 120
METRO_X_CM, METRO_Y_CM = 67.5, 32.5     # rotolo (oggetto 2)
TAVOLO_CM = (130.0, 85.0)               # lunghezza, larghezza (la larghezza e' da rimisurare)
CELLA_CM = 1.0

loc = np.load(f"export/{SEQ}_localizzazione.npz")
cm = float(loc["cm_per_unita"])
centro, n, p0 = loc["centro_scatola"], loc["normale_tavolo"], loc["punto_tavolo"]
scena = np.load(f"export/{SEQ}_scena.npz")
xyz, opacita = scena["scene_xyz"], scena["scene_opacity"][:, 0]

# 1. gaussiane solide nello strato del tavolo
strato = max(3 * float(loc["dispersione_tavolo"]), 1.0 / cm)
sul_piano = (np.abs((xyz - p0) @ n) < strato) & (opacita > 0.5)
e1 = np.cross(n, [1, 0, 0]); e1 /= np.linalg.norm(e1); e2 = np.cross(n, e1)
P = np.stack([(xyz[sul_piano] - p0) @ e1, (xyz[sul_piano] - p0) @ e2], 1) * cm      # coordinate sul piano, in cm
c2 = np.array([(centro - p0) @ e1, (centro - p0) @ e2]) * cm

# 2. griglia, componente che contiene l'oggetto (il rotolo fa un buco: si chiude), rettangolo di area minima
minimo = P.min(0)
ij = np.floor((P - minimo) / CELLA_CM).astype(int)
griglia = torch.zeros(tuple(ij.max(0) + 1))
griglia[ij[:, 0], ij[:, 1]] = 1
allarga = lambda g, k: F.max_pool2d(g[None, None], k, stride=1, padding=k // 2)[0, 0]
griglia = 1 - allarga(1 - allarga(griglia, 25), 25)                    # chiusura: dilata e poi erode (buchi < 25 cm)
seme = tuple(np.floor((c2 - minimo) / CELLA_CM).astype(int))
assert griglia[seme] > 0, "il centro dell'oggetto non cade sul piano del tavolo"
regione = torch.zeros_like(griglia); regione[seme] = 1
while True:                                                            # riempimento dal seme dentro la griglia
    nuova = allarga(regione, 3) * griglia
    if torch.equal(nuova, regione):
        break
    regione = nuova
celle = np.argwhere(regione.numpy() > 0) * CELLA_CM + minimo           # centri delle celle, cm sul piano
migliore = None
for ang in np.radians(np.arange(0, 90, 0.25)):                         # rettangolo di area minima: si ruota e si misura
    R = np.array([[np.cos(ang), -np.sin(ang)], [np.sin(ang), np.cos(ang)]])
    q = celle @ R
    lo, hi = q.min(0), q.max(0)
    if migliore is None or np.prod(hi - lo) < migliore[0]:
        migliore = (np.prod(hi - lo), R, lo, hi)
_, R, lo, hi = migliore
angoli = np.array([[lo[0], lo[1]], [hi[0], lo[1]], [hi[0], hi[1]], [lo[0], hi[1]]]) @ R.T
lati = [(angoli[i], angoli[(i + 1) % 4]) for i in range(4)]
lunghezze = [np.linalg.norm(b - a) for a, b in lati]
print(f"piano del tavolo dalla scena: {max(lunghezze):.0f} x {min(lunghezze):.0f} cm "
      f"(metro: {TAVOLO_CM[0]:.0f} x {TAVOLO_CM[1]:.0f}, larghezza da rimisurare)")


def distanza(p, lato):
    a, b = lato
    d = (b - a) / np.linalg.norm(b - a)
    return abs((p - a)[0] * d[1] - (p - a)[1] * d[0])


# 3. quale lato e' quale: telecamera e persona del fotogramma FOTO, portate sul piano
f = np.load(f"export/{SEQ}_fotogrammi/{FOTO:05d}.npz")
tel = np.linalg.inv(camera_from_npz(f)["viewmat"].cpu().numpy())[:3, 3]
persona = f["human_xyz"].mean(0)
sul = lambda X: np.array([(X - p0) @ e1, (X - p0) @ e2]) * cm
corti = sorted(range(4), key=lambda i: lunghezze[i])[:2]
lunghi = sorted(range(4), key=lambda i: lunghezze[i])[2:]
destro = min(corti, key=lambda i: distanza(sul(tel), lati[i]))
lato_persona = min(lunghi, key=lambda i: distanza(sul(persona), lati[i]))

# 4. distanze del centro e confronto
x, y = distanza(c2, lati[destro]), distanza(c2, lati[lato_persona])
print(f"centro dell'oggetto: x = {x:.1f} cm (metro {METRO_X_CM}), y = {y:.1f} cm (metro {METRO_Y_CM})")
print(f"errore: {x - METRO_X_CM:+.1f} cm lungo il tavolo, {y - METRO_Y_CM:+.1f} cm verso l'interno; "
      f"in tutto {np.hypot(x - METRO_X_CM, y - METRO_Y_CM):.1f} cm")
