# Uso (ambiente cv, dalla cartella ml-hugs):
#     python -m progetto.selezione.voto_visibilita data/stanza2/maschere/borraccia [soglia, 0.5 se manca]
# Sul Mac: PACCHETTO=~/Downloads/pacchetto_stanza2 python -m progetto.selezione.voto_visibilita <cartella delle maschere>
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from PIL import Image
import os
import sys

from progetto.selezione.colmap_io import load_views
from progetto.selezione.proiezione_veloce import proiezione_veloce

scene = os.path.expanduser(os.environ.get("PACCHETTO", "export/pacchetto_stanza2"))
cartella_maschere = sys.argv[1]
#soglia gliela diamo noi per decidere
soglia = float(sys.argv[2]) if len(sys.argv) > 2 else 0.5
views = load_views(scene, image_dir="immagini", colmap_dir="colmap", prefisso="A/")
punti = np.load(f"{scene}/scena.npz")["scene_xyz"]

x, y, z = punti[:, 0], punti[:, 1], punti[:, 2]
scatola = (x > -0.3) & (x < 0.8) & (y > -0.3) & (y < 1.6) & (z > -0.1) & (z < 0.5)
indici = np.where(scatola)[0]
points = punti[indici]

# qua togliamo i punti in modo diverso da prima, ovvero vediamo la profondiità
#degli oggetti e prendiamo solo quello con la profondità minore se si sovrappongono.
#Evitare problema di overlapping di oggetti.
visibili = np.zeros(len(points))
dentro = np.zeros(len(points))

nomi = sorted(f for f in os.listdir(cartella_maschere) if f.endswith(".png"))
valutazione = nomi[::5]

for view in views:
    cam = view["camera"]
    nome = os.path.basename(view["name"])
    percorso = os.path.join(cartella_maschere, nome)
    #salto le foto che non hanno una maschera
    if not os.path.exists(percorso):
        continue
    if nome in valutazione:
        continue
    maschera = np.array(Image.open(percorso)) > 0
    u, v, seen = proiezione_veloce(cam, points, view["width"], view["height"])

    #Francesco ha già fatto un rendering della scena da ogni telecamera.
    #Nel file profondita/A/NNNNN.npz ha salvato, per ogni pixel, a che distanza
    #sta la prima superficie che si vede. Non serve costruire niente, né celle, né minimo.
    dati = np.load(f"{scene}/profondita/A/{os.path.splitext(nome)[0]}.npz")
    profondita = np.where(dati["alpha"] > 0.5, dati["depth"].astype(np.float32), 0)
    #Dove alpha è bassa (il rendering lì non ha una superficie sicura) la distanza
    #non è affidabile, quindi metti 0.
    #profondità di ogni punto, la terza colonna di cam.proj
    prof = cam.proj(points)[:, 2]
    #coordinate u, v arrotondate
    righe = np.clip(v.astype(int), 0, view["height"] - 1)
    colonne = np.clip(u.astype(int), 0, view["width"] - 1)
    #tolleranza del 2%
    visibile = (seen == 1) & (prof <= profondita[righe, colonne] * 1.02)

    visibili += visibile
    dentro += visibile & maschera[righe, colonne]

punteggio = dentro / np.maximum(visibili, 1)
scelti = (punteggio >= soglia) & (visibili >= 5)
scelti_tutti = np.zeros(len(punti), dtype=bool)        # un vero/falso per OGNI gaussiana della scena (contratto)
scelti_tutti[indici[scelti]] = True
np.save("export/stanza2_selezione_visibilita.npy", scelti_tutti)
np.save(f"export/stanza2_selezione_visibilita_{soglia}.npy", scelti_tutti)   # per confrontare le soglie
print(f"soglia {soglia}, punti scelti: {scelti.sum()}")
print("max foto che vedono un punto:", visibili.max())
print("punteggio massimo:", punteggio.max())

view = views[1]
foto = np.array(Image.open(view["path"]))
u, v, seen = proiezione_veloce(view["camera"], points, view["width"], view["height"])
rossi = (seen == 1) & scelti
plt.imshow(foto)
plt.scatter(u[rossi], v[rossi], s=2, c="red")
os.makedirs("output/progetto/selezione", exist_ok=True)
plt.savefig("output/progetto/selezione/voto_visibilita.png", dpi=100, bbox_inches="tight")
