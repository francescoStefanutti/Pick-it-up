# Usage (cv environment, from the ml-hugs folder):
#     python -m progetto.selezione.voto_visibilita data/stanza2/maschere/borraccia [threshold, 0.5 if missing]
# On the Mac: PACCHETTO=~/Downloads/pacchetto_stanza2 python -m progetto.selezione.voto_visibilita <masks folder>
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
#we choose the threshold to decide
soglia = float(sys.argv[2]) if len(sys.argv) > 2 else 0.5
views = load_views(scene, image_dir="immagini", colmap_dir="colmap", prefisso="A/")
punti = np.load(f"{scene}/scena.npz")["scene_xyz"]

x, y, z = punti[:, 0], punti[:, 1], punti[:, 2]
scatola = (x > -0.3) & (x < 0.8) & (y > -0.3) & (y < 1.6) & (z > -0.1) & (z < 0.5)
indici = np.where(scatola)[0]
points = punti[indici]

# here we remove the points differently from before: we look at the depth
#of the objects and keep only the one with the smallest depth if they overlap.
#Avoids the problem of overlapping objects.
visibili = np.zeros(len(points))
dentro = np.zeros(len(points))

nomi = sorted(f for f in os.listdir(cartella_maschere) if f.endswith(".png"))
valutazione = nomi[::5]

for view in views:
    cam = view["camera"]
    nome = os.path.basename(view["name"])
    percorso = os.path.join(cartella_maschere, nome)
    #skip the photos that have no mask
    if not os.path.exists(percorso):
        continue
    if nome in valutazione:
        continue
    maschera = np.array(Image.open(percorso)) > 0
    u, v, seen = proiezione_veloce(cam, points, view["width"], view["height"])

    #Francesco already rendered the scene from every camera.
    #In the file profondita/A/NNNNN.npz he saved, for each pixel, at what distance
    #the first visible surface is. There is nothing to build, neither cells nor minimum.
    dati = np.load(f"{scene}/profondita/A/{os.path.splitext(nome)[0]}.npz")
    profondita = np.where(dati["alpha"] > 0.5, dati["depth"].astype(np.float32), 0)
    #Where alpha is low (the rendering has no reliable surface there) the distance
    #is not reliable, so it is set to 0.
    #depth of each point, the third column of cam.proj
    prof = cam.proj(points)[:, 2]
    #rounded u, v coordinates
    righe = np.clip(v.astype(int), 0, view["height"] - 1)
    colonne = np.clip(u.astype(int), 0, view["width"] - 1)
    #2% tolerance
    visibile = (seen == 1) & (prof <= profondita[righe, colonne] * 1.02)

    visibili += visibile
    dentro += visibile & maschera[righe, colonne]

punteggio = dentro / np.maximum(visibili, 1)
scelti = (punteggio >= soglia) & (visibili >= 5)
scelti_tutti = np.zeros(len(punti), dtype=bool)        # one true/false for EVERY Gaussian of the scene (contract)
scelti_tutti[indici[scelti]] = True
np.save("export/stanza2_selezione_visibilita.npy", scelti_tutti)
np.save(f"export/stanza2_selezione_visibilita_{soglia}.npy", scelti_tutti)   # to compare the thresholds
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
