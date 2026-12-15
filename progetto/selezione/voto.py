# Usage (cv environment, from the ml-hugs folder):
#     python -m progetto.selezione.voto data/stanza2/maschere/borraccia
# On the Mac: PACCHETTO=~/Downloads/pacchetto_stanza2 python -m progetto.selezione.voto <masks folder>
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from PIL import Image
import os as os
import sys as sys 
from progetto.selezione.colmap_io import load_views
from progetto.selezione.proiezione_veloce import proiezione_veloce

scene = os.path.expanduser(os.environ.get("PACCHETTO", "export/pacchetto_stanza2"))
cartella_maschere = sys.argv[1]
views = load_views(scene, image_dir="immagini", colmap_dir="colmap", prefisso="A/")
punti = np.load(f"{scene}/scena.npz")["scene_xyz"]
x, y, z = punti[:, 0], punti[:, 1], punti[:, 2]
scatola = (x > -0.3) & (x < 0.8) & (y > -0.3) & (y < 1.6) & (z > -0.1) & (z < 0.5)
indici = np.where(scatola)[0]
points = punti[indici]

visibili = np.zeros(len(points))
dentro = np.zeros(len(points))
nomi = sorted(f for f in os.listdir(cartella_maschere) if f.endswith(".png"))
valutazione = nomi[::5]
# The problem: a photo tells in which direction the glove is, not at what distance.

# Think of the photo as a window.
# The white of the mask says: "the glove is seen
# through this piece of window".
# But through that piece of window,
# besides the glove, all the things
# aligned behind it also pass, like the worktop or the wall.
# If you project into the photo a point of the wall that is right behind the glove,
# it also falls on the white.
# With a single photo, the glove and the wall behind it are indistinguishable.
# The solution: look from many sides.
# Take that point of the wall and follow it in the photos:
# photo taken from the front: the wall is behind the glove, it falls on the white and votes "glove";
# photo taken from the side: the glove is no longer in front of that piece of wall,
# it falls on the black and votes "not glove";
# photo taken from the other side: it falls on the black and votes "not glove".

# Out of 60 photos, the point of the wall falls on the white only in the few where the glove is in front of it,
# so it gets a low percentage.
for view in views:
    nome = os.path.basename(view["name"])
    percorso = os.path.join(cartella_maschere, nome)
    #skip the photos that have no mask
    if not os.path.exists(percorso): continue
    if nome in valutazione: continue
    maschera = np.array(Image.open(percorso)) > 0
    u, v, seen = proiezione_veloce(view["camera"], points, view["width"], view["height"])
    visibili += np.where(seen==1, 1,0)
    #force rows and columns to stay inside the image
    righe = np.clip(v.astype(int), 0, view["height"] - 1)
    colonne = np.clip(u.astype(int), 0, view["width"] - 1)
    #the values that were not taken are discarded by the condition seen==1
    dentro += np.where((seen ==1) & (maschera[righe,colonne]==1), 1,0)
punteggio = dentro / np.maximum(visibili, 1)
scelti = (punteggio >= 0.5) & (visibili >= 5)
print(scelti.sum())
scelti_tutti = np.zeros(len(punti), dtype=bool)
scelti_tutti[indici[scelti]] = True
np.save("export/stanza2_selezione_voto.npy", scelti_tutti)

print("max foto che vedono un punto:", visibili.max())
print("max voti sul bianco:", dentro.max())
print("punteggio massimo:", punteggio.max())
#drawing test on photo 1
view = views[1]
foto = np.array(Image.open(view["path"]))
u, v, seen = proiezione_veloce(view["camera"], points, view["width"], view["height"])

u_rossi = []
v_rossi = []
for i in range(len(points)):
    if seen[i]==1 and scelti[i]:
        u_rossi.append(u[i])
        v_rossi.append(v[i])
plt.imshow(foto)
plt.scatter(u_rossi, v_rossi, s=2, c="red")
os.makedirs("output/progetto/selezione", exist_ok=True)
plt.savefig("output/progetto/selezione/voto.png", dpi=100, bbox_inches="tight")

