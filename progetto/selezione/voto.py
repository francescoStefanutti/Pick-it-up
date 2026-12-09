# Uso (ambiente cv, dalla cartella ml-hugs):
#     python -m progetto.selezione.voto data/stanza2/maschere/borraccia
# Sul Mac: PACCHETTO=~/Downloads/pacchetto_stanza2 python -m progetto.selezione.voto <cartella delle maschere>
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
# Il problema: una foto dice in che direzione sta il guanto, non a che distanza.

# Pensa alla foto come a una finestra. 
# Il bianco della maschera dice: “il guanto si vede 
# attraverso questo pezzo di finestra”. 
# Però attraverso quel pezzo di finestra, 
# oltre al guanto, passano anche tutte le cose 
# allineate dietro, come il piano di lavoro o il muro. 
# Se proietti nella foto un punto del muro che sta proprio dietro al guanto,
# cade anche lui sul bianco. 
# Con una foto sola, guanto e muro dietro sono indistinguibili.
# La soluzione: guardare da tanti lati.
# Prendi quel punto del muro e seguilo nelle foto:
# foto scattata di fronte: il muro sta dietro al guanto, cade sul bianco e vota “guanto”;
# foto scattata di lato: il guanto non è più davanti a quel pezzo di muro,
# cade sul nero e vota “non guanto”;
# foto scattata dall’altro lato: cade sul nero e vota “non guanto”.

# Su 60 foto, il punto del muro cade sul bianco solo nelle poche in cui il guanto gli sta davanti, 
# quindi prende una percentuale bassa.
for view in views:
    nome = os.path.basename(view["name"])
    percorso = os.path.join(cartella_maschere, nome)
    #salto le foto che non hanno una maschera
    if not os.path.exists(percorso): continue
    if nome in valutazione: continue
    maschera = np.array(Image.open(percorso)) > 0
    u, v, seen = proiezione_veloce(view["camera"], points, view["width"], view["height"])
    visibili += np.where(seen==1, 1,0)
    #costringo righe e colonne a stare dentro l'immagine
    righe = np.clip(v.astype(int), 0, view["height"] - 1)
    colonne = np.clip(u.astype(int), 0, view["width"] - 1)
    #i valori che non venivano presi vengono scartati dalla condizione seen==1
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
#test disegno su foto 1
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

