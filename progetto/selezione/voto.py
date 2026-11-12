import numpy as np
import matplotlib.pyplot as plt
from PIL import Image
import os as os
import matplotlib.pyplot as plt

from colmap_io import load_views, read_points3d
from proiezione_veloce import proiezione_veloce

scene = "counter"

views = load_views(scene)
points, colors = read_points3d(f"{scene}/sparse_txt/points3D.txt")
view = views[0]
photo = np.array(Image.open(view["path"]))
cam = view["camera"]

print(len(views), "foto,", len(points), "punti 3D")
print("foto scelta:", view["name"], view["width"], "x", view["height"])
print("centro della telecamera:", cam.center())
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
    percorso = os.path.join("counter/masks", os.path.splitext(view["name"])[0] + ".png")
    #salto le foto che non hanno una maschera
    if not os.path.exists(percorso): continue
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
np.save("counter/scelti.npy", scelti)
plt.imshow(foto)
plt.scatter(u_rossi, v_rossi, s=2, c="red")
plt.show()

