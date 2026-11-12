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

print(len(views), "foto,", len(points), "punti 3D")
print("foto scelta:", view["name"], view["width"], "x", view["height"])
# qua togliamo i punti in modo diverso da prima, ovvero vediamo la profondiità
#degli oggetti e prendiamo solo quello con la profondità minore se si sovrappongono.
#Evitare problema di overlapping di oggetti. 
visibili = np.zeros(len(points))
dentro = np.zeros(len(points))
for view in views:
    cam = view["camera"]
    percorso = os.path.join("counter/masks", os.path.splitext(view["name"])[0] + ".png")
    #salto le foto che non hanno una maschera
    if not os.path.exists(percorso): continue
    maschera = np.array(Image.open(percorso)) > 0
    u, v, seen = proiezione_veloce(cam, points, view["width"], view["height"])
    #profondità di ogni punto, la terza colonna di cam.proj
    prof = cam.proj(points)[:,2]
    #creo una mappa, all'inizio con tutti infinito e poi faccio un ciclo per
    #tenere solo la minima profondità
    #Mappa inizializzata ad infinito
    Map = np.full((int(view["height"]/4)+1, int(view["width"]/4)+1),np.inf)
    u_map = np.clip(u.astype(int), 0, view["width"] - 1)//4
    v_map = np.clip(v.astype(int), 0, view["height"] - 1)//4
    righe = np.clip(v.astype(int), 0, view["height"] - 1)
    colonne = np.clip(u.astype(int), 0, view["width"] - 1)
    np.minimum.at(Map, (v_map[seen == 1], u_map[seen == 1]), prof[seen == 1])
    visibili +=np.where((seen ==1) & (prof<1.05*Map[v_map, u_map]), 1,0)
    dentro +=np.where((seen ==1) & (prof<1.05*Map[v_map,u_map])& (maschera[righe,colonne]==1),1,0)
punteggio = dentro / np.maximum(visibili, 1)
scelti = (punteggio >= 0.5) & (visibili >= 5)
print("punti con soglia 0.8:", ((punteggio >= 0.8) & (visibili >= 5)).sum())
print(f"punti scelti: {scelti.sum()}")
print("max foto che vedono un punto:", visibili.max())
print("max voti sul bianco:", dentro.max())
print("punteggio massimo:", punteggio.max())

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