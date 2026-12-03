#codice che serve a valutare i miei vari voti e decidere quello da usare definitivamente
#per il progetto
import numpy as np
import matplotlib.pyplot as plt
from PIL import Image
import os as os
import matplotlib.pyplot as plt
import sys as sys 
from colmap_io import load_views
from proiezione_veloce import proiezione_veloce
#solito caricamento della scena
scene = os.path.expanduser("~/Downloads/pacchetto_stanza2")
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
#mi assicuro che siano tipo booleano
scelti = np.load(sys.argv[2])[indici]
#pesi del voto pesato calcolato con GPU francesco
cartella_pesi = os.path.expanduser("~/Downloads/stanza2_pesi_borraccia")
totale = (np.load(f"{cartella_pesi}/dentro.npy") + np.load(f"{cartella_pesi}/fuori.npy"))[indici]
print(len(valutazione))
print(scelti.sum())
#looppiamo sulle foto di validazione ovvero quelle
#che non avevamo usato prima
diz_nome = {os.path.basename(v["name"]): v for v in views}
iou = []
iou_pesato = []
for i in range(len(valutazione)):
    nome = valutazione[i]
    maschera = np.array(Image.open(os.path.join(cartella_maschere, nome))) > 0
    if maschera.sum() == 0: continue #check della maschera vuota
    #print(nome, maschera.shape, maschera.sum())
    #21.  52809
    view = diz_nome[nome]
    u, v, seen = proiezione_veloce(view["camera"], points, view["width"], view["height"])
    dati = np.load(f"{scene}/profondita/A/{os.path.splitext(nome)[0]}.npz")
    profondita = np.where(dati["alpha"] > 0.5, dati["depth"].astype(np.float32), 0)
    prof = view["camera"].proj(points)[:, 2]
    #coordinate u , v arrotondate
    righe = np.clip(v.astype(int), 0, view["height"] - 1)
    colonne = np.clip(u.astype(int), 0, view["width"] - 1)
    #tolleranza del 2%
    visibile = (seen == 1) & (prof <= profondita[righe, colonne] * 1.02)
    #adesso facciamo confronto, quanti punti ho selezionato vs 
    #quanti effettivamente cadevano dentro la maschera di sam
    #questo è quello che dice davvero la maschera
    vero = maschera[righe, colonne][visibile]
    pred = scelti[visibile].astype(bool)
    #se l'unione è vuota skip per non dividere per 0
    union = (pred | vero).sum()
    if union == 0:
        continue 
    iou.append(((pred & vero).sum())/(union))
    #roba per l'iou pesato
    w = totale[visibile]
    union_w = w[pred | vero].sum()
    if union_w ==0:
        continue
    iou_pesato.append(w[pred & vero].sum() / union_w)
    #
    print(len(iou), np.mean(iou), np.min(iou))
    print(len(iou), np.mean(iou), np.min(iou))
    print(len(iou_pesato), np.mean(iou_pesato), np.min(iou_pesato))

#ora dobbiamo vedere com'è la valutazione contro le effettive misure
#della scena

sel = points[scelti]
centro = np.median(sel[:, :2], axis=0)
vero_centro = np.array([0.21, 0.645])
errore_cm = np.linalg.norm(centro - vero_centro) * 100
print(centro, errore_cm)
alto = np.percentile(sel[:, 2], 99) - np.percentile(sel[:, 2], 1)
largo = np.percentile(sel[:, 0], 99) - np.percentile(sel[:, 0], 1)
print(alto * 100, largo * 100)