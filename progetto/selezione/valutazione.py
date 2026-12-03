#codice che serve a valutare i miei vari voti e decidere quello da usare definitivamente
#per il progetto
#
# Uso (ambiente cv, dalla cartella ml-hugs):
#     python -m progetto.selezione.valutazione <cartella delle maschere> <selezione .npy> [nome dell'oggetto]
#     es.: python -m progetto.selezione.valutazione data/stanza2/maschere/borraccia export/stanza2_selezione_voto.npy
# Il nome dell'oggetto (scatola, borraccia, flacone) serve per le misure col metro; se manca e' il nome della cartella.
# Sul Mac: PACCHETTO=~/Downloads/pacchetto_stanza2 e i file in export/ copiati da Francesco.
#
# Misure:
#   1. IoU sui punti, nelle viste tenute da parte (una maschera ogni 5, che nessun voto usa): per ogni punto visibile
#      si confronta "scelto" con "cade nella maschera di SAM". La verita' qui e' SAM, non una maschera fatta a mano.
#   2. IoU pesato: come sopra, ma ogni punto pesa quanto contribuisce al render (dentro + fuori di voto_pesato.py,
#      cioe' il peso totale nelle viste usate per votare; quasi uguale per ogni oggetto).
#   3. Centro (mediana in x, y) e dimensioni (percentili 1-99) contro le misure col metro di export/stanza2_riferimento.npz.
import os
import sys

import numpy as np
from PIL import Image

from progetto.selezione.colmap_io import load_views
from progetto.selezione.proiezione_veloce import proiezione_veloce

#solito caricamento della scena
scene = os.path.expanduser(os.environ.get("PACCHETTO", "export/pacchetto_stanza2"))
cartella_maschere = sys.argv[1]
file_selezione = sys.argv[2]
oggetto = sys.argv[3] if len(sys.argv) > 3 else os.path.basename(os.path.normpath(cartella_maschere))
views = load_views(scene, image_dir="immagini", colmap_dir="colmap", prefisso="A/")
punti = np.load(f"{scene}/scena.npz")["scene_xyz"]
x, y, z = punti[:, 0], punti[:, 1], punti[:, 2]
scatola = (x > -0.3) & (x < 0.8) & (y > -0.3) & (y < 1.6) & (z > -0.1) & (z < 0.5)
indici = np.where(scatola)[0]
points = punti[indici]
nomi = sorted(f for f in os.listdir(cartella_maschere) if f.endswith(".png"))
valutazione = nomi[::5]
#mi assicuro che siano tipo booleano
scelti = np.load(file_selezione)[indici].astype(bool)
#pesi del voto pesato calcolato con GPU francesco
pesi = np.load(os.environ.get("PESI", "export/stanza2_pesi_borraccia.npz"))
totale = (pesi["dentro"] + pesi["fuori"])[indici]
#looppiamo sulle foto di validazione ovvero quelle
#che non avevamo usato prima
diz_nome = {os.path.basename(v["name"]): v for v in views}
iou = []
iou_pesato = []
for nome in valutazione:
    maschera = np.array(Image.open(os.path.join(cartella_maschere, nome))) > 0
    if maschera.sum() == 0: continue #check della maschera vuota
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
    pred = scelti[visibile]
    #se l'unione è vuota skip per non dividere per 0
    union = (pred | vero).sum()
    if union == 0:
        continue
    iou.append((pred & vero).sum() / union)
    #roba per l'iou pesato
    w = totale[visibile]
    union_w = w[pred | vero].sum()
    if union_w == 0:
        continue
    iou_pesato.append(w[pred & vero].sum() / union_w)

#ora dobbiamo vedere com'è la valutazione contro le effettive misure
#della scena
rif = np.load("export/stanza2_riferimento.npz")
i = list(rif["oggetti"]).index(oggetto)
vero_centro = rif["centri_oggetti"][i, :2]
vere_dim = rif["dimensioni_oggetti"][i]            # (lato lungo x, lato y, altezza) in metri
sel = points[scelti]
centro = np.median(sel[:, :2], axis=0)
errore_cm = np.linalg.norm(centro - vero_centro) * 100
alto = np.percentile(sel[:, 2], 99) - np.percentile(sel[:, 2], 1)
largo_x = np.percentile(sel[:, 0], 99) - np.percentile(sel[:, 0], 1)
largo_y = np.percentile(sel[:, 1], 99) - np.percentile(sel[:, 1], 1)

print(f"{os.path.basename(file_selezione)} ({oggetto}): {scelti.sum()} gaussiane scelte")
print(f"  IoU sui punti in {len(iou)} viste tenute da parte: media {np.mean(iou):.3f}, minimo {np.min(iou):.3f}")
print(f"  IoU pesato: media {np.mean(iou_pesato):.3f}, minimo {np.min(iou_pesato):.3f}")
print(f"  centro {centro.round(3)} (metro {vero_centro.round(3)}): errore {errore_cm:.1f} cm")
print(f"  dimensioni x {largo_x * 100:.1f}, y {largo_y * 100:.1f}, altezza {alto * 100:.1f} cm "
      f"(metro {vere_dim[0] * 100:.1f}, {vere_dim[1] * 100:.1f}, {vere_dim[2] * 100:.1f})")
