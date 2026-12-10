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
views = load_views(scene, image_dir="immagini", colmap_dir="colmap", prefisso="A/")     # tutte le camere delle foto di A, con K, R, t, larghezza e altezza.
punti = np.load(f"{scene}/scena.npz")["scene_xyz"]                                      # i centri di tutte le gaussiane della scena, in metri
x, y, z = punti[:, 0], punti[:, 1], punti[:, 2]
scatola = (x > -0.3) & (x < 0.8) & (y > -0.3) & (y < 1.6) & (z > -0.1) & (z < 0.5)      # Si tiene solo una scatola attorno al tavolo. Il tavolo è 49,3 × 129 cm, con origine nello spigolo e z in su. resto della stanza (muri, pavimento) non c'entra con l'oggetto e renderebbe il calcolo lento.
indici = np.where(scatola)[0]                                                           # le posizioni delle gaussiane tenute nella scena originale. Servono per prendere le righe giuste dalla selezione e dai pesi.
points = punti[indici]
nomi = sorted(f for f in os.listdir(cartella_maschere) if f.endswith(".png"))           # Tutti i PNG delle maschere, in ordine di nome, cioè in ordine di video.
valutazione = nomi[::5]                                                                 # una ogni 5, le viste tenute da parte. Sono le stesse che i voti saltano.
scelti = np.load(file_selezione)[indici].astype(bool)                                   # la selezione ha un valore per ogni gaussiana della scena; con [indici] si tengono solo quelle della scatola. astype(bool) garantisce vero/falso.
pesi = np.load(os.environ.get("PESI", f"export/stanza2_pesi_{oggetto}.npz"))             # I pesi: quanto una gaussiana contribuisce al colore delle immagini. Di default quelli dell'oggetto (scritti da voto_pesato.py); PESI= per un altro file.
totale = (pesi["dentro"] + pesi["fuori"])[indici]                                       # per ogni gaussiana, il peso dentro + fuori del voto pesato, cioè quanto colora l'immagine in totale, nella maschera o fuori. Sarà il peso dell'IoU pesato.
#looppiamo sulle foto di validazione ovvero quelle
#che non avevamo usato prima
diz_nome = {os.path.basename(v["name"]): v for v in views}                              # Un dizionario nome della foto → camera,
iou = []
iou_pesato = []
#looppiamo sulle foto di validazione ovvero quelle che non avevamo usato prima. per ogni vista, proiezione e visibilità
for nome in valutazione:
    maschera = np.array(Image.open(os.path.join(cartella_maschere, nome))) > 0              # Si apre la maschera e si trasforma in vero/falso: bianco = oggetto.
    if maschera.sum() == 0: continue                                                        # Se la maschera è vuota (l'oggetto non si vede in quella foto) si salta la vista
    view = diz_nome[nome]                                                                   # Si prende la camera di quella foto.
    u, v, seen = proiezione_veloce(view["camera"], points, view["width"], view["height"])   # Si proiettano tutti i centri nella foto con P = K[R|t]. seen = 1 se cade davanti alla camera e dentro l'immagine.
    dati = np.load(f"{scene}/profondita/A/{os.path.splitext(nome)[0]}.npz")             
    profondita = np.where(dati["alpha"] > 0.5, dati["depth"].astype(np.float32), 0)         # la mappa di profondità disegnata da gsplat per quella foto: per ogni pixel, la distanza della prima superficie. si fida della profondità solo dove il render è abbastanza opaco; altrove la mette a 0
    prof = view["camera"].proj(points)[:, 2]                                                # la distanza di ogni gaussiana dalla camera, cioè la terza coordinata dopo la proiezione
    #coordinate u , v arrotondate
    righe = np.clip(v.astype(int), 0, view["height"] - 1)
    colonne = np.clip(u.astype(int), 0, view["width"] - 1)
    #tolleranza del 2%
    visibile = (seen == 1) & (prof <= profondita[righe, colonne] * 1.02)                    # Il test di visibilità, lo stesso del voto con visibilità
    #adesso facciamo confronto, quanti punti ho selezionato vs quanti effettivamente cadevano dentro la maschera di sam
    vero = maschera[righe, colonne][visibile]                            # cade nel bianco della maschera di SAM? È la verità.
    pred = scelti[visibile]                                              # il voto l'ha scelta? È la predizione.
    union = (pred | vero).sum()                                          # se l'unione è vuota skip per non dividere per 0
    if union == 0:
        continue
    iou.append((pred & vero).sum() / union)                              # valutazione normale: intersezione insiemi / unione insiemi
    w = totale[visibile]
    union_w = w[pred | vero].sum()
    if union_w == 0:
        continue
    iou_pesato.append(w[pred & vero].sum() / union_w)                     # Stessa formula, ma invece di contare le gaussiane si sommano i loro pesi:

# il confronto con il metro
rif = np.load("export/stanza2_riferimento.npz")    # Si apre il file delle misure col metro, salvato da metro.py
i = list(rif["oggetti"]).index(oggetto)            # Si cerca la posizione dell'oggetto nell'elenco: "borraccia" → per esempio i = 1.
vero_centro = rif["centri_oggetti"][i, :2]         # solo x e y del centro, cioè dove sta sul tavolo.
vere_dim = rif["dimensioni_oggetti"][i]            # (lato lungo x, lato y, altezza) in metri
sel = points[scelti]                               # i centri delle gaussiane scelte
centro = np.median(sel[:, :2], axis=0)             # = mediana di x e y. La mediana non si sposta per qualche gaussiana sparsa, la media sì.
errore_cm = np.linalg.norm(centro - vero_centro) * 100                      # errore come distanza fra i due centri sul tavolo, × 100 per passare in cm.
alto = np.percentile(sel[:, 2], 99) - np.percentile(sel[:, 2], 1)           # altezza stimata da gaussiane
largo_x = np.percentile(sel[:, 0], 99) - np.percentile(sel[:, 0], 1)        # dimensioni stimate
largo_y = np.percentile(sel[:, 1], 99) - np.percentile(sel[:, 1], 1)

print(f"{os.path.basename(file_selezione)} ({oggetto}): {scelti.sum()} gaussiane scelte")
print(f"  IoU sui punti in {len(iou)} viste tenute da parte: media {np.mean(iou):.3f}, minimo {np.min(iou):.3f}")
print(f"  IoU pesato: media {np.mean(iou_pesato):.3f}, minimo {np.min(iou_pesato):.3f}")
print(f"  centro {centro.round(3)} (metro {vero_centro.round(3)}): errore {errore_cm:.1f} cm")
print(f"  dimensioni x {largo_x * 100:.1f}, y {largo_y * 100:.1f}, altezza {alto * 100:.1f} cm "
      f"(metro {vere_dim[0] * 100:.1f}, {vere_dim[1] * 100:.1f}, {vere_dim[2] * 100:.1f})")
