#code used to evaluate my various votes and decide which one to use for good
#in the project
#
# Usage (cv environment, from the ml-hugs folder):
#     python -m progetto.selezione.valutazione <masks folder> <selection .npy> [object name]
#     e.g.: python -m progetto.selezione.valutazione data/stanza2/maschere/borraccia export/stanza2_selezione_voto.npy
# The object name (scatola, borraccia, flacone) is used for the tape-measure measurements; if missing it is the folder name.
# On the Mac: PACCHETTO=~/Downloads/pacchetto_stanza2 and the files in export/ copied by Francesco.
#
# Measures:
#   1. IoU on the points, in the held-out views (one mask every 5, not used by any vote): for each visible point
#      "chosen" is compared with "falls in the SAM mask". The ground truth here is SAM, not a hand-made mask.
#   2. Weighted IoU: as above, but each point weighs as much as it contributes to the render (inside + outside of voto_pesato.py,
#      i.e. the total weight in the views used for voting; almost the same for every object).
#   3. Centre (median in x, y) and sizes (percentiles 1-99) against the tape-measure measurements of export/stanza2_riferimento.npz.
import os
import sys

import numpy as np
from PIL import Image

from progetto.selezione.colmap_io import load_views
from progetto.selezione.proiezione_veloce import proiezione_veloce

#usual loading of the scene
scene = os.path.expanduser(os.environ.get("PACCHETTO", "export/pacchetto_stanza2"))
cartella_maschere = sys.argv[1]
file_selezione = sys.argv[2]
oggetto = sys.argv[3] if len(sys.argv) > 3 else os.path.basename(os.path.normpath(cartella_maschere))  
views = load_views(scene, image_dir="immagini", colmap_dir="colmap", prefisso="A/")     # all the cameras of the photos of A, with K, R, t, width and height.
punti = np.load(f"{scene}/scena.npz")["scene_xyz"]                                      # the centres of all the Gaussians of the scene, in metres
x, y, z = punti[:, 0], punti[:, 1], punti[:, 2]
scatola = (x > -0.3) & (x < 0.8) & (y > -0.3) & (y < 1.6) & (z > -0.1) & (z < 0.5)      # Only a box around the table is kept. The table is 49.3 × 129 cm, with the origin at the corner and z up. The rest of the room (walls, floor) has nothing to do with the object and would make the computation slow.
indici = np.where(scatola)[0]                                                           # the positions of the kept Gaussians in the original scene. Needed to take the right rows from the selection and from the weights.
points = punti[indici]
nomi = sorted(f for f in os.listdir(cartella_maschere) if f.endswith(".png"))           # All the mask PNGs, in name order, i.e. in video order.
valutazione = nomi[::5]                                                                 # one every 5, the held-out views. They are the same ones the votes skip.
scelti = np.load(file_selezione)[indici].astype(bool)                                   # the selection has one value for each Gaussian of the scene; with [indici] only those in the box are kept. astype(bool) guarantees true/false.
pesi = np.load(os.environ.get("PESI", f"export/stanza2_pesi_{oggetto}.npz"))             # The weights: how much a Gaussian contributes to the colour of the images. By default those of the object (written by voto_pesato.py); PESI= for another file.
totale = (pesi["dentro"] + pesi["fuori"])[indici]                                       # for each Gaussian, the inside + outside weight of the weighted vote, i.e. how much it colours the image in total, in the mask or outside. It will be the weight of the weighted IoU.
#we loop over the validation photos, i.e. those
#that we had not used before
diz_nome = {os.path.basename(v["name"]): v for v in views}                              # A dictionary photo name → camera,
iou = []
iou_pesato = []
#we loop over the validation photos, i.e. those we had not used before. For each view, projection and visibility
for nome in valutazione:
    maschera = np.array(Image.open(os.path.join(cartella_maschere, nome))) > 0              # The mask is opened and turned into true/false: white = object.
    if maschera.sum() == 0: continue                                                        # If the mask is empty (the object is not visible in that photo) the view is skipped
    view = diz_nome[nome]                                                                   # The camera of that photo is taken.
    u, v, seen = proiezione_veloce(view["camera"], points, view["width"], view["height"])   # All the centres are projected into the photo with P = K[R|t]. seen = 1 if it falls in front of the camera and inside the image.
    dati = np.load(f"{scene}/profondita/A/{os.path.splitext(nome)[0]}.npz")             
    profondita = np.where(dati["alpha"] > 0.5, dati["depth"].astype(np.float32), 0)         # the depth map drawn by gsplat for that photo: for each pixel, the distance of the first surface. The depth is trusted only where the render is opaque enough; elsewhere it is set to 0
    prof = view["camera"].proj(points)[:, 2]                                                # the distance of each Gaussian from the camera, i.e. the third coordinate after the projection
    #rounded u, v coordinates
    righe = np.clip(v.astype(int), 0, view["height"] - 1)
    colonne = np.clip(u.astype(int), 0, view["width"] - 1)
    #2% tolerance
    visibile = (seen == 1) & (prof <= profondita[righe, colonne] * 1.02)                    # The visibility test, the same as in the vote with visibility
    #now the comparison: how many points I selected vs how many actually fell inside the SAM mask
    vero = maschera[righe, colonne][visibile]                            # does it fall in the white of the SAM mask? This is the ground truth.
    pred = scelti[visibile]                                              # did the vote choose it? This is the prediction.
    union = (pred | vero).sum()                                          # if the union is empty skip, so as not to divide by 0
    if union == 0:
        continue
    iou.append((pred & vero).sum() / union)                              # normal evaluation: set intersection / set union
    w = totale[visibile]
    union_w = w[pred | vero].sum()
    if union_w == 0:
        continue
    iou_pesato.append(w[pred & vero].sum() / union_w)                     # Same formula, but instead of counting the Gaussians their weights are summed:

# the comparison with the tape measure
rif = np.load("export/stanza2_riferimento.npz")    # The file with the tape-measure measurements, saved by metro.py, is opened
i = list(rif["oggetti"]).index(oggetto)            # The position of the object in the list is searched: "borraccia" → for example i = 1.
vero_centro = rif["centri_oggetti"][i, :2]         # only x and y of the centre, i.e. where it is on the table.
vere_dim = rif["dimensioni_oggetti"][i]            # (long side x, side y, height) in metres
sel = points[scelti]                               # the centres of the chosen Gaussians
centro = np.median(sel[:, :2], axis=0)             # = median of x and y. The median does not move because of a few scattered Gaussians, the mean does.
errore_cm = np.linalg.norm(centro - vero_centro) * 100                      # error as the distance between the two centres on the table, × 100 to get cm.
alto = np.percentile(sel[:, 2], 99) - np.percentile(sel[:, 2], 1)           # height estimated from the Gaussians
largo_x = np.percentile(sel[:, 0], 99) - np.percentile(sel[:, 0], 1)        # estimated sizes
largo_y = np.percentile(sel[:, 1], 99) - np.percentile(sel[:, 1], 1)

print(f"{os.path.basename(file_selezione)} ({oggetto}): {scelti.sum()} gaussiane scelte")
print(f"  IoU sui punti in {len(iou)} viste tenute da parte: media {np.mean(iou):.3f}, minimo {np.min(iou):.3f}")
print(f"  IoU pesato: media {np.mean(iou_pesato):.3f}, minimo {np.min(iou_pesato):.3f}")
print(f"  centro {centro.round(3)} (metro {vero_centro.round(3)}): errore {errore_cm:.1f} cm")
print(f"  dimensioni x {largo_x * 100:.1f}, y {largo_y * 100:.1f}, altezza {alto * 100:.1f} cm "
      f"(metro {vere_dim[0] * 100:.1f}, {vere_dim[1] * 100:.1f}, {vere_dim[2] * 100:.1f})")
