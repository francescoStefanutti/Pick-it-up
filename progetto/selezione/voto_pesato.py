# Uso (ambiente cv, dalla cartella ml-hugs; serve la GPU, quindi non sul Mac):
#     python -m progetto.selezione.voto_pesato data/stanza2/maschere/borraccia
import numpy as np
from PIL import Image
import os as os
import sys as sys 
from progetto.comune.colmap_metrico import viste_metriche, camera_gsplat
import torch 
from gsplat import rasterization 
from progetto.comune.render_gsplat import gaussians_from_npz, covariances, NEAR_PLANE, EPS2D, DEV

cartella_maschere = sys.argv[1]
nomi = sorted(f for f in os.listdir(cartella_maschere) if f.endswith(".png"))
valutazione = nomi[::5]
#il voto pesato, funziona che più è grande il pezzo di gaussiana sull'oggetto
#più quella gaussiana contribuisce
##1 Preparo le gaussiane:

# Il rasterizzatore calcola ogni pixel come somma, su tutte le gaussiane, 
# di peso × colore. Se a ogni gaussiana dai colore 1, il pixel diventa
# solo la somma dei pesi. Esempio: in un pixel, una gaussiana pesa 0,6 e un'altra 0,3. 
#Con i colori a 1 il pixel vale 0,9.
SCENA = "export/stanza2_scena_gsplat_A_denso.npz"  
d = np.load(SCENA)
g = gaussians_from_npz(d, "scene")
#covars è la forma di ogni gaussiana: quanto è grande e in che direzione è allungata.
# Una gaussiana non è un punto, è una nuvoletta a forma di ellissoide, e covars è la matrice
# 3×3 che descrive quella forma.
covars = covariances(g["scales"], g["rotq"])
colori = torch.ones(len(g["xyz"]), 2, device=DEV, requires_grad=True)
for nome, K, R, t in viste_metriche("A/"):
    nome_maschera = os.path.basename(nome)
    if not nome_maschera in nomi: continue
    if nome_maschera in valutazione: continue
    #print(nome_maschera)
    cam = camera_gsplat(K, R, t)
    maschera = np.array(Image.open(os.path.join(cartella_maschere, nome_maschera))) > 0
    #controllo che siano giuste le forme
    assert maschera.shape == (cam["H"], cam["W"])
    #trasformo maschera in un tensore
    M = torch.tensor(maschera, dtype=torch.float32, device="cuda")
    img, alpha, _ = rasterization(
    means=g["xyz"],
    quats=None,
    scales=None,
    covars=covars,
    opacities=g["opacity"],
    colors=colori,
    sh_degree=None,
    viewmats=cam["viewmat"][None],
    Ks=cam["K"][None],
    width=cam["W"],
    height=cam["H"],
    near_plane=NEAR_PLANE,
    eps2d=EPS2D,
)
    perdita = (img[0, ..., 0] * M + img[0, ..., 1] * (1 - M)).sum()
    perdita.backward()

dentro = colori.grad[:, 0].cpu().numpy().astype(np.float32)
fuori = colori.grad[:, 1].cpu().numpy().astype(np.float32)

oggetto = os.path.basename(os.path.normpath(cartella_maschere))
np.savez(f"export/stanza2_pesi_{oggetto}.npz", dentro=dentro, fuori=fuori)
print(f"gaussiane con peso dentro > 0: {(dentro > 0).sum()}")

# Regola di FlashSplat: una gaussiana e' dell'oggetto se, sommando tutte le viste che votano, pesa piu' nei pixel
# dentro la maschera che in quelli fuori. Le gaussiane mai viste (dentro = fuori = 0) restano fuori.
scelti = dentro > fuori
np.save("export/stanza2_selezione_pesato.npy", scelti)
print(f"gaussiane scelte (dentro > fuori): {scelti.sum()} -> export/stanza2_selezione_pesato.npy")