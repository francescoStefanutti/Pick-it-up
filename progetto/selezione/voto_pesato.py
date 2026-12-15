# Usage (cv environment, from the ml-hugs folder; needs the GPU, so not on the Mac):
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
#the weighted vote works like this: the bigger the piece of the Gaussian on the object,
#the more that Gaussian contributes
##1 I prepare the Gaussians:

# The rasterizer computes each pixel as a sum, over all the Gaussians,
# of weight × colour. If you give colour 1 to every Gaussian, the pixel becomes
# just the sum of the weights. Example: in a pixel, one Gaussian weighs 0.6 and another 0.3.
#With colours set to 1 the pixel is 0.9.
SCENA = "export/stanza2_scena_gsplat_A_denso.npz"  
d = np.load(SCENA)
g = gaussians_from_npz(d, "scene")
#covars is the shape of each Gaussian: how big it is and in which direction it is stretched.
# A Gaussian is not a point, it is a small ellipsoid-shaped cloud, and covars is the 3×3
# matrix that describes that shape.
covars = covariances(g["scales"], g["rotq"])
colori = torch.ones(len(g["xyz"]), 2, device=DEV, requires_grad=True)
for nome, K, R, t in viste_metriche("A/"):
    nome_maschera = os.path.basename(nome)
    if not nome_maschera in nomi: continue
    if nome_maschera in valutazione: continue
    #print(nome_maschera)
    cam = camera_gsplat(K, R, t)
    maschera = np.array(Image.open(os.path.join(cartella_maschere, nome_maschera))) > 0
    #check that the shapes are right
    assert maschera.shape == (cam["H"], cam["W"])
    #turn the mask into a tensor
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

# FlashSplat rule: a Gaussian belongs to the object if, summing all the voting views, it weighs more in the pixels
# inside the mask than in those outside. Gaussians never seen (inside = outside = 0) stay out.
scelti = dentro > fuori
np.save("export/stanza2_selezione_pesato.npy", scelti)
print(f"gaussiane scelte (dentro > fuori): {scelti.sum()} -> export/stanza2_selezione_pesato.npy")