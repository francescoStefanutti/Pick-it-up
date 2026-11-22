"""
articolazioni.py - le 24 articolazioni dello scheletro SMPL in un fotogramma, nelle coordinate della
scena (IK, gradino 1).

HUGS mette in posa la persona con lo scheletro SMPL: SMPL (in metri) -> x smpl_scale -> + transl
(hugs/models/hugs_trimlp.py, righe 458, 511, 515). Non restituisce mai le articolazioni, quindi le
calcoliamo noi con lo stesso modello SMPL e gli stessi parametri del fotogramma che legge HUGS
(<dataset>/4d_humans/smpl_optimized_aligned_scale.npz), senza caricare il modello di HUGS.
Controllo: le articolazioni devono cadere dentro le gaussiane della persona che HUGS ha messo in posa
nello stesso fotogramma (export/<SEQ>_fotogrammi/NNNNN.npz, scritto da export_gaussians.py --frames).

Uso (ambiente `hugs`, dalla cartella ml-hugs):
    python -m progetto.trasporto.articolazioni
"""
import os

import matplotlib.pyplot as plt
import numpy as np
import torch

from hugs.cfg.constants import SMPL_PATH                 # dove sono i file del modello SMPL
from hugs.models.modules.smpl_layer import SMPL           # lo stesso modello SMPL che usa HUGS

SEQ = "stanza"
FOTOGRAMMA = 120           # numero del fotogramma nel video (lo stesso di localizza.py e ik.py)
VICINO_CM = 12.0           # raggio entro cui una gaussiana conta come “vicina” a un’articolazione (in cm, non in unita' della scena)
BRACCIO = {14: "clavicola dx", 17: "spalla dx", 19: "gomito dx", 21: "polso dx", 23: "mano dx"}     # associo agli indici delle osse che mi interessano i loro nomi

# parametri SMPL del fotogramma: le stesse righe che legge HUGS (hugs/datasets/neuman.py, righe 200 e 376-380)
parametri = np.load(f"data/neuman/dataset/{SEQ}/4d_humans/smpl_optimized_aligned_scale.npz")
orientamento = parametri["global_orient"][FOTOGRAMMA]   # (3,)  posizione del corpo: rotazione asse-angolo della radice (il bacino)
posa = parametri["body_pose"][FOTOGRAMMA]               # (69,) posizione delle ossa: rotazioni asse-angolo delle altre 23 articolazioni, 3 numeri l'una
forma = parametri["betas"][FOTOGRAMMA]                  # (10,) parametri che definiscono la forma del corpo
spostamento = parametri["transl"][FOTOGRAMMA]           # (3,)  dove sta il corpo nella scena
scala = float(parametri["scale"][FOTOGRAMMA])           # SMPL e' in metri: unita' della scena = metri x scala
cm_per_unita = 100 / scala

# articolazioni: SMPL in metri, poi gli stessi due passi di HUGS (scala, poi spostamento)
smpl = SMPL(SMPL_PATH)           # crea il modello leggendo il file
# dentro ci sono:
#   - un corpo medio a riposo: una mesh di 6890 vertici, in piedi a braccia aperte;
#   - come deformare quel corpo in base alla forma (betas)
#   - come ricavare le 24 articolazioni dai vertici, e chi è il padre di ognuna (lo scheletro);
#   - i pesi di skinning: quanto ogni vertice segue ogni articolazione.
in_lotto = lambda x: torch.from_numpy(x).float()[None]  # array numpy -> tensore con un "lotto" di un solo corpo
uscita = smpl(betas=in_lotto(forma), body_pose=in_lotto(posa), global_orient=in_lotto(orientamento))   # si costruisce il corpo in posa. con la cinematica diretta. uscita avrà le posizioni delle articolazioni 
articolazioni = uscita.joints[0, :24].detach().numpy() * scala + spostamento   # porto le articolazioni dello scheletro nella stanza. Prima si ingrandisce (da metri a unità della scena, × 8,48), poi si sposta nel punto giusto
np.savez(f"export/{SEQ}_smpl_f{FOTOGRAMMA:03d}.npz", articolazioni=articolazioni, orientamento=orientamento,
         posa=posa, forma=forma, spostamento=spostamento, scala=scala, fotogramma=FOTOGRAMMA) # Salva le articolazioni e tutti i parametri da cui vengono. ik.py leggerà i parametri per modificarli



# controllo con le gaussiane della persona messe in posa da HUGS nello stesso fotogramma
f = np.load(f"export/{SEQ}_fotogrammi/{FOTOGRAMMA:05d}.npz")
persona = f["human_xyz"]  # centri delle gaussiane
print(f"fotogramma {FOTOGRAMMA}: smpl_scale {scala:.3f} -> 1 unita' = {cm_per_unita:.1f} cm")
for j, nome in BRACCIO.items():
    d = np.linalg.norm(persona - articolazioni[j], axis=1)    # distanza di ogni gaussiana dall'articolazione
    vicine = persona[d < VICINO_CM / cm_per_unita]    # solo quelle entro VICINO_CM sono considerate vicine
    scarto = np.linalg.norm(vicine.mean(axis=0) - articolazioni[j])   # calcolo il centro delle gaussiane vicine, e quanto dista dall’articolazione.
    print(f"{j:2d} {nome:13s} gaussiana piu' vicina a {d.min() * cm_per_unita:4.1f} cm, "
          f"{len(vicine):5d} gaussiane entro {VICINO_CM:.0f} cm, il loro centro a {scarto * cm_per_unita:4.1f} cm")

# telecamera del fotogramma, dalla convenzione Inria (render_gsplat qui non si puo' importare: in `hugs` non c'e' gsplat)
W, H = int(f["cam_image_width"]), int(f["cam_image_height"])
V = f["cam_world_view_transform"].T                            # matrice mondo -> telecamera [R | t]
fx, fy = W / (2 * np.tan(f["cam_fovx"] / 2)), H / (2 * np.tan(f["cam_fovy"] / 2))
p = articolazioni @ V[:3, :3].T + V[:3, 3]                     # mondo -> telecamera
u, v = fx * p[:, 0] / p[:, 2] + W / 2, fy * p[:, 1] / p[:, 2] + H / 2   # telecamera -> pixel

# immagine di controllo: ossa (articolazione -> padre) e articolazioni sulla foto; braccio destro in magenta
padri = smpl.parents.numpy()
plt.figure(figsize=(8, 8))
plt.imshow(f["image"])
for j in range(1, 24):
    plt.plot([u[j], u[padri[j]]], [v[j], v[padri[j]]], c="magenta" if j in BRACCIO else "yellow", lw=2)
plt.scatter(u, v, s=15, c="red", zorder=3)
for j in BRACCIO:
    plt.annotate(str(j), (u[j] + 4, v[j]), color="white", fontsize=9)
plt.xlim(u.min() - 120, u.max() + 120)                         # ritaglio attorno allo scheletro
plt.ylim(v.max() + 60, v.min() - 60)                           # asse verticale rovesciato, come nelle immagini
plt.axis("off")
os.makedirs("output/progetto/trasporto", exist_ok=True)
plt.savefig(f"output/progetto/trasporto/articolazioni_f{FOTOGRAMMA:03d}.png", bbox_inches="tight", dpi=80)
print(f"salvati export/{SEQ}_smpl_f{FOTOGRAMMA:03d}.npz e output/progetto/trasporto/articolazioni_f{FOTOGRAMMA:03d}.png")