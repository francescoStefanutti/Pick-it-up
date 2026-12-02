"""
hmr2_a_hugs.py - dalle pose di HMR 2.0 (hmr2_pose.py) ai file che HUGS legge in 4d_humans/, nel mondo di COLMAP.

Per il fotogramma i, HMR 2.0 da' il corpo nella telecamera: x_cam = SMPL(betas, posa, R_go) + t (metri, OpenCV).
La telecamera di COLMAP porta la telecamera nel mondo: x_mondo = c + s0 * R_cw x_cam, con s0 unico per tutto il video,
trovato come in neuman_a_hugs.py: bacino triangolato dai raggi di tutte le telecamere, s0 = mediana di
|bacino - c| / |bacino in metri|. Per HUGS (x_scena = scala * SMPL(betas, posa, R) + spostamento):
  R = R_cw R_go,  scala = s0,  spostamento = c + s0 (R_cw (J0 + t) - J0),
perche' SMPL ruota il corpo attorno al bacino J0. Una sola forma per tutti i fotogrammi (mediana dei betas di HMR 2.0).
Uscita: data/neuman/dataset/<SEQ>/<USCITA>/smpl_optimized_aligned_scale.npz, le maschere copiate da 4d_humans/ e
excluded_frames.txt vuoto.

Uso (ambiente hugs, dalla cartella ml-hugs):
    SEQ=persona python -m progetto.persona.hmr2_a_hugs
"""
import os
import shutil

import numpy as np
import torch
from scipy.spatial.transform import Rotation

from hugs.cfg.constants import SMPL_PATH
from hugs.models.modules.smpl_layer import SMPL

SEQ = os.environ.get("SEQ", "persona")
USCITA = os.environ.get("USCITA", "4d_humans_hmr2")
d = f"data/neuman/dataset/{SEQ}"
g = np.load(f"{d}/hmr2/grezzo.npz")
nomi = [str(n) for n in g["nomi"]]

# telecamere di COLMAP: rotazione telecamera -> mondo e centro
R_cw, c = [], []
viste = {}
for r in [l.split() for l in open(f"{d}/sparse/images.txt") if not l.startswith("#")][::2]:
    w, x, y, z = map(float, r[1:5])
    R = Rotation.from_quat([x, y, z, w]).as_matrix()
    viste[r[9]] = (R.T, -R.T @ np.array(list(map(float, r[5:8]))))
R_cw = np.array([viste[n][0] for n in nomi]); c = np.array([viste[n][1] for n in nomi])

betas = np.median(g["betas"], 0).astype(np.float32)
smpl = SMPL(SMPL_PATH)
J0 = smpl(betas=torch.from_numpy(betas)[None], body_pose=torch.zeros(1, 69),
          global_orient=torch.zeros(1, 3)).joints[0, 0].detach().numpy()

# scala unica dal bacino triangolato (come neuman_a_hugs.py)
D = np.einsum("nij,nj->ni", R_cw, J0[None] + g["cam_t"])        # bacino in metri, direzione nel mondo
u = D / np.linalg.norm(D, axis=1, keepdims=True)
usa = np.arange(len(c))
for _ in range(3):
    P = np.eye(3)[None] - u[usa, :, None] * u[usa, None, :]
    X = np.linalg.solve(P.sum(0), (P @ c[usa, :, None]).sum(0)[:, 0])
    v = X - c
    fuori = np.linalg.norm(v - (v * u).sum(1, keepdims=True) * u, axis=1)
    usa = np.where(fuori <= np.percentile(fuori, 80))[0]
per_fotogramma = np.linalg.norm(X - c, axis=1) / np.linalg.norm(D, axis=1)
s0 = float(np.median(per_fotogramma))

go = Rotation.from_matrix(R_cw @ g["global_orient"]).as_rotvec()
bp = Rotation.from_matrix(g["body_pose"].reshape(-1, 3, 3)).as_rotvec().reshape(len(nomi), 69)
transl = c + s0 * (np.einsum("nij,nj->ni", R_cw, J0[None] + g["cam_t"]) - J0[None])
n = len(nomi)
out = f"{d}/{USCITA}"
os.makedirs(out, exist_ok=True)
np.savez(f"{out}/smpl_optimized_aligned_scale.npz", global_orient=go.astype(np.float32), body_pose=bp.astype(np.float32),
         betas=np.tile(betas, (n, 1)), transl=transl.astype(np.float32), scale=np.full(n, s0, np.float32))
if not os.path.exists(f"{out}/sam_segmentations"):
    shutil.copytree(f"{d}/4d_humans/sam_segmentations", f"{out}/sam_segmentations")
open(f"{out}/excluded_frames.txt", "w").close()
print(f"{SEQ}: {n} fotogrammi -> {out}/")
print(f"scala unica {s0:.3f} (per fotogramma 5-95%: {np.percentile(per_fotogramma, 5):.3f}-"
      f"{np.percentile(per_fotogramma, 95):.3f}; raggi dal bacino: mediana {np.median(fuori):.3f}, 90% {np.percentile(fuori, 90):.3f})")
print(f"betas di HMR 2.0: mediana {betas.round(2).tolist()}, scarto massimo {np.abs(g['betas'] - betas).max():.2f}")
