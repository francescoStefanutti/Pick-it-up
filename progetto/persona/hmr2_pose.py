"""
hmr2_pose.py - pose SMPL per fotogramma con HMR 2.0 (4D-Humans), al posto di quelle di ROMP/NeuMan.

Per ogni immagine di data/neuman/dataset/<SEQ>/images il riquadro della persona viene dalla maschera di NeuMan
(segmentations/, 0 = persona), quindi non serve il rilevatore ViTDet. HMR 2.0 stima, nella telecamera:
orientamento globale e posa del corpo (matrici di rotazione), forma (10 betas), 44 articolazioni 3D (senza spostamento)
e le stesse articolazioni nel ritaglio (2D). Lo spostamento nella telecamera (metri, convenzione OpenCV) si ricava
come in NeuMan: quello che, con la telecamera vera di COLMAP, proietta le articolazioni 3D sulle articolazioni 2D
(minimi quadrati, lineare in t). La conversione di 4D-Humans (cam_crop_to_full) presuppone una focale enorme, quasi
ortografica: con la nostra focale sposta il corpo di lato; e' salvata come cam_t_debole solo per confronto.
Uscita: data/neuman/dataset/<SEQ>/hmr2/grezzo.npz (nomi, global_orient (N,3,3), body_pose (N,23,3,3), betas (N,10),
cam_t (N,3), cam_t_debole (N,3), articolazioni_2d (N,44,2) in pixel, riquadri (N,4), focale).

Uso (ambiente 4dh, dalla cartella ml-hugs):
    SEQ=persona python -m progetto.persona.hmr2_pose
"""
import os

import cv2
import numpy as np
import torch
from hmr2.datasets.vitdet_dataset import ViTDetDataset
from hmr2.configs import get_config
from hmr2.models import DEFAULT_CHECKPOINT, HMR2

SEQ = os.environ.get("SEQ", "persona")
d = f"data/neuman/dataset/{SEQ}"
os.makedirs(f"{d}/hmr2", exist_ok=True)

cam = [l.split() for l in open(f"{d}/sparse/cameras.txt") if not l.startswith("#")][0]
L, A, focale = int(cam[2]), int(cam[3]), float(cam[4])
cx0, cy0 = float(cam[6]), float(cam[7])
# come load_hmr2 di 4D-Humans, ma senza il renderer (OpenGL non c'e' sulla VM e non serve)
cfg = get_config(os.path.join(os.path.dirname(os.path.dirname(DEFAULT_CHECKPOINT)), "model_config.yaml"),
                 update_cachedir=True)
cfg.defrost(); cfg.MODEL.BBOX_SHAPE = [192, 256]; cfg.freeze()
modello = HMR2.load_from_checkpoint(DEFAULT_CHECKPOINT, strict=False, cfg=cfg, init_renderer=False)
modello = modello.cuda().eval()

nomi = sorted(os.listdir(f"{d}/images"))
uscite = {k: [] for k in ("global_orient", "body_pose", "betas", "cam_t", "cam_t_debole", "articolazioni_2d", "riquadri")}


def spostamento(X, uv):
    """t che proietta X + t su uv con la telecamera di COLMAP: fx (X+tx) = u' (Z+tz), fy (Y+ty) = v' (Z+tz)."""
    u, v = uv[:, 0] - cx0, uv[:, 1] - cy0
    n = len(X)
    M = np.zeros((2 * n, 3)); y = np.zeros(2 * n)
    M[:n, 0], M[:n, 2], y[:n] = focale, -u, u * X[:, 2] - focale * X[:, 0]
    M[n:, 1], M[n:, 2], y[n:] = focale, -v, v * X[:, 2] - focale * X[:, 1]
    return np.linalg.lstsq(M, y, rcond=None)[0]


for nome in nomi:
    img = cv2.imread(f"{d}/images/{nome}")
    persona = cv2.imread(f"{d}/segmentations/{nome}", cv2.IMREAD_GRAYSCALE) < 128
    ys, xs = np.where(persona)
    riquadro = np.array([[xs.min(), ys.min(), xs.max(), ys.max()]], np.float32)
    batch = next(iter(torch.utils.data.DataLoader(ViTDetDataset(cfg, img, riquadro), batch_size=1)))
    batch = {k: v.cuda() if torch.is_tensor(v) else v for k, v in batch.items()}
    with torch.no_grad():
        out = modello(batch)
    p = out["pred_smpl_params"]
    s, tx, ty = out["pred_cam"][0].tolist()
    cx, cy = batch["box_center"][0].tolist()
    b = float(batch["box_size"][0])
    W, H = batch["img_size"][0].tolist()
    bs = b * s + 1e-9                                           # cam_crop_to_full con la focale di COLMAP
    uscite["cam_t_debole"].append([tx + 2 * (cx - W / 2) / bs, ty + 2 * (cy - H / 2) / bs, 2 * focale / bs])
    X = out["pred_keypoints_3d"][0].cpu().numpy()
    uv = np.array([cx, cy]) + out["pred_keypoints_2d"][0].cpu().numpy() * b     # dal ritaglio all'immagine
    uscite["cam_t"].append(spostamento(X, uv))
    uscite["articolazioni_2d"].append(uv)
    uscite["global_orient"].append(p["global_orient"][0, 0].cpu().numpy())
    uscite["body_pose"].append(p["body_pose"][0].cpu().numpy())
    uscite["betas"].append(p["betas"][0].cpu().numpy())
    uscite["riquadri"].append(riquadro[0])
uscite = {k: np.array(v, np.float32) for k, v in uscite.items()}
np.savez(f"{d}/hmr2/grezzo.npz", nomi=np.array(nomi), focale=focale, **uscite)
print(f"{SEQ}: {len(nomi)} fotogrammi -> {d}/hmr2/grezzo.npz; distanza della persona (m): "
      f"{np.percentile(uscite['cam_t'][:, 2], [5, 50, 95]).round(2).tolist()}; con la conversione di 4D-Humans "
      f"{np.percentile(uscite['cam_t_debole'][:, 2], [5, 50, 95]).round(2).tolist()}")
