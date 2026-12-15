"""
controlla_sagome.py - per-frame check of the SMPL avatar that HUGS will use (persona sequence, video C).

For each frame:
  1. silhouette: the SMPL mesh of 4d_humans/smpl_optimized_aligned_scale.npz (x = scale * SMPL + translation), projected
     with the COLMAP camera and filled triangle by triangle; IoU with the person mask
     (4d_humans/sam_segmentations). The single scale does not change the projection: the IoU measures pose and position in the image;
  2. side: horizontal angle between the direction the body faces and the camera
     (0 = facing it, 180 = from behind, positive = the left side is visible).
With VECCHIO (another .npz, for example the ROMP poses) it also computes its silhouette and its IoU and draws them in blue.
CARTELLA_4D (default 4d_humans) is the folder of the .npz to check and of the masks.
Writes <CARTELLA_4D>/excluded_frames.txt (frames with IoU < SOGLIA_IOU, added to those already excluded) and
controllo_sagome.txt, and the check image output/progetto/persona/controllo_sagome.jpg:
  - rows of frames (FOTOGRAMMI): photo with the border of the mask (green), the SMPL silhouette (red) and that of
    VECCHIO (blue border);
  - top view: cameras and avatar pelvis before (VECCHIO, the .npz with the NeuMan scales) and after.

Usage (hugs environment, from the ml-hugs folder):
    SEQ=persona VECCHIO=<previous npz> python -m progetto.persona.controlla_sagome
"""
import os

import cv2
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch
from scipy.spatial.transform import Rotation

from hugs.cfg.constants import SMPL_PATH
from hugs.models.modules.smpl_layer import SMPL

SEQ = os.environ.get("SEQ", "persona")
SOGLIA_IOU = float(os.environ.get("SOGLIA_IOU", 0.6))
VECCHIO = os.environ.get("VECCHIO", "")
CARTELLA_4D = os.environ.get("CARTELLA_4D", "4d_humans")
NOME = os.environ.get("NOME", "controllo_sagome")
FOTOGRAMMI = [int(x) for x in os.environ.get("FOTOGRAMMI", "10,30,45,60,120,170,185,200").split(",")]
d = f"data/neuman/dataset/{SEQ}"
os.makedirs("output/progetto/persona", exist_ok=True)

# COLMAP cameras (PINHOLE, a single one): world -> camera and centre
cam = [l.split() for l in open(f"{d}/sparse/cameras.txt") if not l.startswith("#")][0]
L, A = int(cam[2]), int(cam[3])
fx, fy, cx, cy = map(float, cam[4:8])
viste = {}
for r in [l.split() for l in open(f"{d}/sparse/images.txt") if not l.startswith("#")][::2]:
    w, x, y, z = map(float, r[1:5])
    R = Rotation.from_quat([x, y, z, w]).as_matrix()
    t = np.array(list(map(float, r[5:8])))
    viste[r[9]] = (R, t, -R.T @ t)
nomi = sorted(os.listdir(f"{d}/images"))
giu = np.mean([viste[n][0].T @ [0, 1, 0] for n in nomi], 0); giu /= np.linalg.norm(giu)


def avatar(percorso):
    """Vertices of the avatar in the scene for each frame (x = scale * SMPL + translation), pelvis, body direction."""
    p = np.load(percorso)
    smpl = SMPL(SMPL_PATH)
    with torch.no_grad():
        out = smpl(betas=torch.from_numpy(p["betas"]), body_pose=torch.from_numpy(p["body_pose"]),
                   global_orient=torch.from_numpy(p["global_orient"]))
    s = p["scale"][:, None, None]
    v = s * out.vertices.numpy() + p["transl"][:, None]
    bacino = s[:, 0] * out.joints[:, 0].numpy() + p["transl"]
    Rg = Rotation.from_rotvec(p["global_orient"]).as_matrix()
    return v, bacino, Rg[:, :, 2], Rg[:, :, 0], p["scale"], smpl.faces.astype(np.int64)


v, bacino, avanti, sinistra, scala, facce = avatar(f"{d}/{CARTELLA_4D}/smpl_optimized_aligned_scale.npz")
if VECCHIO:
    v_v, b_v, av_v, si_v, s_v, _ = avatar(VECCHIO)


def proietta(vv, R, t):
    """Silhouette of the mesh (vertices in the scene) with the camera R, t."""
    pc = vv @ R.T + t
    uv = np.stack([fx * pc[:, 0] / pc[:, 2] + cx, fy * pc[:, 1] / pc[:, 2] + cy], 1)
    sag = np.zeros((A, L), np.uint8)
    tri = np.round(uv[facce] * 4).astype(np.int32)              # 2 bits of sub-pixel precision
    for tr in tri[(pc[facce, 2] > 0).all(1)]:                  # one at a time: fillPoly with several overlapping
        cv2.fillConvexPoly(sag, tr, 1, shift=2)                 # polygons leaves holes (even-odd rule)
    return sag


def angolo_lato(c, b, av, si):
    """Horizontal angle between the front of the body and the direction towards the camera (positive: left side)."""
    o = lambda u: u - (u @ giu) * giu
    vc, av, si = o(c - b), o(av), o(si)
    return np.degrees(np.arctan2(vc @ si / np.linalg.norm(si), vc @ av / np.linalg.norm(av)))


iou, iou_v, lato, lato_v, sagome = [], [], [], [], {}
for k, nome in enumerate(nomi):
    R, t, c = viste[nome]
    msk = cv2.imread(f"{d}/{CARTELLA_4D}/sam_segmentations/mask_{int(nome[:-4]):04d}.png", cv2.IMREAD_GRAYSCALE) > 127
    sag = proietta(v[k], R, t)
    iou.append((sag.astype(bool) & msk).sum() / max((sag.astype(bool) | msk).sum(), 1))
    lato.append(angolo_lato(c, bacino[k], avanti[k], sinistra[k]))
    sag_v = None
    if VECCHIO:
        sag_v = proietta(v_v[k], R, t)
        iou_v.append((sag_v.astype(bool) & msk).sum() / max((sag_v.astype(bool) | msk).sum(), 1))
        lato_v.append(angolo_lato(c, b_v[k], av_v[k], si_v[k]))
    if int(nome[:-4]) in FOTOGRAMMI:
        sagome[int(nome[:-4])] = (sag, msk, sag_v)
iou, lato, iou_v, lato_v = map(np.array, (iou, lato, iou_v, lato_v))

# excluded frames: those already in the file (written by neuman_a_hugs.py) plus those with low IoU
fe = f"{d}/{CARTELLA_4D}/excluded_frames.txt"
gia = set(np.atleast_1d(np.loadtxt(fe, dtype=int)).tolist()) if os.path.exists(fe) and os.path.getsize(fe) else set()
esclusi = sorted(gia | {int(n[:-4]) for n, x in zip(nomi, iou) if x < SOGLIA_IOU})
np.savetxt(fe, np.array(esclusi, int), fmt="%d")
tenuti = np.array([int(n[:-4]) not in esclusi for n in nomi])


def settori(angoli):
    a = np.abs(angoli)
    return {"fronte": int((a < 45).sum()), "fianco sinistro": int(((a >= 45) & (a <= 135) & (angoli > 0)).sum()),
            "fianco destro": int(((a >= 45) & (a <= 135) & (angoli < 0)).sum()), "spalle": int((a > 135).sum())}


righe = [f"{SEQ}: {len(nomi)} fotogrammi, scala {scala.min():.3f}-{scala.max():.3f}",
         f"IoU sagoma SMPL - maschera: mediana {np.median(iou):.3f}, 5% {np.percentile(iou, 5):.3f}, min {iou.min():.3f}",
         f"IoU < {SOGLIA_IOU}: {int((iou < SOGLIA_IOU).sum())} fotogrammi; esclusi in tutto {len(esclusi)}: {esclusi}",
         f"lati visti nei fotogrammi tenuti ({int(tenuti.sum())}): {settori(lato[tenuti])}",
         f"lati visti negli esclusi: {settori(lato[~tenuti])}",
         ] + ([f"VECCHIO {VECCHIO}: IoU mediana {np.median(iou_v):.3f}, 5% {np.percentile(iou_v, 5):.3f}, min {iou_v.min():.3f}; "
               f"meglio il nuovo in {int((iou > iou_v).sum())} fotogrammi su {len(nomi)}"] if VECCHIO else []) + \
        ["fotogramma, IoU, lato (gradi)" + (", IoU e lato di VECCHIO:" if VECCHIO else ":")] + \
        [f"  {n[:-4]} {iou[k]:.3f} {lato[k]:+.0f}" + (f" {iou_v[k]:.3f} {lato_v[k]:+.0f}" if VECCHIO else "")
         for k, n in enumerate(nomi)]
open(f"{d}/{NOME}.txt", "w").write("\n".join(righe) + "\n")
print("\n".join(righe[:6 if VECCHIO else 5]))

# check image
fig = plt.figure(figsize=(4 * len(sagome), 13))
for j, (i, (sag, msk, sag_v)) in enumerate(sorted(sagome.items())):
    img = cv2.cvtColor(cv2.imread(f"{d}/images/{i:05d}.png"), cv2.COLOR_BGR2RGB)
    img[sag > 0] = (0.5 * img[sag > 0] + [127, 0, 0]).astype(np.uint8)
    for m, col in ((msk.astype(np.uint8), [0, 255, 0]), (sag_v, [0, 80, 255])):
        if m is not None:
            img[cv2.dilate(m, np.ones((5, 5), np.uint8)) - m > 0] = col
    k = nomi.index(f"{i:05d}.png")
    ax = fig.add_subplot(2, len(sagome), j + 1); ax.imshow(img); ax.axis("off")
    ax.set_title(f"{i}: IoU {iou[k]:.2f}" + (f" (blu {iou_v[k]:.2f})" if VECCHIO else "") + f", lato {lato[k]:+.0f}°",
                 fontsize=10)
e1 = np.cross(giu, [1.0, 0, 0]); e1 /= np.linalg.norm(e1); e2 = np.cross(giu, e1)   # horizontal plane
piatto = lambda P: np.stack([P @ e1, P @ e2], -1)
C = piatto(np.array([viste[n][2] for n in nomi]))
ax = fig.add_subplot(2, 2, 3)
if VECCHIO:
    ax.scatter(*piatto(b_v).T, s=8, c="tab:orange", label="bacino di VECCHIO")
ax.scatter(*C.T, s=6, c="gray", label="telecamere")
ax.scatter(*piatto(bacino).T, s=8, c="tab:blue", label="bacino")
ax.set_aspect("equal"); ax.legend(fontsize=9); ax.set_title("vista dall'alto (unita' della scena)")
ax = fig.add_subplot(2, 2, 4)
if VECCHIO:
    ax.plot(s_v, c="tab:orange", label="scala di VECCHIO")
ax.plot(scala, c="tab:blue", label="scala")
ax2 = ax.twinx(); ax2.plot(iou, c="tab:green", lw=0.8)
if VECCHIO:
    ax2.plot(iou_v, c="tab:purple", lw=0.8); ax2.axhline(SOGLIA_IOU, c="tab:green", ls=":")
ax2.set_ylabel("IoU sagoma (verde; viola: VECCHIO)"); ax.set_xlabel("fotogramma"); ax.set_ylabel("unita' per metro"); ax.legend(fontsize=9)
fig.tight_layout()
fig.savefig(f"output/progetto/persona/{NOME}.jpg", dpi=70)
print(f"immagine: output/progetto/persona/{NOME}.jpg; tabella: {d}/{NOME}.txt")
