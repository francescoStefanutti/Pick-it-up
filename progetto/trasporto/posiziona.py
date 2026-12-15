"""
posiziona.py - places the avatar of the person (video C) standing in the stanza2 scene, in front of the object to pick up.
Writes the SMPL skeleton in scene coordinates, which sequenza.py and veste.py then read.

The avatar comes from another video (C), with another world; the scene (A) is already in metres (reference frame of metro.py: origin
at corner AD of the table, x along the short side towards the back, y along the long side towards the left, z up, table
at z = 0, floor at quota_pavimento). SMPL is in metres, so here smpl_scale = 1 and the translation is in metres.

1. body pose (the 23 joints) of frame FOTOGRAMMA_C of C, as optimized by HUGS (pose_NNNNNN.pth,
   our fix 8), and shape (betas) from the same training;
2. orientation: SMPL has y up and looks towards +z; we rotate it so that y goes to the scene z and the gaze towards
   the object, horizontally. LATO "fondo" (default): the avatar stands behind the table, between the table and the blackboard
   (wall at x ~ 1.75 m from the COLMAP points), and looks towards -x, i.e. towards the cameras of A: face,
   hand and object are visible. On the x < 0 side it would stand with its back between camera and table and hide the object;
3. position: pelvis at DISTANZA from the long edge of the table, at the height (y) of the object; feet on the floor
   (the lowest vertex at quota_pavimento). The object is the selected one (export/<SEQ>_selezione.npy, from the votes):
   centre = median of the centres of the chosen Gaussians, robust to the few wrong fragments. localizza.py is not used
   because it reads the avatar to choose the side of the grasp: first posiziona, then localizza.
Check: the projected SMPL silhouette, with the COLMAP cameras in metres, on VISTE photos of A, together with the outline
of the table and the footprint of the object.

Usage (hugs environment, from the ml-hugs folder):
    python -m progetto.trasporto.posiziona
"""
import os

import cv2
import numpy as np
import torch
from omegaconf import OmegaConf
from scipy.spatial.transform import Rotation

from hugs.cfg.constants import SMPL_PATH
from hugs.models.modules.smpl_layer import SMPL
from hugs.utils.rotations import rotation_6d_to_axis_angle
from progetto.comune.colmap_metrico import IMMAGINI, proietta, viste_metriche

SEQ = "stanza2"
FOTOGRAMMA = 0                                # number of the output files (stanza2 has no frame of the person)
POSE_C = "output/pretrained_models/persona_10000"          # training on C from which the pose is taken (pose_PASSO.pth)
PASSO = os.environ.get("PASSO", "010000")
MODELLO = os.environ.get("MODELLO", "output/pretrained_models/persona_nuova")   # avatar that will be dressed (veste.py): the body shape
                                                         # comes from here. Since 12 December our own from the horizontal video C (before, the authors' citron)
FOTOGRAMMA_C = int(os.environ.get("FOTOGRAMMA_C", 10))      # frame of C from which the pose is taken (10: facing, arms down)
DISTANZA = float(os.environ.get("DISTANZA", 0.30))         # metres between the table edge and the pelvis
LATO = os.environ.get("LATO", "fondo")      # "fondo": behind the table (x > short side), facing the cameras of A;
                                            # "davanti": on the cameras' side (x < 0), with its back to them, hides the table
N_FOTOGRAMMI_C = 251                                        # frames of video C
VISTE = 3
USCITA = "output/progetto/trasporto"
os.makedirs(USCITA, exist_ok=True)

rif = np.load(f"export/{SEQ}_riferimento.npz")
pavimento = float(rif["quota_pavimento"])
# selected object: only the centres of the Gaussians (np.load of a .npz reads one field at a time, not the whole scene)
scelte = np.load(f"export/{SEQ}_scena_gsplat_A_denso.npz")["scene_xyz"][np.load(f"export/{SEQ}_selezione.npy")]
centro_ogg = np.append(np.median(scelte[:, :2], axis=0), 0.0)                # on the table plane (z = 0), like the tape measure
dim_ogg = np.percentile(scelte, 95, axis=0) - np.percentile(scelte, 5, axis=0)   # footprint, for the check drawing

# 1. pose and shape from the HUGS training. Training frames = all except the validation and test ones
# (2, 7, 12, ...: get_data_splits in hugs/datasets/neuman.py), in the same increasing order.
addestramento = [i for i in range(N_FOTOGRAMMI_C) if i % 5 != 2]
k = addestramento.index(FOTOGRAMMA_C)
pose = torch.load(f"{POSE_C}/ckpt/pose_{PASSO}.pth", map_location="cpu")
posa = rotation_6d_to_axis_angle(pose["body_pose"][k].reshape(-1, 6)).reshape(69).numpy()
# shape: that of the body on which the avatar was learned (the Gaussians sit on that skeleton). For our own
# training it is in the poses file; for the models of the HUGS authors (output/pretrained_models/<seq>) it is the one
# HUGS reads from the dataset (4d_humans/, the same in all frames)
if os.path.exists(f"{MODELLO}/ckpt/pose_{PASSO}.pth"):
    forma = torch.load(f"{MODELLO}/ckpt/pose_{PASSO}.pth", map_location="cpu")["betas"].numpy()
else:
    seq_modello = OmegaConf.load(f"{MODELLO}/config_train.yaml").dataset.seq
    forma = np.load(f"data/neuman/dataset/{seq_modello}/4d_humans/smpl_optimized_aligned_scale.npz")["betas"][0]

# 2. orientation: columns of R = where the SMPL axes go (x to the left of the body, y up, z forward)
avanti = np.array([-1.0 if LATO == "fondo" else 1.0, 0.0, 0.0])      # towards the object
su = np.array([0.0, 0.0, 1.0])
R = np.stack([np.cross(su, avanti), su, avanti], axis=1)
orientamento = Rotation.from_matrix(R).as_rotvec()

# 3. position: SMPL with the orientation, then the translation that puts the pelvis in front of the object and the feet on the ground
smpl = SMPL(SMPL_PATH)
in_lotto = lambda x: torch.from_numpy(np.asarray(x)).float()[None]
uscita = smpl(betas=in_lotto(forma), body_pose=in_lotto(posa), global_orient=in_lotto(orientamento))
vertici0 = uscita.vertices[0].detach().numpy()
articolazioni0 = uscita.joints[0, :24].detach().numpy()
bordo = float(rif["lato_corto"]) if LATO == "fondo" else 0.0          # long edge of the table on the avatar's side
bacino = np.array([bordo - avanti[0] * DISTANZA, centro_ogg[1]])
spostamento = np.array([bacino[0] - articolazioni0[0, 0], bacino[1] - articolazioni0[0, 1],
                        pavimento - vertici0[:, 2].min()])
vertici, articolazioni = vertici0 + spostamento, articolazioni0 + spostamento
np.savez(f"export/{SEQ}_smpl_f{FOTOGRAMMA:03d}.npz", articolazioni=articolazioni, orientamento=orientamento,
         posa=posa, forma=forma, spostamento=spostamento, scala=1.0, fotogramma=FOTOGRAMMA_C)

altezza = vertici[:, 2].max() - vertici[:, 2].min()
print(f"posa del fotogramma {FOTOGRAMMA_C} di C ({POSE_C}, passo {PASSO}), forma di {MODELLO}; avatar alto {altezza * 100:.1f} cm")
print(f"bacino in ({articolazioni[0, 0]:.3f}, {articolazioni[0, 1]:.3f}, {articolazioni[0, 2]:.3f}) m; "
      f"oggetto selezionato ({len(scelte)} gaussiane) in ({centro_ogg[0]:.3f}, {centro_ogg[1]:.3f}); mano destra a "
      f"{np.linalg.norm(articolazioni[23, :2] - centro_ogg[:2]) * 100:.1f} cm in orizzontale dall'oggetto")
print(f"distanza minima del corpo dal bordo del tavolo: {np.min(avanti[0] * (bordo - vertici[:, 0])) * 100:.1f} cm")


# check: silhouette projected on photos of A
viste = viste_metriche("A/")
dentro = []
for nome, K, Rcw, t in viste:
    uv, z = proietta(vertici, K, Rcw, t)
    L, A = 2 * K[0, 2], 2 * K[1, 2]
    if (z > 0.3).all() and (uv[:, 0] > 0).all() and (uv[:, 0] < L).all() and (uv[:, 1] > 0).all() and (uv[:, 1] < A).all():
        dentro.append((nome, K, Rcw, t))
print(f"viste di A che inquadrano tutto l'avatar: {len(dentro)} su {len(viste)}")
# views as different as possible: the first, then each time the one with the centre farthest from those already chosen
centri = np.array([-Rcw.T @ t for _, _, Rcw, t in dentro])
scelte = [0]
while len(scelte) < min(VISTE, len(dentro)):
    d = np.min(np.linalg.norm(centri[:, None] - centri[scelte][None], axis=2), axis=1)
    scelte.append(int(d.argmax()))
angoli = rif["angoli"]
impronta = centro_ogg + np.array([[np.cos(a) * dim_ogg[0] / 2, np.sin(a) * dim_ogg[1] / 2, 0]
                                  for a in np.linspace(0, 2 * np.pi, 24)])
immagini = []
for i in scelte:
    nome, K, Rcw, t = dentro[i]
    img = cv2.imread(f"{IMMAGINI}/{nome}")
    sag = np.zeros(img.shape[:2], np.uint8)
    uv, _ = proietta(vertici, K, Rcw, t)
    for tr in np.round(uv[smpl.faces.astype(np.int64)] * 4).astype(np.int32):
        cv2.fillConvexPoly(sag, tr, 1, shift=2)
    img[sag > 0] = (0.5 * img[sag > 0] + [0, 0, 127]).astype(np.uint8)
    tav, _ = proietta(angoli[[0, 1, 3, 2]], K, Rcw, t)
    cv2.polylines(img, [tav.round().astype(np.int32)], True, (0, 255, 0), 3)
    imp, _ = proietta(impronta, K, Rcw, t)
    cv2.polylines(img, [imp.round().astype(np.int32)], True, (255, 255, 0), 3)
    for j in (0, 23):
        p, _ = proietta(articolazioni[j:j + 1], K, Rcw, t)
        cv2.circle(img, tuple(p[0].round().astype(int)), 10, (0, 255, 255), -1)
    cv2.putText(img, nome, (20, 60), cv2.FONT_HERSHEY_SIMPLEX, 2, (255, 255, 255), 4)
    immagini.append(cv2.resize(img, (img.shape[1] // 2, img.shape[0] // 2)))
h = min(x.shape[0] for x in immagini)
cv2.imwrite(f"{USCITA}/posiziona_{SEQ}.jpg", np.concatenate([x[:h] for x in immagini], 1), [cv2.IMWRITE_JPEG_QUALITY, 85])
print(f"salvati export/{SEQ}_smpl_f{FOTOGRAMMA:03d}.npz e {USCITA}/posiziona_{SEQ}.jpg "
      f"(rosso: avatar; verde: tavolo; azzurro: oggetto; gialli: bacino e mano destra)")
