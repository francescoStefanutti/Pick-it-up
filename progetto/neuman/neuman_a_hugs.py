"""
neuman_a_hugs.py - from the NeuMan preprocessing to the two files HUGS needs in 4d_humans/.

Besides the NeuMan outputs, HUGS reads (hugs/datasets/neuman.py, lines 200 and 286):
  4d_humans/smpl_optimized_aligned_scale.npz   SMPL of every frame, already placed in the scene:
                                               x_scene = scale * SMPL(betas, body_pose, global_orient) + transl
  4d_humans/sam_segmentations/mask_NNNN.png    person masks, 255 = person
For lab the HUGS authors made them with 4D-Humans. Here we build them from what NeuMan produces:
  smpl_output_optimized.pkl   per frame: pose (72 = root 3 + body 69, axis-angle, no translation) and betas
  alignments.npy              per image a 4x3 matrix [M^T; t] with x_scene = M x + t and M = s R (similarity)
  segmentations/NNNNN.png     Detectron2 masks, 255 = background
This is the same recipe as NeuManReader.read_smpls (hugs/datasets/neuman_utils/neuman_helper.py).

For each frame:  scale = s,  body_pose unchanged,  global_orient = R composed with NeuMan's root rotation,
transl = t + s (R - I) J0, because SMPL rotates the body about the pelvis J0 while the alignment
rotates about the origin. One body shape for all frames (median of NeuMan's betas): HUGS builds
a single canonical body and does not optimize betas.

Usage (environment `hugs`, from the ml-hugs folder):
    python -m progetto.neuman.neuman_a_hugs
If 4d_humans/ already exists (as in lab), the output goes to 4d_humans_neuman/ and the real files are kept.
EXCLUDED_FRAMES are written to 4d_humans/excluded_frames.txt: hugs/datasets/neuman.py (our change) drops them
from the training and validation splits.
"""
import os

import cv2
import joblib
import numpy as np
import torch
from scipy.spatial.transform import Rotation

from hugs.cfg.constants import SMPL_PATH
from hugs.models.modules.smpl_layer import SMPL

SEQ = "stanza"
EXCLUDED_FRAMES = list(range(74, 85))   # stanza: legs hidden by the table, scale 11-20% too small

d = f"data/neuman/dataset/{SEQ}"
out = f"{d}/4d_humans_neuman" if os.path.exists(f"{d}/4d_humans") else f"{d}/4d_humans"
os.makedirs(f"{out}/sam_segmentations", exist_ok=True)

images = sorted(os.listdir(f"{d}/images"))                     # NNNNN.png, the order HUGS uses
neuman = joblib.load(f"{d}/smpl_output_optimized.pkl")
neuman = neuman[list(neuman)[0]]                                # the only person: {'pose': [...], 'betas': [...]}
alignments = np.load(f"{d}/alignments.npy", allow_pickle=True).item()

# one body shape for all frames, and its pelvis at rest (in meters)
all_betas = np.array(neuman["betas"])
betas = np.median(all_betas, axis=0).astype(np.float32)
smpl = SMPL(SMPL_PATH)
rest = smpl(betas=torch.from_numpy(betas)[None], body_pose=torch.zeros(1, 69), global_orient=torch.zeros(1, 3))
J0 = rest.joints[0, 0].detach().numpy()

global_orient, body_pose, transl, scale, not_similar = [], [], [], [], 0.0
for name in images:
    i = int(name[:-4])                                          # NeuMan indexes the pkl by the number in the file name
    pose = np.asarray(neuman["pose"][i])
    A = np.asarray(alignments[name])
    M, t = A[:3].T, A[3]                                        # x_scene = M x + t
    sv = np.linalg.svd(M, compute_uv=False)                     # M = s R: three equal singular values
    s = sv.mean()
    not_similar = max(not_similar, (sv.max() - sv.min()) / s)
    R = M / s
    global_orient.append((Rotation.from_matrix(R) * Rotation.from_rotvec(pose[:3])).as_rotvec())
    body_pose.append(pose[3:])
    transl.append(t + s * (R @ J0 - J0))
    scale.append(s)

    # mask: Detectron2 has 255 = background, HUGS wants 255 = person
    seg = cv2.imread(f"{d}/segmentations/{name}", cv2.IMREAD_GRAYSCALE)
    cv2.imwrite(f"{out}/sam_segmentations/mask_{i:04d}.png", np.where(seg < 128, 255, 0).astype(np.uint8))

n = len(images)
np.savez(f"{out}/smpl_optimized_aligned_scale.npz",
         global_orient=np.array(global_orient, np.float32), body_pose=np.array(body_pose, np.float32),
         betas=np.tile(betas, (n, 1)), transl=np.array(transl, np.float32), scale=np.array(scale, np.float32))

print(f"{SEQ}: {n} frames -> {out}/")
print(f"betas: NeuMan's change by up to {np.abs(all_betas - betas).max():.2f} from the median used for all frames")
print(f"scale (meters -> scene units): {min(scale):.3f} - {max(scale):.3f}; "
      f"largest difference between the singular values of M: {100 * not_similar:.4f}%")
print(f"masks written: {len(os.listdir(f'{out}/sam_segmentations'))}")
np.savetxt(f"{out}/excluded_frames.txt", np.array(EXCLUDED_FRAMES, int), fmt="%d")
print(f"excluded from HUGS training and validation: {EXCLUDED_FRAMES}")
