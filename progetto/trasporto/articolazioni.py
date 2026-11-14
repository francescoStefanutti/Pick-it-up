"""
articolazioni.py - the 24 SMPL joints of one frame, in scene coordinates (IK, step 1).

HUGS poses the person with the SMPL skeleton: SMPL (in meters) -> x smpl_scale -> + transl
(hugs/models/hugs_trimlp.py, lines 458, 511, 515). It never returns the joints, so we compute them
with the same SMPL model and the same per-frame parameters that HUGS reads
(<dataset>/4d_humans/smpl_optimized_aligned_scale.npz), without loading the HUGS model.
Check: the joints must fall inside the person's Gaussians that HUGS posed for the same frame
(export/<SEQ>_fotogrammi/NNNNN.npz, written by export_gaussians.py --frames).

Usage (environment `hugs`, from the ml-hugs folder):
    python -m progetto.trasporto.articolazioni
"""
import os

import matplotlib.pyplot as plt
import numpy as np
import torch

from hugs.cfg.constants import SMPL_PATH
from hugs.models.modules.smpl_layer import SMPL

SEQ = "lab"
FRAME = 56                 # video frame
NEAR = 1.0                 # "nearby" Gaussians: closer than this to a joint (scene units)
ARM = {14: "right collar", 17: "right shoulder", 19: "right elbow", 21: "right wrist", 23: "right hand"}

# SMPL parameters of the frame: the same rows HUGS reads (hugs/datasets/neuman.py, lines 200 and 376-380)
params = np.load(f"data/neuman/dataset/{SEQ}/4d_humans/smpl_optimized_aligned_scale.npz")
global_orient = params["global_orient"][FRAME]     # (3,)  axis-angle of the root (pelvis)
body_pose = params["body_pose"][FRAME]             # (69,) axis-angle of the other 23 joints, 3 numbers each
betas = params["betas"][FRAME]                     # (10,) body shape
transl = params["transl"][FRAME]                   # (3,)  where the body is in the scene
scale = float(params["scale"][FRAME])              # SMPL is in meters: scene units = meters x scale
cm_per_unit = 100 / scale

# joints: SMPL in meters, then the same two steps as HUGS (scale, then translation)
smpl = SMPL(SMPL_PATH)
as_batch = lambda x: torch.from_numpy(x).float()[None]
out = smpl(betas=as_batch(betas), body_pose=as_batch(body_pose), global_orient=as_batch(global_orient))
joints = out.joints[0, :24].detach().numpy() * scale + transl    # the first 24 are the SMPL joints
np.savez(f"export/{SEQ}_smpl_f{FRAME:03d}.npz", joints=joints, global_orient=global_orient,
         body_pose=body_pose, betas=betas, transl=transl, smpl_scale=scale, frame=FRAME)

# check with the person's Gaussians posed by HUGS in the same frame
f = np.load(f"export/{SEQ}_fotogrammi/{FRAME:05d}.npz")
person = f["human_xyz"]
print(f"frame {FRAME}: smpl_scale {scale:.3f} -> 1 unit = {cm_per_unit:.1f} cm")
for j, name in ARM.items():
    d = np.linalg.norm(person - joints[j], axis=1)            # distance of every Gaussian from the joint
    near = person[d < NEAR]
    gap = np.linalg.norm(near.mean(axis=0) - joints[j])        # joint -> center of the nearby Gaussians
    print(f"{j:2d} {name:15s} nearest Gaussian {d.min() * cm_per_unit:4.1f} cm, "
          f"{len(near):5d} Gaussians within {NEAR * cm_per_unit:.0f} cm, their center {gap * cm_per_unit:4.1f} cm away")

# camera of the frame, from the Inria convention (render_gsplat cannot be imported here: no gsplat in `hugs`)
W, H = int(f["cam_image_width"]), int(f["cam_image_height"])
V = f["cam_world_view_transform"].T                            # world -> camera matrix [R | t]
fx, fy = W / (2 * np.tan(f["cam_fovx"] / 2)), H / (2 * np.tan(f["cam_fovy"] / 2))
p = joints @ V[:3, :3].T + V[:3, 3]                            # world -> camera
u, v = fx * p[:, 0] / p[:, 2] + W / 2, fy * p[:, 1] / p[:, 2] + H / 2   # camera -> pixels

# control image: bones (joint -> parent) and joints on the photo; right arm in magenta
parents = smpl.parents.numpy()
plt.figure(figsize=(8, 8))
plt.imshow(f["image"])
for j in range(1, 24):
    plt.plot([u[j], u[parents[j]]], [v[j], v[parents[j]]], c="magenta" if j in ARM else "yellow", lw=2)
plt.scatter(u, v, s=15, c="red", zorder=3)
for j in ARM:
    plt.annotate(str(j), (u[j] + 4, v[j]), color="white", fontsize=9)
plt.xlim(u.min() - 120, u.max() + 120)
plt.ylim(v.max() + 60, v.min() - 60)
plt.axis("off")
os.makedirs("output/progetto/trasporto", exist_ok=True)
plt.savefig(f"output/progetto/trasporto/articolazioni_f{FRAME:03d}.png", bbox_inches="tight", dpi=80)
print(f"saved export/{SEQ}_smpl_f{FRAME:03d}.npz and output/progetto/trasporto/articolazioni_f{FRAME:03d}.png")
