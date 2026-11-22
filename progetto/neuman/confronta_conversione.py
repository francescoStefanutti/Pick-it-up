"""
confronta_conversione.py - compares the SMPL and masks converted from NeuMan (neuman_a_hugs.py, in
4d_humans_neuman/) with the ones made with 4D-Humans that HUGS ships (4d_humans/). Only for sequences
that have both, like lab.

Per frame: the two scales, the distance between the two pelvises and the mean distance of the 24 joints
(in cm, using the real smpl_scale), the IoU of the two person masks; then median and worst value.
Image: the two skeletons (4D-Humans green, converted magenta) on the photos of the best, median and
worst frame.

Usage (environment `hugs`, from the ml-hugs folder):
    python -m progetto.neuman.confronta_conversione
"""
import os

import cv2
import matplotlib.pyplot as plt
import numpy as np
import torch

from hugs.cfg.constants import SMPL_PATH
from hugs.datasets.neuman_utils.neuman_helper import NeuManReader
from hugs.models.modules.smpl_layer import SMPL

SEQ = "lab"

d = f"data/neuman/dataset/{SEQ}"
real = np.load(f"{d}/4d_humans/smpl_optimized_aligned_scale.npz")
conv = np.load(f"{d}/4d_humans_neuman/smpl_optimized_aligned_scale.npz")
smpl = SMPL(SMPL_PATH)


def joints_in_scene(p):
    """24 joints of every frame in scene coordinates: scale * SMPL + transl, as HUGS does."""
    t = lambda k: torch.from_numpy(p[k]).float()
    out = smpl(betas=t("betas"), body_pose=t("body_pose"), global_orient=t("global_orient"))
    return out.joints[:, :24].detach().numpy() * p["scale"][:, None, None] + p["transl"][:, None]


J_real, J_conv = joints_in_scene(real), joints_in_scene(conv)
cm = 100 / real["scale"]                                          # cm per scene unit, frame by frame
pelvis = np.linalg.norm(J_conv[:, 0] - J_real[:, 0], axis=1) * cm
joints = np.linalg.norm(J_conv - J_real, axis=2).mean(axis=1) * cm
ratio = conv["scale"] / real["scale"]

iou = []
for name in sorted(os.listdir(f"{d}/4d_humans/sam_segmentations")):  # same names in both folders
    a = cv2.imread(f"{d}/4d_humans/sam_segmentations/{name}", cv2.IMREAD_GRAYSCALE) > 127
    b = cv2.imread(f"{d}/4d_humans_neuman/sam_segmentations/{name}", cv2.IMREAD_GRAYSCALE) > 127
    iou.append((a & b).sum() / (a | b).sum())
iou = np.array(iou)

print("frame  scale 4DH  scale NeuMan  pelvis cm  joints cm  mask IoU")
for i in range(len(joints)):
    print(f"{i:5d}  {real['scale'][i]:9.3f}  {conv['scale'][i]:12.3f}  {pelvis[i]:9.1f}  {joints[i]:9.1f}  {iou[i]:8.3f}")
print(f"\nscale NeuMan / 4D-Humans: median {np.median(ratio):.3f}, farthest from 1: {ratio[np.argmax(abs(ratio - 1))]:.3f}")
print(f"pelvis distance:          median {np.median(pelvis):.1f} cm, max {pelvis.max():.1f} cm (frame {pelvis.argmax()})")
print(f"mean joint distance:      median {np.median(joints):.1f} cm, max {joints.max():.1f} cm (frame {joints.argmax()})")
print(f"mask IoU:                 median {np.median(iou):.3f}, worst {iou.min():.3f} (frame {iou.argmin()})")

# image: the two skeletons on the photos of the best, median and worst frame (cameras from COLMAP)
caps = NeuManReader.read_captures(d, tgt_size=None)[0]           # one per image, same order as the npz rows
order = np.argsort(joints)
frames = [order[0], order[len(order) // 2], order[-1]]
parents = smpl.parents.numpy()
fig, axes = plt.subplots(1, 3, figsize=(15, 6))
for ax, i in zip(axes, frames):
    K, W2C = caps[i].intrinsic_matrix, caps[i].cam_pose.world_to_camera
    ax.imshow(plt.imread(caps[i].image_path))
    for J, color in [(J_real[i], "lime"), (J_conv[i], "magenta")]:
        p = (J @ W2C[:3, :3].T + W2C[:3, 3]) @ K.T                 # world -> camera -> pixels (homogeneous)
        u, v = p[:, 0] / p[:, 2], p[:, 1] / p[:, 2]
        for j in range(1, 24):
            ax.plot([u[j], u[parents[j]]], [v[j], v[parents[j]]], c=color, lw=2)
    ax.set_xlim(u.min() - 150, u.max() + 150)
    ax.set_ylim(v.max() + 80, v.min() - 80)
    ax.set_title(f"frame {i}: joints {joints[i]:.1f} cm apart")
    ax.axis("off")
axes[0].plot([], [], c="lime", label="4D-Humans (real)")
axes[0].plot([], [], c="magenta", label="converted from NeuMan")
axes[0].legend(loc="lower left")
os.makedirs("output/progetto/neuman", exist_ok=True)
plt.savefig(f"output/progetto/neuman/confronto_{SEQ}.png", bbox_inches="tight", dpi=80)
print(f"image: output/progetto/neuman/confronto_{SEQ}.png (frames {frames})")
