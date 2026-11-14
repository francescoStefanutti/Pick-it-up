"""
ik.py - inverse kinematics (IK, step 2a): the right hand of the SMPL skeleton goes to the grasp point
computed by localizza.py. Only the skeleton, without loading HUGS.

Unknowns: the rotations (axis-angle, 3 numbers each) of the joints in JOINTS: right collar, shoulder,
elbow and wrist, plus the three spine joints so the avatar can bend over the table. Everything else
(other joints, global_orient, betas, smpl_scale) stays as in the frame.
Loss = |hand - target|^2 (in meters, so the weights do not depend on the units of the scene)
       + sum_j LAMBDA_j |theta_j - theta_j,initial|^2 (stay close to the initial pose; the spine weighs
       more, so the body bends only as much as needed), minimized with Adam.
Hand = SMPL joint 23, in scene coordinates as HUGS does: smpl_scale * SMPL + transl.
If the target is horizontally farther than REACH x arm length from the shoulder, the whole avatar is
first moved horizontally (transl) toward it.

Usage (environment `hugs`, from the ml-hugs folder), after articolazioni.py and localizza.py for FRAME:
    python -m progetto.trasporto.ik
"""
import os

import matplotlib.pyplot as plt
import numpy as np
import torch
from scipy.spatial.transform import Rotation

from hugs.cfg.constants import SMPL_PATH
from hugs.models.modules.smpl_layer import SMPL

SEQ = "lab"
FRAME = 56
ARM = [14, 17, 19, 21]               # right collar, shoulder, elbow, wrist
SPINE = [3, 6, 9]                    # spine: lets the avatar bend over the table
JOINTS = ARM + SPINE
LAMBDA_ARM, LAMBDA_SPINE = 1e-3, 1e-2    # m^2 per rad^2: 1 rad costs like ~3 cm (arm) or ~10 cm (spine) of error
REACH = 0.9                          # fraction of the arm length that is comfortably reachable
STEPS, LR = 500, 0.02
SHOULDER, ELBOW, HAND = 17, 19, 23

s = np.load(f"export/{SEQ}_smpl_f{FRAME:03d}.npz")
loc = np.load(f"export/{SEQ}_localizzazione.npz")
target, up, table = loc["punto_presa"], loc["normale_tavolo"], loc["punto_tavolo"]
scale = float(s["smpl_scale"])                                   # scene units per meter
transl = s["transl"].copy()
smpl = SMPL(SMPL_PATH)
betas, glob = torch.from_numpy(s["betas"]).float()[None], torch.from_numpy(s["global_orient"]).float()[None]
pose0 = torch.from_numpy(s["body_pose"]).float().view(23, 3)     # row j-1 = joint j


def joints_in_scene(pose, transl):
    """24 joints in scene coordinates, as HUGS does: smpl_scale * SMPL + transl."""
    out = smpl(betas=betas, body_pose=pose.reshape(1, 69), global_orient=glob)
    return out.joints[0, :24] * scale + torch.from_numpy(transl).float()


# 1. reach: if the target is too far horizontally, move the avatar toward it
J0 = joints_in_scene(pose0, transl).detach().numpy()
arm = sum(np.linalg.norm(J0[a] - J0[b]) for a, b in [(17, 19), (19, 21), (21, 23)])
d = target - J0[SHOULDER]
below = -(d @ up)                                                # how far the target is below the shoulder
horizontal = d + below * up
h = np.linalg.norm(horizontal)
shift = max(h - REACH * arm, 0) * horizontal / h
transl = transl + shift
print(f"arm {100 * arm / scale:.0f} cm; target {100 * below / scale:.0f} cm below the shoulder and "
      f"{100 * h / scale:.0f} cm away horizontally; avatar moved {100 * np.linalg.norm(shift) / scale:.0f} cm toward it")

# 2. IK: Adam on the rotations of JOINTS
rows = torch.tensor([j - 1 for j in JOINTS])
theta0 = pose0[rows].clone()
theta = theta0.clone().requires_grad_(True)
lam = torch.tensor([LAMBDA_SPINE if j in SPINE else LAMBDA_ARM for j in JOINTS])[:, None]
target_t = torch.from_numpy(target).float()
opt = torch.optim.Adam([theta], lr=LR)
for step in range(STEPS):
    pose = pose0.index_put((rows,), theta)                       # initial pose with the JOINTS rows replaced
    error = (joints_in_scene(pose, transl)[HAND] - target_t) / scale     # hand - target, in meters
    loss = (error ** 2).sum() + (lam * (theta - theta0) ** 2).sum()
    opt.zero_grad()
    loss.backward()
    opt.step()
    if step % 100 == 0:
        print(f"step {step:3d}: hand {100 * error.norm().item():5.1f} cm from the target")

# 3. result: distance, how much each joint turned, elbow bending direction
pose = pose0.index_put((rows,), theta).detach()
J1 = joints_in_scene(pose, transl).detach().numpy()
print(f"final: hand {100 * np.linalg.norm(J1[HAND] - target) / scale:.1f} cm from the target")
for j, a, b in zip(JOINTS, theta0.numpy(), pose[rows].numpy()):
    turn = (Rotation.from_rotvec(a).inv() * Rotation.from_rotvec(b)).magnitude()
    print(f"joint {j:2d} turned by {np.degrees(turn):5.1f} degrees")
# the right elbow flexes about its local +y axis: a negative y would mean it bends backwards
print(f"right elbow rotation (local axis-angle): before {np.round(pose0[ELBOW - 1].numpy(), 2)}, "
      f"after {np.round(pose[ELBOW - 1].numpy(), 2)}")
np.savez(f"export/{SEQ}_ik_f{FRAME:03d}.npz", joints=J1, global_orient=s["global_orient"], body_pose=pose.reshape(69).numpy(),
         betas=s["betas"], transl=transl, smpl_scale=scale, frame=FRAME, target=target, shift=shift)

# 4. image: skeleton before (yellow) and after (cyan) and target (red) on the photo, and seen from the side
f = np.load(f"export/{SEQ}_fotogrammi/{FRAME:05d}.npz")
W, H = int(f["cam_image_width"]), int(f["cam_image_height"])
V = f["cam_world_view_transform"].T                              # world -> camera [R | t]
fx, fy = W / (2 * np.tan(f["cam_fovx"] / 2)), H / (2 * np.tan(f["cam_fovy"] / 2))
side = horizontal / h                                            # side view: horizontal toward the target, and up
parents = smpl.parents.numpy()
fig, (photo, view) = plt.subplots(1, 2, figsize=(14, 7))
photo.imshow(f["image"])
for J, color in [(J0, "yellow"), (J1, "cyan")]:
    P = np.vstack([J, target]) @ V[:3, :3].T + V[:3, 3]
    u, v = fx * P[:, 0] / P[:, 2] + W / 2, fy * P[:, 1] / P[:, 2] + H / 2
    x, y = (J - table) @ side * 100 / scale, (J - table) @ up * 100 / scale
    for j in range(1, 24):
        photo.plot([u[j], u[parents[j]]], [v[j], v[parents[j]]], c=color, lw=2)
        view.plot([x[j], x[parents[j]]], [y[j], y[parents[j]]], c=color, lw=2)
photo.scatter(u[24], v[24], s=200, c="red", marker="*", zorder=3)
photo.set_xlim(u.min() - 150, u.max() + 150)
photo.set_ylim(v.max() + 80, v.min() - 80)
photo.axis("off")
view.scatter((target - table) @ side * 100 / scale, (target - table) @ up * 100 / scale, s=200, c="red", marker="*")
view.axhline(0, c="gray")
view.set_aspect("equal")
view.set_xlabel("cm, horizontal toward the target")
view.set_ylabel("cm above the table")
os.makedirs("output/progetto/trasporto", exist_ok=True)
plt.savefig(f"output/progetto/trasporto/ik_f{FRAME:03d}.png", bbox_inches="tight", dpi=80)
print(f"saved export/{SEQ}_ik_f{FRAME:03d}.npz and output/progetto/trasporto/ik_f{FRAME:03d}.png")
