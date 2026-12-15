"""Disegna un avatar canonico (.npz human_*) da 4 lati, inquadratura con margine attorno a tutto il corpo.
Uso (ambiente cv): python canonico_disegna.py AVATAR.npz IMMAGINE.png"""
import sys
import imageio.v2 as imageio
import numpy as np
import torch
from progetto.comune.render_gsplat import gaussians_from_npz, render

g = gaussians_from_npz(np.load(sys.argv[1]), "human")
xyz = g["xyz"].cpu().numpy()
lo, hi = np.percentile(xyz, 0.1, 0), np.percentile(xyz, 99.9, 0)
centro, alto = (lo + hi) / 2, hi[1] - lo[1]
L, A, f = 512, 768, 1000.0
dist = f * alto * 1.25 / A                                         # tutta l'altezza piu' il 25% di margine
viste = []
for ang in np.radians([0, 90, 180, 270]):
    c = centro + dist * np.array([np.sin(ang), 0, np.cos(ang)])   # telecamera sul cerchio orizzontale
    z = (centro - c) / np.linalg.norm(centro - c); y = np.array([0, -1.0, 0]); x = np.cross(y, z); y = np.cross(z, x)
    R = np.stack([x, y, z]); V = np.eye(4); V[:3, :3] = R; V[:3, 3] = -R @ c
    cam = {"viewmat": torch.tensor(V, dtype=torch.float32, device="cuda"),
           "K": torch.tensor([[f, 0, L / 2], [0, f, A / 2], [0, 0, 1]], dtype=torch.float32, device="cuda"), "W": L, "H": A}
    viste.append(render([g], cam, torch.ones(3, device="cuda"), 0)[0])
imageio.imwrite(sys.argv[2], (torch.cat(viste, 1) * 255).byte().cpu().numpy())
print(f"altezza {alto:.3f}, distanza {dist:.2f}, salvato {sys.argv[2]}")
