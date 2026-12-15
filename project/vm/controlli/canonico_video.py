"""Video dell'avatar canonico che ruota (posa A), due modelli affiancati con la stessa inquadratura.
Uso (ambiente cv): python canonico_video.py AVATAR_SINISTRA.npz AVATAR_DESTRA.npz USCITA.mp4"""
import os, subprocess, sys, tempfile
import imageio.v2 as imageio
import numpy as np
import torch
from progetto.comune.render_gsplat import gaussians_from_npz, render

avatar = [gaussians_from_npz(np.load(f), "human") for f in sys.argv[1:3]]
xyz = np.concatenate([a["xyz"].cpu().numpy() for a in avatar])
lo, hi = np.percentile(xyz, 0.1, 0), np.percentile(xyz, 99.9, 0)
centro, alto = (lo + hi) / 2, hi[1] - lo[1]
L, A, f = 512, 768, 1000.0
dist = f * alto * 1.25 / A
cartella = tempfile.mkdtemp()
with torch.no_grad():
    for k, ang in enumerate(np.linspace(0, 2 * np.pi, 72, endpoint=False)):
        c = centro + dist * np.array([np.sin(ang), 0, np.cos(ang)])
        z = (centro - c) / np.linalg.norm(centro - c); y = np.array([0, -1.0, 0]); x = np.cross(y, z); y = np.cross(z, x)
        R = np.stack([x, y, z]); Vm = np.eye(4); Vm[:3, :3] = R; Vm[:3, 3] = -R @ c
        cam = {"viewmat": torch.tensor(Vm, dtype=torch.float32, device="cuda"),
               "K": torch.tensor([[f, 0, L / 2], [0, f, A / 2], [0, 0, 1]], dtype=torch.float32, device="cuda"), "W": L, "H": A}
        img = torch.cat([render([a], cam, torch.ones(3, device="cuda"), 0)[0] for a in avatar], 1)
        imageio.imwrite(f"{cartella}/{k:05d}.png", (img * 255).byte().cpu().numpy())
subprocess.run(["ffmpeg", "-v", "error", "-y", "-framerate", "12", "-i", f"{cartella}/%05d.png", "-c:v", "libx264",
                "-pix_fmt", "yuv420p", "-crf", "20", sys.argv[3]], check=True)
print("salvato", sys.argv[3])
