"""
video.py - il video dell'animazione: per ogni posa la persona vestita da veste.py, disegnata nella scena con
gsplat dalla telecamera di un fotogramma, poi le immagini unite in un .mp4 con ffmpeg (animazione, gradino 3c).

La scena e' una costante: oggi la scena intera (con l'oggetto fermo); poi la scena senza oggetto di rimuovi.py,
piu' l'oggetto trasportato e il tavolo riempito.
Video: libx264, -pix_fmt yuv420p, larghezza e altezza pari (le immagini si ritagliano di un pixel se serve).

Uso (ambiente cv, dalla cartella ml-hugs), dopo veste.py:
    python -m progetto.trasporto.video
"""
import os
import subprocess

import imageio.v2 as imageio
import numpy as np
import torch

from progetto.comune.render_gsplat import camera_from_npz, gaussians_from_npz, render

SEQ = "stanza"
FOTOGRAMMA = 120
VISTA = 120                                    # fotogramma esportato da cui si guarda la scena
SCENA = f"export/{SEQ}_scena.npz"
BIANCO = torch.ones(3, device="cuda")

sequenza = np.load(f"export/{SEQ}_sequenza_f{FOTOGRAMMA:03d}.npz")
fps = int(sequenza["fps"])
scena = gaussians_from_npz(np.load(SCENA), "scene")
cam = camera_from_npz(np.load(f"export/{SEQ}_fotogrammi/{VISTA:05d}.npz"))
immagini = f"output/progetto/trasporto/video_f{FOTOGRAMMA:03d}_vista{VISTA:03d}"
os.makedirs(immagini, exist_ok=True)

for k in range(len(sequenza["pose"])):
    persona = gaussians_from_npz(np.load(f"export/{SEQ}_sequenza_f{FOTOGRAMMA:03d}/{k:03d}.npz"), "human")
    immagine, _, _ = render([persona, scena], cam, BIANCO, 0)            # persona + scena, solo colore base
    immagine = (immagine.cpu().numpy() * 255).round().astype(np.uint8)
    h, w = immagine.shape[0] // 2 * 2, immagine.shape[1] // 2 * 2          # dimensioni pari per yuv420p
    imageio.imwrite(f"{immagini}/{k:03d}.png", immagine[:h, :w])

video = f"output/progetto/trasporto/animazione_{SEQ}_f{FOTOGRAMMA:03d}_vista{VISTA:03d}.mp4"
subprocess.run(["ffmpeg", "-y", "-loglevel", "error", "-framerate", str(fps), "-i", f"{immagini}/%03d.png",
                "-c:v", "libx264", "-pix_fmt", "yuv420p", video], check=True)
print(f"{len(sequenza['pose'])} immagini a {fps} fps ({len(sequenza['pose']) / fps:.1f} s) -> {video}")
