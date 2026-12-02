"""Video: foto vera | modello 2 (124 fotogrammi) | modello nuovo (piu' fotogrammi), persona di HUGS nella posa di
NeuMan + scena gsplat v2. Barra in alto (colore del fotogramma nel modello nuovo): verde addestramento,
arancione validazione, rosso escluso o non usato. Uso (ambiente cv): python video_confronto_piu.py COPPIE CARTELLA_NUOVE"""
import os, subprocess, sys
import imageio.v2 as imageio
import numpy as np
import torch
from progetto.comune.render_gsplat import camera_from_npz, gaussians_from_npz, render

scena = gaussians_from_npz(np.load("export/stanza_scena_gsplat_v2.npz"), "scene")
BIANCO = torch.ones(3, device="cuda")
COLORE = {"train": [0, 0.7, 0], "val": [1, 0.6, 0], "nessuno": [0.9, 0, 0]}


def persona(d):
    g = gaussians_from_npz(d, "human")
    g["shs"] = torch.cat([g["shs"], torch.zeros(len(g["shs"]), 15, 3, device="cuda")], 1)
    return g


os.makedirs("/home/franz17/video_piu", exist_ok=True)
with torch.no_grad():
    for n, riga in enumerate(open(sys.argv[1])):
        k, j, _ = map(int, riga.split())
        vecchio = np.load(f"export/stanza_fotogrammi/{k:05d}.npz"); nuovo = np.load(f"{sys.argv[2]}/{j:05d}.npz")
        vera = torch.from_numpy(vecchio["image"]).cuda().float() / 255
        a = render([persona(vecchio), scena], camera_from_npz(vecchio), BIANCO, 3)[0]
        b = render([persona(nuovo), scena], camera_from_npz(nuovo), BIANCO, 3)[0]
        img = torch.cat([vera, a, b], 1)
        img[:12] = torch.tensor(COLORE[str(nuovo["split"])], device="cuda")
        img = img[::2, ::2]; img = img[: img.shape[0] // 2 * 2, : img.shape[1] // 2 * 2]
        imageio.imwrite(f"/home/franz17/video_piu/{n:05d}.png", (img * 255).byte().cpu().numpy())
subprocess.run(["ffmpeg", "-v", "error", "-y", "-framerate", "4", "-i", "/home/franz17/video_piu/%05d.png",
                "-c:v", "libx264", "-pix_fmt", "yuv420p", "-crf", "20", "/home/franz17/video_persona_piu.mp4"], check=True)
print("video pronto: /home/franz17/video_persona_piu.mp4")
