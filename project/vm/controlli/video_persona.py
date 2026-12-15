"""Video della persona: per i 68 fotogrammi esportati, foto vera | modello 1 (passo 10.000) | modello 2 (traslazione
ottimizzata), persona di HUGS nella posa di NeuMan del fotogramma + scena gsplat v2. Barra in alto: verde =
addestramento, arancione = validazione, rosso = escluso (74-84) o non usato."""
import glob
import os
import subprocess
import numpy as np
import torch
from progetto.comune.render_gsplat import camera_from_npz, gaussians_from_npz, render

scena = gaussians_from_npz(np.load("export/stanza_scena_gsplat_v2.npz"), "scene")
BIANCO = torch.ones(3, device="cuda")
COLORE = {"train": [0, 0.7, 0], "val": [1, 0.6, 0], "nessuno": [0.9, 0, 0]}


def persona(f):
    g = gaussians_from_npz(np.load(f), "human")
    g["shs"] = torch.cat([g["shs"], torch.zeros(len(g["shs"]), 15, 3, device="cuda")], 1)   # grado 0 -> 16 coeff.
    return g


os.makedirs("/home/franz17/video_persona", exist_ok=True)
with torch.no_grad():
    for k, f2 in enumerate(sorted(glob.glob("export/stanza_fotogrammi/*.npz"))):
        f1 = f2.replace("stanza_fotogrammi", "stanza_fotogrammi_m1")
        d = np.load(f2)
        cam = camera_from_npz(d)
        vera = torch.from_numpy(d["image"]).cuda().float() / 255
        colonne = [vera] + [render([persona(f), scena], cam, BIANCO, 3)[0] for f in (f1, f2)]
        img = torch.cat(colonne, 1)
        img[:12] = torch.tensor(COLORE[str(d["split"])], device="cuda")
        img = img[::2, ::2]; img = img[: img.shape[0] // 2 * 2, : img.shape[1] // 2 * 2]
        import imageio.v2 as imageio
        imageio.imwrite(f"/home/franz17/video_persona/{k:05d}.png", (img * 255).byte().cpu().numpy())
subprocess.run(["ffmpeg", "-v", "error", "-y", "-framerate", "4", "-i", "/home/franz17/video_persona/%05d.png",
                "-c:v", "libx264", "-pix_fmt", "yuv420p", "-crf", "20", "/home/franz17/video_persona_stanza.mp4"], check=True)
print("video pronto")
