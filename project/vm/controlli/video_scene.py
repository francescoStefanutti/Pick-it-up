"""Video di controllo: per tutti i 124 fotogrammi, in ordine, foto vera | scena HUGS | gsplat v1 | gsplat v2
(scene senza persona, dalle telecamere del video), a meta' risoluzione, 8 fotogrammi al secondo."""
import os
import subprocess
import imageio.v2 as imageio
import torch
import numpy as np
import confronta_v1_v2 as c       # telecamere, scene caricate e funzione disegna

os.makedirs("/home/franz17/video_scene", exist_ok=True)
with torch.no_grad():
    for i, foto in enumerate(sorted(c.viste)):
        vera = torch.from_numpy(imageio.imread(f"{c.d}/images/{foto}")[..., :3]).cuda().float() / 255
        fila = torch.cat([vera] + [c.disegna(k, foto) for k in ("HUGS", "v1", "v2")], 1)[::2, ::2]
        fila = fila[: fila.shape[0] // 2 * 2, : fila.shape[1] // 2 * 2]
        imageio.imwrite(f"/home/franz17/video_scene/{i:05d}.png", (fila * 255).byte().cpu().numpy())
subprocess.run(["ffmpeg", "-v", "error", "-y", "-framerate", "8", "-i", "/home/franz17/video_scene/%05d.png",
                "-c:v", "libx264", "-pix_fmt", "yuv420p", "-crf", "20", "/home/franz17/video_scene_stanza.mp4"], check=True)
print("video pronto")
