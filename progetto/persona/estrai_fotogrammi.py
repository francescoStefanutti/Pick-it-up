"""
estrai_fotogrammi.py - from the video of the person (C) the images for NeuMan: data/<SEQ>/raw_720p/NNNNN.png.

Like progetto/riprese/estrai_fotogrammi.py: the video is read once with ffmpeg (phone rotation applied),
reduced to LARGHEZZA x ALTEZZA (720x1280, vertical: the same number of pixels as stanza, already tested with NeuMan and
HUGS on the T4); for each group of OGNI frames the sharpest one is kept (variance of the Laplacian).
OGNI = 15 (2 per second at 30 fps), or more if that would exceed MAX_FOTO images (NeuMan slows down, and on
stanza 369 frames had not given a better person than 124). Consecutive numbering 00000, 00001, ...,
as NeuMan wants; the correspondence with the video is in data/<SEQ>/fotogrammi_video.txt.

Usage (cv environment, from the ml-hugs folder): VIDEO=path.mp4 USCITA=folder python -m progetto.persona.estrai_fotogrammi
"""
import math
import os
import subprocess

import imageio.v2 as imageio
import numpy as np


VIDEO = os.environ.get("VIDEO", "data/riprese/C_persona.mp4")
USCITA = os.environ.get("USCITA", "data/persona")
LARGHEZZA, ALTEZZA = 720, 1280                     # vertical (video C); horizontal if the video is (below)
MAX_FOTO = 300



def nitidezza(rgb):
    """Variance of the Laplacian on the grey image (as in progetto/riprese/estrai_fotogrammi.py)."""
    g = rgb.astype(np.float32).mean(2)
    lap = g[1:-1, 2:] + g[1:-1, :-2] + g[2:, 1:-1] + g[:-2, 1:-1] - 4 * g[1:-1, 1:-1]
    return lap.var()


totale = int(subprocess.run(["ffprobe", "-v", "error", "-count_packets", "-select_streams", "v:0", "-show_entries",
                             "stream=nb_read_packets", "-of", "csv=p=0", VIDEO], capture_output=True, text=True).stdout)
OGNI = max(15, math.ceil(totale / MAX_FOTO))
# orientation after the phone rotation (ffmpeg applies it before the filters): a horizontal video (9 December)
# becomes 1280x720, same number of pixels
primo = subprocess.run(["ffmpeg", "-v", "error", "-i", VIDEO, "-frames:v", "1", "-f", "rawvideo", "-pix_fmt", "gray",
                        "-vf", "scale='if(gt(iw,ih),2,1)':'if(gt(iw,ih),1,3)'", "-"], capture_output=True).stdout
if len(primo) == 2:                                # 2x1 pixels if horizontal, 1x3 if vertical
    LARGHEZZA, ALTEZZA = ALTEZZA, LARGHEZZA
os.makedirs(f"{USCITA}/raw_720p", exist_ok=True)
lettore = subprocess.Popen(["ffmpeg", "-v", "error", "-i", VIDEO, "-vf", f"scale={LARGHEZZA}:{ALTEZZA}:flags=area",
                            "-f", "rawvideo", "-pix_fmt", "rgb24", "-"], stdout=subprocess.PIPE)
byte = LARGHEZZA * ALTEZZA * 3
tenuti, migliore, i = [], None, 0
while True:
    dati = lettore.stdout.read(byte)
    fine = len(dati) < byte
    if not fine:
        rgb = np.frombuffer(dati, np.uint8).reshape(ALTEZZA, LARGHEZZA, 3)
        n = nitidezza(rgb)
        if migliore is None or n > migliore[0]:
            migliore = (n, i, rgb)
        i += 1
    if migliore is not None and (fine or i % OGNI == 0):
        imageio.imwrite(f"{USCITA}/raw_720p/{len(tenuti):05d}.png", migliore[2])
        tenuti.append(migliore[1]); migliore = None
    if fine:
        break
np.savetxt(f"{USCITA}/fotogrammi_video.txt", np.array(tenuti, int), fmt="%d")
print(f"{VIDEO}: {i} fotogrammi ({i / 30:.0f} s), uno ogni {OGNI}: {len(tenuti)} immagini {LARGHEZZA}x{ALTEZZA} in {USCITA}/raw_720p/")
