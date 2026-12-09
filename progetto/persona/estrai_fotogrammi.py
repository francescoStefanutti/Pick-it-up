"""
estrai_fotogrammi.py - dal video della persona (C) le immagini per NeuMan: data/<SEQ>/raw_720p/NNNNN.png.

Come progetto/riprese/estrai_fotogrammi.py: il video si legge una volta con ffmpeg (rotazione del telefono applicata),
ridotto a LARGHEZZA x ALTEZZA (720x1280, verticale: lo stesso numero di pixel di stanza, gia' provato con NeuMan e
HUGS sulla T4); per ogni gruppo di OGNI fotogrammi si tiene il piu' nitido (varianza del laplaciano).
OGNI = 15 (2 al secondo a 30 fps), oppure di piu' se cosi' si superano MAX_FOTO immagini (NeuMan rallenta, e su
stanza 369 fotogrammi non avevano dato una persona migliore di 124). Numerazione consecutiva 00000, 00001, ...,
come vuole NeuMan; la corrispondenza con il video e' in data/<SEQ>/fotogrammi_video.txt.

Uso (ambiente cv, dalla cartella ml-hugs): VIDEO=percorso.mp4 USCITA=cartella python -m progetto.persona.estrai_fotogrammi
"""
import math
import os
import subprocess

import imageio.v2 as imageio
import numpy as np


VIDEO = os.environ.get("VIDEO", "data/riprese/C_persona.mp4")
USCITA = os.environ.get("USCITA", "data/persona")
LARGHEZZA, ALTEZZA = 720, 1280                     # verticale (video C); orizzontale se il video lo e' (sotto)
MAX_FOTO = 300



def nitidezza(rgb):
    """Varianza del laplaciano sull'immagine in grigio (come in progetto/riprese/estrai_fotogrammi.py)."""
    g = rgb.astype(np.float32).mean(2)
    lap = g[1:-1, 2:] + g[1:-1, :-2] + g[2:, 1:-1] + g[:-2, 1:-1] - 4 * g[1:-1, 1:-1]
    return lap.var()


totale = int(subprocess.run(["ffprobe", "-v", "error", "-count_packets", "-select_streams", "v:0", "-show_entries",
                             "stream=nb_read_packets", "-of", "csv=p=0", VIDEO], capture_output=True, text=True).stdout)
OGNI = max(15, math.ceil(totale / MAX_FOTO))
# orientamento dopo la rotazione del telefono (ffmpeg la applica prima dei filtri): un video orizzontale (9 dicembre)
# diventa 1280x720, stesso numero di pixel
primo = subprocess.run(["ffmpeg", "-v", "error", "-i", VIDEO, "-frames:v", "1", "-f", "rawvideo", "-pix_fmt", "gray",
                        "-vf", "scale='if(gt(iw,ih),2,1)':'if(gt(iw,ih),1,3)'", "-"], capture_output=True).stdout
if len(primo) == 2:                                # 2x1 pixel se orizzontale, 1x3 se verticale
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
