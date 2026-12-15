"""Estrae da un video il fotogramma piu' nitido di ogni gruppo di PER fotogrammi.

ffmpeg decodifica il video applicando la rotazione salvata dal telefono e lo riduce a 720 x 1280 (verticale);
la nitidezza e' la varianza del laplaciano dell'immagine in grigi. I fotogrammi scelti si chiamano 00000.png,
00001.png, ... come in NeuMan; scelti.json dice da quale fotogramma del video viene ciascuno.
Uso: python estrai_nitidi.py VIDEO CARTELLA_USCITA PER
"""
import json
import os
import subprocess
import sys

import imageio.v2 as imageio
import numpy as np

video, uscita, per = sys.argv[1], sys.argv[2], int(sys.argv[3])
L, A = 720, 1280
os.makedirs(f"{uscita}/raw_720p", exist_ok=True)
ffmpeg = subprocess.Popen(["ffmpeg", "-v", "error", "-i", video, "-vf", f"scale={L}:{A}:flags=area",
                           "-f", "rawvideo", "-pix_fmt", "rgb24", "-"], stdout=subprocess.PIPE)
scelti, migliore, n = [], None, 0


def salva():
    imageio.imwrite(f"{uscita}/raw_720p/{len(scelti):05d}.png", migliore[0])
    scelti.append({"indice": len(scelti), "fotogramma_video": migliore[1], "secondo": migliore[1] / 30,
                   "nitidezza": migliore[2]})


while True:
    dati = ffmpeg.stdout.read(L * A * 3)
    if len(dati) < L * A * 3:
        break
    img = np.frombuffer(dati, np.uint8).reshape(A, L, 3)
    g = img.astype(np.float32).mean(axis=2)
    lap = 4 * g[1:-1, 1:-1] - g[:-2, 1:-1] - g[2:, 1:-1] - g[1:-1, :-2] - g[1:-1, 2:]
    nitidezza = float(lap.var())
    if n > 0 and n % per == 0:                     # inizia un nuovo gruppo: salva il migliore del precedente
        salva()
        migliore = None
    if migliore is None or nitidezza > migliore[2]:
        migliore = (img.copy(), n, nitidezza)
    n += 1
salva()
json.dump(scelti, open(f"{uscita}/scelti.json", "w"), indent=1)
print(f"{video}: {n} fotogrammi letti, {len(scelti)} salvati in {uscita}/raw_720p")
