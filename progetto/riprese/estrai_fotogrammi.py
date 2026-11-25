"""
estrai_fotogrammi.py - dai video della stanza (A con gli oggetti, B con il tavolo vuoto) le immagini per COLMAP e gsplat.

Il video si legge una volta con ffmpeg, gia' raddrizzato (rotazione del telefono) e ridotto a LARGHEZZA x ALTEZZA.
Per ogni gruppo di OGNI fotogrammi consecutivi si tiene il piu' nitido: nitidezza = varianza del laplaciano
dell'immagine in grigio (alta se ci sono bordi netti, bassa se l'immagine e' mossa o sfocata).
Il nome del file e' l'indice del fotogramma nel video (tempo = indice / 30 s), cosi' si risale sempre al video.

Uscite: data/<SEQ>/immagini/<video>/NNNNN.png e data/<SEQ>/estrazione_<video>.npz (indici e nitidezza dei tenuti).

Uso (ambiente cv, dalla cartella ml-hugs):
    python -m progetto.riprese.estrai_fotogrammi
"""
import os
import subprocess

import imageio.v2 as imageio
import numpy as np

SEQ = "stanza2"
VIDEO = {"A": "data/riprese/A_stanza.mp4", "B": "data/riprese/B_tavolo_vuoto.mp4"}
LARGHEZZA, ALTEZZA = 1080, 1920     # meta' del 4K verticale
OGNI = 10                           # un fotogramma tenuto ogni OGNI (a 30 fps: 3 al secondo)


def nitidezza(rgb):
    """Varianza del laplaciano (4 vicini meno 4 volte il centro) sull'immagine in grigio."""
    g = rgb.astype(np.float32).mean(2)
    lap = g[1:-1, 2:] + g[1:-1, :-2] + g[2:, 1:-1] + g[:-2, 1:-1] - 4 * g[1:-1, 1:-1]
    return lap.var()


for nome, percorso in VIDEO.items():
    cartella = f"data/{SEQ}/immagini/{nome}"
    os.makedirs(cartella, exist_ok=True)
    # ffmpeg applica da solo la rotazione scritta nel video; "area" riduce mediando i pixel (niente aliasing)
    lettore = subprocess.Popen(["ffmpeg", "-v", "error", "-i", percorso, "-vf", f"scale={LARGHEZZA}:{ALTEZZA}:flags=area",
                                "-f", "rawvideo", "-pix_fmt", "rgb24", "-"], stdout=subprocess.PIPE)
    byte = LARGHEZZA * ALTEZZA * 3
    tenuti, nit_tenuti, tutte = [], [], []
    migliore, i = None, 0                       # migliore = (nitidezza, indice, immagine) nel gruppo corrente
    while True:
        dati = lettore.stdout.read(byte)
        fine = len(dati) < byte
        if not fine:
            rgb = np.frombuffer(dati, np.uint8).reshape(ALTEZZA, LARGHEZZA, 3)
            n = nitidezza(rgb)
            tutte.append(n)
            if migliore is None or n > migliore[0]:
                migliore = (n, i, rgb)
            i += 1
        if migliore is not None and (fine or i % OGNI == 0):    # gruppo finito: si salva il piu' nitido
            imageio.imwrite(f"{cartella}/{migliore[1]:05d}.png", migliore[2])
            tenuti.append(migliore[1]); nit_tenuti.append(migliore[0])
            migliore = None
        if fine:
            break
    tutte = np.array(tutte)
    np.savez(f"data/{SEQ}/estrazione_{nome}.npz", indici=np.array(tenuti), nitidezza=np.array(nit_tenuti),
             nitidezza_tutti=tutte, ogni=OGNI)
    guadagno = np.median(np.array(nit_tenuti) / np.array([tutte[k // OGNI * OGNI:k // OGNI * OGNI + OGNI].mean() for k in tenuti]))
    print(f"{nome}: {i} fotogrammi letti, {len(tenuti)} tenuti in {cartella}/ "
          f"(nitidezza dei tenuti: mediana {guadagno:.2f} volte la media del loro gruppo)")
