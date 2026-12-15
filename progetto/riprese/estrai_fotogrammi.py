"""
estrai_fotogrammi.py - from the room videos (A with the objects, B with the empty table) the images for COLMAP and gsplat.

The video is read once with ffmpeg, already upright (phone rotation) and reduced to LARGHEZZA x ALTEZZA.
For each group of OGNI consecutive frames the sharpest one is kept: sharpness = variance of the Laplacian
of the grey image (high if there are sharp edges, low if the image is shaky or blurred).
The file name is the index of the frame in the video (time = index / 30 s), so one can always go back to the video.

Outputs: data/<SEQ>/immagini/<video>/NNNNN.png and data/<SEQ>/estrazione_<video>.npz (indices and sharpness of the kept ones).

Usage (cv environment, from the ml-hugs folder):
    python -m progetto.riprese.estrai_fotogrammi
"""
import os
import subprocess                   # to start ffmpeg and read the pixels it produces

import imageio.v2 as imageio        # only used to save the PNGs
import numpy as np

SEQ = "stanza2"                     # all the outputs go to data/stanza2/
VIDEO = {"A": "data/riprese/A_stanza.mp4", "B": "data/riprese/B_tavolo_vuoto.mp4"}   # short name of the video -> file
LARGHEZZA, ALTEZZA = 1080, 1920     # half of vertical 4K
OGNI = 10                           # one frame kept every OGNI (at 30 fps: 3 per second)


def nitidezza(rgb):
    """Variance of the Laplacian (4 neighbours minus 4 times the centre) on the grey image."""
    g = rgb.astype(np.float32).mean(2)          # mean of the 3 colours = grey image, in float to compute without limits
    lap = g[1:-1, 2:] + g[1:-1, :-2] + g[2:, 1:-1] + g[:-2, 1:-1] - 4 * g[1:-1, 1:-1]   # for each pixel: right + left + below + above - 4 times itself (close to 0 if the area is uniform, large on an edge)
    return lap.var()                            # many sharp edges = very different values = high variance; shaky image = low variance


for nome, percorso in VIDEO.items():            # same work first for A, then for B
    cartella = f"data/{SEQ}/immagini/{nome}"    # for example data/stanza2/immagini/A
    os.makedirs(cartella, exist_ok=True)        # creates it; if it already exists nothing happens
    # ffmpeg applies by itself the rotation written in the video; "area" downscales by averaging the pixels (no aliasing)
    lettore = subprocess.Popen(["ffmpeg", "-v", "error", "-i", percorso, "-vf", f"scale={LARGHEZZA}:{ALTEZZA}:flags=area", "-f", "rawvideo", "-pix_fmt", "rgb24", "-"], stdout=subprocess.PIPE)   # with "-" ffmpeg does not write a file but passes us the pixels, one frame after the other
    byte = LARGHEZZA * ALTEZZA * 3              # size of a frame: 3 bytes (red, green, blue) per pixel
    tenuti, nit_tenuti, tutte = [], [], []      # saved indices, their sharpness, sharpness of all the frames
    migliore, i = None, 0                       # best = (sharpness, index, image) in the current group
    while True:
        dati = lettore.stdout.read(byte)        # read a whole frame
        fine = len(dati) < byte                 # if less than a frame arrives, the video is over
        if not fine:
            rgb = np.frombuffer(dati, np.uint8).reshape(ALTEZZA, LARGHEZZA, 3)   # the bytes become an image: rows, columns, 3 colours
            n = nitidezza(rgb)
            tutte.append(n)                     # kept for all frames, even the discarded ones: needed for the final check
            if migliore is None or n > migliore[0]:     # first of the group, or sharper than the best so far
                migliore = (n, i, rgb)
            i += 1                              # index of the next frame
        if migliore is not None and (fine or i % OGNI == 0):    # group finished: the sharpest one is saved
            imageio.imwrite(f"{cartella}/{migliore[1]:05d}.png", migliore[2])   # name = index in the video on 5 digits, for example 01485.png
            tenuti.append(migliore[1]); nit_tenuti.append(migliore[0])
            migliore = None                     # the next group starts from zero
        if fine:
            break                               # the last group, even if short, has already been saved above
    tutte = np.array(tutte)
    np.savez(f"data/{SEQ}/estrazione_{nome}.npz", indici=np.array(tenuti), nitidezza=np.array(nit_tenuti),
             nitidezza_tutti=tutte, ogni=OGNI)  # which frames we kept and how sharp they were, to check them afterwards
    guadagno = np.median(np.array(nit_tenuti) / np.array([tutte[k // OGNI * OGNI:k // OGNI * OGNI + OGNI].mean() for k in tenuti]))   # sharpness of each kept frame divided by the mean of its group (the group of 1485 goes from 1480 to 1489), then the median
    print(f"{nome}: {i} fotogrammi letti, {len(tenuti)} tenuti in {cartella}/ "
          f"(nitidezza dei tenuti: mediana {guadagno:.2f} volte la media del loro gruppo)")   # above 1 = choosing the sharpest one helped