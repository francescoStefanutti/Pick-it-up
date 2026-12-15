"""
confronta_avatar.py - comparison image between two avatars of the person on the same training frames:
photo | avatar A | avatar B, with the pose optimized on the frame. The images come from controlla_addestramento.py
run with SALVA=CARTELLA and NOME=A, then NOME=B (files foto_NNNNN.png, A_NNNNN.png, B_NNNNN.png). CPU only.

Usage (cv environment: needs imageio, which is not in hugs; from the ml-hugs folder):
    CARTELLA=output/progetto/persona/confronto A=10000 B=512 python -m progetto.persona.confronta_avatar
"""
import glob
import os

import imageio.v2 as imageio
import numpy as np

CARTELLA = os.environ["CARTELLA"]
A, B = os.environ["A"], os.environ["B"]

righe = []
for foto in sorted(glob.glob(f"{CARTELLA}/foto_*.png")):
    f = os.path.basename(foto)[5:]
    righe.append(np.concatenate([imageio.imread(foto), imageio.imread(f"{CARTELLA}/{A}_{f}"),
                                 imageio.imread(f"{CARTELLA}/{B}_{f}")], 1)[::2, ::2])
imageio.imwrite(f"{CARTELLA}/confronto_{A}_{B}.jpg", np.concatenate(righe, 0), quality=85)
print(f"{len(righe)} fotogrammi -> {CARTELLA}/confronto_{A}_{B}.jpg (foto | {A} | {B})")
