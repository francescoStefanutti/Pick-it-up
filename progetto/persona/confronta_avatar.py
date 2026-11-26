"""
confronta_avatar.py - immagine di confronto tra due avatar della persona sugli stessi fotogrammi di addestramento:
foto | avatar A | avatar B, con la posa ottimizzata sul fotogramma. Le immagini vengono da controlla_addestramento.py
lanciato con SALVA=CARTELLA e NOME=A, poi NOME=B (file foto_NNNNN.png, A_NNNNN.png, B_NNNNN.png). Solo CPU.

Uso (ambiente cv: serve imageio, che in hugs non c'e'; dalla cartella ml-hugs):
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
