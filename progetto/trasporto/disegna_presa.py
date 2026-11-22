"""
disegna_presa.py - la persona nella posa originale e nella posa di presa, disegnate nella scena con gsplat
da due telecamere (gradino 2b, seconda parte).

Persona originale: quella del fotogramma esportata da export_gaussians.py --frames.
Persona in presa: quella messa in posa da HUGS con la posa dell'IK (presa.py).
La scena e' sempre la stessa (export/<SEQ>_scena.npz); la stella rossa e' il punto di presa.

Uso (ambiente cv, dalla cartella ml-hugs), dopo presa.py:
    python -m progetto.trasporto.disegna_presa
"""
import os

import matplotlib.pyplot as plt
import numpy as np
import torch

from progetto.comune.render_gsplat import camera_from_npz, gaussians_from_npz, render

SEQ = "stanza"
FOTOGRAMMA = 120
ALTRA_VISTA = 84           # fotogramma esportato che vede la persona dalla direzione piu' diversa (14 gradi in lab)
BIANCO = torch.ones(3, device="cuda")

scena = gaussians_from_npz(np.load(f"export/{SEQ}_scena.npz"), "scene")
originale = gaussians_from_npz(np.load(f"export/{SEQ}_fotogrammi/{FOTOGRAMMA:05d}.npz"), "human")
in_presa = gaussians_from_npz(np.load(f"export/{SEQ}_presa_f{FOTOGRAMMA:03d}.npz"), "human")
bersaglio = np.load(f"export/{SEQ}_ik_f{FOTOGRAMMA:03d}.npz")["bersaglio"]

# righe = telecamere, colonne = posa originale e posa di presa
fig, riquadri = plt.subplots(2, 2, figsize=(12, 12))
for riga, vista in zip(riquadri, [FOTOGRAMMA, ALTRA_VISTA]):
    cam = camera_from_npz(np.load(f"export/{SEQ}_fotogrammi/{vista:05d}.npz"))
    V, K = cam["viewmat"].cpu().numpy(), cam["K"].cpu().numpy()
    # pixel delle gaussiane delle due persone e del bersaglio (l'ultimo punto): servono per ritagliare
    punti = np.vstack([originale["xyz"].cpu().numpy(), in_presa["xyz"].cpu().numpy(), bersaglio[None]])
    p = punti @ V[:3, :3].T + V[:3, 3]                                   # mondo -> telecamera
    u = K[0, 0] * p[:, 0] / p[:, 2] + K[0, 2] - 0.5                      # telecamera -> pixel (-0.5: da gsplat
    v = K[1, 1] * p[:, 1] / p[:, 2] + K[1, 2] - 0.5                      # a matplotlib, centro del pixel)
    u0, u1 = np.percentile(u[:-1], [1, 99])
    v0, v1 = np.percentile(v[:-1], [1, 99])
    margine = 0.25 * max(u1 - u0, v1 - v0)
    for riquadro, persona, titolo in zip(riga, [originale, in_presa], ["posa originale", "posa di presa"]):
        immagine, _, _ = render([persona, scena], cam, BIANCO, 0)        # persona + scena, solo colore base
        riquadro.imshow(immagine.cpu().numpy())
        riquadro.scatter(u[-1], v[-1], s=200, c="red", marker="*")
        riquadro.set_xlim(u0 - margine, u1 + margine)
        riquadro.set_ylim(v1 + margine, v0 - margine)
        riquadro.set_title(f"fotogramma {vista}: {titolo}")
        riquadro.axis("off")

os.makedirs("output/progetto/trasporto", exist_ok=True)
plt.savefig(f"output/progetto/trasporto/presa_f{FOTOGRAMMA:03d}.png", bbox_inches="tight", dpi=80)
print(f"salvato output/progetto/trasporto/presa_f{FOTOGRAMMA:03d}.png")
