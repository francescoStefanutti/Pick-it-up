"""
riempi.py - fills the area under the removed object with the Gaussians of the empty-table splat (filling, step 3).

Inputs: the scene without the object and the area to fill (rimuovi.py), the empty-table splat already in the frame of the
scene: dense B (addestra_scena.py, same COLMAP as A, already in metres).
Area = enlarged footprint of the object (box of localizza.py + MARGINE_TAVOLO_CM of rimuovi.py), from the table layer to the
top. Steps:
  1. comparison ring around the footprint (from ANELLO_DA_CM to ANELLO_A_CM outside), solid Gaussians of the plane:
     a. height: difference between the medians of the heights above the table in the two splats -> the empty table is
        moved along the normal (the two splats are trained separately: the plane can differ by a few mm);
     b. colour: ratio, channel by channel, between the medians of the base colours in the two splats -> the colours
        of the added Gaussians are corrected (the two videos have slightly different light and exposure);
  2. the Gaussians of the table plane in the area, marked by rimuovi.py (the never-seen stain), are removed from the scene;
  3. the Gaussians of the same volume (from the bottom of the table layer to the top of the area) are taken from the
     empty-table splat and added;
  4. check image from two views: scene with the object, without the object, filled.
Output: export/<SEQ>_scena_riempita.npz, with the same fields as the scene.

Scene with the object = A_denso, check cameras from COLMAP in metres.

Usage (cv environment, from the ml-hugs folder), after rimuovi.py and the empty-table splat:
    python -m progetto.riempimento.riempi
"""
import os

import matplotlib.pyplot as plt
import numpy as np
import torch

from progetto.comune.colmap_metrico import camera_gsplat, viste_metriche
from progetto.comune.render_gsplat import gaussians_from_npz, render

SEQ = "stanza2"
ANELLO_DA_CM, ANELLO_A_CM = 3.0, 15.0   # comparison ring: how far outside the footprint it starts and ends
STRATO_CM = 2.0                         # in the ring only the Gaussians within 2 cm vertically from the table plane are considered
VISTE = ["A/00000.png", "A/01439.png"]
SCENA_CON_OGGETTO = f"export/{SEQ}_scena_gsplat_A_denso.npz"
TAVOLO_VUOTO = f"export/{SEQ}_scena_gsplat_B_denso.npz"
C0 = 0.28209479177387814                # spherical harmonic of degree 0: base colour = 0.5 + C0 * sh0
BIANCO = torch.ones(3, device="cuda")

zona = np.load(f"export/{SEQ}_zona_da_riempire.npz")                                    # area to fill
centro, assi, mezze = zona["centro_scatola"], zona["assi"], zona["mezze_dimensioni"]    # data of the object box
n, p0, cm = zona["normale_tavolo"], zona["punto_tavolo"], float(zona["cm_per_unita"])   # data of the table and the scale
fondo, cima = float(zona["fondo"]), float(zona["cima"])                                 # the vertical limits of the volume, measured as height above the table
scena = dict(np.load(f"export/{SEQ}_scena_senza_oggetto.npz"))                          # scene without the object (but with the stain to cover)
vuoto = dict(np.load(TAVOLO_VUOTO))                    # empty-table splat
# dict: np.load returns a special object that reads the fields from disk only when needed and cannot be modified


# posizione describes each Gaussian by "how far outside the hole" and "how high above the table"; anello uses these two numbers to choose the table Gaussians around the hole, needed for the comparison of step 1.
def posizione(xyz):
    """Coordinates relative to the area: distance outside the footprint (0 inside) and height above the table."""
    q = (xyz - centro) @ assi            # Gaussians in the object frame: how far along long, short, up
    fuori = np.linalg.norm(np.maximum(np.abs(q[:, :2]) - mezze, 0), axis=1)     # how far a Gaussian is outside the object box
    return fuori, (xyz - p0) @ n    # distance of the Gaussian from the box, height above the table


def anello(g):
    """Given a scene g, returns a true/false for each Gaussian: true if it is a Gaussian of the table plane in the ring around the hole."""
    fuori, h = posizione(g["scene_xyz"])
    return ((fuori > ANELLO_DA_CM / cm) & (fuori < ANELLO_A_CM / cm) & (np.abs(h) < STRATO_CM / cm) & (g["scene_opacity"][:, 0] > 0.5))


# 1. comparison in the ring: height and colour
a_s, a_v = anello(scena), anello(vuoto)         # the two masks, one per scene, to find the Gaussians in the ring
h_s, h_v = posizione(scena["scene_xyz"][a_s])[1], posizione(vuoto["scene_xyz"][a_v])[1]     # height of the ring Gaussians of each scene
dh = np.median(h_s) - np.median(h_v)            # the difference between the medians: how much lower (or higher) the plane of the empty table is than that of the scene.
colore = lambda g, m: 0.5 + C0 * g["scene_shs"][m, 0]                  # conversion of the sh0 coefficient to the colour of the chosen Gaussians
guadagno = np.median(colore(scena, a_s), 0) / np.median(colore(vuoto, a_v), 0)  # ratio between the colour of the table in the scene and in the empty table.
print(f"anello: {a_s.sum()} gaussiane della scena, {a_v.sum()} del tavolo vuoto")
print(f"altezza: tavolo vuoto spostato di {dh * cm * 10:+.1f} mm lungo la normale")
print(f"colore: guadagno per canale R G B = {np.round(guadagno, 3)}")

# 2. remove the stain: the Gaussians of the table plane in the area, marked by rimuovi.py
via = zona["tavolo_da_sostituire"]          # from rimuovi.py take the Gaussians to remove
resta = {k: v[~via] if v.ndim > 0 and len(v) == len(via) else v for k, v in scena.items()}  # keep all the Gaussians except those

# 3. the Gaussians of the empty table in the same volume, moved and with the corrected colour
xyz_v = vuoto["scene_xyz"] + dh * n                 # move all the empty-table Gaussians to the right height
fuori, h = posizione(xyz_v)                         # for each Gaussian compute how far outside the footprint and how high it is
dentro = (fuori == 0) & (h >= fondo) & (h <= cima)  # take only those inside the footprint and between top and bottom, i.e. the volume of the whole box of the object
nuove = {k: v[dentro].copy() if v.ndim > 0 and len(v) == len(dentro) else v for k, v in vuoto.items()} # dictionary for the Gaussians inside
nuove["scene_xyz"] = xyz_v[dentro]                  # positions of the Gaussians inside

base = np.clip(colore(nuove, slice(None)) * guadagno, 0, 1)    # base colour of all the pasted Gaussians multiplied by the gain to make it equal to the table of the scene
nuove["scene_shs"][:, 0] = (base - 0.5) / C0                   # convert the colour back to sh0
nuove["scene_shs"][:, 1:] *= guadagno                          # view-dependent spherical harmonics coefficients, scaled the same way

# The filled scene: the Gaussians of resta plus the new ones
riempita = {k: np.concatenate([resta[k], nuove[k]]) if resta[k].ndim > 0 and len(resta[k]) == len(resta["scene_xyz"]) else resta[k] for k in resta}
np.savez(f"export/{SEQ}_scena_riempita.npz", **riempita)
print(f"tolte {via.sum()} gaussiane della macchia, aggiunte {dentro.sum()} del tavolo vuoto -> "f"export/{SEQ}_scena_riempita.npz ({len(riempita['scene_xyz'])} gaussiane)")

# 4. check: scene with the object, without the object, filled, from two views, around the area
gruppi = [("con l'oggetto", np.load(SCENA_CON_OGGETTO)), ("senza oggetto", scena), ("riempita", riempita)]
angoli = np.array([centro - ((centro - p0) @ n) * n + s0 * mezze[0] * assi[:, 0] + s1 * mezze[1] * assi[:, 1] for s0, s1 in [(1, 1), (1, -1), (-1, -1), (-1, 1), (1, 1)]])
fig, riquadri = plt.subplots(len(VISTE), 3, figsize=(15, 5 * len(VISTE)))
for riga, vista in zip(riquadri, VISTE):
    cam = camera_gsplat(*next(v[1:] for v in viste_metriche() if v[0] == vista))
    V, K = cam["viewmat"].cpu().numpy(), cam["K"].cpu().numpy()
    q = angoli @ V[:3, :3].T + V[:3, 3]
    u, v = K[0, 0] * q[:, 0] / q[:, 2] + K[0, 2] - 0.5, K[1, 1] * q[:, 1] / q[:, 2] + K[1, 2] - 0.5
    lato = 1.3 * max(np.ptp(u), np.ptp(v))                             # tight framing around the area
    for riquadro, (titolo, g) in zip(riga, gruppi):
        immagine = render([gaussians_from_npz(g, "scene")], cam, BIANCO, int(g["scene_sh_degree"]))[0]
        riquadro.imshow(immagine.cpu().numpy())
        riquadro.plot(u, v, c="magenta", lw=1, ls="--")
        riquadro.set_xlim(u.mean() - lato, u.mean() + lato); riquadro.set_ylim(v.mean() + lato, v.mean() - lato)
        riquadro.set_title(f"{vista}: {titolo}")
        riquadro.axis("off")
os.makedirs("output/progetto/riempimento", exist_ok=True)
plt.savefig(f"output/progetto/riempimento/riempimento_{SEQ}.png", bbox_inches="tight", dpi=80)
print(f"immagine: output/progetto/riempimento/riempimento_{SEQ}.png")
