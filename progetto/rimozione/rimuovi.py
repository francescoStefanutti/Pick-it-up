"""
rimuovi.py - removes the object from the scene and marks the area to fill (removal, first step).

Inputs: the scene (export/<SEQ>_scena_gsplat_A_denso.npz, in metres), the selection (one true/false for each Gaussian of the scene) and the
localization (export/<SEQ>_localizzazione.npz: oriented box of the object, table plane, plane
noise and scale in cm). Each Gaussian is described relative to the object: coordinates in the box (long, short, up)
and height above the table.
  a. drop the selected Gaussians;
  b. drop also the unselected ones inside the enlarged box and above the table layer: pieces missed by the
     vote (borders, floating shadows);
  c. area to fill = the volume of the enlarged box, from SOTTO_CM below the table surface up to the top.
     After a and b only the Gaussians of the table plane (with its thickness) remain inside: they are marked, because riempi.py will replace them with the empty
     table, and the limits of the volume are saved;
  d. object to carry: only the core of the removed Gaussians (inside the object box and above the
     table); the fringe around the base is removed but not carried.
Margin in cm (the 2-98 percentiles of localizza.py cut the borders a little, the margin covers them) and table layer
from the plane noise: no value tuned on a specific scene.

Check cameras from COLMAP in metres (progetto/comune/colmap_metrico.py).

Usage (cv environment, from the ml-hugs folder), after localizza.py:
    python -m progetto.rimozione.rimuovi
"""
import os

import matplotlib.pyplot as plt
import numpy as np
import torch

from progetto.comune.colmap_metrico import camera_gsplat, viste_metriche
from progetto.comune.render_gsplat import gaussians_from_npz, render

SEQ = "stanza2"
MARGINE_CM = 3.0           # how much the box is enlarged on each side, and at the top. The enlarged box is used to remove Gaussians missed by the vote
MARGINE_TAVOLO_CM = 6.0    # horizontal area of the table plane to replace (riempi.py)
N_SIGMA = 2.0              # thickness of the table layer: N_SIGMA times the plane noise, above and below
SOTTO_CM = 3.0             # the area to fill goes down to here below the surface: the whole thickness of the plane is replaced
MARGINE_NUCLEO_CM = 1.0    # how much the box of the object to carry is enlarged on each side
BASE_NUCLEO_CM = 1.5       # and minimum height above the table (base of the box to carry) (below it is table fringe, not carried)
VISTE = ["A/00000.png", "A/01439.png"]   # check cameras (photos of A)
BIANCO = torch.ones(3, device="cuda") # the rendering background

scena = np.load(f"export/{SEQ}_scena_gsplat_A_denso.npz")
scelti = np.load(f"export/{SEQ}_selezione.npy")               # Gaussians chosen by the vote
loc = np.load(f"export/{SEQ}_localizzazione.npz")             # output data of the localization: sizes etc. of the object and the table
centro, assi, dimensioni = loc["centro_scatola"], loc["assi"], loc["dimensioni"]
normale, p_tavolo = loc["normale_tavolo"], loc["punto_tavolo"]  # P_tavolo: any point of the table plane
cm_per_unita = float(loc["cm_per_unita"])                       # how many cm one scene unit is worth. Here the scene is already in metres (thanks to the conversion in metro), so it is 100; it is read from loc to work with any scale
margine = MARGINE_CM / cm_per_unita                             # the 3 cm in metres (0.03), to compare them with the positions of the Gaussians
spessore = N_SIGMA * float(loc["dispersione_tavolo"])

# each Gaussian relative to the object
xyz = scena["scene_xyz"]                        # centres of the scene Gaussians
q = (xyz - centro) @ assi                       # coordinates in the reference frame of the box: columns long, short, up
h = (xyz - p_tavolo) @ normale                  # height above the table plane
mezze = dimensioni[:2] / 2 + margine            # horizontal half sizes of the enlarged box
cima = dimensioni[2] + margine                  # dimensioni[2] = height of the object from the table to the top
impronta = (np.abs(q[:, 0]) <= mezze[0]) & (np.abs(q[:, 1]) <= mezze[1])   # Gaussians above or below the enlarged base, so no height limits here (the infinite column)
mezze_tavolo = dimensioni[:2] / 2 + MARGINE_TAVOLO_CM / cm_per_unita     # wider footprint for the plane to replace
impronta_tavolo = (np.abs(q[:, 0]) <= mezze_tavolo[0]) & (np.abs(q[:, 1]) <= mezze_tavolo[1])

a = scelti                                                          # Gaussians chosen by the vote, not the ones left by the filter in the localization. That filter was used to compute the axes and other parameters, not to change the mask that reaches the removal
b = ~scelti & impronta & (h > spessore) & (h < cima)                # Gaussians not chosen by the vote but above the table layer: Gaussians of the object that the vote had missed
tolte = a | b                                                       # remove both
fondo = -SOTTO_CM / cm_per_unita                                    # bottom of the area to fill, below the table surface
c = ~tolte & impronta_tavolo & (h >= fondo) & (h <= spessore)       # the table plane under the object, with its thickness (the never-seen stain). They are not removed here, otherwise a hole would remain: riempi.py will replace them
resta = ~tolte                                                      # the ones that remain in the scene
print(f"margine {MARGINE_CM:.1f} cm (tavolo {MARGINE_TAVOLO_CM:.1f} cm), strato del tavolo +/- {spessore * cm_per_unita:.2f} cm\n"
      f"a. selezionate tolte: {a.sum()}\nb. non selezionate tolte (nella scatola allargata): {b.sum()}\n"
      f"c. gaussiane del tavolo nella zona da riempire: {c.sum()}\nrestano {resta.sum()} gaussiane su {len(xyz)}")

# scene without the object with the same fields as the A_denso scene (read by render_gsplat), and the area to fill
np.savez(f"export/{SEQ}_scena_senza_oggetto.npz",
         **{k: scena[k][resta] if scena[k].ndim > 0 and len(scena[k]) == len(xyz) else scena[k] for k in scena.files})
np.savez(f"export/{SEQ}_zona_da_riempire.npz", tavolo_da_sostituire=c[resta], tolte=tolte, centro_scatola=centro,   # this is everything riempi.py will need
         assi=assi, mezze_dimensioni=mezze_tavolo, fondo=fondo, cima=cima, normale_tavolo=normale,
         punto_tavolo=p_tavolo, margine=margine, spessore=spessore, cm_per_unita=cm_per_unita)
# d. object to carry: only the core of the removed Gaussians. The fringe around the base (table, contact
#    shadow, plane noise) is removed but not taken away with the object: core = inside the object box
#    with a small margin (the percentiles of localizza.py cut the borders a little) and above the table layer
#    by BASE_NUCLEO_CM. Same fields as the scene: used by the transport (video.py)
nucleo = (tolte & (np.abs(q[:, 0]) <= dimensioni[0] / 2 + MARGINE_NUCLEO_CM / cm_per_unita)
          & (np.abs(q[:, 1]) <= dimensioni[1] / 2 + MARGINE_NUCLEO_CM / cm_per_unita) & (h > BASE_NUCLEO_CM / cm_per_unita))
print(f"d. oggetto da trasportare: {nucleo.sum()} gaussiane; tolte ma non trasportate (frangia sul tavolo): {(tolte & ~nucleo).sum()}")
np.savez(f"export/{SEQ}_oggetto.npz",
         **{k: scena[k][nucleo] if scena[k].ndim > 0 and len(scena[k]) == len(xyz) else scena[k] for k in scena.files})


# check: before and after from two cameras, with the outline of the area (enlarged footprint on the table)
prima = gaussians_from_npz(scena, "scene")
dopo = gaussians_from_npz(np.load(f"export/{SEQ}_scena_senza_oggetto.npz"), "scene")
sul_tavolo = centro - ((centro - p_tavolo) @ normale) * normale                # centre of the base, on the plane
angoli = np.array([sul_tavolo + s0 * mezze[0] * assi[:, 0] + s1 * mezze[1] * assi[:, 1]
                   for s0, s1 in [(1, 1), (1, -1), (-1, -1), (-1, 1), (1, 1)]])   # closed rectangle
fig, riquadri = plt.subplots(2, 2, figsize=(12, 9))
for riga, vista in zip(riquadri, VISTE):
    cam = camera_gsplat(*next(v[1:] for v in viste_metriche() if v[0] == vista))
    V, K = cam["viewmat"].cpu().numpy(), cam["K"].cpu().numpy()
    p = angoli @ V[:3, :3].T + V[:3, 3]                                      # world -> camera
    u = K[0, 0] * p[:, 0] / p[:, 2] + K[0, 2] - 0.5                          # camera -> pixel (-0.5: from gsplat
    v = K[1, 1] * p[:, 1] / p[:, 2] + K[1, 2] - 0.5                          # to matplotlib, pixel centre)
    larghezza = max(np.ptp(u), np.ptp(v))
    for riquadro, gaussiane, titolo in zip(riga, [prima, dopo], ["prima", "dopo la rimozione"]):
        immagine, _, _ = render([gaussiane], cam, BIANCO, 0)
        riquadro.imshow(immagine.cpu().numpy())
        riquadro.plot(u, v, c="magenta", lw=2)
        riquadro.set_xlim(u.min() - larghezza, u.max() + larghezza)
        riquadro.set_ylim(v.max() + larghezza, v.min() - 1.5 * larghezza)
        riquadro.set_title(f"{vista}: {titolo}")
        riquadro.axis("off")
os.makedirs("output/progetto/rimozione", exist_ok=True)
plt.savefig(f"output/progetto/rimozione/rimozione_{SEQ}.png", bbox_inches="tight", dpi=80)
print(f"salvati export/{SEQ}_scena_senza_oggetto.npz, export/{SEQ}_zona_da_riempire.npz, export/{SEQ}_oggetto.npz "
      f"e output/progetto/rimozione/rimozione_{SEQ}.png")
