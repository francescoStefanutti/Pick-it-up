"""
pacchetto_stanza2.py - the data for the 3D selection on stanza2 (Ludovica, on the Mac), to be sent separately: not on GitHub.

gsplat does not run on the Mac, so here we also compute the depth and opacity of the scene from every view of A (needed
by the visibility vote and the weighted vote). Writes export/pacchetto_stanza2/ and export/pacchetto_stanza2.zip:
    scena.npz                       Gaussians of A_denso, same order as the scene used by the whole chain;
                                    base colour only (scene_shs (N, 1, 3), sh_degree 0) to keep it lighter
    immagini/A/NNNNN.png            the 406 undistorted images of A (the ones seen by COLMAP)
    colmap/                         cameras.txt, images.txt, points3D.txt in metres (COLMAP text format)
    profondita/A/NNNNN.npz          depth (expected depth along the camera axis, m) and alpha, float16
    riferimento.npz                 tape-measure measurements (metro.py)
    LEGGIMI.md                      content and conventions (copy of progetto/dati/LEGGIMI_stanza2.md)

Usage (cv environment, from the ml-hugs folder; depths on the GPU, ~406 views):
    python -m progetto.dati.pacchetto_stanza2
"""
import os
import shutil

import numpy as np
import torch

from progetto.comune.colmap_metrico import COLMAP, IMMAGINI, camera_gsplat, viste_metriche
from progetto.comune.render_gsplat import gaussians_from_npz, render

SCENA = "export/stanza2_scena_gsplat_A_denso.npz"
USCITA = "export/pacchetto_stanza2"

os.makedirs(f"{USCITA}/profondita/A", exist_ok=True)
os.makedirs(f"{USCITA}/immagini/A", exist_ok=True)
os.makedirs(f"{USCITA}/colmap", exist_ok=True)

# scene with the base colour only: for the vote what matters is centres, shapes and opacities
d = np.load(SCENA)
leggera = {k: d[k] for k in ["scene_xyz", "scene_scales", "scene_rotq", "scene_opacity"]}
leggera["scene_shs"] = d["scene_shs"][:, :1]
leggera["scene_sh_degree"] = np.array(0)
np.savez(f"{USCITA}/scena.npz", **leggera)
print(f"scena: {len(leggera['scene_xyz'])} gaussiane -> {USCITA}/scena.npz")

for f in ["cameras.txt", "images.txt", "points3D.txt"]:
    shutil.copy(f"{COLMAP}/{f}", f"{USCITA}/colmap/{f}")
shutil.copy("export/stanza2_riferimento.npz", f"{USCITA}/riferimento.npz")
shutil.copy("progetto/dati/LEGGIMI_stanza2.md", f"{USCITA}/LEGGIMI.md")

# depth and opacity of the scene from every view of A
scena = gaussians_from_npz(leggera, "scene")
bianco = torch.ones(3, device="cuda")      # irrelevant for depth and opacity
viste = viste_metriche("A/")
for i, (nome, K, R, t) in enumerate(viste):
    shutil.copy(f"{IMMAGINI}/{nome}", f"{USCITA}/immagini/{nome}")
    with torch.no_grad():
        _, profondita, alpha = render([scena], camera_gsplat(K, R, t), bianco, 0)
    np.savez_compressed(f"{USCITA}/profondita/{nome[:-4]}.npz", depth=profondita.cpu().numpy().astype(np.float16),
                        alpha=alpha.cpu().numpy().astype(np.float16))
    if i % 50 == 0:
        print(f"{i + 1}/{len(viste)} {nome}: alpha medio {alpha.mean().item():.3f}, "
              f"profondita' mediana {profondita[alpha > 0.5].median().item():.2f} m")

shutil.make_archive(USCITA, "zip", "export", "pacchetto_stanza2")
print(f"{len(viste)} viste -> {USCITA}/ e {USCITA}.zip ({os.path.getsize(USCITA + '.zip') / 1e9:.2f} GB)")
