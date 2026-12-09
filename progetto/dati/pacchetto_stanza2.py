"""
pacchetto_stanza2.py - i dati per la selezione 3D su stanza2 (Ludovica, sul Mac), da mandare a parte: non va su GitHub.

Sul Mac gsplat non gira, quindi qui si calcolano anche profondita' e opacita' della scena da ogni vista di A (servono
al voto con visibilita' e al voto pesato). Scrive export/pacchetto_stanza2/ e export/pacchetto_stanza2.zip:
    scena.npz                       gaussiane di A_denso, stesso ordine della scena usata da tutta la catena;
                                    solo colore base (scene_shs (N, 1, 3), sh_degree 0) per stare piu' leggeri
    immagini/A/NNNNN.png            le 406 immagini di A raddrizzate (quelle viste da COLMAP)
    colmap/                         cameras.txt, images.txt, points3D.txt in metri (formato testo di COLMAP)
    profondita/A/NNNNN.npz          depth (profondita' attesa lungo l'asse della telecamera, m) e alpha, float16
    riferimento.npz                 misure col metro (metro.py)
    selezione_provvisoria.npy       cilindro attorno alla borraccia (selezione_metro.py), per confronto
    LEGGIMI.md                      contenuto e convenzioni (copia di progetto/dati/LEGGIMI_stanza2.md)

Uso (ambiente cv, dalla cartella ml-hugs; profondita' sulla GPU, ~406 viste):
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

# scena con il solo colore base: per il voto contano centri, forme e opacita'
d = np.load(SCENA)
leggera = {k: d[k] for k in ["scene_xyz", "scene_scales", "scene_rotq", "scene_opacity"]}
leggera["scene_shs"] = d["scene_shs"][:, :1]
leggera["scene_sh_degree"] = np.array(0)
np.savez(f"{USCITA}/scena.npz", **leggera)
print(f"scena: {len(leggera['scene_xyz'])} gaussiane -> {USCITA}/scena.npz")

for f in ["cameras.txt", "images.txt", "points3D.txt"]:
    shutil.copy(f"{COLMAP}/{f}", f"{USCITA}/colmap/{f}")
shutil.copy("export/stanza2_riferimento.npz", f"{USCITA}/riferimento.npz")
shutil.copy("export/stanza2_selezione.npy", f"{USCITA}/selezione_provvisoria.npy")
shutil.copy("progetto/dati/LEGGIMI_stanza2.md", f"{USCITA}/LEGGIMI.md")

# profondita' e opacita' della scena da ogni vista di A
scena = gaussians_from_npz(leggera, "scene")
bianco = torch.ones(3, device="cuda")      # non conta per profondita' e opacita'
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
