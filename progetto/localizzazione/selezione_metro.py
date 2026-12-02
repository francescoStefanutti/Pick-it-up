"""
selezione_metro.py - selezione provvisoria di un oggetto di stanza2 dalle misure col metro, finche' non arriva la
selezione 3D vera (Ludovica). Fa per stanza2 quello che selezione_scatola.py fa per stanza, senza clic: la scena e'
gia' in metri e il centro della base di ogni oggetto e' misurato (export/stanza2_riferimento.npz, da metro.py).

Si scelgono le gaussiane della scena il cui centro sta in un cilindro verticale attorno all'oggetto: raggio = meta'
del lato piu' lungo della base + MARGINE, da z = -MARGINE (tavolo a z = 0) all'altezza misurata + MARGINE. Il
margine e' abbondante di proposito: prende anche un po' di tavolo e di aria, che localizza.py toglie (pulizia,
piano del tavolo). Attenzione: localizza.py su questa selezione non e' una misura indipendente dal metro.

Uscita (contratto con la selezione 3D): export/stanza2_selezione.npy, booleano lungo quanto le gaussiane di SCENA,
nello stesso ordine. Controllo: centri scelti proiettati su una foto di A.

Uso (ambiente cv, dalla cartella ml-hugs):
    python -m progetto.localizzazione.selezione_metro
"""
import os

import imageio.v2 as imageio
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from progetto.comune.colmap_metrico import IMMAGINI, proietta, viste_metriche

SEQ = "stanza2"
SCENA = os.environ.get("SCENA", f"export/{SEQ}_scena_gsplat_A_denso.npz")
OGGETTO = os.environ.get("OGGETTO", "borraccia")
MARGINE = float(os.environ.get("MARGINE", 0.03))       # metri
VISTA = os.environ.get("VISTA", "A/00000.png")

rif = np.load(f"export/{SEQ}_riferimento.npz")
i = list(rif["oggetti"]).index(OGGETTO)
centro, dim = rif["centri_oggetti"][i], rif["dimensioni_oggetti"][i]
xyz = np.load(SCENA)["scene_xyz"]
raggio = max(dim[:2]) / 2 + MARGINE
scelti = (np.linalg.norm(xyz[:, :2] - centro[:2], axis=1) < raggio) & (xyz[:, 2] > -MARGINE) & (xyz[:, 2] < dim[2] + MARGINE)
np.save(f"export/{SEQ}_selezione.npy", scelti)
print(f"{OGGETTO}: cilindro di raggio {raggio * 100:.1f} cm, z da {-MARGINE * 100:.0f} a {(dim[2] + MARGINE) * 100:.1f} cm; "
      f"{scelti.sum()} gaussiane scelte su {len(xyz)} -> export/{SEQ}_selezione.npy")

nome, K, R, t = next(v for v in viste_metriche() if v[0] == VISTA)
uv, _ = proietta(xyz[scelti], K, R, t)
plt.figure(figsize=(6, 10))
plt.imshow(imageio.imread(f"{IMMAGINI}/{nome}"))
plt.scatter(uv[:, 0], uv[:, 1], s=0.2, c="red", alpha=0.3)
plt.axis("off"); plt.title(f"{OGGETTO}: centri scelti, {nome}")
os.makedirs("output/progetto/localizzazione", exist_ok=True)
plt.savefig(f"output/progetto/localizzazione/selezione_metro_{SEQ}.jpg", dpi=100, bbox_inches="tight")
