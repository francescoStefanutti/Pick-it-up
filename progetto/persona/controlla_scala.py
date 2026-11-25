"""
controlla_scala.py - controllo della persona di NeuMan: altezza del corpo SMPL e scala della scena.

  1. altezza del corpo SMPL con la forma stimata (betas mediane di 4d_humans/), in posa di riferimento (posa zero,
     in piedi a braccia aperte): distanza verticale tra il vertice piu' alto e il piu' basso, in cm (SMPL e' in metri),
     contro l'altezza misurata ALTEZZA_CM;
  2. scala di NeuMan (metri -> unita' della scena) per fotogramma: mediana e dispersione.
Uscita: data/neuman/dataset/<SEQ>/controllo_scala.txt.

Uso (ambiente hugs, dalla cartella ml-hugs): SEQ=persona python -m progetto.persona.controlla_scala
"""
import os

import numpy as np
import torch

from hugs.cfg.constants import SMPL_PATH
from hugs.models.modules.smpl_layer import SMPL

SEQ = os.environ.get("SEQ", "persona")
ALTEZZA_CM = 177.0
d = f"data/neuman/dataset/{SEQ}"
p = np.load(f"{d}/4d_humans/smpl_optimized_aligned_scale.npz")
smpl = SMPL(SMPL_PATH)
betas = torch.tensor(p["betas"][:1], dtype=torch.float32)
v = smpl(betas=betas, body_pose=torch.zeros(1, 69), global_orient=torch.zeros(1, 3)).vertices[0].detach().numpy()
altezza = (v[:, 1].max() - v[:, 1].min()) * 100                    # SMPL: y in su, metri
s = p["scale"]
righe = [f"altezza del corpo SMPL (betas {np.round(p['betas'][0], 2).tolist()}): {altezza:.1f} cm, "
         f"misurata {ALTEZZA_CM:.0f} cm, differenza {altezza - ALTEZZA_CM:+.1f} cm ({100 * (altezza / ALTEZZA_CM - 1):+.1f}%)",
         f"scala di NeuMan (unita' della scena per metro), {len(s)} fotogrammi: mediana {np.median(s):.3f}, "
         f"5-95% {np.percentile(s, 5):.3f}-{np.percentile(s, 95):.3f}, min {s.min():.3f}, max {s.max():.3f}"]
open(f"{d}/controllo_scala.txt", "w").write("\n".join(righe) + "\n")
print("\n".join(righe))
