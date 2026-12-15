"""
controlla_scala.py - check of the NeuMan person: height of the SMPL body and scale of the scene.

  1. height of the SMPL body with the estimated shape (median betas of 4d_humans/), in the rest pose (zero pose,
     standing with open arms): vertical distance between the highest and the lowest vertex, in cm (SMPL is in metres),
     against the measured height ALTEZZA_CM;
  2. NeuMan scale (metres -> scene units) per frame: median and spread.
Output: data/neuman/dataset/<SEQ>/controllo_scala.txt.

Usage (hugs environment, from the ml-hugs folder): SEQ=persona python -m progetto.persona.controlla_scala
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
altezza = (v[:, 1].max() - v[:, 1].min()) * 100                    # SMPL: y up, metres
s = p["scale"]
righe = [f"altezza del corpo SMPL (betas {np.round(p['betas'][0], 2).tolist()}): {altezza:.1f} cm, "
         f"misurata {ALTEZZA_CM:.0f} cm, differenza {altezza - ALTEZZA_CM:+.1f} cm ({100 * (altezza / ALTEZZA_CM - 1):+.1f}%)",
         f"scala di NeuMan (unita' della scena per metro), {len(s)} fotogrammi: mediana {np.median(s):.3f}, "
         f"5-95% {np.percentile(s, 5):.3f}-{np.percentile(s, 95):.3f}, min {s.min():.3f}, max {s.max():.3f}"]
open(f"{d}/controllo_scala.txt", "w").write("\n".join(righe) + "\n")
print("\n".join(righe))
