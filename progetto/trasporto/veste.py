"""
veste.py - the Gaussians of the person for every pose of the sequence (animation, step 3b).

sequenza.py computed the poses of the SMPL skeleton. Here HUGS "dresses" each pose with the Gaussians of the person,
with the same function as the export (_human in progetto/esportazione/export_utils.py). The model is loaded only
once; orientation, shape and scale are read once and for each pose only pose and translation change.

The avatar comes from another video (C), so there is no HUGS dataset nor camera of the frame: only the
person model is built (HUGS_TRIMLP, as in GaussianTrainer) with the shape of the sequence and the weights of MODELLO, and
orientation, shape and scale (1: scene in metres) are read from sequenza.py.
For each pose a file export/<SEQ>_sequenza_fNNN/PPP.npz with only the person (base colour only), with the field names
of render_gsplat.py and of the export (human_*): video.py (cv environment) draws them with gsplat, from a camera of A.

Usage (hugs environment, from the ml-hugs folder), after sequenza.py:
    python -m progetto.trasporto.veste
"""
import glob
import os
from types import SimpleNamespace

import numpy as np
import torch
from omegaconf import OmegaConf

from hugs.cfg.config import cfg as cfg_predefinita  # the base configuration of HUGS, with all the parameters and their default values
from hugs.models.hugs_trimlp import HUGS_TRIMLP     # the HUGS person model
from progetto.esportazione.export_utils import _human, _put_gaussians
# _human: the Gaussians of the person in a given pose (HUGS skinning)
# _put_gaussians: puts the Gaussians in a dictionary with the human_* names

SEQ = "stanza2"
FOTOGRAMMA = 0                                          # number in the file names (f000, from posiziona.py)
MODELLO = os.environ.get("MODELLO", "output/pretrained_models/persona_nuova")   # HUGS model folder: since 12 December our own from the horizontal video C (before, citron)
# Halos (11 December): the new avatar from video C has white halos on neck, shoulders and arms. The NeuMan masks are
# slightly wider than the person and behind there were the white walls of the corridor: the border Gaussians learned
# the white of the wall. With TOGLI_ALONI=1 the light (mean brightness > LUM_ALONI) and weakly coloured Gaussians are removed
# (max - min of the channels < SAT_ALONI): ~0.7% of the new avatar, almost transparent. On by default, with the new
# avatar; with citron it must be off (TOGLI_ALONI=0): its T-shirt has a light print that the filter would remove.
TOGLI_ALONI = os.environ.get("TOGLI_ALONI", "1") == "1"
LUM_ALONI, SAT_ALONI = 0.6, 0.15                        # with 0.45 no other halos disappear but the shoes are removed
C0 = 0.28209479177387814                                # colour = 0.5 + C0 * degree-0 coefficient of the spherical harmonics

cfg = OmegaConf.merge(cfg_predefinita, OmegaConf.load(f"{MODELLO}/config_train.yaml"))      # HUGS rebuilds the model exactly as it was when it was trained
sequenza = np.load(f"export/{SEQ}_sequenza_f{FOTOGRAMMA:03d}.npz")    # the skeleton poses computed by sequenza.py
cartella = f"export/{SEQ}_sequenza_f{FOTOGRAMMA:03d}"                  # one file per pose in this folder
os.makedirs(cartella, exist_ok=True)
# 1-2. only the person model, built as in GaussianTrainer (hugs/trainer/gs_trainer.py) and with the weights
# of the last checkpoint; orientation, shape and scale from the sequence (posiziona.py)
h = cfg.human
forma = torch.from_numpy(sequenza["forma"]).float().cuda()
modello = HUGS_TRIMLP(sh_degree=h.sh_degree, n_subdivision=h.n_subdivision, use_surface=h.use_surface,
                      init_2d=h.init_2d, rotate_sh=h.rotate_sh, isotropic=h.isotropic,
                      init_scale_multiplier=h.init_scale_multiplier, n_features=32, use_deformer=h.use_deformer,
                      disable_posedirs=h.disable_posedirs, triplane_res=h.triplane_res, betas=forma)
pesi = sorted(glob.glob(f"{MODELLO}/*human*.pth") + glob.glob(f"{MODELLO}/ckpt/human_*.pth"))[-1]
modello.load_state_dict(torch.load(pesi))
trainer = SimpleNamespace(human_gs=modello)                         # _human only needs trainer.human_gs
dati = {"global_orient": torch.from_numpy(sequenza["orientamento"]).float().cuda(), "betas": forma,
        "smpl_scale": torch.tensor(float(sequenza["scala"])).cuda()}
print(f"modello {pesi}: {modello.get_xyz.shape[0]} gaussiane, triplane {h.triplane_res}")

# 3. for each pose: the pose of the sequence instead of that of the frame, then HUGS dresses the skeleton with the Gaussians
for k, (posa, spostamento) in enumerate(zip(sequenza["pose"], sequenza["spostamenti"])):   # zip runs over poses and translations together: at each iteration pose k and where the body is in that pose
    dati["body_pose"] = torch.from_numpy(posa).float().cuda()           # dati is the "package" built in step 1-2: we overwrite the pose (rotations of the 23 joints)
    dati["transl"] = torch.from_numpy(spostamento).float().cuda()       # and the position in the scene (the avatar moves during the approach)
    with torch.no_grad():                                               # no gradient needed: we are not training
        persona = _human(trainer, dati)                    # Gaussians of the person in pose k (HUGS skinning)
    # 4. person with the names used by render_gsplat.py and the export (human_*)
    uscita = {}
    _put_gaussians(uscita, "human", persona, base_color_only=True)      # base colour only, as in the HUGS image
    if TOGLI_ALONI:                                                     # 5. optional: remove the white halos (see above)
        if k == 0:                                                      # decided on the first pose and the same for all: no Gaussians appearing and disappearing
            colore = np.clip(0.5 + C0 * uscita["human_shs"][:, 0], 0, 1)    # base colour (degree 0 of the spherical harmonics)
            tieni = ~((colore.mean(1) > LUM_ALONI) & (colore.max(1) - colore.min(1) < SAT_ALONI))   # remove the light, weakly coloured ones
            print(f"aloni: tolte {(~tieni).sum()} gaussiane quasi bianche su {len(tieni)}")
        for campo in ["human_xyz", "human_scales", "human_rotq", "human_opacity", "human_shs"]:
            uscita[campo] = uscita[campo][tieni]
    np.savez(f"{cartella}/{k:03d}.npz", **uscita)                       # 000.npz, 001.npz, ...: the same number as the pose in the sequence
    if k % 10 == 0:                                                     # every 10 poses prints how far it is and in which phase
        print(f"posa {k:3d} di {len(sequenza['pose'])} ({sequenza['fasi'][k]})")
print(f"salvate {len(sequenza['pose'])} pose in {cartella}/")
