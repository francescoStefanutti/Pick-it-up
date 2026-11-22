"""
veste.py - le gaussiane della persona per ogni posa della sequenza (animazione, gradino 3b).

sequenza.py ha calcolato le pose dello scheletro SMPL. Qui HUGS "veste" ogni posa con le gaussiane della persona,
con la stessa funzione dell'esportazione (_human in progetto/esportazione/export_utils.py). HUGS si carica una volta
sola; i dati del fotogramma (telecamera, orientamento, forma, scala) si leggono una volta e per ogni posa cambiano
solo posa e spostamento.
Per ogni posa un file export/<SEQ>_sequenza_fNNN/PPP.npz con persona (solo colore base) e telecamera, con i nomi
dei campi di render_gsplat.py e dell'esportazione (human_*, cam_*): video.py (ambiente cv) li disegna con gsplat.

Uso (ambiente hugs, dalla cartella ml-hugs), dopo sequenza.py:
    python -m progetto.trasporto.veste
"""
import glob
import os

import numpy as np
import torch
from omegaconf import OmegaConf

from hugs.cfg.config import cfg as cfg_predefinita
from hugs.trainer import GaussianTrainer
from progetto.esportazione.export_utils import _frame_data, _human, _put_camera, _put_gaussians

SEQ = "stanza"
FOTOGRAMMA = 120
MODELLO = "output/pretrained_models/stanza_transl"      # cartella del modello di HUGS addestrato sulla sequenza

# HUGS come in presa.py: configurazione dell'addestramento in modalita' valutazione e ultimi pesi salvati
cfg = OmegaConf.merge(cfg_predefinita, OmegaConf.load(f"{MODELLO}/config_train.yaml"))
cfg.eval = True
cfg.logdir = cfg.logdir_ckpt = MODELLO
cfg.human.ckpt = sorted(glob.glob(f"{MODELLO}/*human*.pth") + glob.glob(f"{MODELLO}/ckpt/*human*.pth"))[-1]
cfg.scene.ckpt = sorted(glob.glob(f"{MODELLO}/*scene*.pth") + glob.glob(f"{MODELLO}/ckpt/*scene*.pth"))[-1]
trainer = GaussianTrainer(cfg)

dati = _frame_data(trainer.val_dataset, FOTOGRAMMA)    # telecamera e parametri SMPL del fotogramma
sequenza = np.load(f"export/{SEQ}_sequenza_f{FOTOGRAMMA:03d}.npz")
cartella = f"export/{SEQ}_sequenza_f{FOTOGRAMMA:03d}"
os.makedirs(cartella, exist_ok=True)

for k, (posa, spostamento) in enumerate(zip(sequenza["pose"], sequenza["spostamenti"])):
    dati["body_pose"] = torch.from_numpy(posa).float().cuda()
    dati["transl"] = torch.from_numpy(spostamento).float().cuda()
    with torch.no_grad():
        persona = _human(trainer, dati)                    # gaussiane della persona nella posa k
    uscita = {}
    _put_gaussians(uscita, "human", persona, base_color_only=True)
    _put_camera(uscita, dati)
    np.savez(f"{cartella}/{k:03d}.npz", **uscita)
    if k % 10 == 0:
        print(f"posa {k:3d} di {len(sequenza['pose'])} ({sequenza['fasi'][k]})")
print(f"salvate {len(sequenza['pose'])} pose in {cartella}/")
