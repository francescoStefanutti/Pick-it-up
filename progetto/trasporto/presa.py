"""
presa.py - le gaussiane della persona nella posa trovata dall'IK (gradino 2b, prima parte).

ik.py ha mosso solo lo scheletro SMPL. Qui si chiede a HUGS di mettere in posa le gaussiane della persona
con quella posa, con la stessa funzione dell'esportazione (_human in progetto/esportazione/export_utils.py).
Il file salvato contiene la persona e la telecamera del fotogramma con i nomi dei campi di render_gsplat.py
e dell'esportazione (human_*, cam_*), cosi' disegna_presa.py (ambiente cv) lo disegna con gsplat.

Controllo con i pesi di skinning: ogni gaussiana della persona e' "cucita" alle 24 articolazioni con dei pesi.
Quelle cucite soprattutto alla mano o al polso destri sono la mano vera dell'avatar: devono arrivare vicino
al punto di presa, non solo l'articolazione dello scheletro.

Uso (ambiente hugs, dalla cartella ml-hugs), dopo ik.py:
    python -m progetto.trasporto.presa
"""
import glob

import numpy as np
import torch
from omegaconf import OmegaConf

from hugs.cfg.config import cfg as cfg_predefinita
from hugs.trainer import GaussianTrainer
from progetto.esportazione.export_utils import _frame_data, _human, _put_camera, _put_gaussians

SEQ = "lab"
FOTOGRAMMA = 56
MODELLO = "output/pretrained_models/lab"       # cartella del modello di HUGS addestrato sulla sequenza
MANO, POLSO = 23, 21                            # articolazioni della mano destra

# 1. HUGS come in export_gaussians.py: configurazione dell'addestramento in modalita' valutazione e ultimi pesi
#    salvati (nella cartella del modello o nella sua ckpt/, dove li mette un addestramento nostro)
cfg = OmegaConf.merge(cfg_predefinita, OmegaConf.load(f"{MODELLO}/config_train.yaml"))
cfg.eval = True
cfg.logdir = cfg.logdir_ckpt = MODELLO
cfg.human.ckpt = sorted(glob.glob(f"{MODELLO}/*human*.pth") + glob.glob(f"{MODELLO}/ckpt/*human*.pth"))[-1]
cfg.scene.ckpt = sorted(glob.glob(f"{MODELLO}/*scene*.pth") + glob.glob(f"{MODELLO}/ckpt/*scene*.pth"))[-1]
trainer = GaussianTrainer(cfg)

# 2. dati del fotogramma come li costruisce HUGS (telecamera e parametri SMPL). Controllo: devono essere
#    gli stessi letti da articolazioni.py, altrimenti fotogramma o convenzioni non tornano
dati = _frame_data(trainer.val_dataset, FOTOGRAMMA)
iniziale = np.load(f"export/{SEQ}_smpl_f{FOTOGRAMMA:03d}.npz")
ik = np.load(f"export/{SEQ}_ik_f{FOTOGRAMMA:03d}.npz")
differenza = max(np.abs(dati[campo_hugs].cpu().numpy() - iniziale[campo]).max() for campo_hugs, campo in
                 [("body_pose", "posa"), ("global_orient", "orientamento"), ("betas", "forma"),
                  ("transl", "spostamento"), ("smpl_scale", "scala")])
print(f"controllo: differenza massima tra i parametri di HUGS e quelli di articolazioni.py = {differenza:.2e}")

# 3. la posa dell'IK al posto di quella del fotogramma: cambiano solo posa e spostamento
dati["body_pose"] = torch.from_numpy(ik["posa"]).float().cuda()
dati["transl"] = torch.from_numpy(ik["spostamento"]).float().cuda()
with torch.no_grad():
    persona = _human(trainer, dati)              # gaussiane della persona nella nuova posa (skinning di HUGS)

# 4. controllo con i pesi di skinning: le gaussiane cucite soprattutto a mano o polso destri
scala = float(ik["scala"])                       # unita' della scena per metro
xyz = persona["xyz"].cpu().numpy()
della_mano = np.isin(persona["lbs_weights"].cpu().numpy().argmax(axis=1), [MANO, POLSO])
centro_mano = xyz[della_mano].mean(axis=0)
print(f"{della_mano.sum()} gaussiane della mano destra; il loro centro e' a "
      f"{100 * np.linalg.norm(centro_mano - ik['bersaglio']) / scala:.1f} cm dal punto di presa e a "
      f"{100 * np.linalg.norm(centro_mano - ik['articolazioni'][MANO]) / scala:.1f} cm dalla mano dello scheletro; "
      f"la piu' vicina al punto di presa e' a {100 * np.linalg.norm(xyz[della_mano] - ik['bersaglio'], axis=1).min() / scala:.1f} cm")

# 5. persona e telecamera con i nomi che usano render_gsplat.py e l'esportazione (human_*, cam_*)
uscita = {}
_put_gaussians(uscita, "human", persona, base_color_only=True)
_put_camera(uscita, dati)
np.savez(f"export/{SEQ}_presa_f{FOTOGRAMMA:03d}.npz", **uscita)
print(f"salvato export/{SEQ}_presa_f{FOTOGRAMMA:03d}.npz ({len(xyz)} gaussiane della persona)")
