"""
veste.py - le gaussiane della persona per ogni posa della sequenza (animazione, gradino 3b).

sequenza.py ha calcolato le pose dello scheletro SMPL. Qui HUGS "veste" ogni posa con le gaussiane della persona,
con la stessa funzione dell'esportazione (_human in progetto/esportazione/export_utils.py). HUGS si carica una volta
sola; i dati del fotogramma (telecamera, orientamento, forma, scala) si leggono una volta e per ogni posa cambiano
solo posa e spostamento.
Per ogni posa un file export/<SEQ>_sequenza_fNNN/PPP.npz con persona (solo colore base) e telecamera, con i nomi
dei campi di render_gsplat.py e dell'esportazione (human_*, cam_*): video.py (ambiente cv) li disegna con gsplat.

stanza2 (SEQ=stanza2): l'avatar viene da un altro video (C), quindi niente dataset di HUGS ne' telecamera del
fotogramma: si costruisce solo il modello della persona (HUGS_TRIMLP, come in GaussianTrainer) con la forma della
sequenza e i pesi di MODELLO, e orientamento, forma e scala (1: scena in metri) si leggono da sequenza.py. Nei file
c'e' solo la persona (human_*): la telecamera la sceglie video.py tra quelle di A.

Uso (ambiente hugs, dalla cartella ml-hugs), dopo sequenza.py:
    python -m progetto.trasporto.veste
    SEQ=stanza2 python -m progetto.trasporto.veste
"""
import glob
import os
from types import SimpleNamespace

import numpy as np
import torch
from omegaconf import OmegaConf

from hugs.cfg.config import cfg as cfg_predefinita  # la configurazione di base di HUGS, con tutti i parametri e i loro valori predefiniti
from hugs.models.hugs_trimlp import HUGS_TRIMLP     # il modello della persona di HUGS
from hugs.trainer import GaussianTrainer            # la classe centrale di HUGS, che contiene dataset, modello della persona e modello della scena
from progetto.esportazione.export_utils import _frame_data, _human, _put_camera, _put_gaussians
# _frame_data: telecamera, foto e parametri SMPL di un fotogramma qualsiasi
# _human: le gaussiane della persona in una posa data (lo skinning di HUGS)
# _put_gaussians, _put_camera: mettono gaussiane e telecamera in un dizionario con i nomi human_*, cam_*

SEQ = os.environ.get("SEQ", "stanza")
METRICO = SEQ == "stanza2"                              # avatar da un altro video, scena in metri
FOTOGRAMMA = int(os.environ.get("FOTOGRAMMA", 0 if METRICO else 120))
MODELLO = os.environ.get("MODELLO", "output/pretrained_models/citron" if METRICO     # stanza2: per ora citron (il nostro su C e' sfocato)
                         else "output/pretrained_models/stanza_transl")     # cartella del modello di HUGS addestrato sulla sequenza

cfg = OmegaConf.merge(cfg_predefinita, OmegaConf.load(f"{MODELLO}/config_train.yaml"))      # HUGS ricostruisce il modello esattamente come era quando e' stato addestrato
sequenza = np.load(f"export/{SEQ}_sequenza_f{FOTOGRAMMA:03d}.npz")    # le pose dello scheletro calcolate da sequenza.py
cartella = f"export/{SEQ}_sequenza_f{FOTOGRAMMA:03d}"                  # un file per posa in questa cartella
os.makedirs(cartella, exist_ok=True)
if METRICO:
    # 1-2. solo il modello della persona, costruito come in GaussianTrainer (hugs/trainer/gs_trainer.py) e con i pesi
    # dell'ultimo checkpoint; orientamento, forma e scala dalla sequenza (posiziona.py)
    h = cfg.human
    forma = torch.from_numpy(sequenza["forma"]).float().cuda()
    modello = HUGS_TRIMLP(sh_degree=h.sh_degree, n_subdivision=h.n_subdivision, use_surface=h.use_surface,
                          init_2d=h.init_2d, rotate_sh=h.rotate_sh, isotropic=h.isotropic,
                          init_scale_multiplier=h.init_scale_multiplier, n_features=32, use_deformer=h.use_deformer,
                          disable_posedirs=h.disable_posedirs, triplane_res=h.triplane_res, betas=forma)
    pesi = sorted(glob.glob(f"{MODELLO}/*human*.pth") + glob.glob(f"{MODELLO}/ckpt/human_*.pth"))[-1]
    modello.load_state_dict(torch.load(pesi))
    trainer = SimpleNamespace(human_gs=modello)                         # _human vuole solo trainer.human_gs
    dati = {"global_orient": torch.from_numpy(sequenza["orientamento"]).float().cuda(), "betas": forma,
            "smpl_scale": torch.tensor(float(sequenza["scala"])).cuda()}
    print(f"modello {pesi}: {modello.get_xyz.shape[0]} gaussiane, triplane {h.triplane_res}")
else:
    # 1. HUGS come in export_gaussians.py: configurazione dell'addestramento in modalita' valutazione e ultimi pesi salvati (nella cartella del modello o nella sua ckpt/, dove li mette un addestramento nostro)
    cfg.eval = True                                                                             # dice a HUGS che non vogliamo addestrare
    cfg.logdir = cfg.logdir_ckpt = MODELLO                                                      # le cartelle in cui HUGS cerca configurazione e pesi
    cfg.human.ckpt = sorted(glob.glob(f"{MODELLO}/*human*.pth") + glob.glob(f"{MODELLO}/ckpt/*human*.pth"))[-1]     # cerca i pesi che ha imparato per la persona
    cfg.scene.ckpt = sorted(glob.glob(f"{MODELLO}/*scene*.pth") + glob.glob(f"{MODELLO}/ckpt/*scene*.pth"))[-1]     # cerca i pesi che ha imparato per la scena
    trainer = GaussianTrainer(cfg)          # crea il dataset di validazione (foto, telecamere, parametri SMPL di ogni fotogramma), crea i modelli della persona e della scena e ci carica i pesi; si fa una volta sola per tutte le pose

    # 2. dati del fotogramma come li costruisce HUGS: telecamera e parametri SMPL (orientamento, forma, scala restano questi per tutte le pose)
    dati = _frame_data(trainer.val_dataset, FOTOGRAMMA)

# 3. per ogni posa: la posa della sequenza al posto di quella del fotogramma, poi HUGS veste lo scheletro con le gaussiane
for k, (posa, spostamento) in enumerate(zip(sequenza["pose"], sequenza["spostamenti"])):   # zip scorre insieme le pose e gli spostamenti: a ogni giro la posa k e dove sta il corpo in quella posa
    dati["body_pose"] = torch.from_numpy(posa).float().cuda()           # dati e' il "pacchetto" del fotogramma preso al passo 2: sovrascriviamo la posa (rotazioni delle 23 articolazioni)
    dati["transl"] = torch.from_numpy(spostamento).float().cuda()       # e la posizione nella scena (l'avatar avanza durante l'avvicinamento)
    with torch.no_grad():                                               # non serve il gradiente: non stiamo addestrando
        persona = _human(trainer, dati)                    # gaussiane della persona nella posa k (skinning di HUGS)
    # 4. persona e telecamera con i nomi che usano render_gsplat.py e l'esportazione (human_*, cam_*)
    uscita = {}
    _put_gaussians(uscita, "human", persona, base_color_only=True)      # solo colore base, come nell'immagine di HUGS
    if not METRICO:
        _put_camera(uscita, dati)
    np.savez(f"{cartella}/{k:03d}.npz", **uscita)                       # 000.npz, 001.npz, ...: lo stesso numero della posa nella sequenza
    if k % 10 == 0:                                                     # ogni 10 pose stampa a che punto e' e in che fase
        print(f"posa {k:3d} di {len(sequenza['pose'])} ({sequenza['fasi'][k]})")
print(f"salvate {len(sequenza['pose'])} pose in {cartella}/")
