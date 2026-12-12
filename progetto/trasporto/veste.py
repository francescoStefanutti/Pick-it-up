"""
veste.py - le gaussiane della persona per ogni posa della sequenza (animazione, gradino 3b).

sequenza.py ha calcolato le pose dello scheletro SMPL. Qui HUGS "veste" ogni posa con le gaussiane della persona,
con la stessa funzione dell'esportazione (_human in progetto/esportazione/export_utils.py). Il modello si carica una
volta sola; orientamento, forma e scala si leggono una volta e per ogni posa cambiano solo posa e spostamento.

L'avatar viene da un altro video (C), quindi niente dataset di HUGS ne' telecamera del fotogramma: si costruisce solo
il modello della persona (HUGS_TRIMLP, come in GaussianTrainer) con la forma della sequenza e i pesi di MODELLO, e
orientamento, forma e scala (1: scena in metri) si leggono da sequenza.py.
Per ogni posa un file export/<SEQ>_sequenza_fNNN/PPP.npz con la sola persona (solo colore base), con i nomi dei campi
di render_gsplat.py e dell'esportazione (human_*): video.py (ambiente cv) li disegna con gsplat, da una telecamera di A.

Uso (ambiente hugs, dalla cartella ml-hugs), dopo sequenza.py:
    python -m progetto.trasporto.veste
"""
import glob
import os
from types import SimpleNamespace

import numpy as np
import torch
from omegaconf import OmegaConf

from hugs.cfg.config import cfg as cfg_predefinita  # la configurazione di base di HUGS, con tutti i parametri e i loro valori predefiniti
from hugs.models.hugs_trimlp import HUGS_TRIMLP     # il modello della persona di HUGS
from progetto.esportazione.export_utils import _human, _put_gaussians
# _human: le gaussiane della persona in una posa data (lo skinning di HUGS)
# _put_gaussians: mette le gaussiane in un dizionario con i nomi human_*

SEQ = "stanza2"
FOTOGRAMMA = 0                                          # numero nei nomi dei file (f000, da posiziona.py)
MODELLO = os.environ.get("MODELLO", "output/pretrained_models/persona_nuova")   # cartella del modello di HUGS: dal 12 dicembre il nostro dal video C orizzontale (prima citron)
# Aloni (11 dicembre): l'avatar nuovo dal video C ha aloni bianchi su collo, spalle e braccia. Le maschere di NeuMan sono
# un po' piu' larghe della persona e dietro c'erano i muri bianchi del corridoio: le gaussiane del bordo hanno imparato
# il bianco del muro. Con TOGLI_ALONI=1 si tolgono le gaussiane chiare (luminosita' media > LUM_ALONI) e poco colorate
# (max - min dei canali < SAT_ALONI): ~0,7% dell'avatar nuovo, quasi trasparenti. Acceso per default, con l'avatar
# nuovo; con citron va spento (TOGLI_ALONI=0): la sua maglietta ha una stampa chiara che il filtro toglierebbe.
TOGLI_ALONI = os.environ.get("TOGLI_ALONI", "1") == "1"
LUM_ALONI, SAT_ALONI = 0.6, 0.15                        # con 0,45 non spariscono altri aloni ma si tolgono le scarpe
C0 = 0.28209479177387814                                # colore = 0,5 + C0 * coefficiente di grado 0 delle armoniche sferiche

cfg = OmegaConf.merge(cfg_predefinita, OmegaConf.load(f"{MODELLO}/config_train.yaml"))      # HUGS ricostruisce il modello esattamente come era quando e' stato addestrato
sequenza = np.load(f"export/{SEQ}_sequenza_f{FOTOGRAMMA:03d}.npz")    # le pose dello scheletro calcolate da sequenza.py
cartella = f"export/{SEQ}_sequenza_f{FOTOGRAMMA:03d}"                  # un file per posa in questa cartella
os.makedirs(cartella, exist_ok=True)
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

# 3. per ogni posa: la posa della sequenza al posto di quella del fotogramma, poi HUGS veste lo scheletro con le gaussiane
for k, (posa, spostamento) in enumerate(zip(sequenza["pose"], sequenza["spostamenti"])):   # zip scorre insieme le pose e gli spostamenti: a ogni giro la posa k e dove sta il corpo in quella posa
    dati["body_pose"] = torch.from_numpy(posa).float().cuda()           # dati e' il "pacchetto" costruito al passo 1-2: sovrascriviamo la posa (rotazioni delle 23 articolazioni)
    dati["transl"] = torch.from_numpy(spostamento).float().cuda()       # e la posizione nella scena (l'avatar avanza durante l'avvicinamento)
    with torch.no_grad():                                               # non serve il gradiente: non stiamo addestrando
        persona = _human(trainer, dati)                    # gaussiane della persona nella posa k (skinning di HUGS)
    # 4. persona con i nomi che usano render_gsplat.py e l'esportazione (human_*)
    uscita = {}
    _put_gaussians(uscita, "human", persona, base_color_only=True)      # solo colore base, come nell'immagine di HUGS
    if TOGLI_ALONI:                                                     # 5. facoltativo: via gli aloni bianchi (vedi sopra)
        if k == 0:                                                      # deciso sulla prima posa e uguale per tutte: niente gaussiane che compaiono e spariscono
            colore = np.clip(0.5 + C0 * uscita["human_shs"][:, 0], 0, 1)    # colore base (grado 0 delle armoniche sferiche)
            tieni = ~((colore.mean(1) > LUM_ALONI) & (colore.max(1) - colore.min(1) < SAT_ALONI))   # via le chiare e poco colorate
            print(f"aloni: tolte {(~tieni).sum()} gaussiane quasi bianche su {len(tieni)}")
        for campo in ["human_xyz", "human_scales", "human_rotq", "human_opacity", "human_shs"]:
            uscita[campo] = uscita[campo][tieni]
    np.savez(f"{cartella}/{k:03d}.npz", **uscita)                       # 000.npz, 001.npz, ...: lo stesso numero della posa nella sequenza
    if k % 10 == 0:                                                     # ogni 10 pose stampa a che punto e' e in che fase
        print(f"posa {k:3d} di {len(sequenza['pose'])} ({sequenza['fasi'][k]})")
print(f"salvate {len(sequenza['pose'])} pose in {cartella}/")
