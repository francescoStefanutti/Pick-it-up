"""
prova_memoria.py - prova breve di memoria GPU e velocita' per l'addestramento di HUGS (modalita' human) con un
triplane piu' fine, prima di lanciare l'addestramento vero.

Parte dalla configurazione di un addestramento (CARTELLA/config_train.yaml), cambia triplane_res in RISOLUZIONE e
porta l'avatar al limite max_n_gaussians ripetendo (con un piccolo rumore) i centri canonici di un checkpoint (CKPT):
e' il caso peggiore per la memoria, quello degli ultimi passi. Poi PASSI passi di addestramento normale di HUGS, con
densificazione/potatura (correzione 10) e una validazione a meta'. Stampa memoria massima allocata e riservata
da PyTorch e secondi per passo. L'inizializzazione di 7000 passi (optimize_init) qui si salta.

Uso (ambiente hugs, dalla cartella ml-hugs, sulla VM):
    CARTELLA=output/human/neuman/persona/... RISOLUZIONE=512 python -m progetto.persona.prova_memoria
"""
import os
import time

import torch
from omegaconf import OmegaConf

import hugs.trainer.gs_trainer as gs_trainer
from hugs.cfg.config import cfg as cfg_base

CARTELLA = os.environ["CARTELLA"]
CKPT = os.environ.get("CKPT", f"{CARTELLA}/ckpt/human_010000.pth")
RISOLUZIONE = int(os.environ.get("RISOLUZIONE", 512))
PASSI = int(os.environ.get("PASSI", 200))
USCITA = os.environ.get("USCITA", f"output/progetto/persona/prova_memoria_{RISOLUZIONE}")

cfg = OmegaConf.merge(cfg_base, OmegaConf.load(f"{CARTELLA}/config_train.yaml"))
cfg.eval = False
cfg.mode = "human"
cfg.human.ckpt = None
cfg.human.triplane_res = RISOLUZIONE
cfg.logdir = cfg.logdir_ckpt = USCITA
cfg.train.num_steps = PASSI
cfg.train.val_interval = PASSI // 2
cfg.train.save_ckpt_interval = 10 ** 9
cfg.train.anim_interval = 10 ** 9
cfg.human.densify_from_iter = 0
os.makedirs(USCITA, exist_ok=True)
gs_trainer.optimize_init = lambda gs, num_steps: gs        # l'inizializzazione non conta per la memoria
gs_trainer.get_anim_dataset = lambda cfg: None
trainer = gs_trainer.GaussianTrainer(cfg)
gs = trainer.human_gs

# avatar al limite: centri canonici del checkpoint ripetuti fino a max_n_gaussians, con rumore di 1 mm
xyz = torch.load(CKPT)["xyz"].detach().cuda()
n = cfg.human.max_n_gaussians
idx = torch.arange(n, device="cuda") % len(xyz)
gs._xyz = torch.nn.Parameter((xyz[idx] + 1e-3 * torch.randn(n, 3, device="cuda")).requires_grad_(True))
gs.scaling_multiplier = torch.ones((n, 1), device="cuda")       # un moltiplicatore per gaussiana, come in initialize
gs.n_gs = n
gs.max_radii2D = torch.zeros(n, device="cuda")
gs.setup_optimizer(cfg=cfg.human.lr)
print(f"triplane {RISOLUZIONE}: {sum(p.numel() for p in gs.triplane.parameters()) / 1e6:.1f} M parametri; "
      f"avatar portato a {n} gaussiane (checkpoint con {len(xyz)})")

torch.cuda.reset_peak_memory_stats()
t0 = time.time()
trainer.train()
dt = time.time() - t0
print(f"RISULTATO triplane {RISOLUZIONE}, {gs.get_xyz.shape[0]} gaussiane alla fine: "
      f"memoria massima allocata {torch.cuda.max_memory_allocated() / 2**30:.2f} GB, "
      f"riservata {torch.cuda.max_memory_reserved() / 2**30:.2f} GB (T4: 15 GB); "
      f"{dt / PASSI:.3f} s per passo (validazione compresa)")
