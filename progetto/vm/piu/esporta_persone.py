"""Persona di un modello HUGS nella posa di alcuni fotogrammi (stesso formato di export_frames): human_*, cam_*,
image, frame, split. Uso (ambiente hugs, da ml-hugs): python esporta_persone.py CARTELLA_MODELLO COPPIE USCITA
(COPPIE: righe "vecchio nuovo differenza", si esportano i 'nuovo')."""
import os, sys
import numpy as np
import torch
from omegaconf import OmegaConf
from hugs.cfg.config import cfg as default_cfg
from hugs.trainer import GaussianTrainer
from progetto.esportazione.export_utils import _frame_data, _human, _put_gaussians, _put_camera

M, coppie, uscita = sys.argv[1:4]
cfg = OmegaConf.merge(default_cfg, OmegaConf.load(f"{M}/config_train.yaml"))
cfg.eval = True
cfg.logdir = cfg.logdir_ckpt = M
cfg.human.ckpt, cfg.scene.ckpt = f"{M}/human_final.pth", f"{M}/scene_final.pth"
os.makedirs(uscita, exist_ok=True)
with torch.no_grad():
    trainer = GaussianTrainer(cfg)
    ds = trainer.val_dataset
    val, train = set(ds.val_split), set(ds.train_split)
    for riga in open(coppie):
        j = int(riga.split()[1])
        data = _frame_data(ds, j)
        out = {'frame': np.array(j), 'split': np.array('val' if j in val else 'train' if j in train else 'nessuno')}
        _put_gaussians(out, 'human', _human(trainer, data), base_color_only=True)
        _put_camera(out, data)
        out['image'] = (data['rgb'].permute(1, 2, 0).cpu().numpy() * 255).round().astype(np.uint8)
        np.savez(f"{uscita}/{j:05d}.npz", **out)
print("persone esportate in", uscita)
