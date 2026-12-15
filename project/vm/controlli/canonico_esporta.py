"""Avatar canonico di un modello HUGS (posa A, senza scala e traslazione) salvato in .npz con i campi human_*.
Uso (ambiente hugs, dalla cartella ml-hugs): python canonico_esporta.py CARTELLA_MODELLO USCITA.npz"""
import sys
import numpy as np
import torch
from omegaconf import OmegaConf
from hugs.cfg.config import cfg as default_cfg
from hugs.trainer import GaussianTrainer
from hugs.datasets.utils import get_smpl_static_params
from progetto.esportazione.export_utils import _put_gaussians

M, uscita = sys.argv[1], sys.argv[2]
cfg = OmegaConf.merge(default_cfg, OmegaConf.load(f"{M}/config_train.yaml"))
cfg.eval = True
cfg.logdir = cfg.logdir_ckpt = M
cfg.human.ckpt, cfg.scene.ckpt = f"{M}/human_final.pth", f"{M}/scene_final.pth"
with torch.no_grad():
    trainer = GaussianTrainer(cfg)
    trainer.human_gs.eval()
    betas = trainer.val_dataset.cached_data[0]['betas']
    p = get_smpl_static_params(betas=betas, pose_type='a_pose')
    g = trainer.human_gs.forward(global_orient=p['global_orient'], body_pose=p['body_pose'], betas=p['betas'],
                                 transl=p['transl'], smpl_scale=p['smpl_scale'], dataset_idx=-1, is_train=False, ext_tfs=None)
    out = {}
    _put_gaussians(out, 'human', g, base_color_only=True)
    np.savez(uscita, **out)
    print(f"{uscita}: {len(out['human_xyz'])} gaussiane, altezza {np.ptp(out['human_xyz'][:, 1]):.3f}")
