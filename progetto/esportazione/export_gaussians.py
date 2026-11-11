"""
export_gaussians.py - export the Gaussians of a trained HUGS model to .npz files.

WHAT IT DOES
    1. reads the configuration of a trained HUGS model (config_train.yaml);
    2. loads the trained models of HUGS (person and scene) from the .pth checkpoints;
    3. calls our export functions (export_utils.py), which save Gaussians, cameras and
       images to .npz files in export/.

    The .npz files are the bridge between the two conda environments: HUGS runs in the old
    `hugs` environment (Python 3.8, PyTorch 1.13), our vision code in the modern `cv`
    environment (gsplat, SAM 2).

ORIGIN
    This file is a copy of HUGS's scripts/evaluate.py: we reuse its loading code and replace
    the central part (evaluation and animation) with the export.
    Lines added or changed by us are marked with  [PROJECT].

USAGE (environment `hugs`, from the ml-hugs folder)
    # two complete frames (person + scene + camera + HUGS render), for the gsplat check
    python -m progetto.esportazione.export_gaussians -o output/pretrained_models/lab

    # the scene once + camera, real photo and posed person for many frames (3D selection)
    python -m progetto.esportazione.export_gaussians -o output/pretrained_models/lab --frames --step 2
"""

# [PROJECT] our export functions (the actual work is done in export_utils.py)
from progetto.esportazione.export_utils import export_frame, export_scene, export_frames

# For licensing see accompanying LICENSE file.
# Copyright (C) 2024 Apple Inc. All Rights Reserved.

# ---------------------------------------------------------------------------------------------
# Standard libraries
# ---------------------------------------------------------------------------------------------
import os            
import sys           
import json          
import glob         
import torch
import shutil        
import argparse      
import subprocess    
from loguru import logger          
from omegaconf import OmegaConf    

sys.path.append('.')

# ---------------------------------------------------------------------------------------------
# HUGS
# ---------------------------------------------------------------------------------------------
from hugs.trainer import GaussianTrainer          # central class: datasets + person and scene models
from hugs.utils.general import safe_state         # fixes the random seeds (reproducible runs)
from hugs.cfg.config import cfg as default_cfg    # HUGS default configuration


def get_logger(cfg):
    """From here on, every message is also written to <logdir>/render_canon.log,
    and the full configuration is logged, so we can check later which parameters were used.
    (The name 'render_canon' is inherited from HUGS.)"""
    logdir = cfg.logdir

    mode = 'render_canon'
    logger.add(os.path.join(cfg.logdir, f'{mode}.log'), level='INFO')
    logger.info(f'Logging to {logdir}')
    logger.info(OmegaConf.to_yaml(cfg))


# No gradient tracking in the whole function: we do not train, and with ~2.6 million
# Gaussians on 8 GB keeping the computation graph would waste a lot of memory.
@torch.no_grad()
def main(cfg, args):
    safe_state(seed=cfg.seed)

    get_logger(cfg)

    # -----------------------------------------------------------------------------------------
    # Find the checkpoints (.pth = parameters learned during training)
    # -----------------------------------------------------------------------------------------
    # Person: canonical Gaussians + triplane + MLPs (appearance, geometry, skinning weights).
    # Search the model folder and its ckpt/ subfolder (intermediate checkpoints saved during
    # training), sort by name and take the last one = the most advanced (here human_final.pth).
    latest_human_ckpt = None
    human_ckpt_files = glob.glob(cfg.logdir_ckpt + '/*human*.pth')
    human_ckpt_files += glob.glob(cfg.logdir_ckpt + '/ckpt/*human*.pth')
    human_ckpt_files = sorted(human_ckpt_files)

    if len(human_ckpt_files) > 0:
        latest_human_ckpt = human_ckpt_files[-1]
        logger.info(f'Found human ckpt: {latest_human_ckpt}')
        cfg.human.ckpt = latest_human_ckpt    # the trainer will load this file
    else:
        if cfg.mode in ['human', 'human_scene']:
            logger.error(f'Human ckpt is required for {cfg.mode} mode.')
            exit()
        else:
            logger.warning('No human ckpt found')

    # Scene: stored directly as a list of Gaussians (here scene_final.pth).
    latest_scene_ckpt = None
    scene_ckpt_files = sorted(glob.glob(cfg.logdir_ckpt + '/*scene*.pth'))
    if len(scene_ckpt_files) > 0:
        latest_scene_ckpt = scene_ckpt_files[-1]
        logger.info(f'Found scene ckpt: {latest_scene_ckpt}')
        cfg.scene.ckpt = latest_scene_ckpt
    else:
        if cfg.mode in ['scene', 'human_scene']:
            logger.error(f'Scene ckpt is required for {cfg.mode} mode.')
            exit()
        else:
            logger.warning('No scene ckpt found')

    # -----------------------------------------------------------------------------------------
    # Build the trainer = load everything
    # -----------------------------------------------------------------------------------------
    # Creates the dataset (in eval mode only the validation one: photos, cameras, SMPL poses),
    # creates the person model and loads human_final.pth, creates the scene model and loads
    # scene_final.pth. Our fixes to gs_trainer.py (betas read from cached_data) and the model
    # name `hugs_trimlp` in config_train.yaml are needed for this step to work.
    trainer = GaussianTrainer(cfg)

    # -----------------------------------------------------------------------------------------
    # [PROJECT] Export (replaces the evaluation of evaluate.py)
    # -----------------------------------------------------------------------------------------
    seq = cfg.dataset.seq    # sequence name (e.g. 'lab'), used in the file names
    if args.frames:
        # [PROJECT] 3D-selection format: the scene once (it is static, ~2.1M Gaussians),
        # then one file per frame (one every `step`, plus all validation frames) with
        # camera, real photo and the person's Gaussians in that frame's pose.
        export_scene(trainer, f"export/{seq}_scena.npz")
        export_frames(trainer, f"export/{seq}_fotogrammi", step=args.step)
    else:
        # [PROJECT] gsplat-check format: two complete files (person + scene + camera +
        # image rendered by HUGS as reference).
        # Validation indices 0 and 5 of HUGS = frames 2 and 27 of the lab video.
        export_frame(trainer, 0, f"export/{seq}_f000.npz"); export_frame(trainer, 5, f"export/{seq}_f005.npz")

    # [PROJECT] animation removed: evaluate.py rendered the AMASS animation video here.
    pass

    # Inherited from evaluate.py: writes the evaluation metrics. We compute none, so the file
    # is (almost) empty and OVERWRITES the results_eval.json of a real evaluation. Can be removed.
    mode = 'eval' if cfg.eval else 'train'
    with open(os.path.join(cfg.logdir, f'results_{mode}.json'), 'w') as f:
        json.dump(trainer.eval_metrics, f, indent=4)


if __name__=='__main__':
    # -----------------------------------------------------------------------------------------
    # Command-line options
    # -----------------------------------------------------------------------------------------
    parser = argparse.ArgumentParser()
    parser.add_argument("-o", "--output_dir", default=None, help="path to the output directory")
    # [PROJECT] new options
    parser.add_argument("--frames", action="store_true",
                        help="export the scene once, plus camera, image and person for many frames")
    parser.add_argument("--step", type=int, default=2, help="with --frames: export one frame every STEP")

    # Known options go into `args`; everything else goes into `extras` and is read as
    # configuration overrides (e.g. `dataset.seq=lab`).
    args, extras = parser.parse_known_args()

    # -----------------------------------------------------------------------------------------
    # Layered configuration: HUGS defaults < config_train.yaml of the model < command line.
    # When a parameter appears in several layers, the last one wins.
    # -----------------------------------------------------------------------------------------
    cfg_file = args.output_dir + '/config_train.yaml'

    cfg_file = OmegaConf.load(cfg_file)

    cfg = OmegaConf.merge(default_cfg, cfg_file, OmegaConf.from_cli(extras))
    cfg.eval = True    # evaluation mode: no training, only the validation dataset is loaded

    # Logs and checkpoints are in the folder given with -o
    if args.output_dir is not None:
        cfg.logdir = args.output_dir
        cfg.logdir_ckpt = args.output_dir

    main(cfg, args)