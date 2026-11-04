import os

import torch
import numpy as np

CAM_KEYS = ['fovx', 'fovy', 'image_width', 'image_height',
            'world_view_transform', 'full_proj_transform', 'camera_center']


def _np(v):
    if torch.is_tensor(v):
        return v.detach().float().cpu().numpy()
    return np.array(v)


def _put_gaussians(out, name, g, base_color_only=False):
    for k in ['xyz', 'scales', 'rotq', 'opacity']:
        out[f'{name}_{k}'] = _np(g[k])
    if base_color_only:
        # solo il coefficiente di grado 0: nella scena gli altri sono nulli,
        # e HUGS disegna comunque tutto con il grado della persona (0)
        out[f'{name}_shs'] = _np(g['shs'][:, :1])
        out[f'{name}_sh_degree'] = np.array(0)
    else:
        out[f'{name}_shs'] = _np(g['shs'])
        out[f'{name}_sh_degree'] = _np(g['active_sh_degree'])


def _put_camera(out, data):
    for k in CAM_KEYS:
        out[f'cam_{k}'] = _np(data[k])


def _human(trainer, data):
    # gaussiane della persona nella posa SMPL del fotogramma
    return trainer.human_gs.forward(
        global_orient=data['global_orient'], body_pose=data['body_pose'],
        betas=data['betas'], transl=data['transl'],
        smpl_scale=data['smpl_scale'][None],
        dataset_idx=-1, is_train=False, ext_tfs=None,
    )


def _frame_data(ds, idx):
    # get_single_item costruisce telecamera, immagine e posa come in addestramento, ma prende
    # l'indice dentro val_split: la sostituiamo per un attimo con [idx], idx = fotogramma del video
    saved = ds.val_split
    ds.val_split = [idx]
    try:
        data = ds.get_single_item(0)
    finally:
        ds.val_split = saved
    return {k: v.cuda() if torch.is_tensor(v) else v for k, v in data.items()}


@torch.no_grad()
def export_frame(trainer, idx, out_path):
    from hugs.renderer.gs_renderer import render_human_scene
    data = trainer.val_dataset[idx]
    human = _human(trainer, data)
    # gaussiane della scena (fisse)
    scene = trainer.scene_gs.forward()

    # immagine di riferimento disegnata da HUGS
    pkg = render_human_scene(data=data, human_gs_out=human, scene_gs_out=scene,
                             bg_color=trainer.bg_color, render_mode='human_scene')

    out = {}
    _put_gaussians(out, 'human', human)
    _put_gaussians(out, 'scene', scene)
    _put_camera(out, data)
    out['bg_color'] = _np(trainer.bg_color)
    out['hugs_render'] = _np(pkg['render'])
    np.savez(out_path, **out)

    print(f'--- salvato {out_path}')
    for k, v in out.items():
        if v.size > 1:
            print(f'{k:28s} {v.shape} {v.dtype}  min={v.min():.4f} max={v.max():.4f}')
        else:
            print(f'{k:28s} {v}')


@torch.no_grad()
def export_scene(trainer, out_path):
    """Gaussiane della scena, una volta sola: la scena è ferma."""
    out = {}
    _put_gaussians(out, 'scene', trainer.scene_gs.forward(), base_color_only=True)
    np.savez(out_path, **out)
    print(f'--- salvato {out_path}: {len(out["scene_xyz"])} gaussiane')


@torch.no_grad()
def export_frames(trainer, out_dir, step=2):
    """Per un fotogramma ogni `step`, più quelli di validazione di HUGS: telecamera,
    immagine vera e gaussiane della persona nella posa del fotogramma.
    I file si chiamano con il numero del fotogramma nel video (NNNNN.npz)."""
    ds = trainer.val_dataset
    val, train = set(ds.val_split), set(ds.train_split)
    frames = sorted(set(range(0, ds.num_frames, step)) | val)
    os.makedirs(out_dir, exist_ok=True)
    for idx in frames:
        data = _frame_data(ds, idx)
        out = {'frame': np.array(idx),
               'split': np.array('val' if idx in val else 'train' if idx in train else 'nessuno')}
        _put_gaussians(out, 'human', _human(trainer, data), base_color_only=True)
        _put_camera(out, data)
        out['image'] = (data['rgb'].permute(1, 2, 0).cpu().numpy() * 255).round().astype(np.uint8)
        np.savez(f'{out_dir}/{idx:05d}.npz', **out)
    print(f'--- salvati {len(frames)} fotogrammi in {out_dir}: {frames}')
