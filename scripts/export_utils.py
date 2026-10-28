import torch
import numpy as np


def _np(v):
    if torch.is_tensor(v):
        return v.detach().float().cpu().numpy()
    return np.array(v)


@torch.no_grad()
def export_frame(trainer, idx, out_path):
    from hugs.renderer.gs_renderer import render_human_scene
    data = trainer.val_dataset[idx]

    # gaussiane della persona nella posa del fotogramma idx
    human = trainer.human_gs.forward(
        global_orient=data['global_orient'], body_pose=data['body_pose'],
        betas=data['betas'], transl=data['transl'],
        smpl_scale=data['smpl_scale'][None],
        dataset_idx=-1, is_train=False, ext_tfs=None,
    )
    # gaussiane della scena (fisse)
    scene = trainer.scene_gs.forward()

    # immagine di riferimento disegnata da HUGS
    pkg = render_human_scene(data=data, human_gs_out=human, scene_gs_out=scene,
                             bg_color=trainer.bg_color, render_mode='human_scene')

    out = {}
    for name, g in [('human', human), ('scene', scene)]:
        for k in ['xyz', 'scales', 'rotq', 'opacity', 'shs']:
            out[f'{name}_{k}'] = _np(g[k])
        out[f'{name}_sh_degree'] = _np(g['active_sh_degree'])
    for k in ['fovx', 'fovy', 'image_width', 'image_height',
              'world_view_transform', 'full_proj_transform', 'camera_center']:
        out[f'cam_{k}'] = _np(data[k])
    out['bg_color'] = _np(trainer.bg_color)
    out['hugs_render'] = _np(pkg['render'])
    np.savez(out_path, **out)

    print(f'--- salvato {out_path}')
    for k, v in out.items():
        if v.size > 1:
            print(f'{k:28s} {v.shape} {v.dtype}  min={v.min():.4f} max={v.max():.4f}')
        else:
            print(f'{k:28s} {v}')