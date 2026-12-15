"""
export_utils.py - the Gaussians of the HUGS avatar in a pose, saved in a .npz (hugs environment).

Inside HUGS Gaussians and poses are PyTorch tensors on the GPU, collected in dictionaries. These functions ask HUGS
for the person in an SMPL pose and convert it into plain numpy arrays, one named array per field (human_xyz,
human_opacity, ...): this way our code in the cv environment (render_gsplat.py) reads them without knowing anything about HUGS.
Used by progetto/trasporto/veste.py, once for every pose of the sequence.

Functions:
    _human          the person in the given SMPL pose (HUGS skinning)
    _put_gaussians  puts a group of Gaussians in a dictionary, with a prefix ('human')
    _np             tensor -> numpy array
"""
import numpy as np
import torch


def _np(v):
    """Any value -> numpy array. A tensor is detached from the gradient graph, becomes 32-bit float and is
    copied from the GPU to normal memory; only then can it become a numpy array."""
    if torch.is_tensor(v):
        return v.detach().float().cpu().numpy()
    return np.array(v)


def _human(trainer, data):
    """The Gaussians of the person in the SMPL pose of `data`.

    The person model holds the canonical Gaussians, triplane + MLP and the skinning weights. forward() computes
    the attributes of the canonical Gaussians and brings them to the given pose with linear blend skinning (each Gaussian
    follows the joints according to its weights). SMPL parameters:
        global_orient  rotation of the whole body (root joint)
        body_pose      rotations of the other 23 joints (theta)
        betas          body shape (beta)
        transl         where the body is in the world
        smpl_scale     body scale (1 for us: the scene is in metres like SMPL); [None] adds the batch dimension
    The last three arguments mean "we are not training": no frame index (we pass the pose
    ourselves) and no extra external transformation. `trainer` only needs to have `human_gs` (the person model).
    Note: skinning averages rotations, so the quaternions of the person come out with norm < 1
    (see covariances in progetto/comune/render_gsplat.py).
    """
    return trainer.human_gs.forward(
        global_orient=data['global_orient'], body_pose=data['body_pose'],
        betas=data['betas'], transl=data['transl'],
        smpl_scale=data['smpl_scale'][None],
        dataset_idx=-1, is_train=False, ext_tfs=None,
    )


def _put_gaussians(out, name, g, base_color_only=False):
    """Puts the group of Gaussians `g` (dictionary returned by HUGS) in the dictionary `out`, with the prefix `name`.

    Geometry, one row per Gaussian (values already "activated" by HUGS):
        xyz      (N,3)  centre mu
        scales   (N,3)  size along the three axes (true values, not in log; they can be negative: they count squared)
        rotq     (N,4)  rotation as a quaternion (w, x, y, z)
        opacity  (N,1)  opacity in [0,1] (sigmoid already applied)
    Colours: spherical harmonics coefficients, (N,K,3). With base_color_only=True only the first one is kept (degree 0,
    the base colour, the same from every direction): the HUGS avatar is drawn with degree 0 anyway.
    """
    for k in ['xyz', 'scales', 'rotq', 'opacity']:
        out[f'{name}_{k}'] = _np(g[k])
    if base_color_only:
        out[f'{name}_shs'] = _np(g['shs'][:, :1])
        out[f'{name}_sh_degree'] = np.array(0)
    else:
        out[f'{name}_shs'] = _np(g['shs'])
        out[f'{name}_sh_degree'] = _np(g['active_sh_degree'])
