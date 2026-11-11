"""
export_utils.py - get the Gaussians, cameras and images out of HUGS and save them to .npz files.

WHAT IT DOES
    Inside HUGS, Gaussians and cameras are PyTorch tensors on the GPU, grouped in dictionaries.
    This module asks HUGS for the person (in the pose of a given frame), the scene and the
    camera, converts everything to plain numpy arrays and saves them in .npz files, one named
    array per field (human_xyz, scene_opacity, cam_fovx, ...). Our code in the `cv` environment
    can then read them without knowing anything about HUGS.

    The whole file is ours (not part of HUGS). It is called by export_gaussians.py.

STRUCTURE
    helpers (names starting with "_" = internal use):
        _np             tensor -> numpy array
        _put_gaussians  stores one group of Gaussians (person or scene) with a prefix
        _put_camera     stores the camera fields
        _human          asks HUGS for the person in the SMPL pose of a frame (skinning)
        _frame_data     gets camera, photo and pose of ANY frame of the video
    main functions:
        export_frame    one complete file (person + scene + camera + HUGS render): gsplat check
        export_scene    the scene once (it is static)
        export_frames   one file per frame (camera + real photo + posed person): 3D selection

OUTPUT FILES
    lab_f000.npz, lab_f005.npz   person + scene (all SH coeffs), camera, HUGS render, background
    lab_scena.npz                scene only, base color only
    lab_fotogrammi/NNNNN.npz     posed person (base color only), camera, real photo, frame, split
"""
import os

import torch
import numpy as np

# Camera fields to save, in the format of the Inria rasterizer used by HUGS
CAM_KEYS = ['fovx', 'fovy', 'image_width', 'image_height',
            'world_view_transform', 'full_proj_transform', 'camera_center']


def _np(v):
    """Any value -> numpy array.
    For a tensor: detach it from the gradient graph, make it 32-bit float and copy it from GPU
    to normal memory; only then can it become a numpy array."""
    if torch.is_tensor(v):
        return v.detach().float().cpu().numpy()
    return np.array(v)


def _put_gaussians(out, name, g, base_color_only=False):
    """Store one group of Gaussians `g` (dictionary returned by HUGS) in `out`,
    with the prefix `name` ('human' or 'scene').

    Geometry, one row per Gaussian (values already "activated" by HUGS):
        xyz      (N,3)  center mu
        scales   (N,3)  size along the three axes (real values, not log)
        rotq     (N,4)  rotation as a quaternion (w, x, y, z)
        opacity  (N,1)  opacity in [0,1] (sigmoid already applied)
    Colors: spherical-harmonics coefficients, (N,16,3) = 16 coefficients per channel up to degree 3.
    """
    for k in ['xyz', 'scales', 'rotq', 'opacity']:
        out[f'{name}_{k}'] = _np(g[k])
    if base_color_only:
        # Only the first coefficient (degree 0) = base color, the same from every direction.
        # Nothing is lost: in the scene coefficients 1-15 are all zero, and HUGS renders
        # everything with the person's degree (0) anyway. Colors become ~16x lighter.
        out[f'{name}_shs'] = _np(g['shs'][:, :1])
        out[f'{name}_sh_degree'] = np.array(0)
    else:
        out[f'{name}_shs'] = _np(g['shs'])
        out[f'{name}_sh_degree'] = _np(g['active_sh_degree'])


def _put_camera(out, data):
    """Copy the camera fields of a frame (`data`) to `out`, with the prefix 'cam_'.
    No conversion: the camera stays in the Inria format (render_gsplat.py converts it for gsplat)."""
    for k in CAM_KEYS:
        out[f'cam_{k}'] = _np(data[k])


def _human(trainer, data):
    """The person's Gaussians in the SMPL pose of a frame.

    The person model holds canonical Gaussians, triplane + MLPs and skinning weights.
    forward() computes the attributes of the canonical Gaussians and moves them into the given
    pose with linear blend skinning (each Gaussian follows the joints according to its weights).
    SMPL parameters of the frame:
        global_orient  rotation of the whole body (root joint)
        body_pose      rotations of the other 23 joints (theta)
        betas          body shape (beta), the same in every frame
        transl         where the body is in the world
        smpl_scale     body scale that aligns SMPL with the COLMAP scene; [None] adds the batch dimension
    The last three arguments mean "not training": no frame index (we pass the pose explicitly)
    and no extra external transform.
    Note: skinning averages rotations, so the person's quaternions come out with norm < 1.
    """
    return trainer.human_gs.forward(
        global_orient=data['global_orient'], body_pose=data['body_pose'],
        betas=data['betas'], transl=data['transl'],
        smpl_scale=data['smpl_scale'][None],
        dataset_idx=-1, is_train=False, ext_tfs=None,
    )


def _frame_data(ds, idx):
    """Camera, photo and SMPL pose of ANY frame of the video (idx = frame number in the video).

    In evaluation mode the HUGS dataset only prepares the frames in its validation list
    (val_split), and get_single_item(i) wants the position i inside that list.
    Trick: temporarily replace the list with [idx] and ask for element 0, i.e. our frame.
    try/finally puts the original list back even if something fails, so the dataset is never left broken.
    """
    saved = ds.val_split
    ds.val_split = [idx]
    try:
        data = ds.get_single_item(0)
    finally:
        ds.val_split = saved
    # move every tensor to the GPU, where the person model works
    return {k: v.cuda() if torch.is_tensor(v) else v for k, v in data.items()}


@torch.no_grad()
def export_frame(trainer, idx, out_path):
    """One complete file with everything needed to compare gsplat with HUGS.

    idx = position in HUGS's VALIDATION list (not the frame number in the video).
    Saves: person in that pose and scene (all SH coefficients), camera, background color
    (white) and the image rendered by HUGS itself from that camera (the reference).
    """
    from hugs.renderer.gs_renderer import render_human_scene
    data = trainer.val_dataset[idx]
    human = _human(trainer, data)
    # scene Gaussians (static: always the same)
    scene = trainer.scene_gs.forward()

    # reference image rendered by HUGS
    pkg = render_human_scene(data=data, human_gs_out=human, scene_gs_out=scene,
                             bg_color=trainer.bg_color, render_mode='human_scene')

    out = {}
    _put_gaussians(out, 'human', human)
    _put_gaussians(out, 'scene', scene)
    _put_camera(out, data)
    out['bg_color'] = _np(trainer.bg_color)
    out['hugs_render'] = _np(pkg['render'])
    # **out passes every entry of the dictionary as an array with its own name
    np.savez(out_path, **out)

    # Sanity check by eye: shape, min and max of every array
    # (e.g. opacity must be in [0,1], scales must not be in log).
    print(f'--- saved {out_path}')
    for k, v in out.items():
        if v.size > 1:
            print(f'{k:28s} {v.shape} {v.dtype}  min={v.min():.4f} max={v.max():.4f}')
        else:
            print(f'{k:28s} {v}')


@torch.no_grad()
def export_scene(trainer, out_path):
    """The scene Gaussians, once, base color only.
    The scene is static (~2.1M Gaussians): saving it in every frame file would repeat it dozens of times."""
    out = {}
    _put_gaussians(out, 'scene', trainer.scene_gs.forward(), base_color_only=True)
    np.savez(out_path, **out)
    print(f'--- saved {out_path}: {len(out["scene_xyz"])} Gaussians')


@torch.no_grad()
def export_frames(trainer, out_dir, step=2):
    """One file per frame, for 3D selection (which needs many views of the object).

    Frames: one every `step` (0, 2, 4, ...) UNION all HUGS validation frames (always included,
    they are needed for evaluation). Each file is named after the frame number in the video
    (NNNNN.npz, 5 digits so they stay sorted) and contains:
        frame   frame number in the video
        split   'train', 'val' or 'nessuno' (= neither): for an honest evaluation we build with
                some frames and measure on others
        human_* the person's Gaussians in that frame's pose (base color only): the person moves
        cam_*   the camera, to project the Gaussians into the pixels of that view
        image   the real photo, (H,W,3) uint8: SAM 2 will compute the masks on it
    The scene is not included (it is in the separate file written by export_scene).
    """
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
        # HUGS keeps the photo as (3,H,W) in [0,1]: permute -> (H,W,3), *255 -> integers 0-255
        out['image'] = (data['rgb'].permute(1, 2, 0).cpu().numpy() * 255).round().astype(np.uint8)
        np.savez(f'{out_dir}/{idx:05d}.npz', **out)
    print(f'--- saved {len(frames)} frames in {out_dir}: {frames}')