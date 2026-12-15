"""
render_gsplat.py - our rendering of the Gaussians with gsplat, used by the whole chain (cv environment).

Why gsplat and not the Inria rasterizer used by HUGS: Inria returns only the image, gsplat also gives the expected
DEPTH and the accumulated opacity, and allows gradients with respect to the colours (weights of each Gaussian in the
pixels): they are needed by the 3D selection votes and by the checks of the chain.

Functions:
    gaussians_from_npz   the "scene" or "human" Gaussians of a .npz as tensors on the GPU
    covariances          Sigma = R S^2 R^T of each Gaussian, with Inria's formula
    render               draws one or more groups of Gaussians from a camera: colour, depth, alpha
    camera_from_npz      camera from the HUGS (Inria) format to the gsplat one; used by the avatar check scripts
                         in progetto/vm/ (the stanza2 cameras come from colmap_metrico.camera_gsplat)

Check done at the start of the project (on lab): with these functions gsplat reproduces the HUGS image at ~60 dB PSNR,
i.e. identical up to rounding.
"""
import math

import torch
from gsplat import rasterization  # the gsplat function that draws the Gaussians

DEV = 'cuda'
# Two constants copied from the Inria rasterizer, so that the image is the same as HUGS:
NEAR_PLANE = 0.2    # Gaussians too close to the camera (z <= 0.2) are discarded (in_frustum() in auxiliary.h)
EPS2D = 0.3         # added to the diagonal of every 2D covariance after the projection (forward.cu): a small
                    # low-pass filter, so no Gaussian becomes smaller than a pixel (no aliasing)


def gaussians_from_npz(d, prefix, device=DEV):
    """The 'scene' or 'human' Gaussians of a .npz as a dictionary of tensors on the GPU
    (the inverse of _put_gaussians in progetto/esportazione/export_utils.py)."""
    t = lambda k: torch.from_numpy(d[f'{prefix}_{k}']).float().to(device)   # field -> tensor on the GPU
    return {
        'xyz': t('xyz'),
        'scales': t('scales').abs(),    # the HUGS person has negative scales: they only count squared,
                                        # abs() keeps them clean for our computations (for example the PCA)
        'rotq': t('rotq'),              # wxyz quaternions; for the person the norm is not 1 (see covariances)
        'opacity': t('opacity')[:, 0],  # (N,1) -> (N,), the shape gsplat wants
        'shs': t('shs'),
        'sh_degree': int(d[f'{prefix}_sh_degree']),
    }


def covariances(scales, rotq):
    """3D covariance of each Gaussian: Sigma = R diag(s^2) R^T, with R from the quaternion (wxyz), Inria's formula.

    The HUGS rasterizer (computeCov3D in forward.cu) does NOT normalize the quaternion, and those of the person come out
    of the skinning (weighted average of rotations) with norm < 1, which shrinks those Gaussians a little. gsplat
    would always normalize: to get the same image as HUGS we compute Sigma ourselves, with the formula as it is, and
    pass it to gsplat. For the Gaussians trained with gsplat (our scenes) the norm is already 1: nothing changes.
    """
    r, x, y, z = rotq.unbind(-1)
    # rotation matrix from the quaternion (standard formula), 9 values put back into 3x3
    R = torch.stack([
        1 - 2 * (y * y + z * z), 2 * (x * y - r * z), 2 * (x * z + r * y),
        2 * (x * y + r * z), 1 - 2 * (x * x + z * z), 2 * (y * z - r * x),
        2 * (x * z - r * y), 2 * (y * z + r * x), 1 - 2 * (x * x + y * y),
    ], dim=-1).view(-1, 3, 3)
    M = R * scales[:, None, :]          # R S: each column of R multiplied by its scale (S diagonal)
    return M @ M.transpose(1, 2)        # (RS)(RS)^T = R S S^T R^T = Sigma


@torch.no_grad()
def render(groups, cam, bg, sh_degree):
    """Draws the union of one or more groups of Gaussians (for example [scene] or [scene, person, object]) from a
    camera.

    Since `groups` is a list, removing an object = passing the scene without its Gaussians, and carrying it =
    passing its moved Gaussians. All groups must have the same number of coefficients in 'shs'.

    Returns the colour (H,W,3) in [0,1], the expected depth (H,W) and the accumulated opacity alpha (H,W).
    The depth is the camera z averaged with the compositing weights, D = sum(w_i z_i) / sum(w_i)
    with w_i = alpha_i T_i: it is meaningful only where alpha is close to 1.
    """
    cat = lambda k: torch.cat([g[k] for g in groups])             # one field of all the groups in a single list
    covars = torch.cat([covariances(g['scales'], g['rotq']) for g in groups])
    # gsplat does what we saw in theory: EWA projection, tiles, depth sorting, compositing
    rgbd, alpha, _ = rasterization(
        means=cat('xyz'), quats=None, scales=None, covars=covars,   # our Sigma instead of quaternions + scales
        opacities=cat('opacity'),
        colors=cat('shs')[:, :(sh_degree + 1) ** 2],                # the first (degree+1)^2 SH coefficients (1 for degree 0)
        sh_degree=sh_degree,
        viewmats=cam['viewmat'][None], Ks=cam['K'][None],           # [None]: gsplat wants a batch of cameras, we give one
        width=cam['W'], height=cam['H'],
        near_plane=NEAR_PLANE, eps2d=EPS2D,
        render_mode='RGB+ED',                                       # colour + expected depth (Expected Depth), 4 channels
    )
    # the third output (ignored) holds internal information, such as 2D centres and radii
    alpha = alpha[0, ..., 0]
    # Background added by hand (with packed=True gsplat 1.5.3 rejects the backgrounds argument): it is the end of the
    # compositing formula, colour + remaining transmittance * background
    rgb = rgbd[0, ..., :3] + (1 - alpha)[..., None] * bg
    rgb = rgb.clamp(0, 1)               # HUGS does the same clamp after the rasterizer
    return rgb, rgbd[0, ..., 3], alpha


def camera_from_npz(d, device=DEV):
    """Camera from the Inria format (used by HUGS, cam_* fields of the exports) to the gsplat one.

    Inria: TRANSPOSED world -> camera matrix + fields of view (fovx, fovy).
    gsplat: world -> camera matrix [R | t] + intrinsic matrix K.
    """
    W, H = int(d['cam_image_width']), int(d['cam_image_height'])
    # Inria keeps world -> camera transposed (it multiplies points written as rows); gsplat wants the normal one
    viewmat = torch.from_numpy(d['cam_world_view_transform']).float().T
    # focal length from the field of view (pinhole): tan(fov/2) = (W/2) / fx  ->  fx = W / (2 tan(fov/2))
    fx = W / (2 * math.tan(float(d['cam_fovx']) / 2))
    fy = H / (2 * math.tan(float(d['cam_fovy']) / 2))
    # HUGS builds the projection from the field of view only (symmetric): principal point at the image centre
    K = torch.tensor([[fx, 0, W / 2], [0, fy, H / 2], [0, 0, 1]], dtype=torch.float32)
    return {'viewmat': viewmat.to(device), 'K': K.to(device), 'W': W, 'H': H}
