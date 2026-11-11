"""
render_gsplat.py - our renderer: draws the Gaussians exported from HUGS with gsplat
and compares the result with the image rendered by HUGS.

WHAT IT DOES
    1. CHECK: re-renders person + scene from the same camera as HUGS and computes the PSNR
       against HUGS's image. ~60 dB = practically identical, so our renderer is a faithful
       copy of HUGS's and we can build on it.
    2. TOOLS: its functions (camera conversion, covariances, render with depth) are reused by
       the rest of the project, which is why it lives in progetto/comune/ (= shared).

    Why our own renderer: the Inria rasterizer used by HUGS only returns the image; gsplat
    also gives the DEPTH and lets us compute per-Gaussian weights, both needed by the 3D-selection votes.

    The whole file is ours (not part of HUGS). It runs in the `cv` environment.

USAGE (environment `cv`, from the ml-hugs folder)
    python -m progetto.comune.render_gsplat export/lab_f000.npz export/lab_f005.npz --bonus

    For each .npz it saves in output/progetto/: person+scene, scene only, person only,
    depth (.npz with depth and alpha, plus a colored .png) and the difference from HUGS.
    (Output file names are still in Italian: _scena = scene, _persona = person, _profondita = depth.)
"""
import argparse
import math
import time
from pathlib import Path

import imageio.v2 as imageio      # saves .png images
import matplotlib                 # color map for the depth images
import numpy as np
import torch
from gsplat import rasterization  # the gsplat function that draws the Gaussians

DEV = 'cuda'
# Two constants copied from the Inria rasterizer, so that the image matches HUGS's:
NEAR_PLANE = 0.2    # Gaussians too close to the camera (z <= 0.2) are discarded (in_frustum() in auxiliary.h)
EPS2D = 0.3         # added to the diagonal of each 2D covariance after projection (forward.cu):
                    # a small low-pass filter so that no Gaussian becomes smaller than a pixel (avoids aliasing)


def camera_from_npz(d, device=DEV):
    """Convert the camera from the Inria format (used by HUGS) to the gsplat format.

    Inria: world->camera matrix TRANSPOSED + fields of view (fovx, fovy).
    gsplat: world->camera matrix [R | t] + intrinsic matrix K.
    """
    W, H = int(d['cam_image_width']), int(d['cam_image_height'])
    # Inria stores world->camera transposed (it multiplies points written as rows);
    # gsplat wants the normal matrix (points as columns)
    viewmat = torch.from_numpy(d['cam_world_view_transform']).float().T
    # Focal length from the field of view (pinhole): tan(fov/2) = (W/2) / fx  ->  fx = W / (2 tan(fov/2))
    # (about 1100 pixels for lab)
    fx = W / (2 * math.tan(float(d['cam_fovx']) / 2))
    fy = H / (2 * math.tan(float(d['cam_fovy']) / 2))
    # HUGS builds the projection from the fov only (symmetric): principal point at the image center
    K = torch.tensor([[fx, 0, W / 2], [0, fy, H / 2], [0, 0, 1]], dtype=torch.float32)
    return {'viewmat': viewmat.to(device), 'K': K.to(device), 'W': W, 'H': H}


def gaussians_from_npz(d, prefix, device=DEV):
    """Read the 'human' or 'scene' Gaussians of an exported .npz as a dictionary of GPU tensors
    (the inverse of _put_gaussians in export_utils.py)."""
    # one-line helper: "take the field with this name, make it a tensor, put it on the GPU"
    t = lambda k: torch.from_numpy(d[f'{prefix}_{k}']).float().to(device)
    return {
        'xyz': t('xyz'),
        'scales': t('scales').abs(),    # the person has negative scales: they only matter squared,
                                        # abs() keeps them clean for our later computations (e.g. PCA)
        'rotq': t('rotq'),              # wxyz; for the person the norm is not 1 (see covariances)
        'opacity': t('opacity')[:, 0],  # (N,1) -> (N,), the shape gsplat wants
        'shs': t('shs'),
        'sh_degree': int(d[f'{prefix}_sh_degree']),
    }


def load_npz(path, device=DEV):
    """Read a COMPLETE exported .npz (lab_f000.npz, lab_f005.npz): person and scene Gaussians,
    camera (already converted), HUGS image and background color.
    It needs 'hugs_render', so it does not work on the per-frame files of export_frames."""
    d = np.load(path)
    gs = {p: gaussians_from_npz(d, p, device) for p in ['human', 'scene']}
    cam = camera_from_npz(d, device)
    hugs = torch.from_numpy(d['hugs_render']).permute(1, 2, 0).to(device)   # (3,H,W) -> (H,W,3), like gsplat
    return gs, cam, hugs, torch.from_numpy(d['bg_color']).float().to(device)


def covariances(scales, rotq, normalize=False):
    """3D covariance of each Gaussian: Sigma = R diag(s^2) R^T, with R from the quaternion (wxyz)
    computed with the Inria formula.

    HUGS's rasterizer (computeCov3D in forward.cu) does NOT normalize the quaternion, and the
    person's quaternions come out of skinning (a weighted average of rotations) with norm < 1,
    which makes those Gaussians slightly smaller. gsplat would always normalize: to get the same
    image as HUGS we compute Sigma ourselves with the formula as it is and pass it to gsplat.
    normalize=True gives the "clean" case (46 dB instead of 60 against HUGS).
    """
    q = torch.nn.functional.normalize(rotq, dim=-1) if normalize else rotq
    r, x, y, z = q.unbind(-1)
    # rotation matrix from the quaternion (standard formula), 9 entries reshaped to 3x3
    R = torch.stack([
        1 - 2 * (y * y + z * z), 2 * (x * y - r * z), 2 * (x * z + r * y),
        2 * (x * y + r * z), 1 - 2 * (x * x + z * z), 2 * (y * z - r * x),
        2 * (x * z - r * y), 2 * (y * z + r * x), 1 - 2 * (x * x + y * y),
    ], dim=-1).view(-1, 3, 3)
    M = R * scales[:, None, :]          # R*S: each column of R multiplied by its scale (S diagonal)
    return M @ M.transpose(1, 2)        # (RS)(RS)^T = R S S^T R^T = Sigma


@torch.no_grad()
def render(groups, cam, bg, sh_degree, normalize_quat=False):
    """Draw the union of one or more groups of Gaussians (e.g. [person, scene], or [scene] only)
    from one camera.

    Because `groups` is a list, removing an object = passing the scene without its Gaussians,
    and transporting it = passing its moved Gaussians.

    Returns color (H,W,3) in [0,1], expected depth (H,W) and accumulated opacity alpha (H,W).
    The depth is the camera-space z averaged with the blending weights,
    D = sum(w_i z_i) / sum(w_i) with w_i = alpha_i T_i: it is only meaningful where alpha is close to 1.
    """
    # concatenate one field of all the groups into a single list of Gaussians
    cat = lambda k: torch.cat([g[k] for g in groups])
    covars = torch.cat([covariances(g['scales'], g['rotq'], normalize_quat) for g in groups])
    # gsplat does what we saw in theory: EWA projection, tiles, depth sorting, compositing
    rgbd, alpha, _ = rasterization(
        means=cat('xyz'), quats=None, scales=None, covars=covars,   # our Sigma instead of quats + scales
        opacities=cat('opacity'),
        colors=cat('shs')[:, :(sh_degree + 1) ** 2],                # first (degree+1)^2 SH coefficients (1 for degree 0)
        sh_degree=sh_degree,
        viewmats=cam['viewmat'][None], Ks=cam['K'][None],           # [None]: gsplat takes a batch of cameras, we pass one
        width=cam['W'], height=cam['H'],
        near_plane=NEAR_PLANE, eps2d=EPS2D,
        render_mode='RGB+ED',                                       # color + Expected Depth (4 channels)
    )
    # the third output (ignored) holds internal info such as 2D centers and radii
    alpha = alpha[0, ..., 0]
    # Background added by hand (with packed=True gsplat 1.5.3 rejects the backgrounds argument):
    # it is the end of the compositing formula, color + remaining transmittance * background
    rgb = rgbd[0, ..., :3] + (1 - alpha)[..., None] * bg
    rgb = rgb.clamp(0, 1)               # HUGS applies the same clamp after the rasterizer
    return rgb, rgbd[0, ..., 3], alpha


def psnr(a, b):
    """PSNR between two images in [0,1]: 10 log10(1 / MSE). Higher = more similar
    (~30 dB good, ~40 dB differences invisible, ~60 dB identical up to rounding; infinite if identical)."""
    return (10 * torch.log10(1 / torch.mean((a - b) ** 2))).item()


def save_rgb(path, img):
    """Save an image in [0,1] as a .png (integers 0-255)."""
    imageio.imwrite(path, (img.clamp(0, 1).cpu().numpy() * 255).round().astype(np.uint8))


def save_depth(path, depth, alpha):
    """Save raw depth and alpha (.npz, the real numbers for computations) and a colored image
    (.png, near = light, far = dark, empty pixels white). Only pixels with alpha > 0.5 are used,
    and the 1st-99th percentiles set the range, so a few extreme values do not flatten the contrast."""
    depth, alpha = depth.cpu().numpy(), alpha.cpu().numpy()
    np.savez(path.with_suffix('.npz'), depth=depth, alpha=alpha)
    valid = alpha > 0.5
    lo, hi = np.percentile(depth[valid], [1, 99])
    norm = 1 - np.clip((depth - lo) / (hi - lo), 0, 1)
    img = matplotlib.colormaps['turbo'](norm)[..., :3]
    img[~valid] = 1.0
    imageio.imwrite(path.with_suffix('.png'), (img * 255).astype(np.uint8))


def main():
    # -----------------------------------------------------------------------------------------
    # Command-line options
    # -----------------------------------------------------------------------------------------
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('npz', nargs='+', help='complete .npz files exported by progetto/esportazione/export_gaussians.py')
    ap.add_argument('--out', default='output/progetto')
    ap.add_argument('--bonus', action='store_true',
                    help='scene with SH degree 0 vs 3, normalized quaternions, person in the different poses')
    args = ap.parse_args()
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)

    first = None   # person and camera of the first file, for the pose comparison
    for path in args.npz:
        name = Path(path).stem
        gs, cam, hugs, bg = load_npz(path)
        human, scene = gs['human'], gs['scene']
        deg = human['sh_degree']   # HUGS renders person + scene with the person's SH degree (0)
        print(f'--- {name}: person {len(human["xyz"])}, scene {len(scene["xyz"])} Gaussians, '
              f'{cam["W"]}x{cam["H"]}, SH degree {deg}')

        # -------------------------------------------------------------------------------------
        # 1. Main check: person + scene against HUGS
        # -------------------------------------------------------------------------------------
        # synchronize(): the GPU works in parallel with the CPU, wait for it to finish
        # before reading the clock, otherwise the time is wrong
        torch.cuda.synchronize()
        t0 = time.time()
        rgb, depth, alpha = render([human, scene], cam, bg, deg)
        torch.cuda.synchronize()
        print(f'person+scene: PSNR against HUGS {psnr(rgb, hugs):.2f} dB '
              f'(max error {(rgb - hugs).abs().max().item():.3f}, {1000 * (time.time() - t0):.0f} ms)')
        save_rgb(out / f'{name}_gsplat.png', rgb)
        save_rgb(out / f'{name}_hugs.png', hugs)
        save_rgb(out / f'{name}_diff_x10.png', (rgb - hugs).abs() * 10)   # x10: at 60 dB it would be invisible
        save_depth(out / f'{name}_profondita', depth, alpha)

        # -------------------------------------------------------------------------------------
        # 2. Separate renders: scene only and person only, each with its depth
        # -------------------------------------------------------------------------------------
        rgb_s, depth_s, alpha_s = render([scene], cam, bg, deg)
        rgb_h, depth_h, alpha_h = render([human], cam, bg, deg)
        save_rgb(out / f'{name}_scena.png', rgb_s)
        save_rgb(out / f'{name}_persona.png', rgb_h)
        save_depth(out / f'{name}_profondita_scena', depth_s, alpha_s)
        save_depth(out / f'{name}_profondita_persona', depth_h, alpha_h)

        # -------------------------------------------------------------------------------------
        # 3. Sanity check: in the pixels covered by the person, the person must be closer
        #    than the scene behind her (if so, the depth makes sense)
        # -------------------------------------------------------------------------------------
        on_h = alpha_h > 0.5
        print(f'person only: {on_h.sum().item()} pixels covered, median depth '
              f'{depth_h[on_h].median().item():.2f}; scene behind the person '
              f'{depth_s[on_h].median().item():.2f}')

        # -------------------------------------------------------------------------------------
        # 4. Bonus experiments
        # -------------------------------------------------------------------------------------
        if args.bonus:
            # scene with SH degree 0 vs 3 (identical: coefficients 1-15 are all zero)
            rgb_s3, _, _ = render([scene], cam, bg, scene['sh_degree'])
            save_rgb(out / f'{name}_scena_grado{scene["sh_degree"]}.png', rgb_s3)
            print(f'scene SH degree 0 vs {scene["sh_degree"]}: PSNR {psnr(rgb_s, rgb_s3):.2f} dB')
            # normalized quaternions, as gsplat would do by itself (~46 dB: confirms covariances())
            rgb_n, _, _ = render([human, scene], cam, bg, deg, normalize_quat=True)
            print(f'normalized quaternions (as gsplat would do): PSNR against HUGS {psnr(rgb_n, hugs):.2f} dB')
            # person in two poses: keep the first file, compare the following ones with it
            if first is None:
                first = {'name': name, 'human': human, 'scene_xyz': scene['xyz'], 'cam': cam}
            else:
                shift = first['human']['xyz'].mean(0) - human['xyz'].mean(0)
                print(f'scene equal to {first["name"]}: '
                      f'{torch.equal(scene["xyz"], first["scene_xyz"])}; camera equal: '
                      f'{torch.allclose(cam["viewmat"], first["cam"]["viewmat"])}; shift of the '
                      f'person\'s centroid {shift.norm().item():.2f}')
                # the person walks: move her back onto the centroid of the first frame and look at her
                # from the same camera, so that only the difference in pose remains (side by side)
                moved = dict(human, xyz=human['xyz'] + shift)
                a, _, _ = render([first['human']], first['cam'], bg, deg)
                b, _, _ = render([moved], first['cam'], bg, deg)
                save_rgb(out / f'pose_{first["name"]}_{name}.png', torch.cat([a, b], dim=1))

        # free GPU memory before the next file (useful with 8 GB)
        del gs, human, scene
        torch.cuda.empty_cache()
    print(f'images in {out}/')


if __name__ == '__main__':
    main()