"""
selezione_scatola.py - provisional 3D selection with a box (step 1 of the localization task).

WHAT IT DOES
    The real 3D selection (Ludovica, branch ludovica-selezione) does not work on our Gaussians yet,
    but the localization needs a selected object to be developed. So here:
      1. the user clicks an object in the real photo of a frame;
      2. the depth of the scene render at that pixel gives the 3D point that was clicked
         (back-projection with K and the camera matrix [R | t]);
      3. all scene Gaussians whose center falls inside a cube around that point are selected.

    The clicked point lies on the FRONT face of the object, so a cube centered on it would be half
    in the empty air in front of the object. The cube center is therefore pushed behind the surface,
    along the viewing ray, by `--shift` times half the side (1 = the clicked surface is roughly on
    the front face of the cube; 0 = cube centered on the clicked point). The cube is aligned with
    the world (COLMAP) axes, not with the object: it is only a rough, temporary selection, and
    the cleaning in the localization step removes what does not belong to the object.

    The output follows the contract with the 3D selection: a boolean .npy array as long as the
    Gaussians of export/<seq>_scena.npz, in the same order.

    Control image: for the clicking camera and for another one (the exported frame that sees the
    point from the most different direction), the real photo with the cube drawn on it, the whole
    scene, and the selected Gaussians alone on a white background.

USAGE (environment `cv`, from the ml-hugs folder)
    python -m progetto.localizzazione.selezione_scatola --frame 0                    # click in a window
    python -m progetto.localizzazione.selezione_scatola --frame 0 --pixel 1000 550   # no window

OUTPUT
    export/<seq>_selezione_scatola.npy                                   boolean mask of the scene Gaussians
    output/progetto/localizzazione/selezione_scatola_<frame>_<other>.png control image
"""
import argparse
import math
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import torch

from progetto.comune.render_gsplat import NEAR_PLANE, camera_from_npz, gaussians_from_npz, render

DEV = 'cuda'
WHITE = torch.ones(3, device=DEV)


def load_frame(seq, frame):
    """Real photo (H,W,3 uint8) and camera of an exported frame."""
    d = np.load(f'export/{seq}_fotogrammi/{frame:05d}.npz')
    return d['image'], camera_from_npz(d)


def click_pixel(image, title):
    """Show the photo in a window and return the clicked point (x, y) in matplotlib coordinates
    (as in Ludovica's maschere.py: plt.ginput)."""
    plt.figure(figsize=(14, 8))
    plt.imshow(image)
    plt.title(title)
    points = plt.ginput(1, timeout=0)
    plt.close()
    if not points:
        raise SystemExit('no click')
    return points[0]


def camera_center(cam):
    """Camera position in world coordinates: x_cam = R x + t = 0  ->  x = -R^T t."""
    R, t = cam['viewmat'][:3, :3], cam['viewmat'][:3, 3]
    return -R.T @ t


def project(points, cam):
    """World points (N,3) -> pixel coordinates u, v and camera-space depth z.
    gsplat convention: u = fx x/z + cx, and the center of pixel (row i, column j) is at (j+0.5, i+0.5)."""
    R, t, K = cam['viewmat'][:3, :3], cam['viewmat'][:3, 3], cam['K']
    p = points @ R.T + t
    z = p[:, 2]
    return K[0, 0] * p[:, 0] / z + K[0, 2], K[1, 1] * p[:, 1] / z + K[1, 2], z


def backproject(u, v, z, cam):
    """Inverse of project for one pixel: x_cam = z K^-1 [u, v, 1], then x_world = R^T (x_cam - t)."""
    R, t, K = cam['viewmat'][:3, :3], cam['viewmat'][:3, 3], cam['K']
    x_cam = z * torch.linalg.solve(K, torch.tensor([u, v, 1.0], device=K.device))
    return R.T @ (x_cam - t)


def depth_at(depth, alpha, u, v, half=2):
    """Median depth in a (2*half+1)^2 window around pixel (u, v): one pixel on an edge would mix
    the object with the background (the depth is a weighted average along the ray)."""
    r, c = int(v), int(u)
    win = (slice(max(r - half, 0), r + half + 1), slice(max(c - half, 0), c + half + 1))
    if alpha[win].min() < 0.5:
        raise SystemExit('the scene does not cover the clicked pixel (alpha < 0.5): click on an object')
    return depth[win].median().item()


def subset(g, mask):
    """The Gaussians of a group (dictionary of tensors) selected by a boolean mask."""
    return {k: v[mask] if torch.is_tensor(v) else v for k, v in g.items()}


def cube_corners(center, side):
    """The 8 corners of the axis-aligned cube and the 12 edges as pairs of corner indices."""
    signs = torch.tensor([[sx, sy, sz] for sx in (-1, 1) for sy in (-1, 1) for sz in (-1, 1)],
                         dtype=torch.float32, device=center.device)
    corners = center + signs * side / 2
    edges = [(i, j) for i in range(8) for j in range(i + 1, 8) if (signs[i] != signs[j]).sum() == 1]
    return corners, edges


def pick_other_frame(seq, point, cam_ref, exclude):
    """Among the exported frames whose camera sees the point (in front, inside the image), the one
    that looks at it from the most different direction: the best second check of a 3D selection."""
    ref_dir = torch.nn.functional.normalize(point - camera_center(cam_ref), dim=0)
    best, best_angle = None, -1.0
    for f in sorted(Path(f'export/{seq}_fotogrammi').glob('*.npz')):
        frame = int(f.stem)
        if frame == exclude:
            continue
        cam = camera_from_npz(np.load(f))
        u, v, z = project(point[None], cam)
        if z.item() <= NEAR_PLANE or not (0 <= u.item() < cam['W'] and 0 <= v.item() < cam['H']):
            continue
        direction = torch.nn.functional.normalize(point - camera_center(cam), dim=0)
        angle = math.degrees(math.acos(max(-1.0, min(1.0, (direction @ ref_dir).item()))))
        if angle > best_angle:
            best, best_angle = frame, angle
    return best, best_angle


def draw_row(axes, photo, cam, scene, selected, corners, edges, title, clicked=None):
    """One row of the control image: photo with the cube, whole scene, selected Gaussians only."""
    rgb_all, _, _ = render([scene], cam, WHITE, 0)
    rgb_sel, _, _ = render([selected], cam, WHITE, 0)
    for ax, img, name in zip(axes, [photo, rgb_all.cpu().numpy(), rgb_sel.cpu().numpy()],
                             ['real photo + cube', 'whole scene', 'selected Gaussians only']):
        ax.imshow(img)
        ax.set_title(f'{title}: {name}')
        ax.axis('off')
    u, v, z = project(corners, cam)
    u, v = (u - 0.5).cpu().numpy(), (v - 0.5).cpu().numpy()   # gsplat -> matplotlib pixel coordinates
    for i, j in edges:
        if z[i] > NEAR_PLANE and z[j] > NEAR_PLANE:
            axes[0].plot([u[i], u[j]], [v[i], v[j]], c='magenta', lw=1.5)
    if clicked is not None:
        axes[0].scatter([clicked[0]], [clicked[1]], s=60, c='red', marker='x')


@torch.no_grad()
def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--seq', default='lab')
    ap.add_argument('--frame', type=int, default=0, help='frame (video number) whose photo is clicked')
    ap.add_argument('--pixel', type=float, nargs=2, metavar=('X', 'Y'),
                    help='column and row of the click (matplotlib coordinates): skips the window')
    ap.add_argument('--side', type=float, default=5.0, help='side of the cube, in scene units')
    ap.add_argument('--shift', type=float, default=1.0,
                    help='cube center pushed behind the clicked surface by SHIFT * side/2 along the ray')
    ap.add_argument('--other', type=int, help='frame of the second control camera (default: automatic)')
    ap.add_argument('--cm-per-unit', type=float, default=12.0, help='scale of the scene (lab: ~12 cm per unit)')
    args = ap.parse_args()

    scene = gaussians_from_npz(np.load(f'export/{args.seq}_scena.npz'), 'scene')
    photo, cam = load_frame(args.seq, args.frame)

    # 1. click: matplotlib puts the center of pixel j at x = j, gsplat at u = j + 0.5
    x, y = args.pixel if args.pixel else click_pixel(photo, f'frame {args.frame}: click on an object')
    u, v = x + 0.5, y + 0.5

    # 2. depth of the scene only (the person is not part of the objects) at the clicked pixel
    _, depth, alpha = render([scene], cam, WHITE, 0)
    z = depth_at(depth, alpha, u, v)

    # 3. back-projection to the 3D point, checked by projecting it again
    point = backproject(u, v, z, cam)
    u2, v2, _ = project(point[None], cam)
    error = math.hypot(u2.item() - u, v2.item() - v)

    # 4. cube pushed behind the surface along the viewing ray, and the Gaussians inside it
    ray = torch.nn.functional.normalize(point - camera_center(cam), dim=0)
    center = point + args.shift * args.side / 2 * ray
    inside = ((scene['xyz'] - center).abs() <= args.side / 2).all(dim=1)
    mask = inside.cpu().numpy()
    out = Path(f'export/{args.seq}_selezione_scatola.npy')
    np.save(out, mask)

    print(f'frame {args.frame}, pixel ({x:.1f}, {y:.1f}): depth {z:.2f}, '
          f'3D point {np.round(point.cpu().numpy(), 3)} (reprojection error {error:.3f} px)')
    print(f'cube: side {args.side} units = {args.side * args.cm_per_unit:.0f} cm, '
          f'center {np.round(center.cpu().numpy(), 3)}')
    print(f'selected {mask.sum()} of {len(mask)} Gaussians '
          f'({(scene["opacity"][inside] > 0.5).sum().item()} with opacity > 0.5) -> {out}')

    # 5. control image: clicking camera and the most different camera that sees the point
    other = args.other
    if other is None:
        other, angle = pick_other_frame(args.seq, point, cam, args.frame)
        print(f'second camera: frame {other} ({angle:.0f} degrees from the first)')
    photo2, cam2 = load_frame(args.seq, other)
    selected = subset(scene, inside)
    corners, edges = cube_corners(center, args.side)
    fig, axes = plt.subplots(2, 3, figsize=(24, 9))
    draw_row(axes[0], photo, cam, scene, selected, corners, edges, f'frame {args.frame}', clicked=(x, y))
    draw_row(axes[1], photo2, cam2, scene, selected, corners, edges, f'frame {other}')
    plt.tight_layout()
    img_dir = Path('output/progetto/localizzazione')
    img_dir.mkdir(parents=True, exist_ok=True)
    img = img_dir / f'selezione_scatola_{args.frame:05d}_{other:05d}.png'
    fig.savefig(img, dpi=60)
    plt.close(fig)
    print(f'control image: {img}')
    print(f'to repeat: --frame {args.frame} --pixel {x:.1f} {y:.1f} --side {args.side} --shift {args.shift}')


if __name__ == '__main__':
    main()
