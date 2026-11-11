"""Disegna con gsplat le gaussiane esportate da HUGS e le confronta con l'immagine di HUGS.

Uso (ambiente cv, dalla cartella ml-hugs):
    python -m progetto.comune.render_gsplat export/lab_f000.npz export/lab_f005.npz --bonus

Per ogni .npz salva in output/progetto/: persona+scena, solo scena, solo persona,
profondità (.npz con depth e alpha, più .png colorata) e differenza rispetto a HUGS.
"""
import argparse
import math
import time
from pathlib import Path

import imageio.v2 as imageio
import matplotlib
import numpy as np
import torch
from gsplat import rasterization

DEV = 'cuda'
NEAR_PLANE = 0.2    # come in_frustum() di Inria (auxiliary.h): scarta le gaussiane con z <= 0.2
EPS2D = 0.3         # filtro passa-basso sulla covarianza 2D, uguale a Inria (forward.cu)


def camera_from_npz(d, device=DEV):
    """Telecamera per gsplat a partire dalla convenzione Inria usata da HUGS."""
    W, H = int(d['cam_image_width']), int(d['cam_image_height'])
    # Inria salva mondo→telecamera trasposta (vettori riga); gsplat vuole la matrice normale
    viewmat = torch.from_numpy(d['cam_world_view_transform']).float().T
    fx = W / (2 * math.tan(float(d['cam_fovx']) / 2))
    fy = H / (2 * math.tan(float(d['cam_fovy']) / 2))
    # HUGS costruisce la proiezione solo dal fov (simmetrica): punto principale al centro
    K = torch.tensor([[fx, 0, W / 2], [0, fy, H / 2], [0, 0, 1]], dtype=torch.float32)
    return {'viewmat': viewmat.to(device), 'K': K.to(device), 'W': W, 'H': H}


def gaussians_from_npz(d, prefix, device=DEV):
    """Gaussiane 'human' o 'scene' di un .npz esportato, come dizionario di tensori."""
    t = lambda k: torch.from_numpy(d[f'{prefix}_{k}']).float().to(device)
    return {
        'xyz': t('xyz'),
        'scales': t('scales').abs(),    # la persona ha scale negative: contano solo al quadrato
        'rotq': t('rotq'),              # wxyz; per la persona non hanno norma 1 (vedi covariances)
        'opacity': t('opacity')[:, 0],
        'shs': t('shs'),
        'sh_degree': int(d[f'{prefix}_sh_degree']),
    }


def load_npz(path, device=DEV):
    """Legge un .npz esportato: gaussiane di persona e scena, telecamera, immagine di HUGS."""
    d = np.load(path)
    gs = {p: gaussians_from_npz(d, p, device) for p in ['human', 'scene']}
    cam = camera_from_npz(d, device)
    hugs = torch.from_numpy(d['hugs_render']).permute(1, 2, 0).to(device)   # (H,W,3)
    return gs, cam, hugs, torch.from_numpy(d['bg_color']).float().to(device)


def covariances(scales, rotq, normalize=False):
    """Σ = R·diag(s²)·Rᵀ, con R ricavata dal quaternione (wxyz) con la formula di Inria.

    Il rasterizzatore di HUGS (computeCov3D in forward.cu) NON normalizza il quaternione,
    e quelli della persona escono dallo skinning (media pesata di rotazioni) con norma < 1.
    gsplat invece normalizza sempre: per avere la stessa immagine di HUGS calcoliamo noi Σ
    con la formula così com'è e la passiamo a gsplat. normalize=True dà il caso "pulito".
    """
    q = torch.nn.functional.normalize(rotq, dim=-1) if normalize else rotq
    r, x, y, z = q.unbind(-1)
    R = torch.stack([
        1 - 2 * (y * y + z * z), 2 * (x * y - r * z), 2 * (x * z + r * y),
        2 * (x * y + r * z), 1 - 2 * (x * x + z * z), 2 * (y * z - r * x),
        2 * (x * z - r * y), 2 * (y * z + r * x), 1 - 2 * (x * x + y * y),
    ], dim=-1).view(-1, 3, 3)
    M = R * scales[:, None, :]          # R·S
    return M @ M.transpose(1, 2)


@torch.no_grad()
def render(groups, cam, bg, sh_degree, normalize_quat=False):
    """Disegna l'unione di uno o più gruppi di gaussiane (es. [persona, scena]).

    Restituisce colore (H,W,3) in [0,1], profondità attesa (H,W) e opacità accumulata (H,W).
    La profondità è la z in coordinate telecamera, media pesata dai pesi di fusione
    (Σ wᵢ zᵢ / Σ wᵢ): ha senso solo dove alpha è vicino a 1.
    """
    cat = lambda k: torch.cat([g[k] for g in groups])
    covars = torch.cat([covariances(g['scales'], g['rotq'], normalize_quat) for g in groups])
    rgbd, alpha, _ = rasterization(
        means=cat('xyz'), quats=None, scales=None, covars=covars,
        opacities=cat('opacity'),
        colors=cat('shs')[:, :(sh_degree + 1) ** 2],
        sh_degree=sh_degree,
        viewmats=cam['viewmat'][None], Ks=cam['K'][None],
        width=cam['W'], height=cam['H'],
        near_plane=NEAR_PLANE, eps2d=EPS2D,
        render_mode='RGB+ED',
    )
    alpha = alpha[0, ..., 0]
    # sfondo aggiunto a mano (con packed=True gsplat 1.5.3 rifiuta l'argomento backgrounds):
    # è la stessa formula del rasterizzatore, colore + trasmittanza residua · sfondo
    rgb = rgbd[0, ..., :3] + (1 - alpha)[..., None] * bg
    rgb = rgb.clamp(0, 1)               # HUGS fa lo stesso clamp dopo il rasterizzatore
    return rgb, rgbd[0, ..., 3], alpha


def psnr(a, b):
    return (10 * torch.log10(1 / torch.mean((a - b) ** 2))).item()


def save_rgb(path, img):
    imageio.imwrite(path, (img.clamp(0, 1).cpu().numpy() * 255).round().astype(np.uint8))


def save_depth(path, depth, alpha):
    """Salva depth e alpha grezze (.npz) e un'immagine colorata (.png, vicino = chiaro)."""
    depth, alpha = depth.cpu().numpy(), alpha.cpu().numpy()
    np.savez(path.with_suffix('.npz'), depth=depth, alpha=alpha)
    valid = alpha > 0.5
    lo, hi = np.percentile(depth[valid], [1, 99])
    norm = 1 - np.clip((depth - lo) / (hi - lo), 0, 1)
    img = matplotlib.colormaps['turbo'](norm)[..., :3]
    img[~valid] = 1.0
    imageio.imwrite(path.with_suffix('.png'), (img * 255).astype(np.uint8))


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('npz', nargs='+', help='file esportati da progetto/esportazione/export_gaussians.py')
    ap.add_argument('--out', default='output/progetto')
    ap.add_argument('--bonus', action='store_true',
                    help='scena con grado 0 e 3, quaternioni normalizzati, persona nelle varie pose')
    args = ap.parse_args()
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)

    first = None   # persona e telecamera del primo file, per il confronto delle pose
    for path in args.npz:
        name = Path(path).stem
        gs, cam, hugs, bg = load_npz(path)
        human, scene = gs['human'], gs['scene']
        deg = human['sh_degree']   # HUGS disegna persona + scena con il grado della persona (0)
        print(f'--- {name}: persona {len(human["xyz"])}, scena {len(scene["xyz"])} gaussiane, '
              f'{cam["W"]}x{cam["H"]}, grado {deg}')

        torch.cuda.synchronize()
        t0 = time.time()
        rgb, depth, alpha = render([human, scene], cam, bg, deg)
        torch.cuda.synchronize()
        print(f'persona+scena: PSNR rispetto a HUGS {psnr(rgb, hugs):.2f} dB '
              f'(errore max {(rgb - hugs).abs().max().item():.3f}, {1000 * (time.time() - t0):.0f} ms)')
        save_rgb(out / f'{name}_gsplat.png', rgb)
        save_rgb(out / f'{name}_hugs.png', hugs)
        save_rgb(out / f'{name}_diff_x10.png', (rgb - hugs).abs() * 10)
        save_depth(out / f'{name}_profondita', depth, alpha)

        rgb_s, depth_s, alpha_s = render([scene], cam, bg, deg)
        rgb_h, depth_h, alpha_h = render([human], cam, bg, deg)
        save_rgb(out / f'{name}_scena.png', rgb_s)
        save_rgb(out / f'{name}_persona.png', rgb_h)
        save_depth(out / f'{name}_profondita_scena', depth_s, alpha_s)
        save_depth(out / f'{name}_profondita_persona', depth_h, alpha_h)
        on_h = alpha_h > 0.5
        print(f'solo persona: {on_h.sum().item()} pixel coperti, profondità mediana '
              f'{depth_h[on_h].median().item():.2f}; scena dietro la persona '
              f'{depth_s[on_h].median().item():.2f}')

        if args.bonus:
            rgb_s3, _, _ = render([scene], cam, bg, scene['sh_degree'])
            save_rgb(out / f'{name}_scena_grado{scene["sh_degree"]}.png', rgb_s3)
            print(f'scena grado 0 contro grado {scene["sh_degree"]}: PSNR {psnr(rgb_s, rgb_s3):.2f} dB')
            rgb_n, _, _ = render([human, scene], cam, bg, deg, normalize_quat=True)
            print(f'quaternioni normalizzati (come farebbe gsplat): PSNR rispetto a HUGS {psnr(rgb_n, hugs):.2f} dB')
            if first is None:
                first = {'name': name, 'human': human, 'scene_xyz': scene['xyz'], 'cam': cam}
            else:
                shift = first['human']['xyz'].mean(0) - human['xyz'].mean(0)
                print(f'scena uguale a {first["name"]}: '
                      f'{torch.equal(scene["xyz"], first["scene_xyz"])}; telecamera uguale: '
                      f'{torch.allclose(cam["viewmat"], first["cam"]["viewmat"])}; spostamento del '
                      f'baricentro della persona {shift.norm().item():.2f}')
                # la persona cammina: la riportiamo sul baricentro del primo fotogramma e la guardiamo
                # dalla stessa telecamera, così resta solo la differenza di posa
                moved = dict(human, xyz=human['xyz'] + shift)
                a, _, _ = render([first['human']], first['cam'], bg, deg)
                b, _, _ = render([moved], first['cam'], bg, deg)
                save_rgb(out / f'pose_{first["name"]}_{name}.png', torch.cat([a, b], dim=1))

        del gs, human, scene
        torch.cuda.empty_cache()
    print(f'immagini in {out}/')


if __name__ == '__main__':
    main()
