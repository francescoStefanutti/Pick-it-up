"""Prepara il pacchetto di dati per la selezione 3D (da mandare a parte: non va su GitHub).

Uso (ambiente cv, dalla cartella ml-hugs, dopo
`python -m progetto.esportazione.export_gaussians -o output/pretrained_models/lab --fotogrammi` nell'ambiente hugs):
    python -m progetto.dati.prepara_pacchetto

Legge export/lab_scena.npz e export/lab_fotogrammi/*.npz e scrive export/pacchetto_lab/ più lo .zip:
    scena.npz              gaussiane della scena
    fotogrammi/NNNNN.npz   telecamera, profondità e opacità (persona + scena), opacità della sola persona
    immagini/NNNNN.png     immagine vera del fotogramma
    LEGGIMI.md             contenuto e convenzioni (copia di progetto/dati/LEGGIMI_pacchetto.md)
"""
import argparse
import shutil
from pathlib import Path

import imageio.v2 as imageio
import numpy as np
import torch

from progetto.comune.render_gsplat import DEV, camera_from_npz, gaussians_from_npz, render


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--seq', default='lab')
    ap.add_argument('--src', default='export')
    args = ap.parse_args()
    src = Path(args.src)
    out = src / f'pacchetto_{args.seq}'
    (out / 'fotogrammi').mkdir(parents=True, exist_ok=True)
    (out / 'immagini').mkdir(exist_ok=True)

    scene_path = src / f'{args.seq}_scena.npz'
    shutil.copy(scene_path, out / 'scena.npz')
    scene = gaussians_from_npz(np.load(scene_path), 'scene')
    bg = torch.ones(3, device=DEV)   # bianco come in HUGS; non influisce su profondità e opacità

    frames = sorted((src / f'{args.seq}_fotogrammi').glob('*.npz'))
    for f in frames:
        d = np.load(f)
        human = gaussians_from_npz(d, 'human')
        cam = camera_from_npz(d)
        # la persona copre la scena in alcuni fotogrammi, e c'è anche nell'immagine vera:
        # la profondità per la visibilità va calcolata con entrambe
        _, depth, alpha = render([human, scene], cam, bg, 0)
        _, _, alpha_h = render([human], cam, bg, 0)
        imageio.imwrite(out / 'immagini' / f'{f.stem}.png', d['image'])
        half = lambda x: x.cpu().numpy().astype(np.float16)   # a z = 50 il passo è ~0,03 unità
        np.savez_compressed(
            out / 'fotogrammi' / f.name,
            frame=d['frame'], split=d['split'],
            viewmat=cam['viewmat'].cpu().numpy(), K=cam['K'].cpu().numpy(),
            **{k: d[k] for k in d.files if k.startswith('cam_')},
            depth=half(depth), alpha=half(alpha), alpha_persona=half(alpha_h),
        )
        print(f'{f.stem} ({d["split"]}): persona su {(alpha_h > 0.5).sum().item()} pixel, '
              f'profondità mediana {depth[alpha > 0.5].median().item():.1f}')

    shutil.copy(Path(__file__).with_name('LEGGIMI_pacchetto.md'), out / 'LEGGIMI.md')
    archive = shutil.make_archive(str(out), 'zip', out)
    print(f'{len(frames)} fotogrammi in {out}/, archivio {archive}')


if __name__ == '__main__':
    main()
