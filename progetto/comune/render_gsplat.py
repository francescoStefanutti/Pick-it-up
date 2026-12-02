"""
render_gsplat.py - il nostro rendering delle gaussiane con gsplat, usato da tutta la catena (ambiente cv).

Perche' gsplat e non il rasterizzatore di Inria che usa HUGS: Inria restituisce solo l'immagine, gsplat da' anche la
PROFONDITA' attesa e l'opacita' accumulata, e permette i gradienti rispetto ai colori (pesi di ogni gaussiana nei
pixel): servono ai voti della selezione 3D e ai controlli della catena.

Funzioni:
    gaussians_from_npz   le gaussiane "scene" o "human" di un .npz come tensori sulla GPU
    covariances          Sigma = R S^2 R^T di ogni gaussiana, con la formula di Inria
    render               disegna uno o piu' gruppi di gaussiane da una telecamera: colore, profondita', alpha
    camera_from_npz      telecamera dal formato di HUGS (Inria) a quello di gsplat; la usano gli script di controllo
                         degli avatar in progetto/vm/ (le telecamere di stanza2 vengono da colmap_metrico.camera_gsplat)

Verifica fatta all'inizio del progetto (su lab): con queste funzioni gsplat rifa' l'immagine di HUGS a ~60 dB di PSNR,
cioe' uguale a meno degli arrotondamenti.
"""
import math

import torch
from gsplat import rasterization  # la funzione di gsplat che disegna le gaussiane

DEV = 'cuda'
# Due costanti copiate dal rasterizzatore di Inria, perche' l'immagine sia la stessa di HUGS:
NEAR_PLANE = 0.2    # le gaussiane troppo vicine alla telecamera (z <= 0,2) si scartano (in_frustum() in auxiliary.h)
EPS2D = 0.3         # si aggiunge alla diagonale di ogni covarianza 2D dopo la proiezione (forward.cu): un piccolo
                    # filtro passa-basso, cosi' nessuna gaussiana diventa piu' piccola di un pixel (niente aliasing)


def gaussians_from_npz(d, prefix, device=DEV):
    """Le gaussiane 'scene' o 'human' di un .npz come dizionario di tensori sulla GPU
    (l'inverso di _put_gaussians in progetto/esportazione/export_utils.py)."""
    t = lambda k: torch.from_numpy(d[f'{prefix}_{k}']).float().to(device)   # campo -> tensore sulla GPU
    return {
        'xyz': t('xyz'),
        'scales': t('scales').abs(),    # la persona di HUGS ha scale negative: contano solo al quadrato,
                                        # abs() le tiene pulite per i nostri calcoli (per esempio la PCA)
        'rotq': t('rotq'),              # quaternioni wxyz; per la persona la norma non e' 1 (vedi covariances)
        'opacity': t('opacity')[:, 0],  # (N,1) -> (N,), la forma che vuole gsplat
        'shs': t('shs'),
        'sh_degree': int(d[f'{prefix}_sh_degree']),
    }


def covariances(scales, rotq):
    """Covarianza 3D di ogni gaussiana: Sigma = R diag(s^2) R^T, con R dal quaternione (wxyz), formula di Inria.

    Il rasterizzatore di HUGS (computeCov3D in forward.cu) NON normalizza il quaternione, e quelli della persona escono
    dallo skinning (media pesata di rotazioni) con norma < 1, che rimpicciolisce un po' quelle gaussiane. gsplat
    normalizzerebbe sempre: per avere la stessa immagine di HUGS calcoliamo Sigma noi, con la formula cosi' com'e', e
    la passiamo a gsplat. Per le gaussiane addestrate con gsplat (le nostre scene) la norma e' gia' 1: non cambia nulla.
    """
    r, x, y, z = rotq.unbind(-1)
    # matrice di rotazione dal quaternione (formula standard), 9 valori rimessi in 3x3
    R = torch.stack([
        1 - 2 * (y * y + z * z), 2 * (x * y - r * z), 2 * (x * z + r * y),
        2 * (x * y + r * z), 1 - 2 * (x * x + z * z), 2 * (y * z - r * x),
        2 * (x * z - r * y), 2 * (y * z + r * x), 1 - 2 * (x * x + y * y),
    ], dim=-1).view(-1, 3, 3)
    M = R * scales[:, None, :]          # R S: ogni colonna di R moltiplicata per la sua scala (S diagonale)
    return M @ M.transpose(1, 2)        # (RS)(RS)^T = R S S^T R^T = Sigma


@torch.no_grad()
def render(groups, cam, bg, sh_degree):
    """Disegna l'unione di uno o piu' gruppi di gaussiane (per esempio [scena] o [scena, persona, oggetto]) da una
    telecamera.

    Siccome `groups` e' una lista, togliere un oggetto = passare la scena senza le sue gaussiane, e trasportarlo =
    passare le sue gaussiane spostate. Tutti i gruppi devono avere lo stesso numero di coefficienti in 'shs'.

    Restituisce il colore (H,W,3) in [0,1], la profondita' attesa (H,W) e l'opacita' accumulata alpha (H,W).
    La profondita' e' la z nella telecamera mediata con i pesi della composizione, D = somma(w_i z_i) / somma(w_i)
    con w_i = alpha_i T_i: ha senso solo dove alpha e' vicino a 1.
    """
    cat = lambda k: torch.cat([g[k] for g in groups])             # un campo di tutti i gruppi in un'unica lista
    covars = torch.cat([covariances(g['scales'], g['rotq']) for g in groups])
    # gsplat fa quello che abbiamo visto in teoria: proiezione EWA, tile, ordinamento per profondita', composizione
    rgbd, alpha, _ = rasterization(
        means=cat('xyz'), quats=None, scales=None, covars=covars,   # la nostra Sigma al posto di quaternioni + scale
        opacities=cat('opacity'),
        colors=cat('shs')[:, :(sh_degree + 1) ** 2],                # i primi (grado+1)^2 coefficienti SH (1 per il grado 0)
        sh_degree=sh_degree,
        viewmats=cam['viewmat'][None], Ks=cam['K'][None],           # [None]: gsplat vuole un lotto di telecamere, ne diamo una
        width=cam['W'], height=cam['H'],
        near_plane=NEAR_PLANE, eps2d=EPS2D,
        render_mode='RGB+ED',                                       # colore + profondita' attesa (Expected Depth), 4 canali
    )
    # il terzo risultato (ignorato) ha informazioni interne, come centri 2D e raggi
    alpha = alpha[0, ..., 0]
    # Sfondo aggiunto a mano (con packed=True gsplat 1.5.3 rifiuta l'argomento backgrounds): e' la fine della formula
    # della composizione, colore + trasmittanza rimasta * sfondo
    rgb = rgbd[0, ..., :3] + (1 - alpha)[..., None] * bg
    rgb = rgb.clamp(0, 1)               # HUGS fa lo stesso taglio dopo il rasterizzatore
    return rgb, rgbd[0, ..., 3], alpha


def camera_from_npz(d, device=DEV):
    """Telecamera dal formato di Inria (usato da HUGS, campi cam_* degli export) a quello di gsplat.

    Inria: matrice mondo -> telecamera TRASPOSTA + campi visivi (fovx, fovy).
    gsplat: matrice mondo -> telecamera [R | t] + matrice intrinseca K.
    """
    W, H = int(d['cam_image_width']), int(d['cam_image_height'])
    # Inria tiene mondo -> telecamera trasposta (moltiplica punti scritti come righe); gsplat vuole quella normale
    viewmat = torch.from_numpy(d['cam_world_view_transform']).float().T
    # focale dal campo visivo (pinhole): tan(fov/2) = (W/2) / fx  ->  fx = W / (2 tan(fov/2))
    fx = W / (2 * math.tan(float(d['cam_fovx']) / 2))
    fy = H / (2 * math.tan(float(d['cam_fovy']) / 2))
    # HUGS costruisce la proiezione solo dal campo visivo (simmetrica): punto principale al centro dell'immagine
    K = torch.tensor([[fx, 0, W / 2], [0, fy, H / 2], [0, 0, 1]], dtype=torch.float32)
    return {'viewmat': viewmat.to(device), 'K': K.to(device), 'W': W, 'H': H}
