"""
colmap_metrico.py - telecamere di stanza2 nel riferimento in metri (scritto da progetto/riferimento/metro.py).

viste_metriche(): per ogni immagine di data/stanza2/colmap/metrico/images.txt nome (es. "A/00000.png"), K (3x3),
R (mondo -> telecamera, 3x3) e t (3,), convenzione di COLMAP/OpenCV: p_tel = R p + t, pixel = K p_tel / z.
proietta(): punti del mondo (N,3) -> pixel (N,2) e profondita' (N,).
Le immagini (raddrizzate, senza distorsione) sono in IMMAGINI/<nome>.
"""
import numpy as np

COLMAP = "data/stanza2/colmap/metrico"
IMMAGINI = "data/stanza2/colmap/raddrizzate/images"


def matrice_da_quaternione(w, x, y, z):
    """Rotazione da un quaternione wxyz di norma 1 (convenzione di COLMAP), senza scipy (non c'e' nell'ambiente cv)."""
    return np.array([[1 - 2 * (y * y + z * z), 2 * (x * y - w * z), 2 * (x * z + w * y)],
                     [2 * (x * y + w * z), 1 - 2 * (x * x + z * z), 2 * (y * z - w * x)],
                     [2 * (x * z - w * y), 2 * (y * z + w * x), 1 - 2 * (x * x + y * y)]])


def viste_metriche(prefisso=""):
    """Lista di (nome, K, R, t) delle immagini il cui nome comincia con prefisso (es. "A/")."""
    camere = {}
    for r in open(f"{COLMAP}/cameras.txt"):
        if not r.startswith("#"):
            c = r.split()                                           # ID PINHOLE L A fx fy cx cy
            camere[int(c[0])] = np.array([[float(c[4]), 0, float(c[6])], [0, float(c[5]), float(c[7])], [0, 0, 1]])
    righe = [r for r in open(f"{COLMAP}/images.txt") if not r.startswith("#")]
    viste = []
    for r in righe[::2]:                                            # una riga per immagine, poi una con i punti 2D
        c = r.split()                                               # ID QW QX QY QZ TX TY TZ CAMERA NOME
        if c[9].startswith(prefisso):
            R = matrice_da_quaternione(*[float(x) for x in c[1:5]])
            viste.append((c[9], camere[int(c[8])], R, np.array([float(x) for x in c[5:8]])))
    return viste


def proietta(p, K, R, t):
    pc = p @ R.T + t
    return (pc[:, :2] / pc[:, 2:]) * [K[0, 0], K[1, 1]] + [K[0, 2], K[1, 2]], pc[:, 2]


def camera_gsplat(K, R, t, device="cuda"):
    """Telecamera nel formato di render_gsplat.render (come camera_from_npz): viewmat 4x4 mondo -> telecamera, K, W, H.
    Immagini raddrizzate: punto principale al centro, quindi W = 2 cx e H = 2 cy."""
    import torch
    V = np.eye(4)
    V[:3, :3], V[:3, 3] = R, t
    return {"viewmat": torch.tensor(V, dtype=torch.float32, device=device),
            "K": torch.tensor(K, dtype=torch.float32, device=device),
            "W": int(round(2 * K[0, 2])), "H": int(round(2 * K[1, 2]))}
