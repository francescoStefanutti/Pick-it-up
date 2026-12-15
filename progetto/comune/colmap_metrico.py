"""
colmap_metrico.py - stanza2 cameras in the metric reference frame (written by progetto/riferimento/metro.py).

viste_metriche(): for each image of data/stanza2/colmap/metrico/images.txt the name (e.g. "A/00000.png"), K (3x3),
R (world -> camera, 3x3) and t (3,), COLMAP/OpenCV convention: p_cam = R p + t, pixel = K p_cam / z.
proietta(): world points (N,3) -> pixels (N,2) and depths (N,).
The images (undistorted) are in IMMAGINI/<name>.
"""
import numpy as np

COLMAP = "data/stanza2/colmap/metrico"
IMMAGINI = "data/stanza2/colmap/raddrizzate/images"


def matrice_da_quaternione(w, x, y, z):
    """Rotation from a unit-norm wxyz quaternion (COLMAP convention), without scipy (not in the cv environment)."""
    return np.array([[1 - 2 * (y * y + z * z), 2 * (x * y - w * z), 2 * (x * z + w * y)],
                     [2 * (x * y + w * z), 1 - 2 * (x * x + z * z), 2 * (y * z - w * x)],
                     [2 * (x * z - w * y), 2 * (y * z + w * x), 1 - 2 * (x * x + y * y)]])


def viste_metriche(prefisso=""):
    """List of (name, K, R, t) of the images whose name starts with prefisso (e.g. "A/")."""
    camere = {}
    for r in open(f"{COLMAP}/cameras.txt"):
        if not r.startswith("#"):
            c = r.split()                                           # ID PINHOLE L A fx fy cx cy
            camere[int(c[0])] = np.array([[float(c[4]), 0, float(c[6])], [0, float(c[5]), float(c[7])], [0, 0, 1]])
    righe = [r for r in open(f"{COLMAP}/images.txt") if not r.startswith("#")]
    viste = []
    for r in righe[::2]:                                            # one line per image, then one with the 2D points
        c = r.split()                                               # ID QW QX QY QZ TX TY TZ CAMERA NAME
        if c[9].startswith(prefisso):
            R = matrice_da_quaternione(*[float(x) for x in c[1:5]])
            viste.append((c[9], camere[int(c[8])], R, np.array([float(x) for x in c[5:8]])))
    return viste


def proietta(p, K, R, t):
    pc = p @ R.T + t
    return (pc[:, :2] / pc[:, 2:]) * [K[0, 0], K[1, 1]] + [K[0, 2], K[1, 2]], pc[:, 2]


def camera_gsplat(K, R, t, device="cuda"):
    """Camera in the format of render_gsplat.render (like camera_from_npz): 4x4 world -> camera viewmat, K, W, H.
    Undistorted images: principal point at the centre, so W = 2 cx and H = 2 cy."""
    import torch
    V = np.eye(4)
    V[:3, :3], V[:3, 3] = R, t
    return {"viewmat": torch.tensor(V, dtype=torch.float32, device=device),
            "K": torch.tensor(K, dtype=torch.float32, device=device),
            "W": int(round(2 * K[0, 2])), "H": int(round(2 * K[1, 2]))}
