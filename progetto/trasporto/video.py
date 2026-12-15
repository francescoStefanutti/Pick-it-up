"""
video.py - the video of the animation: for each pose the person dressed by veste.py and the carried object, drawn
in the scene with gsplat from a camera that turns around the table, then the images joined into an .mp4 with ffmpeg.

Transport of the object (the Gaussians removed by rimuovi.py, export/<SEQ>_oggetto.npz):
  - before the contact it stays still;
  - from the contact (pose C) it follows the hand with the transformation relative to the contact, read from sequenza.py:
        R = R_hand(k) R_hand(C)^T,   mu -> R (mu - p_hand(C)) + p_hand(k),   q -> q_R * q  (i.e. Sigma -> R Sigma R^T);
    the scales do not change; the SH coefficients rotate with the object, k -> M(R) k (progetto/comune/armoniche.py): in
    A_denso degrees 1-3 weigh more than the base colour and zeroing them changed the look of the object.
Scene: as long as the object does not move (approach and pause) the ORIGINAL scene (SCENA_ORIGINALE) is drawn, with
the object in its place and without removal or filling; from the first pose of the lift SCENA (without the
object, or filled) is drawn plus the carried object. This way the replaced area is seen only once the object has gone
(the empty table of B has Gaussians up to 5-7 cm above the plane, which would cover the base of the object).
The scene (gsplat, degree 3) and the person (HUGS, degree 0) are drawn together: zero coefficients are added to the
person up to the degree of the scene. Video: libx264, -pix_fmt yuv420p, even width and height.
Camera: it starts exactly from the photo A/00000 (VISTA, the same on which the object is clicked in maschere.py), then
turns slowly to the right by ARCO degrees (35) around the action. Pivot p = point of the optical axis of VISTA closest
(horizontally) to the point halfway between the object (localizza.py) and the pelvis of the avatar (posiziona.py).
The camera rotates rigidly about the vertical axis through p: centre C -> p + Rz(theta) (C - p), orientation
world -> camera R -> R Rz^T, so t = -R C. Since p is on the optical axis, it always stays at the centre
of the image; distance, height and tilt do not change, and at theta = 0 the camera is exactly that of VISTA.
The angle follows (1 - cos)/2: it starts and ends slowly. Format: that of the photos of A (1080x1928, vertical).

Usage (cv environment, from the ml-hugs folder), after veste.py and riempi.py:
    python -m progetto.trasporto.video
"""
import os
import subprocess

import imageio.v2 as imageio
import numpy as np
import torch

from progetto.comune.armoniche import matrice_rotazione
from progetto.comune.colmap_metrico import camera_gsplat, viste_metriche
from progetto.comune.render_gsplat import gaussians_from_npz, render

SEQ = "stanza2"
FOTOGRAMMA = 0                                 # number in the file names (f000, from posiziona.py)
SCENA = f"export/{SEQ}_scena_riempita.npz"     # from riempi.py
SCENA_ORIGINALE = f"export/{SEQ}_scena_gsplat_A_denso.npz"   # the one of localizza.py
OGGETTO = f"export/{SEQ}_oggetto.npz"
MANO = 23
VISTA = "A/00000.png"                          # first view: the photo on which the object is clicked
ARCO = 35.0                                    # degrees to the right (beyond ~40 a dark stain appears on the floor, bottom right)
BIANCO = torch.ones(3, device="cuda")


def quaternione(R):
    """3x3 rotation matrix -> quaternion (w, x, y, z)."""
    w = np.sqrt(max(0.0, 1 + np.trace(R))) / 2
    x = np.copysign(np.sqrt(max(0.0, 1 + R[0, 0] - R[1, 1] - R[2, 2])) / 2, R[2, 1] - R[1, 2])
    y = np.copysign(np.sqrt(max(0.0, 1 - R[0, 0] + R[1, 1] - R[2, 2])) / 2, R[0, 2] - R[2, 0])
    z = np.copysign(np.sqrt(max(0.0, 1 - R[0, 0] - R[1, 1] + R[2, 2])) / 2, R[1, 0] - R[0, 1])
    return torch.tensor([w, x, y, z], dtype=torch.float32, device="cuda")


def prodotto(a, b):
    """Quaternion product a * b (wxyz); a is a single one, b are N."""
    w1, x1, y1, z1 = a
    w2, x2, y2, z2 = b.unbind(-1)
    return torch.stack([w1 * w2 - x1 * x2 - y1 * y2 - z1 * z2, w1 * x2 + x1 * w2 + y1 * z2 - z1 * y2,
                        w1 * y2 - x1 * z2 + y1 * w2 + z1 * x2, w1 * z2 + x1 * y2 - y1 * x2 + z1 * w2], -1)


sequenza = np.load(f"export/{SEQ}_sequenza_f{FOTOGRAMMA:03d}.npz")
fps, contatto = int(sequenza["fps"]), int(sequenza["contatto"])
mano_pos, mano_rot = sequenza["articolazioni"][:, MANO], sequenza["rotazioni_mano"]
sollevamento = int(np.argmax(sequenza["fasi"] == "sollevamento"))         # first pose in which the object moves
dati_scena = np.load(SCENA_ORIGINALE)                                      # until the lift: original scene
grado = int(dati_scena["scene_sh_degree"])
scena = gaussians_from_npz(dati_scena, "scene")
oggetto = gaussians_from_npz(np.load(OGGETTO), "scene")
oggetto["shs"] = oggetto["shs"][:, :(grado + 1) ** 2]                    # same degree as the scene
K, R0, t0 = next(v[1:] for v in viste_metriche() if v[0] == VISTA)
C0 = -R0.T @ t0                                                            # centre of the VISTA camera
asse0 = R0[2]                                                              # direction VISTA looks at
oggetto_xy = np.load(f"export/{SEQ}_localizzazione.npz")["centro_scatola"][:2]
bacino_xy = np.load(f"export/{SEQ}_smpl_f{FOTOGRAMMA:03d}.npz")["articolazioni"][0, :2]
azione_xy = (oggetto_xy + bacino_xy) / 2
s = (azione_xy - C0[:2]) @ asse0[:2] / (asse0[:2] @ asse0[:2])           # step along the axis of VISTA
perno = C0 + s * asse0                                                     # on the axis: it stays at the centre of the image


def camera_ruotata(gradi):
    """The VISTA camera turned by `gradi` to the right about the vertical axis through the pivot."""
    a = np.radians(gradi)
    Rz = np.array([[np.cos(a), -np.sin(a), 0], [np.sin(a), np.cos(a), 0], [0, 0, 1]])
    C = perno + Rz @ (C0 - perno)
    R = R0 @ Rz.T
    return camera_gsplat(K, R, -R @ C)


n_pose = len(sequenza["pose"])
angoli = ARCO * (1 - np.cos(np.pi * np.arange(n_pose) / max(n_pose - 1, 1))) / 2   # from 0 to ARCO
immagini = f"output/progetto/trasporto/video_{SEQ}_f{FOTOGRAMMA:03d}"
os.makedirs(immagini, exist_ok=True)

for k in range(len(sequenza["pose"])):
    if k == sollevamento:                                                  # from here: scene without the object (or filled)
        del scena                                                          # one scene at a time on the GPU (8 GB)
        torch.cuda.empty_cache()
        dati_scena = np.load(SCENA)
        assert int(dati_scena["scene_sh_degree"]) == grado
        scena = gaussians_from_npz(dati_scena, "scene")
    persona =gaussians_from_npz(np.load(f"export/{SEQ}_sequenza_f{FOTOGRAMMA:03d}/{k:03d}.npz"), "human")
    mancanti = (grado + 1) ** 2 - persona["shs"].shape[1]
    persona["shs"] = torch.cat([persona["shs"], torch.zeros(len(persona["shs"]), mancanti, 3, device="cuda")], 1)
    mosso = dict(oggetto)
    if k >= contatto:                                                      # the object follows the hand
        R = mano_rot[k] @ mano_rot[contatto].T
        Rt = torch.tensor(R, dtype=torch.float32, device="cuda")
        pc = torch.tensor(mano_pos[contatto], dtype=torch.float32, device="cuda")
        pk = torch.tensor(mano_pos[k], dtype=torch.float32, device="cuda")
        mosso["xyz"] = (oggetto["xyz"] - pc) @ Rt.T + pk
        mosso["rotq"] = prodotto(quaternione(R), oggetto["rotq"])
        M = torch.tensor(matrice_rotazione(R)[:(grado + 1) ** 2, :(grado + 1) ** 2], dtype=torch.float32, device="cuda")
        mosso["shs"] = torch.einsum("ij,njc->nic", M, oggetto["shs"])      # the colour rotates with the object
    gruppi = [persona, scena, mosso] if k >= sollevamento else [persona, scena]   # before that, the object is already in the original scene
    immagine, _, _ = render(gruppi, camera_ruotata(angoli[k]), BIANCO, grado)
    immagine = (immagine.cpu().numpy() * 255).round().astype(np.uint8)
    h, w = immagine.shape[0] // 2 * 2, immagine.shape[1] // 2 * 2          # even sizes for yuv420p
    imageio.imwrite(f"{immagini}/{k:03d}.png", immagine[:h, :w])

video = f"output/progetto/trasporto/animazione_{SEQ}_f{FOTOGRAMMA:03d}.mp4"
subprocess.run(["ffmpeg", "-y", "-loglevel", "error", "-framerate", str(fps), "-i", f"{immagini}/%03d.png",
                "-c:v", "libx264", "-pix_fmt", "yuv420p", video], check=True)
print(f"{len(sequenza['pose'])} immagini a {fps} fps ({len(sequenza['pose']) / fps:.1f} s), contatto alla posa "
      f"{contatto}, scena sostituita dalla posa {sollevamento} -> {video}")
