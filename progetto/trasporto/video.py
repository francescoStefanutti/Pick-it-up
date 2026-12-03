"""
video.py - il video dell'animazione: per ogni posa la persona vestita da veste.py e l'oggetto trasportato, disegnati
nella scena con gsplat da una telecamera che gira attorno al tavolo, poi le immagini unite in un .mp4 con ffmpeg.

Trasporto dell'oggetto (le gaussiane tolte da rimuovi.py, export/<SEQ>_oggetto.npz):
  - prima del contatto resta fermo;
  - dal contatto (posa C) segue la mano con la trasformazione relativa al contatto, letta da sequenza.py:
        R = R_mano(k) R_mano(C)^T,   mu -> R (mu - p_mano(C)) + p_mano(k),   q -> q_R * q  (cioe' Sigma -> R Sigma R^T);
    le scale non cambiano; i coefficienti SH ruotano con l'oggetto, k -> M(R) k (progetto/comune/armoniche.py): in
    A_denso i gradi 1-3 pesano piu' del colore base e azzerarli cambiava l'aspetto dell'oggetto.
Scena: finche' l'oggetto non si muove (avvicinamento e pausa) si disegna la scena ORIGINALE (SCENA_ORIGINALE), con
l'oggetto al suo posto e senza rimozione ne' riempimento; dalla prima posa del sollevamento si disegna SCENA (senza
oggetto, o riempita) piu' l'oggetto trasportato. Cosi' la zona sostituita si vede solo quando l'oggetto se n'e' andato
(il tavolo vuoto di B ha gaussiane fino a 5-7 cm sopra il piano, che coprirebbero la base dell'oggetto).
La scena (gsplat, grado 3) e la persona (HUGS, grado 0) si disegnano insieme: alla persona si aggiungono coefficienti
nulli fino al grado della scena. Video: libx264, -pix_fmt yuv420p, larghezza e altezza pari.
Telecamera: parte esattamente dalla foto A/00000 (VISTA, la stessa su cui si clicca l'oggetto in maschere.py), poi
gira lentamente verso destra di ARCO gradi (35) attorno all'azione. Perno p = punto dell'asse ottico di VISTA piu'
vicino (in orizzontale) al punto a meta' tra l'oggetto (localizza.py) e il bacino dell'avatar (posiziona.py).
La telecamera ruota rigidamente attorno all'asse verticale per p: centro C -> p + Rz(theta) (C - p), orientamento
mondo -> telecamera R -> R Rz^T, quindi t = -R C. Siccome p sta sull'asse ottico, resta sempre al centro
dell'immagine; distanza, altezza e inclinazione non cambiano, e a theta = 0 la telecamera e' proprio quella di VISTA.
L'angolo segue (1 - cos)/2: parte e arriva piano. Formato: quello delle foto di A (1080x1928, verticale).

Uso (ambiente cv, dalla cartella ml-hugs), dopo veste.py e riempi.py:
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
FOTOGRAMMA = 0                                 # numero nei nomi dei file (f000, da posiziona.py)
SCENA = f"export/{SEQ}_scena_riempita.npz"     # da riempi.py
SCENA_ORIGINALE = f"export/{SEQ}_scena_gsplat_A_denso.npz"   # quella di localizza.py
OGGETTO = f"export/{SEQ}_oggetto.npz"
MANO = 23
VISTA = "A/00000.png"                          # prima vista: la foto su cui si clicca l'oggetto
ARCO = 35.0                                    # gradi verso destra (oltre ~40 compare una macchia scura sul pavimento, in basso a destra)
BIANCO = torch.ones(3, device="cuda")


def quaternione(R):
    """Matrice di rotazione 3x3 -> quaternione (w, x, y, z)."""
    w = np.sqrt(max(0.0, 1 + np.trace(R))) / 2
    x = np.copysign(np.sqrt(max(0.0, 1 + R[0, 0] - R[1, 1] - R[2, 2])) / 2, R[2, 1] - R[1, 2])
    y = np.copysign(np.sqrt(max(0.0, 1 - R[0, 0] + R[1, 1] - R[2, 2])) / 2, R[0, 2] - R[2, 0])
    z = np.copysign(np.sqrt(max(0.0, 1 - R[0, 0] - R[1, 1] + R[2, 2])) / 2, R[1, 0] - R[0, 1])
    return torch.tensor([w, x, y, z], dtype=torch.float32, device="cuda")


def prodotto(a, b):
    """Prodotto di quaternioni a * b (wxyz); a e' uno solo, b sono N."""
    w1, x1, y1, z1 = a
    w2, x2, y2, z2 = b.unbind(-1)
    return torch.stack([w1 * w2 - x1 * x2 - y1 * y2 - z1 * z2, w1 * x2 + x1 * w2 + y1 * z2 - z1 * y2,
                        w1 * y2 - x1 * z2 + y1 * w2 + z1 * x2, w1 * z2 + x1 * y2 - y1 * x2 + z1 * w2], -1)


sequenza = np.load(f"export/{SEQ}_sequenza_f{FOTOGRAMMA:03d}.npz")
fps, contatto = int(sequenza["fps"]), int(sequenza["contatto"])
mano_pos, mano_rot = sequenza["articolazioni"][:, MANO], sequenza["rotazioni_mano"]
sollevamento = int(np.argmax(sequenza["fasi"] == "sollevamento"))         # prima posa in cui l'oggetto si muove
dati_scena = np.load(SCENA_ORIGINALE)                                      # fino al sollevamento: scena originale
grado = int(dati_scena["scene_sh_degree"])
scena = gaussians_from_npz(dati_scena, "scene")
oggetto = gaussians_from_npz(np.load(OGGETTO), "scene")
oggetto["shs"] = oggetto["shs"][:, :(grado + 1) ** 2]                    # stesso grado della scena
K, R0, t0 = next(v[1:] for v in viste_metriche() if v[0] == VISTA)
C0 = -R0.T @ t0                                                            # centro della telecamera di VISTA
asse0 = R0[2]                                                              # direzione in cui guarda VISTA
oggetto_xy = np.load(f"export/{SEQ}_localizzazione.npz")["centro_scatola"][:2]
bacino_xy = np.load(f"export/{SEQ}_smpl_f{FOTOGRAMMA:03d}.npz")["articolazioni"][0, :2]
azione_xy = (oggetto_xy + bacino_xy) / 2
s = (azione_xy - C0[:2]) @ asse0[:2] / (asse0[:2] @ asse0[:2])           # passo lungo l'asse di VISTA
perno = C0 + s * asse0                                                     # sull'asse: resta al centro dell'immagine


def camera_ruotata(gradi):
    """La telecamera di VISTA girata di `gradi` verso destra attorno all'asse verticale per il perno."""
    a = np.radians(gradi)
    Rz = np.array([[np.cos(a), -np.sin(a), 0], [np.sin(a), np.cos(a), 0], [0, 0, 1]])
    C = perno + Rz @ (C0 - perno)
    R = R0 @ Rz.T
    return camera_gsplat(K, R, -R @ C)


n_pose = len(sequenza["pose"])
angoli = ARCO * (1 - np.cos(np.pi * np.arange(n_pose) / max(n_pose - 1, 1))) / 2   # da 0 ad ARCO
immagini = f"output/progetto/trasporto/video_{SEQ}_f{FOTOGRAMMA:03d}"
os.makedirs(immagini, exist_ok=True)

for k in range(len(sequenza["pose"])):
    if k == sollevamento:                                                  # da qui: scena senza oggetto (o riempita)
        del scena                                                          # una scena alla volta sulla GPU (8 GB)
        torch.cuda.empty_cache()
        dati_scena = np.load(SCENA)
        assert int(dati_scena["scene_sh_degree"]) == grado
        scena = gaussians_from_npz(dati_scena, "scene")
    persona =gaussians_from_npz(np.load(f"export/{SEQ}_sequenza_f{FOTOGRAMMA:03d}/{k:03d}.npz"), "human")
    mancanti = (grado + 1) ** 2 - persona["shs"].shape[1]
    persona["shs"] = torch.cat([persona["shs"], torch.zeros(len(persona["shs"]), mancanti, 3, device="cuda")], 1)
    mosso = dict(oggetto)
    if k >= contatto:                                                      # l'oggetto segue la mano
        R = mano_rot[k] @ mano_rot[contatto].T
        Rt = torch.tensor(R, dtype=torch.float32, device="cuda")
        pc = torch.tensor(mano_pos[contatto], dtype=torch.float32, device="cuda")
        pk = torch.tensor(mano_pos[k], dtype=torch.float32, device="cuda")
        mosso["xyz"] = (oggetto["xyz"] - pc) @ Rt.T + pk
        mosso["rotq"] = prodotto(quaternione(R), oggetto["rotq"])
        M = torch.tensor(matrice_rotazione(R)[:(grado + 1) ** 2, :(grado + 1) ** 2], dtype=torch.float32, device="cuda")
        mosso["shs"] = torch.einsum("ij,njc->nic", M, oggetto["shs"])      # il colore ruota con l'oggetto
    gruppi = [persona, scena, mosso] if k >= sollevamento else [persona, scena]   # prima l'oggetto e' gia' nella scena originale
    immagine, _, _ = render(gruppi, camera_ruotata(angoli[k]), BIANCO, grado)
    immagine = (immagine.cpu().numpy() * 255).round().astype(np.uint8)
    h, w = immagine.shape[0] // 2 * 2, immagine.shape[1] // 2 * 2          # dimensioni pari per yuv420p
    imageio.imwrite(f"{immagini}/{k:03d}.png", immagine[:h, :w])

video = f"output/progetto/trasporto/animazione_{SEQ}_f{FOTOGRAMMA:03d}.mp4"
subprocess.run(["ffmpeg", "-y", "-loglevel", "error", "-framerate", str(fps), "-i", f"{immagini}/%03d.png",
                "-c:v", "libx264", "-pix_fmt", "yuv420p", video], check=True)
print(f"{len(sequenza['pose'])} immagini a {fps} fps ({len(sequenza['pose']) / fps:.1f} s), contatto alla posa "
      f"{contatto}, scena sostituita dalla posa {sollevamento} -> {video}")
