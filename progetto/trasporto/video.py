"""
video.py - il video dell'animazione: per ogni posa la persona vestita da veste.py e l'oggetto trasportato, disegnati
nella scena senza oggetto con gsplat dalla telecamera di un fotogramma, poi le immagini unite in un .mp4 con ffmpeg.

Trasporto dell'oggetto (le gaussiane tolte da rimuovi.py, export/<SEQ>_oggetto.npz):
  - prima del contatto resta fermo;
  - dal contatto (posa C) segue la mano con la trasformazione relativa al contatto, letta da sequenza.py:
        R = R_mano(k) R_mano(C)^T,   mu -> R (mu - p_mano(C)) + p_mano(k),   q -> q_R * q  (cioe' Sigma -> R Sigma R^T);
    le scale non cambiano; i coefficienti SH ruotano con l'oggetto, k -> M(R) k (progetto/comune/armoniche.py): in
    A_denso i gradi 1-3 pesano piu' del colore base e azzerarli cambiava l'aspetto dell'oggetto.
Scena: finche' l'oggetto non si muove (avvicinamento e pausa) si disegna la scena ORIGINALE (SCENA_ORIGINALE), con
l'oggetto al suo posto e senza rimozione ne' riempimento; dalla prima posa del sollevamento si disegna SCENA (senza
oggetto, o riempita) piu' l'oggetto trasportato. Cosi' la zona sostituita si vede solo quando l'oggetto se n'e' andato
(in stanza2 il tavolo vuoto di B ha gaussiane fino a 5-7 cm sopra il piano, che coprirebbero la base dell'oggetto).
La scena (gsplat, grado 3) e la persona (HUGS, grado 0) si disegnano insieme: alla persona si aggiungono coefficienti
nulli fino al grado della scena. Video: libx264, -pix_fmt yuv420p, larghezza e altezza pari.

stanza2 (SEQ=stanza2): scena riempita (riempi.py) e telecamera VISTA tra le foto di A, da COLMAP in metri.

Uso (ambiente cv, dalla cartella ml-hugs), dopo veste.py e rimuovi.py:
    python -m progetto.trasporto.video
    SEQ=stanza2 python -m progetto.trasporto.video          # dopo veste.py e riempi.py
"""
import os
import subprocess

import imageio.v2 as imageio
import numpy as np
import torch

from progetto.comune.armoniche import matrice_rotazione
from progetto.comune.colmap_metrico import camera_gsplat, viste_metriche
from progetto.comune.render_gsplat import camera_from_npz, gaussians_from_npz, render

SEQ = os.environ.get("SEQ", "stanza")
METRICO = SEQ == "stanza2"                     # scena in metri, telecamere da COLMAP
FOTOGRAMMA = int(os.environ.get("FOTOGRAMMA", 0 if METRICO else 120))
VISTA = os.environ.get("VISTA", "A/00000.png") if METRICO else 120   # da dove si guarda: foto di A, o fotogramma esportato
SCENA = f"export/{SEQ}_scena_riempita.npz" if METRICO else f"export/{SEQ}_scena_senza_oggetto.npz"
SCENA_ORIGINALE = f"export/{SEQ}_scena_gsplat_A_denso.npz" if METRICO else f"export/{SEQ}_scena.npz"   # quella di localizza.py
OGGETTO = f"export/{SEQ}_oggetto.npz"
MANO = 23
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
if METRICO:
    cam = camera_gsplat(*next(v[1:] for v in viste_metriche() if v[0] == VISTA))
    nome_vista = VISTA.replace("/", "_").replace(".png", "")
else:
    cam = camera_from_npz(np.load(f"export/{SEQ}_fotogrammi/{VISTA:05d}.npz"))
    nome_vista = f"{VISTA:03d}"
immagini = f"output/progetto/trasporto/video_{SEQ}_f{FOTOGRAMMA:03d}_vista{nome_vista}"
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
    immagine, _, _ = render(gruppi, cam, BIANCO, grado)
    immagine = (immagine.cpu().numpy() * 255).round().astype(np.uint8)
    h, w = immagine.shape[0] // 2 * 2, immagine.shape[1] // 2 * 2          # dimensioni pari per yuv420p
    imageio.imwrite(f"{immagini}/{k:03d}.png", immagine[:h, :w])

video = f"output/progetto/trasporto/animazione_{SEQ}_f{FOTOGRAMMA:03d}_vista{nome_vista}.mp4"
subprocess.run(["ffmpeg", "-y", "-loglevel", "error", "-framerate", str(fps), "-i", f"{immagini}/%03d.png",
                "-c:v", "libx264", "-pix_fmt", "yuv420p", video], check=True)
print(f"{len(sequenza['pose'])} immagini a {fps} fps ({len(sequenza['pose']) / fps:.1f} s), contatto alla posa "
      f"{contatto}, scena sostituita dalla posa {sollevamento} -> {video}")
