"""
controlla_addestramento.py - l'avatar HUGS sui fotogrammi di ADDESTRAMENTO, per capire se un brutto risultato in
validazione viene dalle pose o dalla catena. Vale per la persona di stanza2 e per i modelli vecchi (stanza).

Modello: CKPT (default CARTELLA/ckpt/human_<PASSO>.pth); pose ottimizzate da HUGS in CARTELLA/ckpt/pose_<PASSO>.pth
(la nostra correzione 8), se ci sono. Configurazione da CARTELLA/config_train.yaml, sempre in modalita' human.
Per un fotogramma ogni OGNI dei fotogrammi di addestramento, PSNR dentro la maschera della persona con:
  hugs      le pose ottimizzate da HUGS in addestramento (se salvate);
  neuman    le pose di NeuMan (4d_humans);
  ottimizz. posa, orientamento e spostamento ottimizzati sul solo fotogramma con l'avatar fermo (OTTIMIZZA passi di
            Adam sull'L1 contro la foto su sfondo nero), partendo dalle pose di HUGS se ci sono, se no da NeuMan;
  colore    come "ottimizz." ma con guadagno e scarto per canale adattati ai minimi quadrati dentro la maschera
            (misura quanto pesa uno scarto di luminosita'/colore).
Stampa anche gaussiane dell'avatar e limite, risoluzione delle immagini, colore medio nella maschera (foto e avatar).
Immagine per i FOTOGRAMMI: foto con i bordi della sagoma SMPL (rosso) e della maschera (verde) | avatar con la posa
ottimizzata sul fotogramma | avatar con la posa di NeuMan. Uscite in USCITA (default CARTELLA)/controllo_addestramento_<NOME>.

Uso (ambiente hugs, dalla cartella ml-hugs):
    CARTELLA=output/human/neuman/persona/... PASSO=012500 python -m progetto.persona.controlla_addestramento
    CARTELLA=output/pretrained_models/stanza_transl CKPT=output/pretrained_models/stanza_transl/human_final.pth \
        FOTOGRAMMI=... python -m progetto.persona.controlla_addestramento
"""
import os

import cv2
import numpy as np
import torch
from omegaconf import OmegaConf

from hugs.cfg.config import cfg as cfg_base
from hugs.renderer.gs_renderer import render_human_scene
from hugs.trainer import GaussianTrainer
from hugs.trainer.gs_trainer import get_train_dataset
from hugs.utils.rotations import rotation_6d_to_axis_angle

CARTELLA = os.environ["CARTELLA"]
PASSO = os.environ.get("PASSO", "012500")
CKPT = os.environ.get("CKPT", f"{CARTELLA}/ckpt/human_{PASSO}.pth")
POSE = f"{CARTELLA}/ckpt/pose_{PASSO}.pth"
NOME = os.environ.get("NOME", PASSO)
USCITA = os.environ.get("USCITA", CARTELLA)
OGNI = int(os.environ.get("OGNI", 10))
OTTIMIZZA = int(os.environ.get("OTTIMIZZA", 100))
FOTOGRAMMI = [int(x) for x in os.environ.get("FOTOGRAMMI", "10,45,120,185,190").split(",")]
SALVA = os.environ.get("SALVA")     # se c'e': cartella dove salvare foto e render (posa ottimizzata) dei FOTOGRAMMI
if SALVA:
    os.makedirs(SALVA, exist_ok=True)
NERO = torch.zeros(3, device="cuda")

cfg = OmegaConf.merge(cfg_base, OmegaConf.load(f"{CARTELLA}/config_train.yaml"))
cfg.eval = True
cfg.mode = "human"
cfg.human.ckpt = CKPT
cfg.logdir = cfg.logdir_ckpt = USCITA
os.makedirs(USCITA, exist_ok=True)
import hugs.trainer.gs_trainer as gs_trainer
gs_trainer.get_anim_dataset = lambda cfg: None     # l'animazione non serve (e cercherebbe sequenze AMASS)
trainer = GaussianTrainer(cfg)
gs = trainer.human_gs
gs.eval()
for p in [gs._xyz, gs.scaling_multiplier] + [p for m in (gs.triplane, gs.appearance_dec, gs.geometry_dec, gs.deformation_dec)
                                              for p in m.parameters()]:
    p.requires_grad_(False)
ds = get_train_dataset(cfg)
pose = {k: v.cuda() for k, v in torch.load(POSE).items()} if os.path.exists(POSE) else None
if pose is not None:
    assert len(pose["transl"]) == len(ds), (len(pose["transl"]), len(ds))


def disegna(data, go, bp, tr):
    """Render dell'avatar (sfondo nero) e vertici SMPL nella scena."""
    out = gs.forward(global_orient=go, body_pose=bp, betas=data["betas"], transl=tr,
                     smpl_scale=data["smpl_scale"][None], dataset_idx=-1, is_train=False, ext_tfs=None)
    img = render_human_scene(data=data, human_gs_out=out, scene_gs_out=None, bg_color=NERO, render_mode="human")["render"]
    return img


def vertici(data, go, bp, tr):
    smpl = gs.smpl(betas=data["betas"][None], body_pose=bp[None], global_orient=go[None])
    return smpl.vertices[0] * data["smpl_scale"] + tr


def psnr_maschera(img, vera, m):
    mse = (((img - vera) ** 2) * m).sum() / (3 * m.sum()).clamp_min(1)
    return (-10 * torch.log10(mse)).item()


def adatta_colore(img, vera, m):
    """Guadagno e scarto per canale ai minimi quadrati dentro la maschera: vera ~ a * img + b."""
    sel = m[0] > 0.5
    x, y = img[:, sel], vera[:, sel]
    mx, my = x.mean(1, keepdim=True), y.mean(1, keepdim=True)
    a = ((x - mx) * (y - my)).mean(1, keepdim=True) / ((x - mx) ** 2).mean(1, keepdim=True).clamp_min(1e-8)
    return (img * a[:, :, None] + (my - a * mx)[:, :, None]).clamp(0, 1)


def ottimizza(data, go, bp, tr):
    """Posa, orientamento e spostamento sul solo fotogramma, avatar fermo: L1 contro la foto su sfondo nero."""
    go, bp, tr = (t.detach().clone().requires_grad_(True) for t in (go, bp, tr))
    opt = torch.optim.Adam([{"params": [go, bp], "lr": 3e-3}, {"params": [tr], "lr": 1e-3}])
    bersaglio = data["rgb"] * data["mask"][None]
    for _ in range(OTTIMIZZA):
        opt.zero_grad()
        (disegna(data, go, bp, tr) - bersaglio).abs().mean().backward()
        opt.step()
    return go.detach(), bp.detach(), tr.detach()


def sagoma(v, data):
    """Sagoma SMPL proiettata con la telecamera del fotogramma (triangolo per triangolo)."""
    K = data["cam_intrinsics"].cpu().numpy(); V = data["world_view_transform"].cpu().numpy().T
    pc = v.detach().cpu().numpy() @ V[:3, :3].T + V[:3, 3]
    uv = np.stack([K[0, 0] * pc[:, 0] / pc[:, 2] + K[0, 2], K[1, 1] * pc[:, 1] / pc[:, 2] + K[1, 2]], 1)
    s = np.zeros((data["image_height"], data["image_width"]), np.uint8)
    for t in np.round(uv[gs.smpl.faces.astype(np.int64)] * 4).astype(np.int32):
        cv2.fillConvexPoly(s, t, 1, shift=2)
    return s


def bordi(img, sag, msk):
    img = img.copy()
    for m, col in ((msk, (0, 255, 0)), (sag, (255, 0, 0))):
        img[cv2.dilate(m, np.ones((5, 5), np.uint8)) - m > 0] = col
    return img


h = lambda t: (t.detach().clamp(0, 1).permute(1, 2, 0).cpu().numpy() * 255).astype(np.uint8)
scelti = sorted(set(range(0, len(ds), OGNI)) | {k for k, f in enumerate(ds.train_split) if f in FOTOGRAMMI})
righe, valori, colori = [], [], []
for k in scelti:
    data = ds[k]
    f = ds.train_split[k]
    vera, m = data["rgb"], data["mask"][None]
    neu = (data["global_orient"], data["body_pose"], data["transl"])
    if pose is not None:
        hug = (rotation_6d_to_axis_angle(pose["global_orient"][k].reshape(-1, 6)).reshape(3),
               rotation_6d_to_axis_angle(pose["body_pose"][k].reshape(-1, 6)).reshape(69), pose["transl"][k])
    ott = ottimizza(data, *(hug if pose is not None else neu))
    with torch.no_grad():
        a_neu, a_ott = disegna(data, *neu), disegna(data, *ott)
        riga = [f, psnr_maschera(disegna(data, *hug), vera, m) if pose is not None else np.nan,
                psnr_maschera(a_neu, vera, m), psnr_maschera(a_ott, vera, m),
                psnr_maschera(adatta_colore(a_ott, vera, m), vera, m)]
        valori.append(riga)
        sel = m[0] > 0.5
        colori.append(torch.cat([vera[:, sel].mean(1), a_ott[:, sel].mean(1)]).cpu().numpy())
        if f in FOTOGRAMMI and SALVA:       # foto e render con la posa ottimizzata, per confrontare due modelli
            cv2.imwrite(f"{SALVA}/foto_{f:05d}.png", cv2.cvtColor(h(vera), cv2.COLOR_RGB2BGR))
            cv2.imwrite(f"{SALVA}/{NOME}_{f:05d}.png", cv2.cvtColor(h(a_ott), cv2.COLOR_RGB2BGR))
        if f in FOTOGRAMMI:
            sag, msk = sagoma(vertici(data, *ott), data), (data["mask"].cpu().numpy() > 0.5).astype(np.uint8)
            img = np.concatenate([bordi(h(vera), sag, msk), bordi(h(a_ott), sag, msk), h(a_neu)], 1)
            cv2.putText(img, f"{f}: ottimizzata {riga[3]:.1f} dB, NeuMan {riga[2]:.1f} dB", (10, 40),
                        cv2.FONT_HERSHEY_SIMPLEX, 1.0, (255, 255, 0), 2)
            righe.append(img[::2, ::2])
valori, colori = np.array(valori), np.array(colori)
media = lambda c: "media nan" if np.isnan(valori[:, c]).all() else \
    f"media {np.nanmean(valori[:, c]):.2f}, 5-95% {np.nanpercentile(valori[:, c], 5):.1f}-{np.nanpercentile(valori[:, c], 95):.1f}"
d0 = ds[0]
testo = [f"modello {CKPT}: {gs.get_xyz.shape[0]} gaussiane dell'avatar, limite max_n_gaussians {cfg.human.max_n_gaussians}",
         f"immagini di addestramento {d0['image_width']}x{d0['image_height']}, {len(ds)} fotogrammi; misurati {len(scelti)}",
         f"PSNR dentro la maschera, pose di HUGS:            {media(1)}",
         f"PSNR dentro la maschera, pose di NeuMan:          {media(2)}",
         f"PSNR dentro la maschera, posa ottimizzata ({OTTIMIZZA} passi): {media(3)}",
         f"  ... con il colore adattato (guadagno e scarto): {media(4)}",
         f"colore medio nella maschera (RGB): foto {colori[:, :3].mean(0).round(3).tolist()}, "
         f"avatar {colori[:, 3:].mean(0).round(3).tolist()}",
         "fotogramma, hugs, neuman, ottimizzata, colore adattato:"] + \
        [f"  {int(r[0])} " + " ".join(f"{x:.2f}" for x in r[1:]) for r in valori]
open(f"{USCITA}/controllo_addestramento_{NOME}.txt", "w").write("\n".join(testo) + "\n")
print("\n".join(testo[:7]))
cv2.imwrite(f"{USCITA}/controllo_addestramento_{NOME}.jpg", cv2.cvtColor(np.concatenate(righe, 0), cv2.COLOR_RGB2BGR),
            [cv2.IMWRITE_JPEG_QUALITY, 85])
print(f"immagine: {USCITA}/controllo_addestramento_{NOME}.jpg")
