"""
addestra_scena.py - la scena di una sequenza (stanza, tavolo, oggetti) come gaussiane, addestrata con gsplat.

Perche': la scena di HUGS e' addestrata insieme alla persona e senza i fotogrammi esclusi (74-84 in stanza, i primi
piani del tavolo). Qui si addestra solo la scena, con TUTTI i fotogrammi, sullo stesso modello COLMAP di NeuMan che
legge HUGS: le telecamere sono le stesse, quindi le gaussiane stanno nello stesso sistema di riferimento della
persona di HUGS e dei nostri export.

Passi:
1. telecamere (PINHOLE), immagini raddrizzate e maschere della persona di NeuMan (data/neuman/dataset/<SEQ>);
2. punti iniziali: i punti sparsi di COLMAP piu' punti presi dalle profondita' dense di COLMAP (persona esclusa);
3. gaussiane iniziali: centro = punto, colore = colore del punto, scala = distanza media dai 3 punti piu' vicini;
4. addestramento: a ogni passo una foto a caso, rendering con gsplat, perdita 0,8 L1 + 0,2 (1 - SSIM) solo fuori
   dalla persona (maschera allargata di MARGINE_PX e allungata in basso di MARGINE_SOTTO_PX, per scarpe e ombra);
   densificazione e potatura con la DefaultStrategy di gsplat;
   checkpoint con tutto lo stato ogni CKPT_OGNI passi: se nella cartella ce n'e' uno, lo script riparte da li';
5. uscita: export/<SEQ>_scena_gsplat<VERSIONE>.npz con i campi scene_* di <SEQ>_scena.npz (valori gia' attivati), salvata
   prima della valutazione;
6. valutazione sui fotogrammi di validazione di HUGS (PSNR e SSIM fuori dalla persona), anche per la scena di
   HUGS (export/<SEQ>_scena.npz, solo colore base) per confronto, se c'e'.

Uso (ambiente cv, dalla cartella ml-hugs):
    python -m progetto.scena.addestra_scena
"""
import math
import os
import random

import imageio.v2 as imageio
import numpy as np
import torch
import torch.nn.functional as F
from gsplat import rasterization
from gsplat.strategy import DefaultStrategy

SEQ = "stanza"
VERSIONE = "_v2"               # suffisso di uscita, immagini e checkpoint ("" = prima versione, maschera di 8 px)
PASSI = 30_000
SH_MAX = 3                      # grado massimo delle armoniche sferiche (un grado in piu' ogni 1000 passi)
MARGINE_PX = 20                 # di quanto si allarga la maschera della persona, per non imparare i suoi bordi
MARGINE_SOTTO_PX = 40           # di quanto si allunga ancora verso il basso: scarpe e ombra sul pavimento
OGNI = 4                        # punti dalle profondita' dense: un fotogramma ogni OGNI
PUNTI_PER_FOTO = 20_000         # ... e al massimo tanti punti per fotogramma
TIENI_VALIDAZIONE = True        # True: i fotogrammi di validazione di HUGS non si usano per addestrare
BIANCO = 1.0                    # sfondo, come in HUGS
CKPT_OGNI = 5_000               # checkpoint con tutto lo stato ogni tanti passi; se ce n'e' uno si riparte da li'
d = f"data/neuman/dataset/{SEQ}"
cartella_ckpt = f"output/progetto/scena/ckpt_{SEQ}{VERSIONE}"
os.makedirs(cartella_ckpt, exist_ok=True)
ckpt_salvati = sorted(f for f in os.listdir(cartella_ckpt) if f.endswith(".pt"))
ckpt = torch.load(f"{cartella_ckpt}/{ckpt_salvati[-1]}", map_location="cuda") if ckpt_salvati else None
dev = "cuda"
torch.manual_seed(0); random.seed(0); np.random.seed(0)

# ---------- 1. telecamere, immagini, maschere ----------
cam = [l.split() for l in open(f"{d}/sparse/cameras.txt") if not l.startswith("#")][0]
L, A = int(cam[2]), int(cam[3])
fx, fy, cx, cy = map(float, cam[4:8])
K = torch.tensor([[fx, 0, cx], [0, fy, cy], [0, 0, 1]], device=dev)

nomi, viste = [], []                                          # viste: matrici mondo -> telecamera 4x4
righe = [l.split() for l in open(f"{d}/sparse/images.txt") if not l.startswith("#")][::2]
for r in sorted(righe, key=lambda r: r[9]):
    qw, qx, qy, qz, tx, ty, tz = map(float, r[1:8])
    R = np.array([[1 - 2 * (qy * qy + qz * qz), 2 * (qx * qy - qz * qw), 2 * (qx * qz + qy * qw)],
                  [2 * (qx * qy + qz * qw), 1 - 2 * (qx * qx + qz * qz), 2 * (qy * qz - qx * qw)],
                  [2 * (qx * qz - qy * qw), 2 * (qy * qz + qx * qw), 1 - 2 * (qx * qx + qy * qy)]])
    V = np.eye(4); V[:3, :3] = R; V[:3, 3] = [tx, ty, tz]
    nomi.append(r[9]); viste.append(V)
viste = torch.tensor(np.array(viste), dtype=torch.float32, device=dev)
n = len(nomi)

foto = torch.stack([torch.from_numpy(imageio.imread(f"{d}/images/{x}")[..., :3]) for x in nomi]).to(dev)  # uint8
persona = torch.stack([torch.from_numpy(imageio.imread(f"{d}/segmentations/{x}") < 128) for x in nomi]).to(dev)
persona = F.max_pool2d(persona[:, None].float(), 2 * MARGINE_PX + 1, stride=1, padding=MARGINE_PX)    # in ogni direzione
persona = F.max_pool2d(F.pad(persona, (0, 0, MARGINE_SOTTO_PX, 0)), (MARGINE_SOTTO_PX + 1, 1), stride=1)[:, 0] > 0
# la seconda riga: ogni pixel diventa persona se lo e' uno dei MARGINE_SOTTO_PX pixel sopra di lui -> maschera allungata in basso

# fotogrammi di validazione di HUGS: la stessa formula di get_data_splits (hugs/datasets/neuman.py), prima meta'
passo_val = int(1 / (n // 5) * n)
lista_val = list(range(n))[passo_val // 2::passo_val]
val = lista_val[:len(lista_val) // 2]
addestramento = [i for i in range(n) if not (TIENI_VALIDAZIONE and i in val)]
print(f"{n} fotogrammi {L}x{A}; addestramento {len(addestramento)}, validazione {val}")

# ---------- 2. punti iniziali (solo se non si riparte da un checkpoint) ----------
p = [l.split() for l in open(f"{d}/sparse/points3D.txt") if not l.startswith("#")] if ckpt is None else []
xyz = [np.array([[float(v) for v in r[1:4]] for r in p])]
rgb = [np.array([[float(v) for v in r[4:7]] for r in p]) / 255]


def leggi_profondita(nome):
    """Mappa di profondita' geometrica di COLMAP (formato: 'larghezza&altezza&canali&' poi float32 per colonne)."""
    with open(f"{d}/depth_maps/{nome}.geometric.bin", "rb") as f:
        intest = b""
        while intest.count(b"&") < 3:
            intest += f.read(1)
        w, h, c = map(int, intest.decode().split("&")[:3])
        return np.fromfile(f, np.float32).reshape((w, h, c), order="F").transpose(1, 0, 2).squeeze()


for i in range(0, n, OGNI) if ckpt is None else []:
    z = leggi_profondita(nomi[i])
    v, u = np.nonzero((z > 0) & ~persona[i].cpu().numpy())
    scelti = np.random.choice(len(v), min(PUNTI_PER_FOTO, len(v)), replace=False)
    v, u = v[scelti], u[scelti]
    zz = z[v, u]
    cam_pt = np.stack([(u - cx) / fx * zz, (v - cy) / fy * zz, zz], 1)     # punti nel sistema della telecamera
    Vi = viste[i].cpu().numpy()
    xyz.append((cam_pt - Vi[:3, 3]) @ Vi[:3, :3])                         # telecamera -> mondo: R^T (p - t)
    rgb.append(foto[i, v, u].cpu().numpy() / 255)

# ---------- 3. gaussiane iniziali (o quelle del checkpoint) ----------
if ckpt is None:
    xyz = torch.tensor(np.concatenate(xyz), dtype=torch.float32, device=dev)
    rgb = torch.tensor(np.concatenate(rgb), dtype=torch.float32, device=dev)
    print(f"punti iniziali: {len(p)} sparsi + {len(xyz) - len(p)} dalle profondita' dense")
    dist = []
    for blocco in torch.split(xyz, 512):                                 # 3 vicini piu' vicini, a blocchi (~1,3 GB)
        dd = torch.cdist(blocco, xyz)
        dist.append(dd.topk(4, largest=False).values[:, 1:].mean(1))     # il primo e' il punto stesso
    dist = torch.cat(dist).clamp_min(1e-4)
    C0 = 0.28209479177387814                                              # armonica sferica di grado 0
    iniziali = {
        "means": xyz,
        "scales": torch.log(dist)[:, None].repeat(1, 3),
        "quats": torch.tensor([1.0, 0, 0, 0], device=dev).repeat(len(xyz), 1),
        "opacities": torch.logit(torch.full((len(xyz),), 0.1, device=dev)),
        "sh0": ((rgb - 0.5) / C0)[:, None],
        "shN": torch.zeros(len(xyz), (SH_MAX + 1) ** 2 - 1, 3, device=dev),
    }
else:
    iniziali = ckpt["params"]
params = torch.nn.ParameterDict({k: torch.nn.Parameter(v) for k, v in iniziali.items()})
centri = torch.linalg.inv(viste)[:, :3, 3]
estensione = 1.1 * (centri - centri.mean(0)).norm(dim=1).max().item()    # grandezza della scena, come in gsplat
vel = {"means": 1.6e-4 * estensione, "scales": 5e-3, "quats": 1e-3, "opacities": 5e-2, "sh0": 2.5e-3, "shN": 2.5e-3 / 20}
ottimizzatori = {k: torch.optim.Adam([params[k]], lr=vel[k], eps=1e-15) for k in params}
calo_centri = torch.optim.lr_scheduler.ExponentialLR(ottimizzatori["means"], gamma=0.01 ** (1 / PASSI))
strategia = DefaultStrategy()
stato = strategia.initialize_state(scene_scale=estensione)
strategia.check_sanity(params, ottimizzatori)
inizio = 0
if ckpt is not None:                                                      # si riparte: ottimizzatori, calo, strategia
    for k, o in ottimizzatori.items():
        o.load_state_dict(ckpt["ottimizzatori"][k])
    calo_centri.load_state_dict(ckpt["calo_centri"])
    stato = ckpt["stato"]
    random.setstate(ckpt["random"])
    inizio = ckpt["passo"]
    print(f"ripartenza dal checkpoint {ckpt_salvati[-1]}: passo {inizio}, {len(params['means'])} gaussiane")
    del ckpt


def disegna(i, grado):
    """Rendering del fotogramma i con lo sfondo bianco composto a mano (gsplat con packed=True non accetta backgrounds)."""
    colori, alfa, info = rasterization(
        params["means"], params["quats"], torch.exp(params["scales"]), torch.sigmoid(params["opacities"]),
        torch.cat([params["sh0"], params["shN"]], 1), viste[i:i + 1], K[None], L, A, sh_degree=grado, packed=True)
    return colori[0] + (1 - alfa[0]) * BIANCO, info


def ssim(a, b):
    """SSIM con finestra gaussiana 11x11 (sigma 1,5), immagini (H, W, 3) in [0, 1]."""
    g = torch.exp(-((torch.arange(11, device=dev) - 5.0) ** 2) / (2 * 1.5 ** 2)); g = g / g.sum()
    w = (g[:, None] * g[None, :]).expand(3, 1, 11, 11)
    a, b = a.permute(2, 0, 1)[None], b.permute(2, 0, 1)[None]
    m = lambda x: F.conv2d(x, w, padding=5, groups=3)
    ma, mb = m(a), m(b)
    va, vb, cab = m(a * a) - ma ** 2, m(b * b) - mb ** 2, m(a * b) - ma * mb
    return (((2 * ma * mb + 1e-4) * (2 * cab + 9e-4)) / ((ma ** 2 + mb ** 2 + 1e-4) * (va + vb + 9e-4))).mean()


# ---------- 4. addestramento ----------
for passo in range(inizio, PASSI):
    i = random.choice(addestramento)
    vera = foto[i].float() / 255
    img, info = disegna(i, min(passo // 1000, SH_MAX))
    strategia.step_pre_backward(params, ottimizzatori, stato, passo, info)
    fuori = ~persona[i]
    l1 = ((img - vera).abs().mean(-1) * fuori).sum() / fuori.sum()
    vera_senza_persona = torch.where(fuori[..., None], vera, img.detach())     # dove c'e' la persona niente gradiente
    perdita = 0.8 * l1 + 0.2 * (1 - ssim(img, vera_senza_persona))
    perdita.backward()
    for o in ottimizzatori.values():
        o.step(); o.zero_grad(set_to_none=True)
    calo_centri.step()
    strategia.step_post_backward(params, ottimizzatori, stato, passo, info, packed=True)
    if passo % 1000 == 0 or passo == PASSI - 1:
        print(f"passo {passo}: perdita {perdita.item():.4f}, gaussiane {len(params['means'])}, "
              f"memoria {torch.cuda.max_memory_allocated() / 2 ** 30:.1f} GB")
    if (passo + 1) % CKPT_OGNI == 0 and passo + 1 < PASSI:               # tutto lo stato, per ripartire da qui
        torch.save({"passo": passo + 1, "params": {k: v.detach() for k, v in params.items()},
                    "ottimizzatori": {k: o.state_dict() for k, o in ottimizzatori.items()},
                    "calo_centri": calo_centri.state_dict(), "stato": stato, "random": random.getstate()},
                   f"{cartella_ckpt}/passo_{passo + 1:06d}.pt")
        print(f"checkpoint salvato: passo {passo + 1}")

# ---------- 5. uscita con i campi di <SEQ>_scena.npz (prima della valutazione, cosi' non si perde) ----------
with torch.no_grad():
    np.savez(f"export/{SEQ}_scena_gsplat{VERSIONE}.npz",
             scene_xyz=params["means"].cpu().numpy(),
             scene_scales=torch.exp(params["scales"]).cpu().numpy(),
             scene_rotq=F.normalize(params["quats"], dim=-1).cpu().numpy(),             # wxyz, come gsplat e Inria
             scene_opacity=torch.sigmoid(params["opacities"])[:, None].cpu().numpy(),
             scene_shs=torch.cat([params["sh0"], params["shN"]], 1).cpu().numpy(),
             scene_sh_degree=np.array(SH_MAX))
print(f"salvato export/{SEQ}_scena_gsplat{VERSIONE}.npz ({len(params['means'])} gaussiane)")

# ---------- 6. valutazione fuori dalla persona, con la scena di HUGS per confronto se c'e' ----------
g_hugs = None
if os.path.exists(f"export/{SEQ}_scena.npz"):
    hugs = np.load(f"export/{SEQ}_scena.npz")
    g_hugs = {k: torch.tensor(hugs[f"scene_{k}"], device=dev) for k in ("xyz", "scales", "rotq", "opacity", "shs")}


def psnr_ssim(img, vera, fuori):
    mse = (((img - vera) ** 2).mean(-1) * fuori).sum() / fuori.sum()
    return (-10 * torch.log10(mse)).item(), ssim(img, torch.where(fuori[..., None], vera, img)).item()


risultati = {"gsplat": [], "hugs": []}
os.makedirs("output/progetto/scena", exist_ok=True)
with torch.no_grad():
    for i in val:
        vera, fuori = foto[i].float() / 255, ~persona[i]
        img = disegna(i, SH_MAX)[0].clamp(0, 1)
        risultati["gsplat"].append(psnr_ssim(img, vera, fuori))
        fila = [vera, img]
        if g_hugs is not None:
            c, a, _ = rasterization(g_hugs["xyz"], g_hugs["rotq"], g_hugs["scales"].abs(), g_hugs["opacity"][:, 0],
                                    g_hugs["shs"], viste[i:i + 1], K[None], L, A, sh_degree=0, packed=True)
            img_h = (c[0] + (1 - a[0]) * BIANCO).clamp(0, 1)
            risultati["hugs"].append(psnr_ssim(img_h, vera, fuori))
            fila = [vera, img_h, img]
        if i in val[:2]:
            imageio.imwrite(f"output/progetto/scena/{SEQ}_{i:05d}_vera_hugs_gsplat{VERSIONE}.png",
                            (torch.cat(fila, 1) * 255).byte().cpu().numpy())
for k, v in risultati.items():
    if v:
        v = np.array(v)
        print(f"scena {k}: PSNR {v[:, 0].mean():.2f}, SSIM {v[:, 1].mean():.3f} (fotogrammi {val}, persona esclusa)")
print("immagini di confronto (vera | HUGS | gsplat) in output/progetto/scena/")
