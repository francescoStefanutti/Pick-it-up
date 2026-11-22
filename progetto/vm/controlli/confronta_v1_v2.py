"""Confronto delle scene di stanza senza persona: HUGS, gsplat v1 (maschera 8 px), gsplat v2 (20 px + 40 in basso).
1. immagini dai fotogrammi 0, 60, 120: vera | HUGS | v1 | v2;
2. PSNR e SSIM sui 12 fotogrammi di validazione di HUGS, sugli STESSI pixel per tutte e tre: fuori dalla maschera v2
   (che contiene quella v1), cosi' i numeri sono confrontabili."""
import imageio.v2 as imageio
import numpy as np
import torch
import torch.nn.functional as F
from gsplat import rasterization

d = "data/neuman/dataset/stanza"
cam = [l.split() for l in open(f"{d}/sparse/cameras.txt") if not l.startswith("#")][0]
L, A = int(cam[2]), int(cam[3]); fx, fy, cx, cy = map(float, cam[4:8])
K = torch.tensor([[fx, 0, cx], [0, fy, cy], [0, 0, 1]], device="cuda")[None]
viste = {}
for r in [l.split() for l in open(f"{d}/sparse/images.txt") if not l.startswith("#")][::2]:
    qw, qx, qy, qz, tx, ty, tz = map(float, r[1:8])
    R = np.array([[1-2*(qy*qy+qz*qz), 2*(qx*qy-qz*qw), 2*(qx*qz+qy*qw)], [2*(qx*qy+qz*qw), 1-2*(qx*qx+qz*qz), 2*(qy*qz-qx*qw)], [2*(qx*qz-qy*qw), 2*(qy*qz+qx*qw), 1-2*(qx*qx+qy*qy)]])
    V = np.eye(4); V[:3, :3] = R; V[:3, 3] = [tx, ty, tz]; viste[r[9]] = torch.tensor(V, dtype=torch.float32, device="cuda")[None]
scene = {}
for nome, f in [("HUGS", "export/stanza_scena.npz"), ("v1", "export/stanza_scena_gsplat.npz"), ("v2", "export/stanza_scena_gsplat_v2.npz")]:
    g = np.load(f)
    scene[nome] = ({k: torch.tensor(g[f"scene_{k}"], device="cuda") for k in ("xyz", "rotq", "scales", "opacity", "shs")},
                   int(g["scene_sh_degree"]) if g["scene_shs"].shape[1] > 1 else 0)
    print(f"{nome}: {len(g['scene_xyz'])} gaussiane")


def disegna(nome, foto):
    g, sh = scene[nome]
    c, a, _ = rasterization(g["xyz"], g["rotq"], g["scales"].abs(), g["opacity"][:, 0], g["shs"], viste[foto], K, L, A,
                            sh_degree=sh, packed=True)
    return (c[0] + 1 - a[0]).clamp(0, 1)


def ssim(a, b):
    g = torch.exp(-((torch.arange(11, device="cuda") - 5.0) ** 2) / 4.5); g = g / g.sum()
    w = (g[:, None] * g[None, :]).expand(3, 1, 11, 11)
    a, b = a.permute(2, 0, 1)[None], b.permute(2, 0, 1)[None]
    m = lambda x: F.conv2d(x, w, padding=5, groups=3)
    ma, mb = m(a), m(b); va, vb, cab = m(a * a) - ma ** 2, m(b * b) - mb ** 2, m(a * b) - ma * mb
    return (((2 * ma * mb + 1e-4) * (2 * cab + 9e-4)) / ((ma ** 2 + mb ** 2 + 1e-4) * (va + vb + 9e-4))).mean().item()


def maschera_v2(foto):
    p = torch.from_numpy(imageio.imread(f"{d}/segmentations/{foto}") < 128).cuda()[None, None].float()
    p = F.max_pool2d(p, 41, stride=1, padding=20)
    return F.max_pool2d(F.pad(p, (0, 0, 40, 0)), (41, 1), stride=1)[0, 0] > 0


if __name__ == "__main__":
    with torch.no_grad():
        righe = []
        for foto in ["00000.png", "00060.png", "00120.png"]:
            vera = torch.from_numpy(imageio.imread(f"{d}/images/{foto}")[..., :3]).cuda().float() / 255
            righe.append(torch.cat([vera] + [disegna(k, foto) for k in ("HUGS", "v1", "v2")], 1))
        imageio.imwrite("/home/franz17/confronto_v1_v2.png", (torch.cat(righe, 0)[::2, ::2] * 255).byte().cpu().numpy())
        n = len(viste); passo = int(1 / (n // 5) * n); lista = list(range(n))[passo // 2::passo]; val = lista[:len(lista) // 2]
        ris = {k: [] for k in scene}
        for i in val:
            foto = f"{i:05d}.png"
            vera = torch.from_numpy(imageio.imread(f"{d}/images/{foto}")[..., :3]).cuda().float() / 255
            fuori = ~maschera_v2(foto)
            for k in scene:
                img = disegna(k, foto)
                mse = (((img - vera) ** 2).mean(-1) * fuori).sum() / fuori.sum()
                ris[k].append(((-10 * torch.log10(mse)).item(), ssim(img, torch.where(fuori[..., None], vera, img))))
        for k, v in ris.items():
            v = np.array(v)
            print(f"{k}: PSNR {v[:, 0].mean():.2f}, SSIM {v[:, 1].mean():.3f} (fotogrammi {val}, fuori dalla maschera v2)")
