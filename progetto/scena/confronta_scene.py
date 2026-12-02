"""
confronta_scene.py - confronta piu' versioni della stessa scena gsplat di stanza2 sulle stesse viste.

Versioni: export/<SEQ>_scena_gsplat_<nome>.npz per ogni nome in SCENE (per esempio A, A_pulita, A_denso).
  1. PSNR e SSIM sulle viste tenute da parte (le stesse di addestra_scena.py), senza correzione e con il colore
     adattato ai minimi quadrati (guadagno e scarto per canale), disegnate con render() di render_gsplat.py come in
     tutti i nostri script (near_plane 0,2 m);
  2. immagini: foto vera e versioni affiancate per alcune viste tenute da parte (VISTE e le due peggiori della prima
     versione);
  3. giro di telecamere virtuali attorno al tavolo all'altezza degli occhi (le viste possibili del video finale),
     versioni affiancate.
Uscite: output/progetto/scena/<SEQ>_confronto_viste.jpg e <SEQ>_confronto_giro.jpg.

Uso (ambiente cv, dalla cartella ml-hugs):
    SCENE=A,A_pulita,A_denso python -m progetto.scena.confronta_scene
"""
import os

import imageio.v2 as imageio
import numpy as np
import torch
import torch.nn.functional as F

from progetto.comune.render_gsplat import gaussians_from_npz, render

SEQ = "stanza2"
SCENE = os.environ.get("SCENE", "A,A_pulita,A_denso").split(",")
CARTELLA = SCENE[0][0]                              # A o B: la cartella delle telecamere
ESCLUSI = {"A": (1766, 2040), "B": (1909, 2200)}   # come in addestra_scena.py
VISTE = [4, 12]                                     # indici (nella cartella) da mostrare
TAVOLO = np.array([0.2465, 0.645, 0.05])           # centro del tavolo nel riferimento di metro.py (m)
BIANCO = torch.ones(3, device="cuda")
m = f"data/{SEQ}/colmap/metrico"


def rotazione(q):
    w, x, y, z = q
    return np.array([[1 - 2 * (y * y + z * z), 2 * (x * y - z * w), 2 * (x * z + y * w)],
                     [2 * (x * y + z * w), 1 - 2 * (x * x + z * z), 2 * (y * z - x * w)],
                     [2 * (x * z - y * w), 2 * (y * z + x * w), 1 - 2 * (x * x + y * y)]])


def adatta_colore(img, vera):
    """Guadagno e scarto per canale ai minimi quadrati: vera ~ a * img + b."""
    x, y = img.reshape(-1, 3), vera.reshape(-1, 3)
    mx, my = x.mean(0), y.mean(0)
    a = ((x - mx) * (y - my)).mean(0) / ((x - mx) ** 2).mean(0).clamp_min(1e-8)
    return (img * a + (my - a * mx)).clamp(0, 1)


def ssim(a, b):
    """SSIM con finestra gaussiana 11x11 (sigma 1,5), come in addestra_scena.py."""
    g = torch.exp(-((torch.arange(11, device="cuda") - 5.0) ** 2) / (2 * 1.5 ** 2)); g = g / g.sum()
    w = (g[:, None] * g[None, :]).expand(3, 1, 11, 11)
    a, b = a.permute(2, 0, 1)[None], b.permute(2, 0, 1)[None]
    f = lambda x: F.conv2d(x, w, padding=5, groups=3)
    ma, mb = f(a), f(b)
    va, vb, cab = f(a * a) - ma ** 2, f(b * b) - mb ** 2, f(a * b) - ma * mb
    return (((2 * ma * mb + 1e-4) * (2 * cab + 9e-4)) / ((ma ** 2 + mb ** 2 + 1e-4) * (va + vb + 9e-4))).mean().item()


# telecamere della cartella e viste tenute da parte, come in addestra_scena.py
righe = sorted([r for r in [l.split() for l in open(f"{m}/images.txt") if not l.startswith("#")][::2]
                if r[9].startswith(f"{CARTELLA}/")], key=lambda r: r[9])
cam = {r[0]: r for r in [l.split() for l in open(f"{m}/cameras.txt") if not l.startswith("#")]}[righe[0][8]]
L, A = int(cam[2]), int(cam[3])
fx, fy, cx, cy = map(float, cam[4:8])
K = torch.tensor([[fx, 0, cx], [0, fy, cy], [0, 0, 1]], device="cuda")
nomi, viste = [], []
for r in righe:
    V = np.eye(4); V[:3, :3] = rotazione(list(map(float, r[1:5]))); V[:3, 3] = list(map(float, r[5:8]))
    nomi.append(r[9]); viste.append(V)
viste = torch.tensor(np.array(viste), dtype=torch.float32, device="cuda")
esclusi = [i for i, x in enumerate(nomi) if ESCLUSI[CARTELLA][0] <= int(x[2:7]) <= ESCLUSI[CARTELLA][1]]
val = [i for i in range(len(nomi)) if i not in esclusi][4::8]

# 1. PSNR e SSIM, una versione alla volta (in memoria ce n'e' una sola)
risultati, immagini = {}, {i: [] for i in val}
for nome in SCENE:
    G = gaussians_from_npz(np.load(f"export/{SEQ}_scena_gsplat_{nome}.npz"), "scene")
    r = []
    with torch.no_grad():
        for i in val:
            vera = torch.tensor(imageio.imread(f"data/{SEQ}/colmap/raddrizzate/images/{nomi[i]}")[..., :3],
                                device="cuda").float() / 255
            img = render([G], {"viewmat": viste[i], "K": K, "W": L, "H": A}, BIANCO, 3)[0]
            adattata = adatta_colore(img, vera)
            r.append([(-10 * torch.log10(((img - vera) ** 2).mean())).item(), ssim(img, vera),
                      (-10 * torch.log10(((adattata - vera) ** 2).mean())).item(), ssim(adattata, vera)])
            immagini[i].append(adattata[::3, ::3].cpu())
    risultati[nome] = np.array(r)
    print(f"{nome:10s} ({len(G['xyz'])} gaussiane): PSNR {risultati[nome][:, 0].mean():.2f}, SSIM {risultati[nome][:, 1].mean():.3f}; "
          f"colore adattato PSNR {risultati[nome][:, 2].mean():.2f}, SSIM {risultati[nome][:, 3].mean():.3f}; "
          f"vista peggiore {risultati[nome][:, 2].min():.1f}")
    del G; torch.cuda.empty_cache()

# 2. immagini: VISTE e le due peggiori della prima versione (colore adattato)
peggiori = [val[j] for j in np.argsort(risultati[SCENE[0]][:, 2])[:2]]
righe_img = []
for i in VISTE + peggiori:
    vera = torch.tensor(imageio.imread(f"data/{SEQ}/colmap/raddrizzate/images/{nomi[i]}")[..., :3]).float()[::3, ::3] / 255
    righe_img.append(torch.cat([vera] + immagini[i], 1))
    print(f"vista {i} ({nomi[i]}): PSNR con colore adattato " + ", ".join(
        f"{n} {risultati[n][val.index(i), 2]:.1f}" for n in SCENE))
os.makedirs("output/progetto/scena", exist_ok=True)
imageio.imwrite(f"output/progetto/scena/{SEQ}_confronto_viste.jpg", (torch.cat(righe_img, 0) * 255).byte().numpy(), quality=90)


# 3. giro di telecamere virtuali attorno al tavolo (come in pulisci_scena.py)
def guarda(occhio, punto):
    """Matrice mondo -> telecamera (x a destra, y in basso, z in avanti) che guarda punto da occhio, z del mondo in su."""
    z = punto - occhio; z /= np.linalg.norm(z)
    x = np.cross(z, [0, 0, 1.0]); x /= np.linalg.norm(x)
    y = np.cross(z, x)
    V = np.eye(4); V[:3, :3] = np.stack([x, y, z]); V[:3, 3] = -V[:3, :3] @ occhio
    return torch.tensor(V, dtype=torch.float32, device="cuda")


Kv = torch.tensor([[700.0, 0, 480], [0, 700, 270], [0, 0, 1]], device="cuda")
giro = {az: [] for az in range(0, 360, 45)}
for nome in SCENE:
    G = gaussians_from_npz(np.load(f"export/{SEQ}_scena_gsplat_{nome}.npz"), "scene")
    with torch.no_grad():
        for az in giro:
            a = np.radians(az)
            occhio = TAVOLO + [1.6 * np.cos(a), 1.6 * np.sin(a), 0.80]     # 1,6 m dal tavolo, occhi a ~1,6 m da terra
            c = {"viewmat": guarda(occhio, TAVOLO), "K": Kv, "W": 960, "H": 540}
            giro[az].append(render([G], c, BIANCO, 3)[0][::2, ::2].cpu())
    del G; torch.cuda.empty_cache()
imageio.imwrite(f"output/progetto/scena/{SEQ}_confronto_giro.jpg",
                (torch.cat([torch.cat(v, 1) for v in giro.values()], 0) * 255).byte().numpy(), quality=90)
print(f"immagini: output/progetto/scena/{SEQ}_confronto_viste.jpg (vera | {' | '.join(SCENE)}) e "
      f"{SEQ}_confronto_giro.jpg ({' | '.join(SCENE)})")
