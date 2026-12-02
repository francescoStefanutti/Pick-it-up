"""
pulisci_scena.py - toglie le "nuvole" (floaters) da una scena gsplat di stanza2 con lo scavo dello spazio libero.

Le nuvole: gaussiane piccole e spesso opache a 10-90 cm davanti alle telecamere (soprattutto davanti alla lavagna,
scura e lucida), che l'addestramento usa per riprodurre una sola vista. Contare le viste che le inquadrano non basta
(sono inquadrate da molte). Criterio usato: lo spazio libero visto da COLMAP. Se una telecamera ha osservato un punto
sparso a distanza D in una direzione, lo spazio davanti a quel punto e' vuoto:
  1. per ogni vista di addestramento, griglia di celle CELLA x CELLA pixel con la profondita' minima dei punti sparsi
     che quella vista osserva (tracce di COLMAP);
  2. una gaussiana che cade in una cella con un punto osservato e sta a meno di RAPPORTO volte la sua profondita'
     viola lo spazio libero in quella vista;
  3. via le gaussiane che lo violano in almeno MIN_VIOLAZIONI viste e in almeno FRAZIONE delle viste in cui si puo'
     provare (cella con un punto).
Controlli: PSNR sulle viste tenute da parte prima e dopo (con il colore adattato ai minimi quadrati, come in
addestra_scena.py), gaussiane tolte sul tavolo e sugli oggetti, immagini prima/dopo di due viste e di un giro di
telecamere virtuali attorno al tavolo all'altezza degli occhi (le viste del video finale).
Uscita: export/<SEQ>_scena_gsplat_<CARTELLA>_pulita.npz, con gli stessi campi.

Uso (ambiente cv, dalla cartella ml-hugs), dopo addestra_scena.py:
    python -m progetto.scena.pulisci_scena
    CARTELLA=B python -m progetto.scena.pulisci_scena
"""
import os

import imageio.v2 as imageio
import numpy as np
import torch

from progetto.comune.render_gsplat import gaussians_from_npz, render

SEQ = "stanza2"
CARTELLA = os.environ.get("CARTELLA", "A")
CELLA = 16                  # pixel per lato delle celle della griglia di profondita'
RAPPORTO = 0.7              # davanti al punto osservato: piu' vicina di RAPPORTO volte la sua profondita'
MIN_VIOLAZIONI, FRAZIONE = 3, 0.5
ESCLUSI = {"A": (1766, 2040), "B": (1909, 2200)}   # come in addestra_scena.py
VISTE_IMMAGINI = [4, 12]                           # indici (nella cartella) delle viste prima/dopo
TAVOLO = np.array([0.2465, 0.645, 0.05])           # centro del tavolo nel riferimento di metro.py (m)
BIANCO = torch.ones(3, device="cuda")
m = f"data/{SEQ}/colmap/metrico"


def rotazione(q):
    w, x, y, z = q
    return np.array([[1 - 2 * (y * y + z * z), 2 * (x * y - z * w), 2 * (x * z + y * w)],
                     [2 * (x * y + z * w), 1 - 2 * (x * x + z * z), 2 * (y * z - x * w)],
                     [2 * (x * z - y * w), 2 * (y * z + x * w), 1 - 2 * (x * x + y * y)]])


# ---------- telecamere della cartella, divisione come in addestra_scena.py ----------
righe = sorted([r for r in [l.split() for l in open(f"{m}/images.txt") if not l.startswith("#")][::2]
                if r[9].startswith(f"{CARTELLA}/")], key=lambda r: r[9])
cam = {r[0]: r for r in [l.split() for l in open(f"{m}/cameras.txt") if not l.startswith("#")]}[righe[0][8]]
L, A = int(cam[2]), int(cam[3])
fx, fy, cx, cy = map(float, cam[4:8])
K = torch.tensor([[fx, 0, cx], [0, fy, cy], [0, 0, 1]], device="cuda")
nomi, viste, ids = [], [], []
for r in righe:
    V = np.eye(4); V[:3, :3] = rotazione(list(map(float, r[1:5]))); V[:3, 3] = list(map(float, r[5:8]))
    nomi.append(r[9]); viste.append(V); ids.append(int(r[0]))
viste = torch.tensor(np.array(viste), dtype=torch.float32, device="cuda")
esclusi = [i for i, x in enumerate(nomi) if ESCLUSI[CARTELLA][0] <= int(x[2:7]) <= ESCLUSI[CARTELLA][1]]
val = [i for i in range(len(nomi)) if i not in esclusi][4::8]
addestramento = [i for i in range(len(nomi)) if i not in val and i not in esclusi]
telecamera = lambda i: {"viewmat": viste[i], "K": K, "W": L, "H": A}

# ---------- punti sparsi e viste che li osservano ----------
punti, osservati = [], {}
for l in open(f"{m}/points3D.txt"):
    if l.startswith("#"):
        continue
    r = l.split()
    for im in r[8::2]:                                     # traccia: (IMAGE_ID, POINT2D_IDX) ...
        osservati.setdefault(int(im), []).append(len(punti))
    punti.append([float(v) for v in r[1:4]])
punti = torch.tensor(np.array(punti), dtype=torch.float32, device="cuda")

# ---------- scavo dello spazio libero ----------
g = np.load(f"export/{SEQ}_scena_gsplat_{CARTELLA}.npz")
G = gaussians_from_npz(g, "scene")
X = G["xyz"]
nc, nr = (L + CELLA - 1) // CELLA, (A + CELLA - 1) // CELLA
violazioni = torch.zeros(len(X), dtype=torch.int32, device="cuda")
provate = torch.zeros_like(violazioni)
for i in addestramento:
    R, t = viste[i, :3, :3], viste[i, :3, 3]
    q = punti[osservati[ids[i]]] @ R.T + t                  # punti osservati da questa vista, nel suo sistema
    u = (fx * q[:, 0] / q[:, 2] + cx).long() // CELLA
    v = (fy * q[:, 1] / q[:, 2] + cy).long() // CELLA
    ok = (q[:, 2] > 0) & (u >= 0) & (u < nc) & (v >= 0) & (v < nr)
    griglia = torch.full((nr * nc,), float("inf"), device="cuda")
    griglia.scatter_reduce_(0, (v * nc + u)[ok], q[ok, 2], reduce="amin")     # profondita' minima per cella
    for b in torch.split(torch.arange(len(X), device="cuda"), 1_000_000):
        q = X[b] @ R.T + t
        u, v = fx * q[:, 0] / q[:, 2] + cx, fy * q[:, 1] / q[:, 2] + cy
        dentro = (q[:, 2] > 0.05) & (u >= 0) & (u < L) & (v >= 0) & (v < A)
        d = griglia[(v.long().clamp(0, A - 1) // CELLA) * nc + u.long().clamp(0, L - 1) // CELLA]
        dentro = dentro & torch.isfinite(d)
        provate[b] += dentro.int()
        violazioni[b] += (dentro & (q[:, 2] < RAPPORTO * d)).int()
via = (violazioni >= MIN_VIOLAZIONI) & (violazioni.float() >= FRAZIONE * provate.float())
sul_tavolo = ((X[:, 0] > -0.03) & (X[:, 0] < 0.52) & (X[:, 1] > -0.03) & (X[:, 1] < 1.32)
              & (X[:, 2] > -0.03) & (X[:, 2] < 0.30))
print(f"{CARTELLA}: {len(X)} gaussiane; tolte {via.sum().item()} ({via.float().mean().item():.1%}), "
      f"di cui sul tavolo o sugli oggetti {(via & sul_tavolo).sum().item()} su {sul_tavolo.sum().item()}")
pulita = {k: (v[~via] if torch.is_tensor(v) else v) for k, v in G.items()}
tieni = (~via).cpu().numpy()
np.savez(f"export/{SEQ}_scena_gsplat_{CARTELLA}_pulita.npz",
         **{k: g[k][tieni] if g[k].ndim > 0 and len(g[k]) == len(tieni) else g[k] for k in g.files})


# ---------- PSNR sulle viste tenute da parte, prima e dopo ----------
def adatta_colore(img, vera):
    """Guadagno e scarto per canale ai minimi quadrati, come in addestra_scena.py."""
    x, y = img.reshape(-1, 3), vera.reshape(-1, 3)
    mx, my = x.mean(0), y.mean(0)
    a = ((x - mx) * (y - my)).mean(0) / ((x - mx) ** 2).mean(0).clamp_min(1e-8)
    return (img * a + (my - a * mx)).clamp(0, 1)


psnr = {"prima": [], "dopo": []}
coppie = []
with torch.no_grad():
    for i in val:
        vera = torch.tensor(imageio.imread(f"data/{SEQ}/colmap/raddrizzate/images/{nomi[i]}")[..., :3],
                            device="cuda").float() / 255
        immagini = []
        for nome, gauss in [("prima", G), ("dopo", pulita)]:
            img = adatta_colore(render([gauss], telecamera(i), BIANCO, 3)[0], vera)
            psnr[nome].append((-10 * torch.log10(((img - vera) ** 2).mean())).item())
            immagini.append(img)
        if i in VISTE_IMMAGINI:
            coppie.append(torch.cat([vera] + immagini, 1)[::2, ::2])
prima, dopo = np.array(psnr["prima"]), np.array(psnr["dopo"])
print(f"PSNR sulle {len(val)} viste tenute da parte (colore adattato): prima {prima.mean():.2f}, dopo {dopo.mean():.2f}; "
      f"vista per vista da {np.min(dopo - prima):+.2f} a {np.max(dopo - prima):+.2f} dB")
for j in np.argsort(dopo - prima)[:3]:
    print(f"   peggiorata: {nomi[val[j]]} {prima[j]:.1f} -> {dopo[j]:.1f}")
os.makedirs("output/progetto/scena", exist_ok=True)
imageio.imwrite(f"output/progetto/scena/{SEQ}_pulizia_{CARTELLA}_viste.jpg",
                (torch.cat(coppie, 0) * 255).byte().cpu().numpy(), quality=90)


# ---------- giro di telecamere virtuali attorno al tavolo (viste del video finale) ----------
def guarda(occhio, punto):
    """Matrice mondo -> telecamera (x a destra, y in basso, z in avanti) che guarda punto da occhio, z del mondo in su."""
    z = punto - occhio; z /= np.linalg.norm(z)
    x = np.cross(z, [0, 0, 1.0]); x /= np.linalg.norm(x)
    y = np.cross(z, x)
    V = np.eye(4); V[:3, :3] = np.stack([x, y, z]); V[:3, 3] = -V[:3, :3] @ occhio
    return torch.tensor(V, dtype=torch.float32, device="cuda")


Kv = torch.tensor([[700.0, 0, 480], [0, 700, 270], [0, 0, 1]], device="cuda")
giro = []
with torch.no_grad():
    for az in range(0, 360, 45):
        a = np.radians(az)
        occhio = TAVOLO + [1.6 * np.cos(a), 1.6 * np.sin(a), 0.80]          # 1,6 m dal tavolo, occhi a ~1,6 m da terra
        c = {"viewmat": guarda(occhio, TAVOLO), "K": Kv, "W": 960, "H": 540}
        giro.append(torch.cat([render([G], c, BIANCO, 3)[0], render([pulita], c, BIANCO, 3)[0]], 1)[::2, ::2])
imageio.imwrite(f"output/progetto/scena/{SEQ}_pulizia_{CARTELLA}_giro.jpg",
                (torch.cat(giro, 0) * 255).byte().cpu().numpy(), quality=90)
print(f"salvati export/{SEQ}_scena_gsplat_{CARTELLA}_pulita.npz e output/progetto/scena/{SEQ}_pulizia_{CARTELLA}_*.jpg "
      f"(viste: vera | prima | dopo; giro: prima | dopo)")
