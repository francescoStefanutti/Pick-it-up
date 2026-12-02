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

Sorgente "colmap" (stanza2, riprese senza persone): modello COLMAP in metri di progetto/riferimento/metro.py, una
cartella di immagini alla volta (A = stanza con gli oggetti, B = tavolo vuoto), nessuna maschera, solo punti sparsi.
  - immagini tenute nella memoria del PC e portate sulla GPU una alla volta (406 immagini 1080x1928 = 2,5 GB);
  - ESCLUSI: tratti con l'ombra di chi filma, non usati per addestrare (le telecamere restano nel COLMAP);
  - correzione di colore per immagine (esposizione e bilanciamento del bianco automatici del telefono): l'immagine
    disegnata diventa guadagno_i * immagine + scarto_i, 3 + 3 numeri per immagine imparati con le gaussiane, con una
    piccola penalita' verso (1, 0). Le gaussiane salvate hanno il colore "medio", senza correzione. In valutazione le
    immagini tenute da parte non hanno una correzione imparata: si stima con i minimi quadrati sull'immagine stessa
    (6 numeri, non toccano la geometria) e si stampa il PSNR con e senza.

Uso (ambiente cv, dalla cartella ml-hugs):
    python -m progetto.scena.addestra_scena
    CARTELLA=B python -m progetto.scena.addestra_scena          # tavolo vuoto di stanza2
    VARIANTE=_denso python -m progetto.scena.addestra_scena     # A contro le nuvole (sotto)

Variante "_denso" (stanza2, contro le nuvole davanti alle telecamere; uscita export/<SEQ>_scena_gsplat_A_denso.npz):
  - punti iniziali anche dalle profondita' dense di COLMAP (progetto/colmap/denso.py, una immagine ogni OGNI),
    come per stanza;
  - perdita sulla profondita': dove una vista ha osservato un punto di COLMAP, la profondita' disegnata deve
    coincidere (in disparita', 1/profondita'), con peso PESO_PROFONDITA;
  - scavo dello spazio libero (come pulisci_scena.py) ogni SCAVO_OGNI passi su SCAVO_VISTE viste a caso: via le
    gaussiane molto piu' vicine alla telecamera dei punti che quella vista ha osservato.
    PASSI=1000 python -m progetto.scena.addestra_scena          # prova breve (memoria e tempo)
"""
import math
import os
import random
import time

import imageio.v2 as imageio
import numpy as np
import torch
import torch.nn.functional as F
from gsplat import rasterization
from gsplat.strategy import DefaultStrategy
from gsplat.strategy.ops import remove

SEQ = "stanza2"
SORGENTE = "colmap"             # "neuman": il video principale (modello di NeuMan, persona mascherata, profondita' dense);
                                # "tavolo_vuoto": il video del tavolo vuoto (telecamere da allinea_tavolo.py, niente persona)
                                # "colmap": stanza2, modello COLMAP in metri, cartella CARTELLA, niente persona
CARTELLA = os.environ.get("CARTELLA", "A")     # solo per "colmap": A (stanza con gli oggetti) o B (tavolo vuoto)
VARIANTE = os.environ.get("VARIANTE", "")      # "" come prima; "_denso": profondita' dense, perdita di profondita', scavo
VERSIONE = {"neuman": "_v2", "tavolo_vuoto": "_tavolo_vuoto", "colmap": f"_{CARTELLA}"}[SORGENTE] + VARIANTE   # suffisso di uscita
DENSO = SORGENTE == "colmap" and VARIANTE == "_denso"
PESO_PROFONDITA = 0.1 if DENSO else 0.0        # perdita sulla disparita' dei punti di COLMAP
MAX_GAUSSIANE = int(os.environ.get("MAX_GAUSSIANE", 0))   # 0 = nessun tetto; oltre, la densificazione si ferma
SCAVO_OGNI, SCAVO_VISTE = 1000, 40             # scavo dello spazio libero: ogni quanti passi, su quante viste a caso
SCAVO_CELLA, SCAVO_RAPPORTO, SCAVO_MIN, SCAVO_FRAZIONE = 16, 0.7, 3, 0.5   # come in pulisci_scena.py
PASSI = int(os.environ.get("PASSI", 30_000))
ESCLUSI = {"A": (1766, 2040), "B": (1909, 2200)}   # "colmap": fotogrammi (indice nel video) con l'ombra di chi filma
CORREZIONE_COLORE = SORGENTE == "colmap"       # guadagno e scarto per canale per ogni immagine
PENALITA_COLORE = 0.01                         # quanto si tiene la correzione vicina a (1, 0)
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
if SORGENTE == "colmap":                                      # stanza2: modello in metri, una cartella, foto raddrizzate
    m = f"data/{SEQ}/colmap/metrico"
    righe = [l.split() for l in open(f"{m}/images.txt") if not l.startswith("#")][::2]
    righe = sorted([r for r in righe if r[9].startswith(f"{CARTELLA}/")], key=lambda r: r[9])
    cam = {r[0]: r for r in [l.split() for l in open(f"{m}/cameras.txt") if not l.startswith("#")]}[righe[0][8]]
    L, A = int(cam[2]), int(cam[3])                           # una telecamera per cartella
    fx, fy, cx, cy = map(float, cam[4:8])
    K = torch.tensor([[fx, 0, cx], [0, fy, cy], [0, 0, 1]], device=dev)
    nomi, viste, ids = [], [], []
    for r in righe:
        ids.append(int(r[0]))
        qw, qx, qy, qz, tx, ty, tz = map(float, r[1:8])
        R = np.array([[1 - 2 * (qy * qy + qz * qz), 2 * (qx * qy - qz * qw), 2 * (qx * qz + qy * qw)],
                      [2 * (qx * qy + qz * qw), 1 - 2 * (qx * qx + qz * qz), 2 * (qy * qz - qx * qw)],
                      [2 * (qx * qz - qy * qw), 2 * (qy * qz + qx * qw), 1 - 2 * (qx * qx + qy * qy)]])
        V = np.eye(4); V[:3, :3] = R; V[:3, 3] = [tx, ty, tz]
        nomi.append(r[9]); viste.append(V)
    viste = torch.tensor(np.array(viste), dtype=torch.float32, device=dev)
    n = len(nomi)
    cartella_img = f"data/{SEQ}/colmap/raddrizzate/images"
    foto = torch.stack([torch.from_numpy(imageio.imread(f"{cartella_img}/{x}")[..., :3]) for x in nomi]).pin_memory()  # sul PC
    persona = torch.zeros(1, 1, dtype=torch.bool).expand(n, A, L)   # nessuna persona (vista senza memoria in piu')
    esclusi = [i for i, x in enumerate(nomi) if ESCLUSI[CARTELLA][0] <= int(x[2:7]) <= ESCLUSI[CARTELLA][1]]
    val = [i for i in range(n) if i not in esclusi][4::8]     # un'immagine ogni 8 (tra le non escluse) per la valutazione
    print(f"esclusi per l'ombra: {len(esclusi)} fotogrammi ({nomi[esclusi[0]]} - {nomi[esclusi[-1]]})")
elif SORGENTE == "tavolo_vuoto":                                # telecamere gia' nel sistema della scena, foto raddrizzate
    t = np.load(f"export/{SEQ}_tavolo_vuoto_camere.npz")
    nomi = list(t["nomi"])
    viste = torch.tensor(t["viste"], dtype=torch.float32, device=dev)
    K = torch.tensor(t["K"], dtype=torch.float32, device=dev)
    L, A = int(t["larghezza"]), int(t["altezza"])
    n = len(nomi)
    foto = torch.stack([torch.from_numpy(imageio.imread(f"{d}_congiunto/raddrizzate/images/{x}")[..., :3]) for x in nomi]).to(dev)
    persona = torch.zeros(foto.shape[:3], dtype=torch.bool, device=dev)   # nessuna persona da mascherare
    val = list(range(4, n, 8))                                 # un'immagine ogni 8 per la valutazione
else:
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
esclusi = esclusi if SORGENTE == "colmap" else []
addestramento = [i for i in range(n) if not (TIENI_VALIDAZIONE and i in val) and i not in esclusi]
print(f"{n} fotogrammi {L}x{A}; addestramento {len(addestramento)}, validazione {val}")

# ---------- 2. punti iniziali (solo se non si riparte da un checkpoint) ----------
if SORGENTE == "colmap":                                      # punti sparsi del modello in metri (A e B insieme)
    tutti = [l.split() for l in open(f"{m}/points3D.txt") if not l.startswith("#")]
    p = tutti if ckpt is None else []
    xyz = [np.array([[float(v) for v in r[1:4]] for r in p]).reshape(-1, 3)]
    rgb = [np.array([[float(v) for v in r[4:7]] for r in p]).reshape(-1, 3) / 255]
    if DENSO:                                                 # per ogni vista, i punti sparsi che ha osservato
        punti_sparsi = torch.tensor(np.array([[float(v) for v in r[1:4]] for r in tutti]), dtype=torch.float32, device=dev)
        osservati = {}
        for k, r in enumerate(tutti):
            for im in r[8::2]:                                # traccia: (IMAGE_ID, POINT2D_IDX) ...
                osservati.setdefault(int(im), []).append(k)
        osservati = [torch.tensor(osservati.get(ids[i], []), dtype=torch.long, device=dev) for i in range(n)]
elif SORGENTE == "tavolo_vuoto":                                # punti sparsi del modello congiunto, gia' nella scena
    p = t["punti"] if ckpt is None else []
    xyz, rgb = [np.asarray(p).reshape(-1, 3)], [t["colori"] if ckpt is None else np.zeros((0, 3))]
else:
    p = [l.split() for l in open(f"{d}/sparse/points3D.txt") if not l.startswith("#")] if ckpt is None else []
    xyz = [np.array([[float(v) for v in r[1:4]] for r in p])]
    rgb = [np.array([[float(v) for v in r[4:7]] for r in p]) / 255]


def leggi_profondita(nome):
    """Mappa di profondita' geometrica di COLMAP (formato: 'larghezza&altezza&canali&' poi float32 per colonne)."""
    cartella = f"data/{SEQ}/colmap/denso/stereo/depth_maps" if SORGENTE == "colmap" else f"{d}/depth_maps"
    if not os.path.exists(f"{cartella}/{nome}.geometric.bin"):
        return None                                                        # mappa mancante: si salta
    with open(f"{cartella}/{nome}.geometric.bin", "rb") as f:
        intest = b""
        while intest.count(b"&") < 3:
            intest += f.read(1)
        w, h, c = map(int, intest.decode().split("&")[:3])
        return np.fromfile(f, np.float32).reshape((w, h, c), order="F").transpose(1, 0, 2).squeeze()


for i in range(0, n, OGNI) if ckpt is None and (SORGENTE == "neuman" or DENSO) else []:   # profondita' dense
    z = leggi_profondita(nomi[i])
    if z is None:
        continue
    s = z.shape[1] / L                                                     # mappe ridotte (denso.py): 560 / 1080
    libera = ~persona[i].cpu().numpy() if SORGENTE == "neuman" else True  # stanza2: nessuna persona da escludere
    v, u = np.nonzero((z > 0) & libera)
    scelti = np.random.choice(len(v), min(PUNTI_PER_FOTO, len(v)), replace=False)
    v, u = v[scelti], u[scelti]
    zz = z[v, u]
    cam_pt = np.stack([((u + 0.5) / s - 0.5 - cx) / fx * zz, ((v + 0.5) / s - 0.5 - cy) / fy * zz, zz], 1)   # nella telecamera
    Vi = viste[i].cpu().numpy()
    xyz.append((cam_pt - Vi[:3, 3]) @ Vi[:3, :3])                         # telecamera -> mondo: R^T (p - t)
    vv, uu = np.minimum((v / s).astype(int), A - 1), np.minimum((u / s).astype(int), L - 1)
    rgb.append(foto[i, vv, uu].cpu().numpy() / 255)

# ---------- 3. gaussiane iniziali (o quelle del checkpoint) ----------
if ckpt is None:
    xyz = torch.tensor(np.concatenate(xyz), dtype=torch.float32, device=dev)
    rgb = torch.tensor(np.concatenate(rgb), dtype=torch.float32, device=dev)
    print(f"punti iniziali: {len(p)} sparsi + {len(xyz) - len(p)} dalle profondita' dense")
    dist = []
    for blocco in torch.split(xyz, 128):                                 # 3 vicini piu' vicini, a blocchi (128 x N distanze)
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
# correzione di colore per immagine: guadagno (1 all'inizio) e scarto (0) per canale; fuori da params, che la strategia
# di gsplat tratta come gaussiane (li clona e li pota)
colore = torch.nn.ParameterDict({"guadagno": torch.nn.Parameter(torch.ones(n, 3, device=dev)),
                                 "scarto": torch.nn.Parameter(torch.zeros(n, 3, device=dev))})
ottimizzatore_colore = torch.optim.Adam(colore.parameters(), lr=2.5e-3)
inizio = 0
if ckpt is not None:                                                      # si riparte: ottimizzatori, calo, strategia
    if "colore" in ckpt:
        colore.load_state_dict(ckpt["colore"]); ottimizzatore_colore.load_state_dict(ckpt["ottimizzatore_colore"])
    for k, o in ottimizzatori.items():
        o.load_state_dict(ckpt["ottimizzatori"][k])
    calo_centri.load_state_dict(ckpt["calo_centri"])
    stato = ckpt["stato"]
    random.setstate(ckpt["random"])
    inizio = ckpt["passo"]
    print(f"ripartenza dal checkpoint {ckpt_salvati[-1]}: passo {inizio}, {len(params['means'])} gaussiane")
    del ckpt


def disegna(i, grado, profondita=False):
    """Rendering del fotogramma i con lo sfondo bianco composto a mano (gsplat con packed=True non accetta backgrounds).
    Con profondita=True anche la profondita' attesa (somma pesata delle z delle gaussiane, divisa per alfa)."""
    colori, alfa, info = rasterization(
        params["means"], params["quats"], torch.exp(params["scales"]), torch.sigmoid(params["opacities"]),
        torch.cat([params["sh0"], params["shN"]], 1), viste[i:i + 1], K[None], L, A, sh_degree=grado, packed=True,
        render_mode="RGB+ED" if profondita else "RGB")
    prof = colori[0, ..., 3] if profondita else None
    return colori[0, ..., :3] + (1 - alfa[0]) * BIANCO, info, prof


@torch.no_grad()
def scava(scelte):
    """Scavo dello spazio libero (come pulisci_scena.py) sulle viste scelte: vero per le gaussiane da togliere."""
    X = params["means"]
    nc, nr = (L + SCAVO_CELLA - 1) // SCAVO_CELLA, (A + SCAVO_CELLA - 1) // SCAVO_CELLA
    violazioni = torch.zeros(len(X), dtype=torch.int32, device=dev)
    provate = torch.zeros_like(violazioni)
    for j in scelte:
        R, t = viste[j, :3, :3], viste[j, :3, 3]
        q = punti_sparsi[osservati[j]] @ R.T + t                 # punti osservati da questa vista
        u = (fx * q[:, 0] / q[:, 2] + cx).long() // SCAVO_CELLA
        v = (fy * q[:, 1] / q[:, 2] + cy).long() // SCAVO_CELLA
        ok = (q[:, 2] > 0) & (u >= 0) & (u < nc) & (v >= 0) & (v < nr)
        griglia = torch.full((nr * nc,), float("inf"), device=dev)
        griglia.scatter_reduce_(0, (v * nc + u)[ok], q[ok, 2], reduce="amin")   # profondita' minima per cella
        q = X @ R.T + t
        u, v = fx * q[:, 0] / q[:, 2] + cx, fy * q[:, 1] / q[:, 2] + cy
        dentro = (q[:, 2] > 0.05) & (u >= 0) & (u < L) & (v >= 0) & (v < A)
        dd = griglia[(v.long().clamp(0, A - 1) // SCAVO_CELLA) * nc + u.long().clamp(0, L - 1) // SCAVO_CELLA]
        dentro = dentro & torch.isfinite(dd)
        provate += dentro.int()
        violazioni += (dentro & (q[:, 2] < SCAVO_RAPPORTO * dd)).int()
    return (violazioni >= SCAVO_MIN) & (violazioni.float() >= SCAVO_FRAZIONE * provate.float())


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
orologio = time.time()
for passo in range(inizio, PASSI):
    i = random.choice(addestramento)
    vera = foto[i].to(dev, non_blocking=True).float() / 255             # la foto va sulla GPU solo adesso
    img, info, prof = disegna(i, min(passo // 1000, SH_MAX), profondita=DENSO)
    strategia.step_pre_backward(params, ottimizzatori, stato, passo, info)
    if CORREZIONE_COLORE:                                                 # luce e tinta di questa immagine
        img = img * colore["guadagno"][i] + colore["scarto"][i]
    fuori = ~persona[i].to(dev)
    l1 = ((img - vera).abs().mean(-1) * fuori).sum() / fuori.sum()
    vera_senza_persona = torch.where(fuori[..., None], vera, img.detach())     # dove c'e' la persona niente gradiente
    perdita = 0.8 * l1 + 0.2 * (1 - ssim(img, vera_senza_persona))
    if DENSO and len(osservati[i]):                                       # profondita' dei punti osservati da questa vista
        q = punti_sparsi[osservati[i]] @ viste[i, :3, :3].T + viste[i, :3, 3]
        u, v = fx * q[:, 0] / q[:, 2] + cx, fy * q[:, 1] / q[:, 2] + cy
        ok = (q[:, 2] > 0.1) & (u >= 0) & (u < L) & (v >= 0) & (v < A)
        disegnata = prof[v[ok].long(), u[ok].long()].clamp_min(0.05)
        perdita = perdita + PESO_PROFONDITA * (1 / disegnata - 1 / q[ok, 2]).abs().mean()   # in disparita' (1/m)
    if CORREZIONE_COLORE:                                                 # niente deriva: vicino a guadagno 1, scarto 0
        perdita = perdita + PENALITA_COLORE * (((colore["guadagno"][i] - 1) ** 2).sum() + (colore["scarto"][i] ** 2).sum())
    perdita.backward()
    for o in ottimizzatori.values():
        o.step(); o.zero_grad(set_to_none=True)
    if CORREZIONE_COLORE:
        ottimizzatore_colore.step(); ottimizzatore_colore.zero_grad(set_to_none=True)
    calo_centri.step()
    strategia.step_post_backward(params, ottimizzatori, stato, passo, info, packed=True)
    if MAX_GAUSSIANE and len(params["means"]) > MAX_GAUSSIANE and strategia.refine_stop_iter > passo:
        strategia.refine_stop_iter = passo                                # tetto: niente piu' densificazione (memoria)
        print(f"passo {passo}: {len(params['means'])} gaussiane, oltre il tetto di {MAX_GAUSSIANE}: densificazione ferma")
    if DENSO and passo > 0 and passo % SCAVO_OGNI == 0 and passo < PASSI - 500:   # via le nuvole davanti alle telecamere
        via = scava(random.sample(addestramento, min(SCAVO_VISTE, len(addestramento))))
        remove(params, ottimizzatori, stato, via)
        print(f"passo {passo}: scavo dello spazio libero, tolte {via.sum().item()} gaussiane")
    if passo % 1000 == 0 or passo == PASSI - 1:
        print(f"passo {passo}: perdita {perdita.item():.4f}, gaussiane {len(params['means'])}, "
              f"memoria {torch.cuda.max_memory_allocated() / 2 ** 30:.1f} GB, {time.time() - orologio:.0f} s")
    if (passo + 1) % CKPT_OGNI == 0 and passo + 1 < PASSI:               # tutto lo stato, per ripartire da qui
        torch.save({"passo": passo + 1, "params": {k: v.detach() for k, v in params.items()},
                    "ottimizzatori": {k: o.state_dict() for k, o in ottimizzatori.items()},
                    "colore": colore.state_dict(), "ottimizzatore_colore": ottimizzatore_colore.state_dict(),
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
    if CORREZIONE_COLORE:                                                 # la correzione imparata, per i controlli
        g = colore["guadagno"].cpu().numpy()
        np.savez(f"export/{SEQ}_correzione_colore{VERSIONE}.npz", nomi=np.array(nomi), guadagno=g,
                 scarto=colore["scarto"].cpu().numpy())
        print(f"correzione di colore imparata: guadagno R G B da {g.min(0).round(2)} a {g.max(0).round(2)}")
print(f"salvato export/{SEQ}_scena_gsplat{VERSIONE}.npz ({len(params['means'])} gaussiane)")

# ---------- 6. valutazione fuori dalla persona, con la scena di HUGS per confronto se c'e' ----------
g_hugs = None
if SORGENTE == "neuman" and os.path.exists(f"export/{SEQ}_scena.npz"):
    hugs = np.load(f"export/{SEQ}_scena.npz")
    g_hugs = {k: torch.tensor(hugs[f"scene_{k}"], device=dev) for k in ("xyz", "scales", "rotq", "opacity", "shs")}


def psnr_ssim(img, vera, fuori):
    mse = (((img - vera) ** 2).mean(-1) * fuori).sum() / fuori.sum()
    return (-10 * torch.log10(mse)).item(), ssim(img, torch.where(fuori[..., None], vera, img)).item()


def adatta_colore(img, vera):
    """Guadagno e scarto per canale ai minimi quadrati: vera ~ a * img + b (per le immagini tenute da parte)."""
    x, y = img.reshape(-1, 3), vera.reshape(-1, 3)
    mx, my = x.mean(0), y.mean(0)
    a = ((x - mx) * (y - my)).mean(0) / ((x - mx) ** 2).mean(0).clamp_min(1e-8)
    return (img * a + (my - a * mx)).clamp(0, 1)


risultati = {"gsplat": [], "hugs": [], "gsplat, colore adattato": []}
os.makedirs("output/progetto/scena", exist_ok=True)
with torch.no_grad():
    for i in val:
        vera, fuori = foto[i].to(dev).float() / 255, ~persona[i].to(dev)
        img = disegna(i, SH_MAX)[0].clamp(0, 1)
        risultati["gsplat"].append(psnr_ssim(img, vera, fuori))
        if CORREZIONE_COLORE:
            img = adatta_colore(img, vera)
            risultati["gsplat, colore adattato"].append(psnr_ssim(img, vera, fuori))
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
