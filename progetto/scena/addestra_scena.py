"""
addestra_scena.py - la scena di stanza2 (stanza, tavolo, oggetti) come gaussiane, addestrata con gsplat.

Le riprese A (stanza con gli oggetti) e B (tavolo vuoto) non hanno persone: si addestra una cartella di immagini alla
volta sul modello COLMAP in metri di progetto/riferimento/metro.py, quindi le gaussiane stanno gia' nel riferimento
del tavolo (metri, z in su).

Passi:
1. telecamere (PINHOLE) e immagini raddrizzate della cartella CARTELLA (A o B); le immagini restano nella memoria del
   PC e vanno sulla GPU una alla volta (406 immagini 1080x1928 = 2,5 GB); ESCLUSI: tratti con l'ombra di chi filma,
   non usati per addestrare (le telecamere restano nel COLMAP); un'immagine ogni 8 tenuta da parte per la valutazione;
2. punti iniziali: i punti sparsi di COLMAP (con VARIANTE=_denso anche punti dalle profondita' dense);
3. gaussiane iniziali: centro = punto, colore = colore del punto, scala = distanza media dai 3 punti piu' vicini;
4. addestramento: a ogni passo una foto a caso, rendering con gsplat, perdita 0,8 L1 + 0,2 (1 - SSIM);
   densificazione e potatura con la DefaultStrategy di gsplat;
   correzione di colore per immagine (esposizione e bilanciamento del bianco automatici del telefono): l'immagine
   disegnata diventa guadagno_i * immagine + scarto_i, 3 + 3 numeri per immagine imparati con le gaussiane, con una
   piccola penalita' verso (1, 0). Le gaussiane salvate hanno il colore "medio", senza correzione;
   checkpoint con tutto lo stato ogni CKPT_OGNI passi: se nella cartella ce n'e' uno, lo script riparte da li';
5. uscita: export/<SEQ>_scena_gsplat<VERSIONE>.npz con i campi scene_* (valori gia' attivati), salvata prima della
   valutazione;
6. valutazione (PSNR e SSIM) sulle immagini tenute da parte. Non hanno una correzione di colore imparata: si stima con
   i minimi quadrati sull'immagine stessa (6 numeri, non toccano la geometria) e si stampa il PSNR con e senza.

Variante "_denso" (contro le nuvole davanti alle telecamere; uscita export/<SEQ>_scena_gsplat_A_denso.npz):
  - punti iniziali anche dalle profondita' dense di COLMAP (progetto/colmap/denso.py, una immagine ogni OGNI);
  - perdita sulla profondita': dove una vista ha osservato un punto di COLMAP, la profondita' disegnata deve
    coincidere (in disparita', 1/profondita'), con peso PESO_PROFONDITA;
  - scavo dello spazio libero ogni SCAVO_OGNI passi su SCAVO_VISTE viste a caso: se una telecamera ha osservato un
    punto di COLMAP a distanza D, lo spazio davanti a quel punto e' vuoto; via le gaussiane molto piu' vicine alla
    telecamera dei punti che quella vista ha osservato (le "nuvole" davanti alla lavagna).

Uso (ambiente cv, dalla cartella ml-hugs; sulla VM con gli script di progetto/vm/):
    VARIANTE=_denso python -m progetto.scena.addestra_scena               # A, la scena usata dalla catena
    CARTELLA=B VARIANTE=_denso python -m progetto.scena.addestra_scena    # B, il tavolo vuoto
    PASSI=1000 python -m progetto.scena.addestra_scena                    # prova breve (memoria e tempo)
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

# ---------- costanti ----------
# quale scena e quale variante (si scelgono da terminale) 
SEQ = "stanza2"
CARTELLA = os.environ.get("CARTELLA", "A")     # legge da terminale su che cartella fare addestramento. se non si scrive niente parte A. A (stanza con gli oggetti) o B (tavolo vuoto)
VARIANTE = os.environ.get("VARIANTE", "")      # "": solo punti sparsi; "_denso": profondita' dense, perdita di profondita', scavo
VERSIONE = f"_{CARTELLA}{VARIANTE}"            # suffisso del file in uscita
DENSO = VARIANTE == "_denso"                   # definisco variabile DENSO, true se ho lanciato _denso
# addestramento
PASSI = int(os.environ.get("PASSI", 30_000))       # Quanti passi di addestramento: 30.000 di default.
MAX_GAUSSIANE = int(os.environ.get("MAX_GAUSSIANE", 0))   # 0 = nessun tetto; oltre, la densificazione si ferma
SH_MAX = 3                      # grado massimo delle armoniche sferiche (un grado in piu' ogni 1000 passi)
BIANCO = 1.0                    # colore dello sfondo, bianco
ESCLUSI = {"A": (1766, 2040), "B": (1909, 2200)}   # Per ogni cartella, un intervallo di fotogrammi da non usare per addestrare (quelli con l'ombra di chi filma)
PENALITA_COLORE = 0.01                         # Quanto si "frena" la correzione del colore per immagine
# variante densa: punti iniziali dalle profondita' di COLMAP denso
OGNI = 4                        # Per i punti iniziali densi: si prende una foto ogni 4
PUNTI_PER_FOTO = 20_000         # e al massimo 20.000 punti per fotogramma
# variante densa: perdita sulla profondita' 
PESO_PROFONDITA = 0.1 if DENSO else 0.0        # Quanto pesa la perdita sulla profondità rispetto a quella sul colore (attiva solo con denso)
# variante densa: scavo dello spazio libero 
SCAVO_OGNI, SCAVO_VISTE = 1000, 40             # scavo dello spazio libero: ogni quanti passi, su quante viste a caso
SCAVO_CELLA, SCAVO_RAPPORTO, SCAVO_MIN, SCAVO_FRAZIONE = 16, 0.7, 3, 0.5   # l'immagine si divide in celle 16x16 pixel, una gaussiana "viola" lo spazio libero se sta a meno del 70% della distanza del punto che la telecamera ha visto in quella cella, e si toglie se viola in almeno 3 viste e in almeno metà di quelle in cui è stata controllata.
# checkpoint 
CKPT_OGNI = 5_000               # checkpoint con tutto lo stato ogni tanti passi; se ce n'e' uno si riparte da li'
cartella_ckpt = f"output/progetto/scena/ckpt_{SEQ}{VERSIONE}"           # La cartella dei checkpoint, diversa per ogni versione
os.makedirs(cartella_ckpt, exist_ok=True)                               # makedirs la crea se non esiste;
ckpt_salvati = sorted(f for f in os.listdir(cartella_ckpt) if f.endswith(".pt"))    # elenca i file .pt nella cartella, in ordine di nome
ckpt = torch.load(f"{cartella_ckpt}/{ckpt_salvati[-1]}", map_location="cuda") if ckpt_salvati else None     # se c'è almeno un checkpoint, carica l'ultimo ([-1]) direttamente sulla GPU
# calcolo 
dev = "cuda"                    # tutti i calcoli sulla GPU
torch.manual_seed(0); random.seed(0); np.random.seed(0) # semi: fissano i generatori di numeri casuali (di PyTorch, di Python e di NumPy)


# ---------- 1. telecamere e immagini ----------
# Prima di addestrare, lo script deve sapere da dove è stata scattata ogni foto e cosa si vede in ogni foto. 
# Legge quindi da COLMAP in metri le telecamere della cartella scelta (A o B) e carica le foto raddrizzate. 
m = f"data/{SEQ}/colmap/metrico"                  # m è la cartella del modello COLMAP in metri prodotto da metro.py
righe = [l.split() for l in open(f"{m}/images.txt") if not l.startswith("#")][::2]          # legge le righe saltando commenti e tiene una riga ogni due (solo numero, quaternione, traslazione, telecamera, nome)
righe = sorted([r for r in righe if r[9].startswith(f"{CARTELLA}/")], key=lambda r: r[9])   # Il modello contiene le foto di A e B insieme, ma l'addestramento è di una cartella sola. quindi teniamo solo quelle che iniziano per A o B, poi le ordiniamo per nome (cioè per tempo nel video)
cam = {r[0]: r for r in [l.split() for l in open(f"{m}/cameras.txt") if not l.startswith("#")]}[righe[0][8]]    # legge cameras.txt e costruisce un dizionario: numero della telecamera → la sua riga spezzata; [righe[0][8]] prende subito, da quel dizionario, la telecamera della prima foto della cartella (r[8] è il numero della telecamera nella testa). basta la prima perchè poi hanno tutte stesso obiettivo
L, A = int(cam[2]), int(cam[3])                   # larghezza e altezza delle foto
fx, fy, cx, cy = map(float, cam[4:8])             # larghezza e altezza delle foto
K = torch.tensor([[fx, 0, cx], [0, fy, cy], [0, 0, 1]], device=dev)  # la matrice della telecamera come tensore PyTorch sulla GPU
nomi, viste, ids = [], [], []       # Tre liste vuote da riempire: il nome della foto, la sua posa (come matrice),  il numero che COLMAP le ha dato
for r in righe:                     
    ids.append(int(r[0]))
    qw, qx, qy, qz, tx, ty, tz = map(float, r[1:8])   # legge i 4 numeri del quaternione e i 3 della traslazione, e trasforma il quaternione in matrice di rotazione R.
    R = np.array([[1 - 2 * (qy * qy + qz * qz), 2 * (qx * qy - qz * qw), 2 * (qx * qz + qy * qw)],
                  [2 * (qx * qy + qz * qw), 1 - 2 * (qx * qx + qz * qz), 2 * (qy * qz - qx * qw)],
                  [2 * (qx * qz - qy * qw), 2 * (qy * qz + qx * qw), 1 - 2 * (qx * qx + qy * qy)]])
    V = np.eye(4); V[:3, :3] = R; V[:3, 3] = [tx, ty, tz]  # Costruisce la matrice di vista 4 × 4
    nomi.append(r[9]); viste.append(V)
viste = torch.tensor(np.array(viste), dtype=torch.float32, device=dev)      # Trasforma la lista di matrici in un unico tensore sulla GPU, di forma (n, 4, 4): una matrice per foto.
n = len(nomi)                 # numero di foto della cartella

# dividiamo le foto in tre gruppi: quelle da escludere (con l'ombra di chi filma), quelle da tenere da parte per la valutazione, e quelle per l'addestramento.
cartella_img = f"data/{SEQ}/colmap/raddrizzate/images"          # Carica tutte le foto raddrizzate della cartella
foto = torch.stack([torch.from_numpy(imageio.imread(f"{cartella_img}/{x}")[..., :3]) for x in nomi]).pin_memory()  # sul PC
# imageio.imread(...) legge un'immagine come array di pixel;
# [..., :3] tiene solo i canali R, G, B (se ci fosse un quarto canale di trasparenza, lo toglie);
# torch.from_numpy la trasforma in tensore;
# torch.stack le impila tutte: foto ha forma (n, altezza, larghezza, 3), con i pixel come interi da 0 a 255.
esclusi = [i for i, x in enumerate(nomi) if ESCLUSI[CARTELLA][0] <= int(x[2:7]) <= ESCLUSI[CARTELLA][1]]        # escludo le foto con ombre di persona
val = [i for i in range(n) if i not in esclusi][4::8]         # un'immagine ogni 8 (tra le non escluse) per la valutazione
print(f"esclusi per l'ombra: {len(esclusi)} fotogrammi ({nomi[esclusi[0]]} - {nomi[esclusi[-1]]})")   # Stampa quante foto sono escluse, e il nome della prima e dell'ultima, per controllare che l'intervallo sia giusto.
addestramento = [i for i in range(n) if i not in val and i not in esclusi]      # tutte le altre foto, cioè né tenute da parte né escluse.
print(f"{n} fotogrammi {L}x{A}; addestramento {len(addestramento)}, validazione {val}") #Stampa il riepilogo:

# ---------- 2. punti iniziali (solo se non si riparte da un checkpoint) ----------
# le gaussiane devono partire da un punto 3D con un colore, e questo blocco raccoglie quei punti da due fonti:
# i punti sparsi di COLMAP, solo dove c'erano punti caratteristici;
# i punti dalle profondità dense di denso.py, (se abbiamo fatto partire con DENSO)
tutti = [l.split() for l in open(f"{m}/points3D.txt") if not l.startswith("#")]   # Legge points3D.txt del modello in metri e spezza ogni riga (sono i punti A  e B insieme)
p = tutti if ckpt is None else []       # p sono i punti da usare come partenza (tutti se non abbiamo checkpoint)
xyz = [np.array([[float(v) for v in r[1:4]] for r in p]).reshape(-1, 3)]        # le coordinate dei punti di partenza. lista a cui dopo aggiungerò i punti ricavati da denzo
rgb = [np.array([[float(v) for v in r[4:7]] for r in p]).reshape(-1, 3) / 255]  # il colore
if DENSO:                                                     # per ogni vista, i punti sparsi che ha osservato
    punti_sparsi = torch.tensor(np.array([[float(v) for v in r[1:4]] for r in tutti]), dtype=torch.float32, device=dev)   # Le coordinate di tutti i punti sparsi, sulla GPU. A differenza di xyz, questa variabile serve anche quando si riparte da un checkpoint:
    osservati = {}                                            # Costruisce, per ogni foto, l'elenco dei punti che quella foto ha visto. saarà un dizionario: numero della foto → posizioni dei punti che ha visto.
    for k, r in enumerate(tutti):                             # k è la posizione del punto nella lista tutti
        for im in r[8::2]:                                    # prendo solo i numeri delle foto, saltando i numeri dei punti 2D
            osservati.setdefault(int(im), []).append(k)       # prende la lista della foto im e, se non esiste ancora, la crea vuota; .append(k) ci aggiunge il punto
    osservati = [torch.tensor(osservati.get(ids[i], []), dtype=torch.long, device=dev) for i in range(n)]   # Lo trasforma in una lista nell'ordine delle foto della cartella


# Legge una mappa di profondità prodotta da denso.py
def leggi_profondita(nome):
    cartella = f"data/{SEQ}/colmap/denso/stereo/depth_maps"
    if not os.path.exists(f"{cartella}/{nome}.geometric.bin"):
        return None                                                    # Se per quella foto la mappa non c'è, restituisce None, e il ciclo la salterà.
    with open(f"{cartella}/{nome}.geometric.bin", "rb") as f:
        intest = b""
        # Lo script legge il file un byte alla volta (f.read(1)) finché non ha visto tre &, poi spezza il testo e ricava i tre numeri.
        while intest.count(b"&") < 3:
            intest += f.read(1)
        w, h, c = map(int, intest.decode().split("&")[:3])
        return np.fromfile(f, np.float32).reshape((w, h, c), order="F").transpose(1, 0, 2).squeeze() # è un'immagine z[riga, colonna] con la profondità in metri per ogni pixel, 0 dove il filtro l'ha scartata.


for i in range(0, n, OGNI) if ckpt is None and DENSO else []:   # Scorre una foto ogni 4 , ma solo se si parte da zero e con la variante densa
    z = leggi_profondita(nomi[i])   # Legge la mappa della foto
    if z is None:
        continue                    # se manca, passa alla foto successiva
    s = z.shape[1] / L              # le mappe sono ridotte (denso.py): 560 / 1080
    v, u = np.nonzero(z > 0)        # dà righe (v) e colonne (u) dei pixel con una profondità valida
    scelti = np.random.choice(len(v), min(PUNTI_PER_FOTO, len(v)), replace=False)    # tra questi se ne scelgono a caso al massimo 20.000
    v, u = v[scelti], u[scelti]
    zz = z[v, u]                    # profondità dei pixel scelti
    cam_pt = np.stack([((u + 0.5) / s - 0.5 - cx) / fx * zz, ((v + 0.5) / s - 0.5 - cy) / fy * zz, zz], 1)   # ogni pixel con la sua profondità diventa un punto 3D nel sys camera
    Vi = viste[i].cpu().numpy()
    xyz.append((cam_pt - Vi[:3, 3]) @ Vi[:3, :3])               # dal sistema della telecamera si passa al mondo e metto il risultato nella lista xyz
    vv, uu = np.minimum((v / s).astype(int), A - 1), np.minimum((u / s).astype(int), L - 1)     # l colore di ogni punto, preso dalla foto vera: si riporta il pixel della mappa ridotta alla foto intera (diviso s, arrotondato all'intero) e, con np.minimum, si evita di uscire dall'immagine sull'ultima riga o colonna. Poi si legge il colore e lo si porta tra 0 e 1.
    rgb.append(foto[i, vv, uu].cpu().numpy() / 255)

# ---------- 3. gaussiane iniziali (o quelle del checkpoint) ----------
# ora che ci sono i punti, ogni punto diventa una gaussiana: centro nel punto, colore del punto, piccola, sferica e poco opaca. Poi si prepara tutto quello che serve per addestrarle
if ckpt is None:            # se si parte da zero dobbiamo ttrasformare punti in gaussiame
    xyz = torch.tensor(np.concatenate(xyz), dtype=torch.float32, device=dev)        # mettiamo le liste di pezzi in una tabella e la portiamo su gpu
    rgb = torch.tensor(np.concatenate(rgb), dtype=torch.float32, device=dev)        # idem
    print(f"punti iniziali: {len(p)} sparsi + {len(xyz) - len(p)} dalle profondita' dense")     # dice quanti punti vengono da ciascuna fonte (sparsi o densi)
    dist = []                                               # Ogni gaussiana deve partire grande quanto la distanza dai suoi vicini:
    for blocco in torch.split(xyz, 128):                    # Per ogni punto si calcola la distanza media dai 3 vicini piu' vicini, a blocchi (128 x N distanze)
        dd = torch.cdist(blocco, xyz)                       # calcola le distanze tra i punti del blocco e tutti i punti.
        dist.append(dd.topk(4, largest=False).values[:, 1:].mean(1))     # prende le 4 distanze più piccole di ogni riga. Sono 4 e non 3 perché la più piccola è sempre il punto con se stesso. faccio la media
    dist = torch.cat(dist).clamp_min(1e-4)
    C0 = 0.28209479177387814                                              # armonica sferica di grado 0
    # dizionario con i sei parametri iniziali di ogni gaussiana, una riga per gaussiana:
    iniziali = {
        "means": xyz,
        "scales": torch.log(dist)[:, None].repeat(1, 3),    # la scala è proprio òa distanza media dai vicini calcolata (è una sfera)
        "quats": torch.tensor([1.0, 0, 0, 0], device=dev).repeat(len(xyz), 1),      # nessuna rotazione
        "opacities": torch.logit(torch.full((len(xyz),), 0.1, device=dev)),         # poca opacità
        "sh0": ((rgb - 0.5) / C0)[:, None],                                         # colore del funto in formato armoniche
        "shN": torch.zeros(len(xyz), (SH_MAX + 1) ** 2 - 1, 3, device=dev),         # niente variazione di colore con direzione
    }
else:                       
    iniziali = ckpt["params"]       #Se si riparte da un checkpoint, i parametri iniziali sono quelli salvati: le gaussiane come erano a quel passo.
#Trasforma ogni tabella in un parametro di PyTorch, cioè una cosa da ottimizzare: PyTorch ne calcolerà il gradiente. params è il "modello" della scena.
params = torch.nn.ParameterDict({k: torch.nn.Parameter(v) for k, v in iniziali.items()})

centri = torch.linalg.inv(viste)[:, :3, 3]          # sono le posizioni del telefono in tutte le foto.
estensione = 1.1 * (centri - centri.mean(0)).norm(dim=1).max().item()    # la distanza massima di una telecamera dal centro del percorso, più il 10%: una misura di "quanto è grande la scena", in metri.
vel = {"means": 1.6e-4 * estensione, "scales": 5e-3, "quats": 1e-3, "opacities": 5e-2, "sh0": 2.5e-3, "shN": 2.5e-3 / 20}         #Ogni tipo di parametro ha la sua velocità di apprendimento (learning rate), cioè di quanto Adam lo sposta a ogni passo
ottimizzatori = {k: torch.optim.Adam([params[k]], lr=vel[k], eps=1e-15) for k in params}        # C'è un Adam per ogni parametro
calo_centri = torch.optim.lr_scheduler.ExponentialLR(ottimizzatori["means"], gamma=0.01 ** (1 / PASSI))     # La velocità dei centri cala durante l'addestramento. All'inizio le gaussiane si spostano molto per trovare il posto giusto; alla fine si fanno solo piccoli ritocchi, e la scena si stabilizza.
strategia = DefaultStrategy()       # DefaultStrategy è la densificazione di 3DGS
stato = strategia.initialize_state(scene_scale=estensione)     # è la sua memoria: accumula, passo dopo passo, i gradienti di ogni gaussiana per decidere chi clonare. scene scale dice quanto è grande la scena      
strategia.check_sanity(params, ottimizzatori)       # controlla che params e ottimizzatori abbiano i nomi che la strategia si aspetta
# correzione di colore per immagine: guadagno (1 all'inizio) e scarto (0) per canale; fuori da params, che la strategia di gsplat tratta come gaussiane (li clona e li pota)
colore = torch.nn.ParameterDict({"guadagno": torch.nn.Parameter(torch.ones(n, 3, device=dev)), "scarto": torch.nn.Parameter(torch.zeros(n, 3, device=dev))})
ottimizzatore_colore = torch.optim.Adam(colore.parameters(), lr=2.5e-3)

# ripartenza da checpoint se è presente
inizio = 0      # è il passo da cui parte il ciclo di addestramento: 0, oppure quello del checkpoint.
if ckpt is not None:                # si riparte: ottimizzatori, calo, strategia
    if "colore" in ckpt:
        colore.load_state_dict(ckpt["colore"]); ottimizzatore_colore.load_state_dict(ckpt["ottimizzatore_colore"])
    for k, o in ottimizzatori.items():
        o.load_state_dict(ckpt["ottimizzatori"][k])
    calo_centri.load_state_dict(ckpt["calo_centri"])
    stato = ckpt["stato"]
    random.setstate(ckpt["random"])
    inizio = ckpt["passo"]
    print(f"ripartenza dal checkpoint {ckpt_salvati[-1]}: passo {inizio}, {len(params['means'])} gaussiane")
    del ckpt        # cancella il checkpoint dalla memoria (del



#  il render con gsplat da una telecamera, cioè "che immagine producono le gaussiane da qui"
def disegna(i, grado, profondita=False):        # Riceve tre cose: quale foto (i, cioè da quale telecamera disegnare), fino a che grado usare le armoniche sferiche (cresce durante l'addestramento), e se calcolare anche la profondità.
    # passiamo guassiane, colori, le telecamere, gradi delle armoniche, packed true (modo di organizzare i calcoli che usa meno memoria), render mode che aggiugne un quarto canale (profondità attesa come media prodondità gaussiane)
    # restuituisce l'immagine (colori), alfa (quanto è coperta ogni gaussiana), e informazioni sul render
    colori, alfa, info = rasterization(
        params["means"], params["quats"], torch.exp(params["scales"]), torch.sigmoid(params["opacities"]),
        torch.cat([params["sh0"], params["shN"]], 1), viste[i:i + 1], K[None], L, A, sh_degree=grado, packed=True,
        render_mode="RGB+ED" if profondita else "RGB")
    prof = colori[0, ..., 3] if profondita else None        # prof è il quarto canale, la profondità, se richiesta.
    return colori[0, ..., :3] + (1 - alfa[0]) * BIANCO, info, prof  # dove le gaussiane non coprono del tutto il pixel (alfa < 1), la parte mancante si riempie di bianco

# Lo scavo dello spazio libero
# Se una telecamera ha visto un punto di un oggetto a 3 m in una certa direzione, lo spazio, in mezzoin quella direzione deve essere vuoto. se trovo gaussiane in quello spazio le toglo
@torch.no_grad()        # dice a PyTorch di non preparare i gradienti: qui non si impara niente,
def scava(scelte):
    X = params["means"]                      #i centri di tutte le gaussiane
    nc, nr = (L + SCAVO_CELLA - 1) // SCAVO_CELLA, (A + SCAVO_CELLA - 1) // SCAVO_CELLA     # quante colonne e righe di celle da 16 × 16 pixel servono per coprire l'immagine
    violazioni = torch.zeros(len(X), dtype=torch.int32, device=dev)  # Contatore che parte da 0 per gaussiane che violano lo spazio
    provate = torch.zeros_like(violazioni)                           # contatore che dice in quante viste è stato possibile controllare quella gaussinaa
    for j in scelte:                                             # Per ogni vista j
        R, t = viste[j, :3, :3], viste[j, :3, 3]
        q = punti_sparsi[osservati[j]] @ R.T + t                 # si prendono i punti sparsi che j ha osservato (preparati nel blocco 2) e si portano nel sistema della telecamera: q;
        u = (fx * q[:, 0] / q[:, 2] + cx).long() // SCAVO_CELLA  # si proiettano in pixel con la formula pinhole si trova in quale cella cade ognuno
        v = (fy * q[:, 1] / q[:, 2] + cy).long() // SCAVO_CELLA
        ok = (q[:, 2] > 0) & (u >= 0) & (u < nc) & (v >= 0) & (v < nr)      # tiene solo i punti davanti alla telecamera (z > 0) e dentro l'immagine.
        griglia = torch.full((nr * nc,), float("inf"), device=dev)          # ai costruisce una griglia di profondità: per ogni cella, la distanza del punto osservato più vicino in quella cella.
        griglia.scatter_reduce_(0, (v * nc + u)[ok], q[ok, 2], reduce="amin")   # profondita' minima per cella
        q = X @ R.T + t     # si portano tutte nel sistema della stessa telecamera
        u, v = fx * q[:, 0] / q[:, 2] + cx, fy * q[:, 1] / q[:, 2] + cy         # si proiettano in pixel
        dentro = (q[:, 2] > 0.05) & (u >= 0) & (u < L) & (v >= 0) & (v < A)     # tiene solo quelle almeno 5 cm davanti alla telecamera e che cadono nell'immagine:
        dd = griglia[(v.long().clamp(0, A - 1) // SCAVO_CELLA) * nc + u.long().clamp(0, L - 1) // SCAVO_CELLA]      # Per ogni gaussiana si legge nella griglia la profondità della superficie nella sua cella
        dentro = dentro & torch.isfinite(dd)
        provate += dentro.int()     # +1 per ogni gaussiana che questa vista ha potuto giudicare.
        violazioni += (dentro & (q[:, 2] < SCAVO_RAPPORTO * dd)).int()          # +1 se la gaussiana sta a meno del 70% della profondità della superficie
    return (violazioni >= SCAVO_MIN) & (violazioni.float() >= SCAVO_FRAZIONE * provate.float())     # Una gaussiana si toglie se valgono tutte e due le condizioni:


# L'SSIM confronta due immagini come le guarderebbe una persona: non pixel per pixel, ma zona per zona, guardando tre cose: luminosità media, contrasto e struttura
def ssim(a, b):
    # La "zona" è una finestra gaussiana 11 × 11 pixel: pesa di più il centro e meno i bordi.
    g = torch.exp(-((torch.arange(11, device=dev) - 5.0) ** 2) / (2 * 1.5 ** 2)); g = g / g.sum() # g è una gaussiana 1D su 11 valori (da −5 a 5, deviazione 1,5), normalizzata a somma 1;
    w = (g[:, None] * g[None, :]).expand(3, 1, 11, 11)              #  la trasforma in una finestra 2D 11 × 11 e poi ne fa una copia per ognuno dei 3 canali colore.
    a, b = a.permute(2, 0, 1)[None], b.permute(2, 0, 1)[None]       #  Le immagini passano dalla forma (altezza, larghezza, canali) a (1, canali, altezza, larghezza), quella che vuole la convoluzione di PyTorch.
    m = lambda x: F.conv2d(x, w, padding=5, groups=3)               # m è la media locale: la convoluzione con la finestra calcola, per ogni pixel, la media pesata della zona 11 × 11 attorno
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
    img = img * colore["guadagno"][i] + colore["scarto"][i]               # luce e tinta di questa immagine
    perdita = 0.8 * (img - vera).abs().mean() + 0.2 * (1 - ssim(img, vera))
    if DENSO and len(osservati[i]):                                       # profondita' dei punti osservati da questa vista
        q = punti_sparsi[osservati[i]] @ viste[i, :3, :3].T + viste[i, :3, 3]
        u, v = fx * q[:, 0] / q[:, 2] + cx, fy * q[:, 1] / q[:, 2] + cy
        ok = (q[:, 2] > 0.1) & (u >= 0) & (u < L) & (v >= 0) & (v < A)
        disegnata = prof[v[ok].long(), u[ok].long()].clamp_min(0.05)
        perdita = perdita + PESO_PROFONDITA * (1 / disegnata - 1 / q[ok, 2]).abs().mean()   # in disparita' (1/m)
    # correzione di colore senza deriva: vicina a guadagno 1, scarto 0
    perdita = perdita + PENALITA_COLORE * (((colore["guadagno"][i] - 1) ** 2).sum() + (colore["scarto"][i] ** 2).sum())
    perdita.backward()
    for o in ottimizzatori.values():
        o.step(); o.zero_grad(set_to_none=True)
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

# ---------- 5. uscita con i campi scene_* (prima della valutazione, cosi' non si perde) ----------
with torch.no_grad():
    np.savez(f"export/{SEQ}_scena_gsplat{VERSIONE}.npz",
             scene_xyz=params["means"].cpu().numpy(),
             scene_scales=torch.exp(params["scales"]).cpu().numpy(),
             scene_rotq=F.normalize(params["quats"], dim=-1).cpu().numpy(),             # wxyz, come gsplat e Inria
             scene_opacity=torch.sigmoid(params["opacities"])[:, None].cpu().numpy(),
             scene_shs=torch.cat([params["sh0"], params["shN"]], 1).cpu().numpy(),
             scene_sh_degree=np.array(SH_MAX))
    g = colore["guadagno"].cpu().numpy()                                  # la correzione imparata, per i controlli
    np.savez(f"export/{SEQ}_correzione_colore{VERSIONE}.npz", nomi=np.array(nomi), guadagno=g,
             scarto=colore["scarto"].cpu().numpy())
    print(f"correzione di colore imparata: guadagno R G B da {g.min(0).round(2)} a {g.max(0).round(2)}")
print(f"salvato export/{SEQ}_scena_gsplat{VERSIONE}.npz ({len(params['means'])} gaussiane)")

# ---------- 6. valutazione sulle immagini tenute da parte ----------
def psnr_ssim(img, vera):
    return (-10 * torch.log10(((img - vera) ** 2).mean())).item(), ssim(img, vera).item()


def adatta_colore(img, vera):
    """Guadagno e scarto per canale ai minimi quadrati: vera ~ a * img + b (per le immagini tenute da parte)."""
    x, y = img.reshape(-1, 3), vera.reshape(-1, 3)
    mx, my = x.mean(0), y.mean(0)
    a = ((x - mx) * (y - my)).mean(0) / ((x - mx) ** 2).mean(0).clamp_min(1e-8)
    return (img * a + (my - a * mx)).clamp(0, 1)


risultati = {"gsplat": [], "gsplat, colore adattato": []}
os.makedirs("output/progetto/scena", exist_ok=True)
with torch.no_grad():
    for i in val:
        vera = foto[i].to(dev).float() / 255
        img = disegna(i, SH_MAX)[0].clamp(0, 1)
        risultati["gsplat"].append(psnr_ssim(img, vera))
        img = adatta_colore(img, vera)
        risultati["gsplat, colore adattato"].append(psnr_ssim(img, vera))
        if i in val[:2]:
            imageio.imwrite(f"output/progetto/scena/{SEQ}_{i:05d}_vera_gsplat{VERSIONE}.png",
                            (torch.cat([vera, img], 1) * 255).byte().cpu().numpy())
for k, v in risultati.items():
    v = np.array(v)
    print(f"scena {k}: PSNR {v[:, 0].mean():.2f}, SSIM {v[:, 1].mean():.3f} (immagini {val})")
print("immagini di confronto (vera | gsplat) in output/progetto/scena/")
