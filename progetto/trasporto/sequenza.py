"""
sequenza.py - le pose dello scheletro per l'animazione: avvicinamento, pausa al contatto, sollevamento
(IK, gradino 3a). Solo lo scheletro SMPL, senza caricare HUGS; le gaussiane le veste veste.py.

1. posa di presa: la stessa IK di ik.py (rotazioni di braccio destro e spina, Adam, distanza in metri,
   regolarizzazione verso la posa iniziale);
2. avvicinamento: da posa iniziale a posa di presa. Ogni articolazione ruota con lo slerp (interpolazione delle
   rotazioni, non dei numeri asse-angolo) e il tempo e' "addolcito" (parte e arriva piano: 3s^2 - 2s^3);
3. pausa: la mano resta ferma sul bersaglio. `contatto` = indice della prima posa a contatto (t0 del trasporto);
4. sollevamento: il bersaglio sale lungo la normale del tavolo; a ogni posa l'IK riparte dalla precedente e
   regolarizza verso la posa di presa.
Durate in secondi: il numero di pose viene da FPS. Salva anche articolazioni e rotazione della mano di ogni posa
(serviranno al trasporto dell'oggetto).

Uso (ambiente hugs, dalla cartella ml-hugs), dopo articolazioni.py e localizza.py per FOTOGRAMMA:
    python -m progetto.trasporto.sequenza
"""
import os

import matplotlib.pyplot as plt
import numpy as np
import torch
from scipy.spatial.transform import Rotation, Slerp

from hugs.cfg.constants import SMPL_PATH
from hugs.models.modules.smpl_layer import SMPL

SEQ = "stanza"
FOTOGRAMMA = 120
BRACCIO = [14, 17, 19, 21]               # clavicola, spalla, gomito, polso destri
SCHIENA = [3, 6, 9]                      # spina: permette all'avatar di chinarsi sul tavolo
ARTICOLAZIONI = BRACCIO + SCHIENA        # le articolazioni che l'IK puo' ruotare
LAMBDA_BRACCIO, LAMBDA_SCHIENA = 1e-3, 1e-2   # quanto "costa" cambiare la posa (m^2 per rad^2, come in ik.py): il corpo usa prima il braccio e si china solo se non basta
PORTATA = 0.9                            # bersaglio comodo entro il 90% della lunghezza del braccio
PASSI_PRESA, PASSI_SOLLEVAMENTO, PASSO_ADAM = 500, 100, 0.02   # correzioni di Adam per la posa di presa e per ogni posa del sollevamento, e quanto grande ognuna
FPS = 15                                 # pose al secondo (15 per le prove, 25 nel video finale)
DURATA_AVVICINAMENTO, PAUSA, DURATA_SOLLEVAMENTO = 2.0, 0.5, 1.5    # secondi
SOLLEVAMENTO_CM = 20.0                   # di quanto sale la mano con l'oggetto
MEZZA_MANO_CM = 2.0                      # l'IK porta li' l'articolazione della mano: il bersaglio sta fuori dall'oggetto
SPALLA, GOMITO, MANO = 17, 19, 23        # numeri delle articolazioni usate per nome piu' avanti

scheletro = np.load(f"export/{SEQ}_smpl_f{FOTOGRAMMA:03d}.npz")    # lo scheletro del fotogramma, da articolazioni.py
loc = np.load(f"export/{SEQ}_localizzazione.npz")                  # punto di presa, tavolo e scala, da localizza.py
su, p_tavolo = loc["normale_tavolo"], loc["punto_tavolo"]          # il "su" e' la normale del tavolo; p_tavolo e' un punto del piano
# bersaglio: punto di presa spostato verso l'esterno dell'oggetto (-avvicinamento) di mezza mano, se no
# l'articolazione della mano finisce sulla superficie e meta' mano entra nell'oggetto
bersaglio = loc["punto_presa"] - loc["avvicinamento"] * MEZZA_MANO_CM / float(loc["cm_per_unita"])
scala = float(scheletro["scala"])                                  # unita' della scena per metro (smpl_scale del fotogramma, quella con cui HUGS mette in posa l'avatar)
smpl = SMPL(SMPL_PATH)                                             # stesso modello usato in articolazioni.py
forma = torch.from_numpy(scheletro["forma"]).float()[None]         # forma e orientamento non cambiano durante l'animazione
orientamento = torch.from_numpy(scheletro["orientamento"]).float()[None]
posa0 = torch.from_numpy(scheletro["posa"]).float().view(23, 3)    # la posa iniziale, una riga per articolazione: riga j-1 = articolazione j
righe = torch.tensor([j - 1 for j in ARTICOLAZIONI])               # righe delle articolazioni che si muovono
lam = torch.tensor([LAMBDA_SCHIENA if j in SCHIENA else LAMBDA_BRACCIO for j in ARTICOLAZIONI])[:, None]   # il lambda di ogni articolazione


# Come articolazioni_nella_scena di ik.py (SMPL, prime 24 articolazioni, x scala, + spostamento), ma restituisce
# anche le trasformazioni rigide A di ogni articolazione: la rotazione della mano serve al trasporto dell'oggetto.
# Resta tutto in PyTorch (niente .detach()), cosi' l'IK puo' calcolare il gradiente.
def scheletro_nella_scena(posa, spostamento):
    """Articolazioni (24 x 3) e trasformazioni rigide (24 x 4 x 4) nella posa, come HUGS: scala * SMPL + spostamento."""
    uscita = smpl(betas=forma, body_pose=posa.reshape(1, 69), global_orient=orientamento)
    return uscita.joints[0, :24] * scala + torch.from_numpy(spostamento).float(), uscita.A[0]


# L'IK di ik.py chiusa in una funzione, perche' qui serve molte volte (posa di presa e ogni posa del sollevamento).
# Due differenze: Adam parte da `partenza` (non sempre dalla posa iniziale) e la perdita tiene la posa vicina a
# `riferimento` (non sempre alla posa iniziale).
def ik(bersaglio, partenza, riferimento, spostamento, passi):
    """Rotazioni di ARTICOLAZIONI che portano la mano sul bersaglio: Adam parte da `partenza` e la perdita
    tiene la posa vicina a `riferimento`. Restituisce la posa completa (23 x 3)."""
    theta = partenza[righe].clone().requires_grad_(True)            # le incognite: PyTorch ne segue i calcoli
    ottimizzatore = torch.optim.Adam([theta], lr=PASSO_ADAM)
    for _ in range(passi):
        mano = scheletro_nella_scena(partenza.index_put((righe,), theta), spostamento)[0][MANO]   # posa di partenza con le righe di ARTICOLAZIONI sostituite, poi la mano
        errore = (mano - torch.from_numpy(bersaglio).float()) / scala                     # mano - bersaglio, in metri
        perdita = (errore ** 2).sum() + (lam * (theta - riferimento[righe]) ** 2).sum()   # distanza^2 della mano + quanto ci si allontana dal riferimento
        ottimizzatore.zero_grad()                                   # cancella i gradienti del passo prima
        perdita.backward()                                          # calcola i gradienti
        ottimizzatore.step()                                        # corregge theta
    return partenza.index_put((righe,), theta).detach()


# 1. posa di presa (come ik.py), con lo spostamento dell'avatar se il bersaglio e' troppo lontano in orizzontale
spostamento0 = scheletro["spostamento"]                            # dove sta il corpo nel fotogramma
J0 = scheletro_nella_scena(posa0, spostamento0)[0].detach().numpy()   # scheletro nella posa iniziale
braccio = sum(np.linalg.norm(J0[a] - J0[b]) for a, b in [(17, 19), (19, 21), (21, 23)])  # lunghezza del braccio: spalla->gomito, gomito->polso, polso->mano
d = bersaglio - J0[SPALLA]                                         # vettore spalla -> bersaglio
orizzontale = d - (d @ su) * su                                    # la sua parte orizzontale: d meno la parte verticale
dist_orizz = np.linalg.norm(orizzontale)
spostamento_avatar = max(dist_orizz - PORTATA * braccio, 0) * orizzontale / dist_orizz   # quanto avanzare per avere il bersaglio al limite della portata comoda
spostamento_presa = spostamento0 + spostamento_avatar              # dove sta il corpo nella posa di presa
posa_presa1 = ik(bersaglio, posa0, posa0, spostamento_presa, PASSI_PRESA)   # primo passaggio: come ik.py, vicino alla posa iniziale
# secondo passaggio, regolarizzato verso se stesso: la mano arriva davvero sul bersaglio, cosi' il sollevamento
# (regolarizzato verso la posa di presa) non parte con uno scatto
posa_presa = ik(bersaglio, posa_presa1, posa_presa1, spostamento_presa, PASSI_PRESA)
cm = float(loc["cm_per_unita"])                     # cm per unita' (mediana di smpl_scale, come in localizza.py)
for nome, p in [("primo", posa_presa1), ("secondo", posa_presa)]:  # quanto e' lontana la mano dal bersaglio dopo ogni passaggio
    mano = scheletro_nella_scena(p, spostamento_presa)[0][MANO].detach().numpy()
    print(f"posa di presa, {nome} passaggio: mano a {np.linalg.norm(mano - bersaglio) * cm:.1f} cm dal bersaglio")
for j in ARTICOLAZIONI:                                            # quanto ha cambiato il secondo passaggio, articolazione per articolazione
    giro = (Rotation.from_rotvec(posa_presa1[j - 1].numpy()).inv() * Rotation.from_rotvec(posa_presa[j - 1].numpy())).magnitude()
    print(f"  secondo passaggio: articolazione {j:2d} ruotata di {np.degrees(giro):4.1f} gradi")
# il gomito destro si piega attorno al suo asse y locale: una y negativa vorrebbe dire piegato al contrario
print(f"gomito destro (asse-angolo locale): iniziale {np.round(posa0[GOMITO - 1].numpy(), 2)}, "
      f"primo {np.round(posa_presa1[GOMITO - 1].numpy(), 2)}, secondo {np.round(posa_presa[GOMITO - 1].numpy(), 2)}")

# 2-4. la sequenza: avvicinamento (slerp addolcito), pausa al contatto, sollevamento con IK ripetuta
n_avv, n_pausa, n_soll = [round(FPS * durata) for durata in (DURATA_AVVICINAMENTO, PAUSA, DURATA_SOLLEVAMENTO)]   # pose di ogni fase: secondi x pose al secondo
# per ogni articolazione che si muove, l'interpolazione tra la sua rotazione iniziale (s = 0) e quella di presa (s = 1)
interpolazioni = [Slerp([0, 1], Rotation.from_rotvec(np.stack([posa0[j - 1].numpy(), posa_presa[j - 1].numpy()])))
                  for j in ARTICOLAZIONI]
pose, spostamenti, bersagli, fasi = [], [], [], []                 # per ogni posa: la posa, dove sta il corpo, dove deve stare la mano, la fase
for k in range(n_avv):                                             # 2. avvicinamento
    s = k / (n_avv - 1)                                            # da 0 (inizio) a 1 (presa)
    s = 3 * s ** 2 - 2 * s ** 3                                    # tempo addolcito: parte e arriva piano
    posa = posa0.clone()
    posa[righe] = torch.from_numpy(np.stack([r([s]).as_rotvec()[0] for r in interpolazioni])).float()   # ogni articolazione a meta' strada (al punto s) tra le due rotazioni
    pose.append(posa), spostamenti.append(spostamento0 + s * spostamento_avatar), bersagli.append(bersaglio), fasi.append("avvicinamento")   # anche il corpo avanza con lo stesso s
contatto = n_avv - 1                                               # prima posa con la mano sul bersaglio
for _ in range(n_pausa):                                           # 3. pausa: la posa di presa ripetuta
    pose.append(posa_presa), spostamenti.append(spostamento_presa), bersagli.append(bersaglio), fasi.append("pausa")
salita = SOLLEVAMENTO_CM / float(loc["cm_per_unita"]) * su         # spostamento totale del bersaglio, in unita', verso l'alto
posa = posa_presa
for k in range(1, n_soll + 1):                                     # 4. sollevamento
    b = bersaglio + k / n_soll * salita                            # il bersaglio sale un po' a ogni posa
    posa = ik(b, posa, posa_presa, spostamento_presa, PASSI_SOLLEVAMENTO)   # l'IK parte dalla posa precedente e resta vicina alla posa di presa
    pose.append(posa), spostamenti.append(spostamento_presa), bersagli.append(b), fasi.append("sollevamento")

# articolazioni e rotazione della mano di ogni posa, e controlli
scheletri = [scheletro_nella_scena(p, t) for p, t in zip(pose, spostamenti)]   # lo scheletro di ogni posa
articolazioni = np.stack([J.detach().numpy() for J, _ in scheletri])           # (pose x 24 x 3)
rotazioni_mano = np.stack([A[MANO, :3, :3].detach().numpy() for _, A in scheletri])   # rotazione della mano in ogni posa: servira' a far ruotare l'oggetto con lei
distanze = np.linalg.norm(articolazioni[:, MANO] - np.array(bersagli), axis=1) * cm   # mano - bersaglio in ogni posa, in cm
passi = np.linalg.norm(np.diff(articolazioni[:, MANO], axis=0), axis=1) * cm   # passo k = da posa k a posa k+1: quanto si muove la mano (scatti)
fine_pausa = contatto + n_pausa
altezze = (articolazioni[:n_avv, MANO] - p_tavolo) @ su * cm      # altezza della mano sopra il tavolo durante l'avvicinamento: non deve attraversarlo
fasi = np.array(fasi)
print(f"{len(pose)} pose a {FPS} fps: {n_avv} avvicinamento, {n_pausa} pausa, {n_soll} sollevamento; contatto = posa {contatto}")
print(f"avatar spostato di {np.linalg.norm(spostamento_avatar) * cm:.0f} cm; mano al contatto a {distanze[contatto]:.1f} cm dal bersaglio")
print(f"altezza minima della mano sopra il tavolo durante l'avvicinamento: {altezze.min():.1f} cm"
      + ("  <-- SOTTO IL TAVOLO" if altezze.min() < 0 else ""))
print(f"sollevamento: mano dal bersaglio in media {distanze[fasi == 'sollevamento'].mean():.1f} cm, "
      f"al massimo {distanze[fasi == 'sollevamento'].max():.1f} cm; alla fine a {distanze[-1]:.1f} cm")
print(f"spostamento della mano tra pose consecutive (cm): avvicinamento max {passi[:contatto].max():.1f}, "
      f"pausa max {passi[contatto:fine_pausa].max():.1f}, passaggio pausa->sollevamento {passi[fine_pausa]:.1f}, "
      f"sollevamento max {passi[fine_pausa + 1:].max():.1f}")
# tutto quello che serve a veste.py (pose, spostamenti, forma, orientamento, scala) e al trasporto (contatto, articolazioni, rotazioni della mano)
np.savez(f"export/{SEQ}_sequenza_f{FOTOGRAMMA:03d}.npz", pose=torch.stack(pose).reshape(-1, 69).numpy(),
         spostamenti=np.array(spostamenti), bersagli=np.array(bersagli), fasi=fasi, contatto=contatto, fps=FPS,
         articolazioni=articolazioni, rotazioni_mano=rotazioni_mano, orientamento=scheletro["orientamento"],
         forma=scheletro["forma"], scala=scala, fotogramma=FOTOGRAMMA)

# immagine: vista di lato con alcuni scheletri della sequenza (colore = tempo) e il percorso della mano
parents = smpl.parents.numpy()                                     # il "padre" di ogni articolazione, per disegnare le ossa
lato = orizzontale / dist_orizz                                    # orizzontale, verso l'oggetto
x, y = (articolazioni - p_tavolo) @ lato * cm, (articolazioni - p_tavolo) @ su * cm   # coordinate di lato in cm: verso l'oggetto e sopra il tavolo
colori = plt.cm.viridis(np.linspace(0, 1, len(pose)))
plt.figure(figsize=(8, 8))
for k in list(range(0, len(pose), 8)) + [contatto, len(pose) - 1]:   # una posa ogni 8, piu' il contatto e l'ultima
    for j in range(1, 24):
        plt.plot([x[k, j], x[k, parents[j]]], [y[k, j], y[k, parents[j]]], c=colori[k], lw=1.5)
plt.plot(x[:, MANO], y[:, MANO], "r.-", ms=3, label="mano")
bx, by = (np.array(bersagli) - p_tavolo) @ lato * cm, (np.array(bersagli) - p_tavolo) @ su * cm
plt.plot(bx, by, "k*", ms=6, label="bersagli")
plt.axhline(0, c="gray")                                           # il piano del tavolo
plt.gca().set_aspect("equal")
plt.xlabel("cm, in orizzontale verso l'oggetto")
plt.ylabel("cm sopra il tavolo")
plt.legend()
plt.title("sequenza (viola = inizio, giallo = fine)")
os.makedirs("output/progetto/trasporto", exist_ok=True)
plt.savefig(f"output/progetto/trasporto/sequenza_f{FOTOGRAMMA:03d}.png", bbox_inches="tight", dpi=80)
print(f"salvati export/{SEQ}_sequenza_f{FOTOGRAMMA:03d}.npz e output/progetto/trasporto/sequenza_f{FOTOGRAMMA:03d}.png")
