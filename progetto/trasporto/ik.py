"""
ik.py - cinematica inversa (IK, gradino 2a): la mano destra dello scheletro SMPL va sul punto di presa
calcolato da localizza.py. Solo lo scheletro, senza caricare HUGS.

Incognite: le rotazioni (asse-angolo, 3 numeri ciascuna) delle articolazioni in ARTICOLAZIONI: clavicola,
spalla, gomito e polso destri, piu' le tre articolazioni della schiena, cosi' l'avatar si puo' chinare
sul tavolo. Tutto il resto (altre articolazioni, orientamento, forma, scala) resta come nel fotogramma.
Perdita = |mano - bersaglio|^2 (in metri, cosi' i pesi non dipendono dalle unita' della scena)
          + somma_j LAMBDA_j |theta_j - theta_j,iniziale|^2 (restare vicini alla posa iniziale; la schiena
          pesa di piu', cosi' il corpo si china solo quanto serve), minimizzata con Adam.
Mano = articolazione 23 di SMPL, nelle coordinate della scena come fa HUGS: smpl_scale * SMPL + transl.
Se il bersaglio e' piu' lontano in orizzontale di PORTATA x lunghezza del braccio dalla spalla, prima si
sposta tutto l'avatar in orizzontale (transl) verso di lui.

Uso (ambiente `hugs`, dalla cartella ml-hugs), dopo articolazioni.py e localizza.py per FOTOGRAMMA:
    python -m progetto.trasporto.ik
"""
import os

import matplotlib.pyplot as plt
import numpy as np
import torch
from scipy.spatial.transform import Rotation

from hugs.cfg.constants import SMPL_PATH
from hugs.models.modules.smpl_layer import SMPL

SEQ = "stanza"
FOTOGRAMMA = 120
BRACCIO = [14, 17, 19, 21]             # clavicola, spalla, gomito, polso destri
SCHIENA = [3, 6, 9]                    # spina: permette all'avatar di chinarsi sul tavolo
ARTICOLAZIONI = BRACCIO + SCHIENA      # le articolazioni che l'IK puo' ruotare
LAMBDA_BRACCIO, LAMBDA_SCHIENA = 1e-3, 1e-2   # quanto “costa” cambiare la posa. il corpo usa prima il braccio, e si china solo quando il braccio non basta, come una persona vera.
PORTATA = 0.9                          # il bersaglio è “comodo” se sta entro il 90% della lunghezza del braccio.
PASSI, PASSO_ADAM = 500, 0.02          # quante correzioni fa Adam e quanto grande ognuna
SPALLA, GOMITO, MANO = 17, 19, 23      # numeri delle articolazioni usate per nome più avanti

scheletro = np.load(f"export/{SEQ}_smpl_f{FOTOGRAMMA:03d}.npz")      # carico il file da articolazioni.py
loc = np.load(f"export/{SEQ}_localizzazione.npz")                     # carico il file da localizza.py
bersaglio, su, p_tavolo = loc["punto_presa"], loc["normale_tavolo"], loc["punto_tavolo"] # da localizza py prendo il punto di presa, la normale del tavolo e il punto medio
scala = float(scheletro["scala"])                                     # unita' della scena per metro
spostamento = scheletro["spostamento"].copy()                         # copia dello scheletro per modificarla dopo
smpl = SMPL(SMPL_PATH)                                                # stesso modello usato in articolazioni.py
forma = torch.from_numpy(scheletro["forma"]).float()[None]
orientamento = torch.from_numpy(scheletro["orientamento"]).float()[None]    # ridefinisco forma e orientamento come in articolazioni.py perchè questi non cambiano durante ik
posa0 = torch.from_numpy(scheletro["posa"]).float().view(23, 3)      # la posa iniziale. .view(23, 3) riorganizza i 69 numeri in una tabella di 23 righe e 3 colonne, una riga per articolazione:


# È lo stesso calcolo di articolazioni.py: SMPL, prime 24 articolazioni, × scala, + spostamento. 
# Le differenze sono due:
# è una funzione, perché va chiamata 500 volte nel ciclo dell’IK con pose diverse;
# resta tutto in PyTorch: niente .detach() né .numpy(). È essenziale, perché PyTorch deve poter seguire il calcolo dalla posa fino alla posizione della mano, e poi calcolare all’indietro il gradiente
def articolazioni_nella_scena(posa, spostamento):
    uscita = smpl(betas=forma, body_pose=posa.reshape(1, 69), global_orient=orientamento)
    return uscita.joints[0, :24] * scala + torch.from_numpy(spostamento).float()


# 1. portata: se il bersaglio e' troppo lontano in orizzontale, si avvicina l'avatar
J0 = articolazioni_nella_scena(posa0, spostamento).detach().numpy()   # calcolo dello scheletro nella posa iniziale
braccio = sum(np.linalg.norm(J0[a] - J0[b]) for a, b in [(17, 19), (19, 21), (21, 23)])  # calcolo della lunghezza del braccio come somma dei tre segmenti: spalla→gomito, gomito→polso, polso→mano
d = bersaglio - J0[SPALLA]                      # vettore spalla bersaglio
sotto = -(d @ su)                               # quanto il bersaglio e' sotto la spalla
orizzontale = d + sotto * su                    # la parte orizzontale di d: d meno la sua parte verticale
dist_orizz = np.linalg.norm(orizzontale)
spostamento_avatar = max(dist_orizz - PORTATA * braccio, 0) * orizzontale / dist_orizz      # ci dice quanto dobbiamo spostare lavatar per portare il bersaglio al limite della portata comoda.
spostamento = spostamento + spostamento_avatar
print(f"braccio {100 * braccio / scala:.0f} cm; bersaglio {100 * sotto / scala:.0f} cm sotto la spalla e "
      f"{100 * dist_orizz / scala:.0f} cm lontano in orizzontale; avatar avvicinato di "
      f"{100 * np.linalg.norm(spostamento_avatar) / scala:.0f} cm")

# 2. IK: Adam sulle rotazioni di ARTICOLAZIONI
righe = torch.tensor([j - 1 for j in ARTICOLAZIONI])                  # righe associate alle articolazioni che si muovono
theta0 = posa0[righe].clone()                                         # le 7 rotazioni di partenza, una tabella 7 × 3. Restano fisse: servono come riferimento per il termine “non allontanarti troppo”.
theta = theta0.clone().requires_grad_(True)                           # le incognite: PyTorch ne segue i calcoli
lam = torch.tensor([LAMBDA_SCHIENA if j in SCHIENA else LAMBDA_BRACCIO for j in ARTICOLAZIONI])[:, None]        # i lambda delle articolazioni
bersaglio_t = torch.from_numpy(bersaglio).float()       
ottimizzatore = torch.optim.Adam([theta], lr=PASSO_ADAM)        # i numeri da ottimizzare sono le theta
for passo in range(PASSI):
    posa = posa0.index_put((righe,), theta)                           # posa iniziale con le righe attuali di ARTICOLAZIONI sostituite
    errore = (articolazioni_nella_scena(posa, spostamento)[MANO] - bersaglio_t) / scala   # mano - bersaglio, in metri
    perdita = (errore ** 2).sum() + (lam * (theta - theta0) ** 2).sum()     # la perdita è una funzione energia che allo stesso momento vuole minimizzare la distanza² della mano dal bersaglio e Σ λ × (cambio di rotazione)², vuole che le articolazioni non si allontanino dalla posa iniziale.
    ottimizzatore.zero_grad()                                         # cancella i gradienti del passo prima
    perdita.backward()                                                # calcola i gradienti
    ottimizzatore.step()                                              # corregge theta
    if passo % 100 == 0:        # ogni 100 passi stampa la distanza
        print(f"passo {passo:3d}: mano a {100 * errore.norm().item():5.1f} cm dal bersaglio")

# 3. risultato: distanza, quanto ha ruotato ogni articolazione, verso della piega del gomito
posa = posa0.index_put((righe,), theta).detach()                     # quella iniziale con le 7 rotazioni trovate dall’IK
J1 = articolazioni_nella_scena(posa, spostamento).detach().numpy()   # lo scheletro nella posa finale, in numpy.
print(f"finale: mano a {100 * np.linalg.norm(J1[MANO] - bersaglio) / scala:.1f} cm dal bersaglio")  # La stampa dà la distanza finale della mano dal bersaglio in cm
# La posa finale viene rimessa in fila (69 numeri, reshape(69)) e in numpy.
np.savez(f"export/{SEQ}_ik_f{FOTOGRAMMA:03d}.npz", articolazioni=J1, orientamento=scheletro["orientamento"],
         posa=posa.reshape(69).numpy(), forma=scheletro["forma"], spostamento=spostamento, scala=scala,
         fotogramma=FOTOGRAMMA, bersaglio=bersaglio, spostamento_avatar=spostamento_avatar)



# controllo di quanto hanno ruotato le articolazioni
for j, prima, dopo in zip(ARTICOLAZIONI, theta0.numpy(), posa[righe].numpy()):      # zip scorre tre elenchi insieme: a ogni giro dà il numero di un’articolazione, la sua rotazione iniziale e quella finale.
    rotazione = (Rotation.from_rotvec(prima).inv() * Rotation.from_rotvec(dopo)).magnitude()
    print(f"articolazione {j:2d} ruotata di {np.degrees(rotazione):5.1f} gradi")
# il gomito destro si piega attorno al suo asse locale +y: una y negativa vorrebbe dire piegato al contrario
print(f"rotazione del gomito destro (asse-angolo locale): prima {np.round(posa0[GOMITO - 1].numpy(), 2)}, "
      f"dopo {np.round(posa[GOMITO - 1].numpy(), 2)}")

# 4. immagine: scheletro prima (giallo) e dopo (ciano) e bersaglio (rosso), sulla foto e visto di lato
f = np.load(f"export/{SEQ}_fotogrammi/{FOTOGRAMMA:05d}.npz")
W, H = int(f["cam_image_width"]), int(f["cam_image_height"])
V = f["cam_world_view_transform"].T                                   # mondo -> telecamera [R | t]
fx, fy = W / (2 * np.tan(f["cam_fovx"] / 2)), H / (2 * np.tan(f["cam_fovy"] / 2))
lato = orizzontale / dist_orizz                                       # vista di lato: orizzontale verso il bersaglio, e su
padri = smpl.parents.numpy()
fig, (foto, vista) = plt.subplots(1, 2, figsize=(14, 7))
foto.imshow(f["image"])
for J, colore in [(J0, "yellow"), (J1, "cyan")]:
    P = np.vstack([J, bersaglio]) @ V[:3, :3].T + V[:3, 3]           # mondo -> telecamera
    u, v = fx * P[:, 0] / P[:, 2] + W / 2, fy * P[:, 1] / P[:, 2] + H / 2   # telecamera -> pixel
    x, y = (J - p_tavolo) @ lato * 100 / scala, (J - p_tavolo) @ su * 100 / scala   # cm, di lato
    for j in range(1, 24):
        foto.plot([u[j], u[padri[j]]], [v[j], v[padri[j]]], c=colore, lw=2)
        vista.plot([x[j], x[padri[j]]], [y[j], y[padri[j]]], c=colore, lw=2)
foto.scatter(u[24], v[24], s=200, c="red", marker="*", zorder=3)     # l'ultimo punto proiettato e' il bersaglio
foto.set_xlim(u.min() - 150, u.max() + 150)
foto.set_ylim(v.max() + 80, v.min() - 80)
foto.axis("off")
vista.scatter((bersaglio - p_tavolo) @ lato * 100 / scala, (bersaglio - p_tavolo) @ su * 100 / scala,
              s=200, c="red", marker="*")
vista.axhline(0, c="gray")                                            # il piano d'appoggio
vista.set_aspect("equal")
vista.set_xlabel("cm, in orizzontale verso il bersaglio")
vista.set_ylabel("cm sopra il tavolo")
os.makedirs("output/progetto/trasporto", exist_ok=True)
plt.savefig(f"output/progetto/trasporto/ik_f{FOTOGRAMMA:03d}.png", bbox_inches="tight", dpi=80)
print(f"salvati export/{SEQ}_ik_f{FOTOGRAMMA:03d}.npz e output/progetto/trasporto/ik_f{FOTOGRAMMA:03d}.png")