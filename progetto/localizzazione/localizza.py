"""
localizza.py - dove sta l'oggetto selezionato, com'e' orientato, su cosa poggia e dove prenderlo.

Parte dall'idea di localizzazione.py di Ludovica (pulizia con la mediana, centro, assi con la PCA,
disegno di controllo) e la porta dai punti di COLMAP alle gaussiane. Una gaussiana ha due cose in
piu' di un punto: l'opacita' (quanto si vede) e la forma Sigma_i (e' una piccola nuvola).

Passi:
  A. pulizia; centro e covarianza pesati con l'opacita', con la forma di ogni gaussiana
  B. piano d'appoggio (il tavolo) con RANSAC: la sua normale e' il "su"
  C. assi dritti: verticale = normale del tavolo, i due orizzontali con la PCA sul piano
  D. punto di presa sul lato destro dell'oggetto visto dalla persona, a meta' altezza

La scena e' gia' in metri (metro.py), quindi 1 unita' = 100 cm; le telecamere vengono da COLMAP in metri
(progetto/comune/colmap_metrico.py); la persona e' l'avatar messo nella scena da posiziona.py (bacino dello scheletro).

Uso (ambiente cv, dalla cartella ml-hugs):
    python -m progetto.localizzazione.localizza
"""
import os

import matplotlib
matplotlib.use("Agg")
import imageio.v2 as imageio
import matplotlib.pyplot as plt
import numpy as np
import torch

from progetto.comune.colmap_metrico import IMMAGINI, viste_metriche
from progetto.comune.render_gsplat import covariances

SEQ = "stanza2"
VISTA = "A/00000.png"      # foto di A per il disegno di controllo

cm_per_unita = 100.0       # scena in metri (metro.py)
scena = np.load(f"export/{SEQ}_scena_gsplat_A_denso.npz")
scelti = np.load(f"export/{SEQ}_selezione.npy")   # una voce vero/falso per ogni gaussiana della scena: oggi dalla selezione provvisoria, poi dagli script di voto

# gaussiane dell'oggetto
xyz = scena["scene_xyz"][scelti]                # centro oggetto
opacita = scena["scene_opacity"][scelti, 0]     # opacità
scale = np.abs(scena["scene_scales"][scelti])   # dimensioni, abs perchè gaussiane possono avere scale engativa ma a noiserve valore assoluto per calcoli
rotq = scena["scene_rotq"][scelti]              # rotazione

# ---------------------------------------------------------------------------------------------
# A1. pulizia: via le quasi trasparenti, poi (come Ludovica) quelle lontane dalla mediana. 
tieni = opacita >= 0.1                      # tengo solo quelle non trapsarenti               
mediano = np.median(xyz[tieni], axis=0)     
d = np.linalg.norm(xyz - mediano, axis=1)
tieni &= d < 3 * np.median(d[tieni])        # tengo le guassiane a una distanza minore di 3 volte quella tipica
# Questa pulizia toglie gli intrusi lontani e isolati. Non toglie quelli attaccati all’oggetto, servono i passi successivi

# ---------------------------------------------------------------------------------------------
# B. il tavolo
# B1. "su" approssimativo dalle telecamere: chi filma tiene il telefono dritto. L'asse y della telecamera punta in basso nell'immagine, quindi il suo "su" nel mondo e' -(riga 1 di R).
su_tel = np.mean([-R[1] for _, _, R, _ in viste_metriche("A/")], axis=0)   # per ogni telecamera di A prendo -(riga 1 di R) e poi faccio la media
su_tel /= np.linalg.norm(su_tel)

# B2. Ransac dopo calcolerà il piano, per facilitargli il lavoro calcoliamo prima dei plausibili candidati: 
#     gaussiane solide della scena, non dell'oggetto, attorno alla base dell'oggetto
h_ogg = (xyz[tieni] - mediano) @ su_tel                                    # altezza delle gaussiane dell'oggetto: prodotto scalare tra posizione gaussiane rispetto a mediano e vettore "su" 
fondo, cima = np.percentile(h_ogg, [2, 98])                                # tolgo outlier
r_ogg = np.percentile(np.linalg.norm(xyz[tieni] - mediano - np.outer(h_ogg, su_tel), axis=1), 98)  # tengo solo parte orizzontale togliendo la parte verticale calcolata
tutte = scena["scene_xyz"] - mediano                                        # stessi conti appena fatti ma per tutte le gaussiane così da comparare
h = tutte @ su_tel                                                          # altezza di ogni gaussiana
r = np.linalg.norm(tutte - np.outer(h, su_tel), axis=1)                     # distanza orizzontale
cand = scena["scene_xyz"][~scelti & (scena["scene_opacity"][:, 0] > 0.5)                    # le gaussiane del tavolo: non appartengono all'oggetto, non sono semitrasparenti
                          & (np.abs(h - fondo) < 0.5 * (cima - fondo)) & (r < 8 * r_ogg)]   # stanno all'altezza del fondo dell'oggetto, e a una distanza minore di 8 raggi
# 8 raggi e non 2 (2 dicembre): su un pezzo di tavolo di ~12 cm attorno a un oggetto stretto la normale usciva storta
# (flacone 5,1 gradi, borraccia 2,5 gradi dalla z del metro) e il riempimento sbagliava strato e altezza; con 8 raggi
# (~40 cm) l'errore scende sotto 1 grado

# B3. RANSAC: tanti piani per 3 punti a caso; tra quelli quasi orizzontali vince quello con piu' candidati vicini
tol = 0.03 * max(cima - fondo, 2 * r_ogg)                          # tolleranza per cui un punto è "vicino al piano"
rng = np.random.default_rng(0)
migliori = None
for _ in range(300):
    a, b, c = cand[rng.choice(len(cand), 3, replace=False)]        # prende tre punti a caso tra i candidati
    n = np.cross(b - a, c - a)                                     # normale del piano per a, b, c
    if np.linalg.norm(n) == 0:                                     # skip se sono allineati su una retta
        continue
    n /= np.linalg.norm(n)
    if abs(n @ su_tel) < np.cos(np.radians(30)):                   # scarto piani troppo inclinati
        continue
    vicini = np.abs((cand - a) @ n) < tol                          # i vicini hanno distanza minore di tolleranza                 
    if migliori is None or vicini.sum() > migliori.sum():          # aggiorno tenendo piano che ha maggior numero di vicini
        migliori = vicini
assert migliori is not None, "nessun piano d'appoggio trovato"
# piano rifinito con tutti i punti vicini calcolati: passa per la loro media, normale = direzione di minima dispersione
p_tavolo = cand[migliori].mean(axis=0)                             # baricentro
normale = np.linalg.svd(cand[migliori] - p_tavolo, full_matrices=False)[2][-1]    # svd per calcolare direzione di minima dispersione, cioè la  del tavolo
if normale @ su_tel < 0:
    normale = -normale                                             # si orienta la normale verso l'alto
dispersione_tavolo = np.std((cand[migliori] - p_tavolo) @ normale)  # quanto le gaussiane del tavolo si scostano dal piano (rumore), serve a rimuovi.py

# B4. via le gaussiane dell'oggetto che stanno sul tavolo o sotto
tieni &= (xyz - p_tavolo) @ normale > 2 * tol           # il prodotto scalare mi dice se una gaussiana sta sopra o sotto il tavolo. tengo solo quelle più in alto di due volte la tolleranza
xyz, opacita, scale, rotq = xyz[tieni], opacita[tieni], scale[tieni], rotq[tieni]     # applico la maschera definitiva e ottengo le gaussiane pulite dell'oggetto
print(f"{scelti.sum()} gaussiane scelte, {len(xyz)} dopo la pulizia; "
      f"tavolo: {migliori.sum()} gaussiane, {np.degrees(np.arccos(normale @ su_tel)):.1f} gradi dal 'su' delle telecamere")

# ---------------------------------------------------------------------------------------------
# A2. centro pesato con l'opacita': le gaussiane che si vedono di piu' contano di piu'
w = opacita / opacita.sum()       # calcolo dei pesi delle opacità
centro = w @ xyz                  # calcolo del centro pesato sulle opacità

# covarianza dell'oggetto = sparsita' dei centri + forma di ogni gaussiana (Sigma_i = R S^2 R^T)
sigma = covariances(torch.from_numpy(scale), torch.from_numpy(rotq)).numpy()     # calcolo quanto è larga ogni gaussiana 
dist = xyz - centro
C = (w[:, None] * dist).T @ dist + (w[:, None, None] * sigma).sum(axis=0)        # calcolo la covarianza  Σ wᵢ (μᵢ − c)(μᵢ − c)ᵀ  +  Σ wᵢ Σᵢ -> estensione totale = quanto sono sparsi i centri  +  quanto è larga, in media, ogni nuvoletta

# ---------------------------------------------------------------------------------------------
# C. assi dritti: il verticale e' la normale del tavolo; i due orizzontali escono dalla PCA della covarianza schiacciata sul piano orizzontale
P = np.eye(3) - np.outer(normale, normale)                                  # toglie la componente verticale
_, vettori = np.linalg.eigh(P @ C @ P)                                      # P C P è la covarianza dell’oggetto “schiacciato” sul piano del tavolo, ne ricavo autovettori e scarto autovalori
asse1 = vettori[:, -1] - (vettori[:, -1] @ normale) * normale               # autovettore piu' lungo e per sicurezza tolgo componente verticale anche se già non ci dovrebbe esserre
asse1 /= np.linalg.norm(asse1)
asse2 = np.cross(normale, asse1)                                            # altro autovettore orizzontale calcolato come perpendicolare
assi = np.stack([asse1, asse2, normale], axis=1)                            # assi dell'oggetto. colonne: lungo, corto, su

# dimensioni lungo ogni asse: dal 2% al 98% delle posizioni; in verticale si parte dal tavolo
coord = dist @ assi                                                         # calcoliamo coordinate gaussiane su nuovo sistema di assi
lo, hi = np.percentile(coord, [2, 98], axis=0)                              # per scartare outlier
lo[2] = (p_tavolo - centro) @ normale                                       # lo[2] è l’estremo inferiore in verticale. Invece del 2% delle gaussiane, lo si mette all’altezza del tavolo rispetto al centro
dimensioni = hi - lo                                                        # dimensioni della bounding box intorno all'oggetto
centro_scatola = centro + assi @ ((lo + hi) / 2)                            # a meta' altezza sopra il tavolo

# ---------------------------------------------------------------------------------------------
# D. punto di presa: si trova la direzione orizzontale dall’oggetto alla persona, si cammina dal centro dell’oggetto in quella direzione fino al bordo, quel punto sul bordo è il punto di presa.
# Dal 2 dicembre la presa e' sul lato DESTRO dell'oggetto visto dalla persona (la mano destra lo prende di fianco, piu'
# naturale che sul lato rivolto alla persona): si cammina nella direzione destra = (persona -> oggetto) x su.
centro_persona = np.load(f"export/{SEQ}_smpl_f000.npz")["articolazioni"][0]     # bacino dell'avatar, da posiziona.py
verso = centro_persona - centro_scatola                                     # direzione da scatola a persona
verso -= (verso @ normale) * normale                                        # solo la parte orizzontale
verso /= np.linalg.norm(verso)
verso = np.cross(-verso, normale)                                           # destra della persona che guarda l'oggetto
if min(dimensioni[:2]) > 0.85 * max(dimensioni[:2]):                        # se l'oggetto è tondo (dimensioni sui due assi orizzontali simili)
    t = dimensioni[:2].mean() / 2                                           # allora la distanza è il raggio
else:
    l = np.abs(assi[:, :2].T @ verso)                                       # il prodotto scalare mi dice le componenti del vettore verso sugli assi
    t = min(dimensioni[0] / 2 / max(l[0], 1e-9), dimensioni[1] / 2 / max(l[1], 1e-9)) # ho raggiunto un bordo se la componente è amggiore della metà ella dimensione su quell'asse
punto_presa = centro_scatola + t * verso                                    # calcolo punto preciso dove avviene la presa
avvicinamento = -verso                                                      # la direzione con cui la manoa arriva verso l’oggetto. Servirà per l’animazione

print("centro:", np.round(centro_scatola, 2), " dimensioni (cm):", np.round(dimensioni * cm_per_unita),
      " punto di presa:", np.round(punto_presa, 2),
      f" scala: 1 unita' = {cm_per_unita:.1f} cm; rumore del tavolo: {dispersione_tavolo * cm_per_unita:.2f} cm")
np.savez(f"export/{SEQ}_localizzazione.npz", centro=centro, centro_scatola=centro_scatola, assi=assi,
         dimensioni=dimensioni, normale_tavolo=normale, punto_tavolo=p_tavolo,
         cm_per_unita=cm_per_unita, dispersione_tavolo=dispersione_tavolo,
         punto_presa=punto_presa, avvicinamento=avvicinamento)

# ---------------------------------------------------------------------------------------------
# controllo: assi (rosso, verde = orizzontali; blu = su) e presa (magenta) disegnati su una foto
nome, K, Rv, tv = next(v for v in viste_metriche() if v[0] == VISTA)
V = np.eye(4); V[:3, :3], V[:3, 3] = Rv, tv
foto = imageio.imread(f"{IMMAGINI}/{nome}")
lungo = max(dimensioni)
estremi = np.vstack([centro_scatola, centro_scatola + (assi * dimensioni / 2).T,
                     punto_presa + verso * 0.5 * lungo, punto_presa])
p = estremi @ V[:3, :3].T + V[:3, 3]                                        # mondo -> telecamera
u = K[0, 0] * p[:, 0] / p[:, 2] + K[0, 2]                                   # telecamera -> pixel
v = K[1, 1] * p[:, 1] / p[:, 2] + K[1, 2]
plt.imshow(foto)
for k, colore in enumerate(["red", "lime", "blue"]):
    plt.plot([u[0], u[k + 1]], [v[0], v[k + 1]], c=colore, lw=2)
plt.plot([u[4], u[5]], [v[4], v[5]], c="magenta", lw=2)
plt.scatter(u[5], v[5], s=120, c="magenta", marker="*")
os.makedirs("output/progetto/localizzazione", exist_ok=True)
plt.savefig(f"output/progetto/localizzazione/localizzazione_{SEQ}.png")