"""
riempi.py - riempie la zona sotto l'oggetto tolto con le gaussiane dello splat del tavolo vuoto (riempimento, gradino 3).

Ingressi: la scena senza oggetto e la zona da riempire (rimuovi.py), lo splat del tavolo vuoto gia' nel sistema della
scena (addestra_scena.py con SORGENTE = "tavolo_vuoto", telecamere da allinea_tavolo.py).
Zona = impronta allargata dell'oggetto (scatola di localizza.py + margine di rimuovi.py), dallo strato del tavolo alla
cima. Passi:
  1. anello di confronto attorno all'impronta (da ANELLO_DA_CM a ANELLO_A_CM fuori), gaussiane solide del piano:
     a. altezza: differenza tra le mediane delle altezze sul tavolo nei due splat -> si sposta il tavolo vuoto lungo
        la normale (l'allineamento delle telecamere lascia qualche mm);
     b. colore: rapporto, canale per canale, tra le mediane dei colori base nei due splat -> si correggono i colori
        delle gaussiane aggiunte (i due video hanno luce ed esposizione un po' diverse);
  2. dalla scena si tolgono le gaussiane del piano del tavolo nella zona, segnate da rimuovi.py (la macchia mai vista);
  3. dallo splat del tavolo vuoto si prendono le gaussiane dello stesso volume e si aggiungono, APPIATTITE nello strato
     del piano (+/- spessore di rimuovi.py): B ha un piano "spesso" (gaussiane fino a 5-7 cm sopra il tavolo) che
     coprirebbe la base dell'oggetto trasportato. Centro: l'altezza sul piano si limita a +/- spessore; forma:
     Sigma' = P Sigma P + s^2 n n^T (P = proiezione sul piano, n = normale, s = deviazione verticale limitata a
     spessore / 2), poi di nuovo scale e quaternione con gli autovettori. Colore e opacita' restano. Sopra
     ALTEZZA_B_CM non si prende niente (nuvole di B, non tavolo);
  4. immagine di controllo da due viste: scena con l'oggetto, senza oggetto, riempita.
Uscita: export/<SEQ>_scena_riempita.npz, con gli stessi campi della scena.

stanza2 (SEQ=stanza2): tavolo vuoto = splat di B (stesso COLMAP di A, gia' in metri: niente allinea_tavolo.py),
scena con l'oggetto = A_denso, telecamere di controllo da COLMAP in metri.

Uso (ambiente cv, dalla cartella ml-hugs), dopo rimuovi.py e lo splat del tavolo vuoto:
    python -m progetto.riempimento.riempi
    SEQ=stanza2 python -m progetto.riempimento.riempi
"""
import os

import matplotlib.pyplot as plt
import numpy as np
import torch

from progetto.comune.colmap_metrico import camera_gsplat, viste_metriche
from progetto.comune.render_gsplat import camera_from_npz, covariances, gaussians_from_npz, render

SEQ = os.environ.get("SEQ", "stanza")
METRICO = SEQ == "stanza2"   # scena in metri, riferimento di metro.py
ANELLO_DA_CM, ANELLO_A_CM = 3.0, 15.0   # anello di confronto: quanto fuori dall'impronta comincia e finisce
ALTEZZA_B_CM = 10.0                     # da B si prendono solo gaussiane fino a qui sopra il piano: piu' in alto non e' tavolo
                                        # (in stanza2 il piano spesso arriva a 8 cm, poi nuvole di B tra 21 e 30 cm)
STRATO_CM = 2.0                         # nell'anello si considerano solo le gaussiane entro 2 cm dal piano del tavolo verticalmente
VISTE = ["A/00000.png", "A/01439.png"] if METRICO else [30, 120]
SCENA_CON_OGGETTO = f"export/{SEQ}_scena_gsplat_A_denso.npz" if METRICO else f"export/{SEQ}_scena.npz"
TAVOLO_VUOTO = f"export/{SEQ}_scena_gsplat_B.npz" if METRICO else f"export/{SEQ}_scena_gsplat_tavolo_vuoto.npz"
C0 = 0.28209479177387814                # armonica sferica di grado 0: colore base = 0,5 + C0 * sh0
BIANCO = torch.ones(3, device="cuda")

zona = np.load(f"export/{SEQ}_zona_da_riempire.npz")                                    # zona da riempire
centro, assi, mezze = zona["centro_scatola"], zona["assi"], zona["mezze_dimensioni"]    # dati della scatola dell'oggetto
n, p0, cm = zona["normale_tavolo"], zona["punto_tavolo"], float(zona["cm_per_unita"])   # dati del tavolo e la scala
fondo, cima = float(zona["fondo"]), float(zona["cima"])                                 # i limiti verticali del volume misurati come altezza sul tavolo
scena = dict(np.load(f"export/{SEQ}_scena_senza_oggetto.npz"))                          # scena stanza senza rotolo ( ma con la macchia da coprire)
vuoto = dict(np.load(TAVOLO_VUOTO))                    # splat del tavolo vuoto
# dict restituisce un oggetto speciale che legge i campi dal disco solo quando servono e non si può modificare


# posizione descrive ogni gaussiana con "quanto fuori dal buco" e "quanto sopra il tavolo"; anello usa questi due numeri per scegliere le gaussiane del tavolo attorno al buco, che servono per il confronto del pezzo 4.

def posizione(xyz):
    """Coordinate rispetto alla zona: distanza fuori dall'impronta (0 dentro) e altezza sul tavolo."""
    q = (xyz - centro) @ assi            # gaussiane in riferimento oggetto: quanto lungo, quanto corto, quanto su
    fuori = np.linalg.norm(np.maximum(np.abs(q[:, :2]) - mezze, 0), axis=1)     # quanto una guassiana sta fuori dalla scatola dell'oggetto
    return fuori, (xyz - p0) @ n    # distanza dalla scatola della gaussiana, altezza sopra il tavolo


def anello(g):
    """Data una scena g, restituisce un vero/falso per ogni gaussiana: vero se è una gaussiana del piano del tavolo nell'anello attorno al buco."""
    fuori, h = posizione(g["scene_xyz"])
    return ((fuori > ANELLO_DA_CM / cm) & (fuori < ANELLO_A_CM / cm) & (np.abs(h) < STRATO_CM / cm) & (g["scene_opacity"][:, 0] > 0.5))


# 1. confronto nell'anello: altezza e colore
a_s, a_v = anello(scena), anello(vuoto)         # le due maschere per ciascuna scena per individuare le guawssiane nell'anello
h_s, h_v = posizione(scena["scene_xyz"][a_s])[1], posizione(vuoto["scene_xyz"][a_v])[1]     # altezza delle gaussiane degli anelli di ciascuna scena
dh = np.median(h_s) - np.median(h_v)            # la differenza tra le mediane: di quanto il piano del tavolo vuoto sta più in basso (o più in alto) di quello della scena.
colore = lambda g, m: 0.5 + C0 * g["scene_shs"][m, 0]                  # conversione coefficiente sh0 colore delle gaussiane scelte
guadagno = np.median(colore(scena, a_s), 0) / np.median(colore(vuoto, a_v), 0)  # rapporto tra il colore del tavolo nella scena e quello nel tavolo vuoto.
print(f"anello: {a_s.sum()} gaussiane della scena, {a_v.sum()} del tavolo vuoto")
print(f"altezza: tavolo vuoto spostato di {dh * cm * 10:+.1f} mm lungo la normale")
print(f"colore: guadagno per canale R G B = {np.round(guadagno, 3)}")

# 2. via la macchia: le gaussiane del piano del tavolo nella zona, segnate da rimuovi.py
via = zona["tavolo_da_sostituire"]          # da rimuovi.py prendo le gaussiane da togliere
resta = {k: v[~via] if v.ndim > 0 and len(v) == len(via) else v for k, v in scena.items()}  # tengo tutte le guassiane tranne quelle

# 3. le gaussiane del tavolo vuoto nello stesso volume, spostate e con il colore corretto
xyz_v = vuoto["scene_xyz"] + dh * n                 # sposto tutte le gaussiane tavolo vuoto ad altezza giuste
fuori, h = posizione(xyz_v)                         # calcolo per ogni guassiana quanto sta fuori dall'impornta e quanto su
dentro = (fuori == 0) & (h >= fondo) & (h <= min(cima, ALTEZZA_B_CM / cm))  # prendo solo quelle che stanno dentro l'improtna e tra cima e fondo, è quindi volume di tutta la scatola dell'oggetto
nuove = {k: v[dentro].copy() if v.ndim > 0 and len(v) == len(dentro) else v for k, v in vuoto.items()} # dizionario per guassiane che stanno dentro
nuove["scene_xyz"] = xyz_v[dentro]                  # posizioni di gaussiane che stanno dentro


def quaternione(R):
    """Matrice di rotazione 3x3 (determinante +1) -> quaternione wxyz."""
    w = np.sqrt(max(0.0, 1 + np.trace(R))) / 2
    x = np.copysign(np.sqrt(max(0.0, 1 + R[0, 0] - R[1, 1] - R[2, 2])) / 2, R[2, 1] - R[1, 2])
    y = np.copysign(np.sqrt(max(0.0, 1 - R[0, 0] + R[1, 1] - R[2, 2])) / 2, R[0, 2] - R[2, 0])
    z = np.copysign(np.sqrt(max(0.0, 1 - R[0, 0] - R[1, 1] + R[2, 2])) / 2, R[1, 0] - R[0, 1])
    return np.array([w, x, y, z])


# appiattimento nello strato del piano: centro dentro +/- spessore, estensione verticale al piu' spessore / 2
spessore = float(zona["spessore"])
h_n = (nuove["scene_xyz"] - p0) @ n
nuove["scene_xyz"] = nuove["scene_xyz"] - np.outer(h_n - np.clip(h_n, -spessore, spessore), n)
Sigma = covariances(torch.from_numpy(np.abs(nuove["scene_scales"])).float(),
                    torch.from_numpy(nuove["scene_rotq"]).float()).double().numpy()
P = np.eye(3) - np.outer(n, n)
verticale = np.minimum(np.sqrt(np.einsum("i,nij,j->n", n, Sigma, n)), spessore / 2)    # deviazione lungo la normale
Sigma = P @ Sigma @ P + verticale[:, None, None] ** 2 * np.outer(n, n)
valori, vettori = np.linalg.eigh(Sigma)
vettori[np.linalg.det(vettori) < 0, :, 0] *= -1                    # rotazione vera (determinante +1)
nuove["scene_scales"] = np.sqrt(np.maximum(valori, 1e-12)).astype(np.float32)
nuove["scene_rotq"] = np.array([quaternione(V) for V in vettori], np.float32)
print(f"appiattite {len(h_n)} gaussiane di B: altezza sul piano prima {h_n.min() * cm:+.1f}..{h_n.max() * cm:+.1f} cm, "
      f"ora entro +/- {spessore * cm:.1f} cm")

base = np.clip(colore(nuove, slice(None)) * guadagno, 0, 1)    # colore base di tutte le gaussiane incollate moltiplicato per il guadagno per renderlo uguale al tavolo della scena
nuove["scene_shs"][:, 0] = (base - 0.5) / C0                   # converto colore di nuovo a sh0
nuove["scene_shs"][:, 1:] *= guadagno                          # coefficienti delle armoniche sferiche che dipendono dalla direzione, scalati allo stesso modo

# La scena riempita, le gaussiane di resta più quelle di nuove
riempita = {k: np.concatenate([resta[k], nuove[k]]) if resta[k].ndim > 0 and len(resta[k]) == len(resta["scene_xyz"])
            else resta[k] for k in resta}
np.savez(f"export/{SEQ}_scena_riempita.npz", **riempita)
print(f"tolte {via.sum()} gaussiane della macchia, aggiunte {dentro.sum()} del tavolo vuoto -> "
      f"export/{SEQ}_scena_riempita.npz ({len(riempita['scene_xyz'])} gaussiane)")

# 4. controllo: scena con l'oggetto, senza oggetto, riempita, da due viste, attorno alla zona
gruppi = [("con l'oggetto", np.load(SCENA_CON_OGGETTO)), ("senza oggetto", scena), ("riempita", riempita)]
angoli = np.array([centro - ((centro - p0) @ n) * n + s0 * mezze[0] * assi[:, 0] + s1 * mezze[1] * assi[:, 1]
                   for s0, s1 in [(1, 1), (1, -1), (-1, -1), (-1, 1), (1, 1)]])
fig, riquadri = plt.subplots(len(VISTE), 3, figsize=(15, 5 * len(VISTE)))
for riga, vista in zip(riquadri, VISTE):
    if METRICO:
        cam = camera_gsplat(*next(v[1:] for v in viste_metriche() if v[0] == vista))
    else:
        cam = camera_from_npz(np.load(f"export/{SEQ}_fotogrammi/{vista:05d}.npz"))
    V, K = cam["viewmat"].cpu().numpy(), cam["K"].cpu().numpy()
    q = angoli @ V[:3, :3].T + V[:3, 3]
    u, v = K[0, 0] * q[:, 0] / q[:, 2] + K[0, 2] - 0.5, K[1, 1] * q[:, 1] / q[:, 2] + K[1, 2] - 0.5
    lato = 1.3 * max(np.ptp(u), np.ptp(v))                             # inquadratura stretta attorno alla zona
    for riquadro, (titolo, g) in zip(riga, gruppi):
        immagine = render([gaussians_from_npz(g, "scene")], cam, BIANCO, int(g["scene_sh_degree"]))[0]
        riquadro.imshow(immagine.cpu().numpy())
        riquadro.plot(u, v, c="magenta", lw=1, ls="--")
        riquadro.set_xlim(u.mean() - lato, u.mean() + lato); riquadro.set_ylim(v.mean() + lato, v.mean() - lato)
        riquadro.set_title(f"{vista}: {titolo}")
        riquadro.axis("off")
os.makedirs("output/progetto/riempimento", exist_ok=True)
plt.savefig(f"output/progetto/riempimento/riempimento_{SEQ}.png", bbox_inches="tight", dpi=80)
print(f"immagine: output/progetto/riempimento/riempimento_{SEQ}.png")
