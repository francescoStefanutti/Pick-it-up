"""
rimuovi.py - toglie l'oggetto dalla scena e segna la zona da riempire (rimozione, primo gradino).

Ingressi: la scena (export/<SEQ>_scena_gsplat_A_denso.npz, in metri), la selezione (un vero/falso per ogni gaussiana della scena) e la
localizzazione (export/<SEQ>_localizzazione.npz: scatola orientata dell'oggetto, piano del tavolo, rumore del
piano e scala in cm). Ogni gaussiana si descrive rispetto all'oggetto: coordinate nella scatola (lungo, corto, su)
e altezza sul tavolo.
  a. via le gaussiane selezionate;
  b. via anche quelle non selezionate dentro la scatola allargata e sopra lo strato del tavolo: pezzi persi dal
     voto (bordi, ombre sospese);
  c. zona da riempire = il volume della scatola allargata, da SOTTO_CM sotto la superficie del tavolo fino alla cima.
     Dopo a e b dentro restano solo le gaussiane del piano del tavolo (con il suo spessore): si segnano, perche' riempi.py le sostituira' con il tavolo
     vuoto, e si salvano i limiti del volume;
  d. oggetto da trasportare: solo il nucleo delle gaussiane tolte (dentro la scatola dell'oggetto e sopra il
     tavolo); la frangia attorno alla base si toglie ma non si trasporta.
Margine in cm (i percentili 2-98 di localizza.py tagliano un po' i bordi, il margine li copre) e strato del tavolo
dal rumore del piano: nessun valore tarato su una scena precisa.

Telecamere di controllo da COLMAP in metri (progetto/comune/colmap_metrico.py).

Uso (ambiente cv, dalla cartella ml-hugs), dopo localizza.py:
    python -m progetto.rimozione.rimuovi
"""
import os

import matplotlib.pyplot as plt
import numpy as np
import torch

from progetto.comune.colmap_metrico import camera_gsplat, viste_metriche
from progetto.comune.render_gsplat import gaussians_from_npz, render

SEQ = "stanza2"
MARGINE_CM = 3.0           # di quanto si allarga la scatola per lato, e in alto. la scatola allargata serve a togliere gaussiane non individuate dal voto
MARGINE_TAVOLO_CM = 6.0    # zona orizzontale del piano del tavolo da sostituire (riempi.py) 
N_SIGMA = 2.0              # spessore dello strato del tavolo: N_SIGMA volte il rumore del piano, sopra e sotto
SOTTO_CM = 3.0             # la zona da riempire scende fin qui sotto la superficie: si sostituisce tutto lo spessore del piano
MARGINE_NUCLEO_CM = 1.0    # quanto mi sposto internamente per selezione la scatola dell'oggetto da trasportare
BASE_NUCLEO_CM = 1.5       # e altezza minima sopra il tavolo (base della scatola da trasportare) (sotto e' frangia del tavolo, non si trasporta)
VISTE = ["A/00000.png", "A/01439.png"]   # telecamere di controllo (foto di A)
BIANCO = torch.ones(3, device="cuda") # lo sfondo del rendering

scena = np.load(f"export/{SEQ}_scena_gsplat_A_denso.npz")
scelti = np.load(f"export/{SEQ}_selezione.npy")               # gaussiane scelte dal voto
loc = np.load(f"export/{SEQ}_localizzazione.npz")             # dati in uscita da localizzazione, ci dice dimensioni ecc di oggetto e tavolo
centro, assi, dimensioni = loc["centro_scatola"], loc["assi"], loc["dimensioni"]
normale, p_tavolo = loc["normale_tavolo"], loc["punto_tavolo"]  # P_tavolo: un punto qualsiasi del piano del tavolo
cm_per_unita = float(loc["cm_per_unita"])                       # quanti cm vale un'unità della scena, per. In questo caso la scena e' gia' in metri (grazie a conversione di metro), quindi vale 100; si legge da loc per funzionare con qualsiasi scala
margine = MARGINE_CM / cm_per_unita                             # i 3 cm in metri (0.03), per confrontarli con le posizioni delle gaussiane
spessore = N_SIGMA * float(loc["dispersione_tavolo"])

# ogni gaussiana rispetto all'oggetto
xyz = scena["scene_xyz"]                        # centri delle gaussiane della scena
q = (xyz - centro) @ assi                       # coordinate rispetto a sistema di riferimento della scatola: colonne lungo, corto, su
h = (xyz - p_tavolo) @ normale                  # altezza sul piano del tavolo
mezze = dimensioni[:2] / 2 + margine            # mezze dimensioni orizzontali della scatola allargata
cima = dimensioni[2] + margine                  # dimensioni[2] = altezza dell'oggetto dal tavolo alla cima
impronta = (np.abs(q[:, 0]) <= mezze[0]) & (np.abs(q[:, 1]) <= mezze[1])   # gaussiane sopra o sotto la base allargata, non consideriamo quindi limiti d'altezza (la colonna infinita)
mezze_tavolo = dimensioni[:2] / 2 + MARGINE_TAVOLO_CM / cm_per_unita     # impronta piu' larga per il piano da sostituire
impronta_tavolo = (np.abs(q[:, 0]) <= mezze_tavolo[0]) & (np.abs(q[:, 1]) <= mezze_tavolo[1])

a = scelti                                                          # gaussiane scelte dal voto. non quelle che erano rimaste dal filtro fatto in localizzazione. il filtro fatto serviva per calcolare gli assi e altri parametri, non per modificare la maschera che arrivava qua in rimozione
b = ~scelti & impronta & (h > spessore) & (h < cima)                # gaussiane non scelte dal voto, ma che stanno sopra lo strato del tavolo. gaussiane dell'oggetto ma che non erano state prese dal voto
tolte = a | b                                                       # le tolgo entrambe
fondo = -SOTTO_CM / cm_per_unita                                    # fondo della zona da riempire, sotto la superficie del tavolo
c = ~tolte & impronta_tavolo & (h >= fondo) & (h <= spessore)       # il piano del tavolo sotto l'oggetto, con il suo spessore (la macchia mai vista). Non si tolgono qui, perché altrimenti resterebbe un buco: riempi.py le sostituira'
resta = ~tolte                                                      # quelle che rimangono nella scena
print(f"margine {MARGINE_CM:.1f} cm (tavolo {MARGINE_TAVOLO_CM:.1f} cm), strato del tavolo +/- {spessore * cm_per_unita:.2f} cm\n"
      f"a. selezionate tolte: {a.sum()}\nb. non selezionate tolte (nella scatola allargata): {b.sum()}\n"
      f"c. gaussiane del tavolo nella zona da riempire: {c.sum()}\nrestano {resta.sum()} gaussiane su {len(xyz)}")

# scena senza oggetto con gli stessi campi della scena A_denso (la legge render_gsplat), e la zona da riempire
np.savez(f"export/{SEQ}_scena_senza_oggetto.npz",
         **{k: scena[k][resta] if scena[k].ndim > 0 and len(scena[k]) == len(xyz) else scena[k] for k in scena.files})
np.savez(f"export/{SEQ}_zona_da_riempire.npz", tavolo_da_sostituire=c[resta], tolte=tolte, centro_scatola=centro,   # È tutto quello che servirà a riempi.py
         assi=assi, mezze_dimensioni=mezze_tavolo, fondo=fondo, cima=cima, normale_tavolo=normale,
         punto_tavolo=p_tavolo, margine=margine, spessore=spessore, cm_per_unita=cm_per_unita)
# d. oggetto da trasportare: solo il nucleo delle gaussiane tolte. La frangia attorno alla base (tavolo, ombra di
#    contatto, rumore del piano) si toglie ma non si porta via con l'oggetto: nucleo = dentro la scatola dell'oggetto
#    con un margine piccolo (i percentili di localizza.py tagliano un po' i bordi) e sopra lo strato del tavolo
#    di BASE_NUCLEO_CM. Stessi campi della scena: lo usera' il trasporto (video.py)
nucleo = (tolte & (np.abs(q[:, 0]) <= dimensioni[0] / 2 + MARGINE_NUCLEO_CM / cm_per_unita)
          & (np.abs(q[:, 1]) <= dimensioni[1] / 2 + MARGINE_NUCLEO_CM / cm_per_unita) & (h > BASE_NUCLEO_CM / cm_per_unita))
print(f"d. oggetto da trasportare: {nucleo.sum()} gaussiane; tolte ma non trasportate (frangia sul tavolo): {(tolte & ~nucleo).sum()}")
np.savez(f"export/{SEQ}_oggetto.npz",
         **{k: scena[k][nucleo] if scena[k].ndim > 0 and len(scena[k]) == len(xyz) else scena[k] for k in scena.files})


# controllo: prima e dopo da due telecamere, con il contorno della zona (impronta allargata sul tavolo)
prima = gaussians_from_npz(scena, "scene")
dopo = gaussians_from_npz(np.load(f"export/{SEQ}_scena_senza_oggetto.npz"), "scene")
sul_tavolo = centro - ((centro - p_tavolo) @ normale) * normale                # centro della base, sul piano
angoli = np.array([sul_tavolo + s0 * mezze[0] * assi[:, 0] + s1 * mezze[1] * assi[:, 1]
                   for s0, s1 in [(1, 1), (1, -1), (-1, -1), (-1, 1), (1, 1)]])   # rettangolo chiuso
fig, riquadri = plt.subplots(2, 2, figsize=(12, 9))
for riga, vista in zip(riquadri, VISTE):
    cam = camera_gsplat(*next(v[1:] for v in viste_metriche() if v[0] == vista))
    V, K = cam["viewmat"].cpu().numpy(), cam["K"].cpu().numpy()
    p = angoli @ V[:3, :3].T + V[:3, 3]                                      # mondo -> telecamera
    u = K[0, 0] * p[:, 0] / p[:, 2] + K[0, 2] - 0.5                          # telecamera -> pixel (-0.5: da gsplat
    v = K[1, 1] * p[:, 1] / p[:, 2] + K[1, 2] - 0.5                          # a matplotlib, centro del pixel)
    larghezza = max(np.ptp(u), np.ptp(v))
    for riquadro, gaussiane, titolo in zip(riga, [prima, dopo], ["prima", "dopo la rimozione"]):
        immagine, _, _ = render([gaussiane], cam, BIANCO, 0)
        riquadro.imshow(immagine.cpu().numpy())
        riquadro.plot(u, v, c="magenta", lw=2)
        riquadro.set_xlim(u.min() - larghezza, u.max() + larghezza)
        riquadro.set_ylim(v.max() + larghezza, v.min() - 1.5 * larghezza)
        riquadro.set_title(f"{vista}: {titolo}")
        riquadro.axis("off")
os.makedirs("output/progetto/rimozione", exist_ok=True)
plt.savefig(f"output/progetto/rimozione/rimozione_{SEQ}.png", bbox_inches="tight", dpi=80)
print(f"salvati export/{SEQ}_scena_senza_oggetto.npz, export/{SEQ}_zona_da_riempire.npz, export/{SEQ}_oggetto.npz "
      f"e output/progetto/rimozione/rimozione_{SEQ}.png")
