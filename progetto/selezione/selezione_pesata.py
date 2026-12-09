# Uso (ambiente cv, dalla cartella ml-hugs), dopo voto_pesato.py:
#     python -m progetto.selezione.selezione_pesata <oggetto> <soglia> <peso minimo>
#     es.: python -m progetto.selezione.selezione_pesata borraccia 0.5 0
# Rifa' solo la scelta dai pesi salvati (export/stanza2_pesi_<oggetto>.npz), senza ricalcolare i gradienti.
# Con soglia 0.5 e peso minimo 0 la scelta e' la stessa di voto_pesato.py (dentro > fuori).
import numpy as np
import sys
#fondamentalmente dentro e fuori sono quanto pesa la gaussiana dentro e fuori dall'oggetto,
#ma non è ancora una selezione, dobbiamo renderla booleana
oggetto = sys.argv[1]
soglia = float(sys.argv[2])
peso_min = float(sys.argv[3])

pesi = np.load(f"export/stanza2_pesi_{oggetto}.npz")
dentro = pesi["dentro"]
fuori = pesi["fuori"]
totale = dentro + fuori
score = dentro / np.maximum(totale, 1e-9)

scelti = (score >= soglia) & (totale > peso_min)
print(f"soglia {soglia}, peso minimo {peso_min}, scelte: {scelti.sum()}")
np.save(f"export/stanza2_selezione_pesato_{soglia}_{peso_min}.npy", scelti)
semplice = np.load("export/stanza2_selezione_voto.npy")
print("scelte dal semplice:", semplice.sum())
print("di queste, scelte anche dal pesato:", (semplice & scelti).sum())
print("score mediano sulle scelte del semplice:", np.median(score[semplice]))
print("peso totale mediano sulle scelte del semplice:", np.median(totale[semplice]))

# Il voto semplice sceglie una gaussiana se cade dentro la maschera, e basta.
# Il voto pesato la sceglie se contribuisce davvero al render dentro la maschera.
# Molte gaussiane sono quasi trasparenti o minuscole: nell'immagine non si vedono,
# ma i loro centri cadono comunque dentro la maschera. Il semplice le prende, il pesato le ignora,
# perché il loro contributo è praticamente zero.
# L'IoU sui punti però conta ogni gaussiana come una, importante o no.
# Così il pesato "perde" circa il 40% dei punti pur avendo preso tutte quelle che si vedono.
# In pratica la metrica premia il metodo che somiglia di più a come è fatta la metrica stessa
# (contare i punti nella maschera), non quello che descrive meglio ciò che si vede.
