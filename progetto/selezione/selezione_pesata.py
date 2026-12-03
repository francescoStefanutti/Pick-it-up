import numpy as np
import os
import sys
#fondamentalmente dentro e fuori sono quanto pesa la gaussiana dentro e fuori dall'oggetto,
#ma non è ancora una selezione, dobbiamo renderla booleana 
cartella = os.path.expanduser("~/Downloads/stanza2_pesi_borraccia")
soglia = float(sys.argv[1])
peso_min = float(sys.argv[2])

dentro = np.load(f"{cartella}/dentro.npy")
fuori = np.load(f"{cartella}/fuori.npy")
totale = dentro + fuori
score = dentro / np.maximum(totale, 1e-9)

scelti = (score >= soglia) & (totale > peso_min)
print(f"soglia {soglia}, peso minimo {peso_min}, scelte: {scelti.sum()}")
np.save(f"stanza/scelti_pesato_{soglia}_{peso_min}.npy", scelti)
semplice = np.load("stanza/scelti.npy")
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