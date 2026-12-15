"""Per ogni fotogramma esportato del modello 2 (export/stanza_fotogrammi, numeri della prima versione) il fotogramma
della nuova versione piu' vicino nel video. Uso: python mappa.py SCELTI_VECCHI TABELLA_NUOVA USCITA"""
import glob, json, os, sys
import numpy as np
vecchi = json.load(open(sys.argv[1])); nuovi = json.load(open(sys.argv[2]))
fv_nuovi = np.array([t["fotogramma_video"] for t in nuovi])
with open(sys.argv[3], "w") as f:
    for p in sorted(glob.glob("export/stanza_fotogrammi/*.npz")):
        k = int(os.path.basename(p)[:5]); fv = vecchi[k]["fotogramma_video"]
        j = int(np.argmin(np.abs(fv_nuovi - fv)))
        f.write(f"{k} {j} {fv_nuovi[j] - fv}\n")
print("coppie scritte in", sys.argv[3])
