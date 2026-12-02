"""
denso.py - COLMAP denso (patch match stereo, sulla GPU) per le immagini di una cartella di stanza2: mappe di
profondita' per la variante _denso di addestra_scena.py (punti iniziali, perdita sulla profondita').

Spazio di lavoro data/<SEQ>/colmap/denso: immagini raddrizzate e modello in metri (collegamenti), quindi le
profondita' escono gia' in metri. Passi:
  1. viste vicine scelte a mano: per ogni immagine della cartella le VICINE immagini della STESSA cartella con piu'
     punti di COLMAP in comune (le immagini di B hanno il tavolo vuoto: come vicine di A darebbero profondita'
     sbagliate attorno agli oggetti);
  2. passata fotometrica su tutte le immagini della cartella (immagini ridotte a LATO_MAX pixel di lato lungo);
  3. passata geometrica (coerenza tra le profondita' delle vicine, con filtro) su una immagine ogni OGNI, quelle che
     addestra_scena.py usa per i punti iniziali.
Uscite: stereo/depth_maps/<cartella>/<nome>.photometric.bin e .geometric.bin (formato di COLMAP).

Uso (ambiente colmap, dalla cartella ml-hugs; serve la GPU), dopo progetto.riferimento.metro:
    python -m progetto.colmap.denso
"""
import os
import time

import pycolmap

SEQ = "stanza2"
CARTELLA = os.environ.get("CARTELLA", "A")
LATO_MAX = 1000          # pixel del lato lungo per il patch match (1080x1928 -> 560x1000)
VICINE = 10              # viste vicine per immagine
OGNI = 4                 # passata geometrica: una immagine ogni OGNI (come OGNI in addestra_scena.py)
c = f"data/{SEQ}/colmap"
W = f"{c}/denso"

# spazio di lavoro: collegamenti alle immagini raddrizzate e al modello in metri
os.makedirs(f"{W}/stereo", exist_ok=True)
for nome, sorgente in [("images", "../raddrizzate/images"), ("sparse", "../metrico")]:
    if not os.path.exists(f"{W}/{nome}"):
        os.symlink(sorgente, f"{W}/{nome}")
for sotto in ("depth_maps", "normal_maps", "consistency_graphs"):
    os.makedirs(f"{W}/stereo/{sotto}/{CARTELLA}", exist_ok=True)

# 1. viste vicine: punti in comune tra le immagini della cartella (dalle tracce di points3D.txt)
nomi = {int(r[0]): r[9] for r in [l.split() for l in open(f"{c}/metrico/images.txt") if not l.startswith("#")][::2]}
mie = {i for i, n in nomi.items() if n.startswith(f"{CARTELLA}/")}
comuni = {i: {} for i in mie}
for l in open(f"{c}/metrico/points3D.txt"):
    if l.startswith("#"):
        continue
    traccia = sorted({int(x) for x in l.split()[8::2]} & mie)
    for a in traccia:
        for b in traccia:
            if a != b:
                comuni[a][b] = comuni[a].get(b, 0) + 1
ordinate = sorted(mie, key=lambda i: nomi[i])
vicine = {i: sorted(comuni[i], key=comuni[i].get, reverse=True)[:VICINE] for i in ordinate}


def scrivi_cfg(riferimenti, percorso):
    """patch-match.cfg: per ogni immagine di riferimento, il nome e la lista delle sue vicine."""
    with open(percorso, "w") as f:
        for i in riferimenti:
            f.write(f"{nomi[i]}\n{', '.join(nomi[j] for j in vicine[i])}\n")


opzioni = pycolmap.PatchMatchOptions()
opzioni.max_image_size = LATO_MAX
# 2. passata fotometrica su tutte
scrivi_cfg(ordinate, f"{W}/stereo/patch-match.cfg")
opzioni.geom_consistency = False
inizio = time.time()
pycolmap.patch_match_stereo(W, options=opzioni, config_path=f"{W}/stereo/patch-match.cfg")
print(f"2. fotometrica: {len(ordinate)} immagini in {time.time() - inizio:.0f} s")
# 3. passata geometrica su una ogni OGNI
scrivi_cfg(ordinate[::OGNI], f"{W}/stereo/patch-match-geometrica.cfg")
opzioni.geom_consistency = True
opzioni.filter = True
inizio = time.time()
pycolmap.patch_match_stereo(W, options=opzioni, config_path=f"{W}/stereo/patch-match-geometrica.cfg")
print(f"3. geometrica: {len(ordinate[::OGNI])} immagini in {time.time() - inizio:.0f} s")
fatte = [n for n in os.listdir(f"{W}/stereo/depth_maps/{CARTELLA}") if n.endswith(".geometric.bin")]
print(f"mappe geometriche in {W}/stereo/depth_maps/{CARTELLA}/: {len(fatte)}")
