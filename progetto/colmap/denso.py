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
CARTELLA = os.environ.get("CARTELLA", "A")      # lavoriamo solo su cartella A perchè cartella B ha tavolo vuoto quindi confronteremmo con profondità sbagliate
LATO_MAX = 1000          # PatchMatch lavora su foto ridotte a 1000 px di lato lungo (più veloce)
VICINE = 10              # viste vicine per immagine (per confrontare)
OGNI = 4                 # passata geometrica: una immagine ogni OGNI (come OGNI in addestra_scena.py)
c = f"data/{SEQ}/colmap" # abbreviazione della cartella di COLMAP
W = f"{c}/denso"         # lo spazio di lavoro (W sta per workspace)

# spazio di lavoro: collegamenti alle immagini raddrizzate e al modello in metri
# serve spazio di lavoro perchè PatchMatch di COLMAP si aspetta una cartella con una struttura fissa:
os.makedirs(f"{W}/stereo", exist_ok=True)       # crea la cartella stereo
 # invece di copiare migliaia di immagini crea due collegamenti con symlink
for nome, sorgente in [("images", "../raddrizzate/images"), ("sparse", "../metrico")]:      # images punta alle foto raddrizzate (comap vuole camer pinhole), sparse punta al modello metrico così abbiamo uscita in metri
    if not os.path.exists(f"{W}/{nome}"):
        os.symlink(sorgente, f"{W}/{nome}") 
for sotto in ("depth_maps", "normal_maps", "consistency_graphs"):       # crea le tre sottocartelle di uscita
    os.makedirs(f"{W}/stereo/{sotto}/{CARTELLA}", exist_ok=True)

# 1. la scelta delle viste vicine
# Obiettivo: per ogni foto di A trovare le 10 foto di A che vedono di più la stessa zona.
# Criterio: due foto si somigliano tanto quanti sono i punti 3D che vedono entrambe.
nomi = {int(r[0]): r[9] for r in [l.split() for l in open(f"{c}/metrico/images.txt") if not l.startswith("#")][::2]}        # prende nome dell'immagine
mie = {i for i, n in nomi.items() if n.startswith(f"{CARTELLA}/")}  # si tengono solo le foto della cartella A
comuni = {i: {} for i in mie}                          # Si prepara una tabella vuota: per ogni foto, un dizionario che dirà "con la foto b ho N punti in comune".
for l in open(f"{c}/metrico/points3D.txt"):                     # itero sui punti colmap
    if l.startswith("#"):
        continue
    traccia = sorted({int(x) for x in l.split()[8::2]} & mie)   # prende solo gli ID delle foto che vedono il punto e creoq quindi l'elenco delle foto di A che vedono questo punto.
    # voglio contare quante volte due foto vedono lo stesso punto.
    for a in traccia:   
        for b in traccia:       # prendo due foto diverse della traccia
            if a != b:
                comuni[a][b] = comuni[a].get(b, 0) + 1      # aggiungo che hanno una combinazione
ordinate = sorted(mie, key=lambda i: nomi[i])               # Gli ID vengono ordinati per nome
vicine = {i: sorted(comuni[i], key=comuni[i].get, reverse=True)[:VICINE] for i in ordinate}   # mette le altre foto in ordine di punti in comune, dal più alto; e tiene le prime 10.


def scrivi_cfg(riferimenti, percorso):          # riferimenti: per quali foto calcolare la profondità. Cambia fra le due passate.
    """patch-match.cfg: per ogni immagine di riferimento, il nome e la lista delle sue vicine."""
    with open(percorso, "w") as f:
        for i in riferimenti:
            f.write(f"{nomi[i]}\n{', '.join(nomi[j] for j in vicine[i])}\n")


opzioni = pycolmap.PatchMatchOptions()          # Si crea l'oggetto con tutte le impostazioni di default di PatchMatch.
opzioni.max_image_size = LATO_MAX               # Si cambia solo la dimensione: le foto vengono ridotte a 1000 px di lato lungo

# 2. passata fotometrica su tutte
scrivi_cfg(ordinate, f"{W}/stereo/patch-match.cfg")     # riferimenti = TUTTE le foto di A
opzioni.geom_consistency = False                        # confronto solo usando somiglianza fra i colori
inizio = time.time()
pycolmap.patch_match_stereo(W, options=opzioni, config_path=f"{W}/stereo/patch-match.cfg")      # il calcolo vero, sulla GPU:
print(f"2. fotometrica: {len(ordinate)} immagini in {time.time() - inizio:.0f} s")

# 3. passata geometrica su una ogni OGNI
scrivi_cfg(ordinate[::OGNI], f"{W}/stereo/patch-match-geometrica.cfg")      # riferimenti: una foto ogni 4, in ordine di video
opzioni.geom_consistency = True                         # oltre ai colori controlla che la profondità del pixel, proiettata nella vicina
opzioni.filter = True                                   # alla fine cancella i pixel che non sono confermati da abbastanza vicine
inizio = time.time()
pycolmap.patch_match_stereo(W, options=opzioni, config_path=f"{W}/stereo/patch-match-geometrica.cfg")
print(f"3. geometrica: {len(ordinate[::OGNI])} immagini in {time.time() - inizio:.0f} s")
fatte = [n for n in os.listdir(f"{W}/stereo/depth_maps/{CARTELLA}") if n.endswith(".geometric.bin")]
print(f"mappe geometriche in {W}/stereo/depth_maps/{CARTELLA}/: {len(fatte)}")
