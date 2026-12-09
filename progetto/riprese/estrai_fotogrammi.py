"""
estrai_fotogrammi.py - dai video della stanza (A con gli oggetti, B con il tavolo vuoto) le immagini per COLMAP e gsplat.

Il video si legge una volta con ffmpeg, gia' raddrizzato (rotazione del telefono) e ridotto a LARGHEZZA x ALTEZZA.
Per ogni gruppo di OGNI fotogrammi consecutivi si tiene il piu' nitido: nitidezza = varianza del laplaciano
dell'immagine in grigio (alta se ci sono bordi netti, bassa se l'immagine e' mossa o sfocata).
Il nome del file e' l'indice del fotogramma nel video (tempo = indice / 30 s), cosi' si risale sempre al video.

Uscite: data/<SEQ>/immagini/<video>/NNNNN.png e data/<SEQ>/estrazione_<video>.npz (indici e nitidezza dei tenuti).

Uso (ambiente cv, dalla cartella ml-hugs):
    python -m progetto.riprese.estrai_fotogrammi
"""
import os
import subprocess                   # per avviare ffmpeg e leggere i pixel che produce

import imageio.v2 as imageio        # serve solo a salvare i PNG
import numpy as np

SEQ = "stanza2"                     # tutte le uscite vanno in data/stanza2/
VIDEO = {"A": "data/riprese/A_stanza.mp4", "B": "data/riprese/B_tavolo_vuoto.mp4"}   # nome corto del video -> file
LARGHEZZA, ALTEZZA = 1080, 1920     # meta' del 4K verticale
OGNI = 10                           # un fotogramma tenuto ogni OGNI (a 30 fps: 3 al secondo)


def nitidezza(rgb):
    """Varianza del laplaciano (4 vicini meno 4 volte il centro) sull'immagine in grigio."""
    g = rgb.astype(np.float32).mean(2)          # media dei 3 colori = immagine in grigio, in float per fare i conti senza limiti
    lap = g[1:-1, 2:] + g[1:-1, :-2] + g[2:, 1:-1] + g[:-2, 1:-1] - 4 * g[1:-1, 1:-1]   # per ogni pixel: destra + sinistra + sotto + sopra - 4 volte se stesso (vicino a 0 se la zona e' uniforme, grande su un bordo)
    return lap.var()                            # tanti bordi netti = valori molto diversi = varianza alta; immagine mossa = varianza bassa


for nome, percorso in VIDEO.items():            # stesso lavoro prima per A, poi per B
    cartella = f"data/{SEQ}/immagini/{nome}"    # per esempio data/stanza2/immagini/A
    os.makedirs(cartella, exist_ok=True)        # la crea; se c'e' gia' non succede nulla
    # ffmpeg applica da solo la rotazione scritta nel video; "area" riduce mediando i pixel (niente aliasing)
    lettore = subprocess.Popen(["ffmpeg", "-v", "error", "-i", percorso, "-vf", f"scale={LARGHEZZA}:{ALTEZZA}:flags=area", "-f", "rawvideo", "-pix_fmt", "rgb24", "-"], stdout=subprocess.PIPE)   # con "-" ffmpeg non scrive un file ma ci passa i pixel, un fotogramma dopo l'altro
    byte = LARGHEZZA * ALTEZZA * 3              # peso di un fotogramma: 3 byte (rosso, verde, blu) per pixel
    tenuti, nit_tenuti, tutte = [], [], []      # indici salvati, loro nitidezza, nitidezza di tutti i fotogrammi
    migliore, i = None, 0                       # migliore = (nitidezza, indice, immagine) nel gruppo corrente
    while True:
        dati = lettore.stdout.read(byte)        # leggiamo un fotogramma intero
        fine = len(dati) < byte                 # se arriva meno di un fotogramma, il video e' finito
        if not fine:
            rgb = np.frombuffer(dati, np.uint8).reshape(ALTEZZA, LARGHEZZA, 3)   # i byte diventano un'immagine: righe, colonne, 3 colori
            n = nitidezza(rgb)
            tutte.append(n)                     # la teniamo per tutti, anche gli scartati: serve al controllo finale
            if migliore is None or n > migliore[0]:     # primo del gruppo, o piu' nitido del migliore finora
                migliore = (n, i, rgb)
            i += 1                              # indice del prossimo fotogramma
        if migliore is not None and (fine or i % OGNI == 0):    # gruppo finito: si salva il piu' nitido
            imageio.imwrite(f"{cartella}/{migliore[1]:05d}.png", migliore[2])   # nome = indice nel video su 5 cifre, per esempio 01485.png
            tenuti.append(migliore[1]); nit_tenuti.append(migliore[0])
            migliore = None                     # il gruppo successivo riparte da zero
        if fine:
            break                               # l'ultimo gruppo, anche se corto, e' gia' stato salvato qui sopra
    tutte = np.array(tutte)
    np.savez(f"data/{SEQ}/estrazione_{nome}.npz", indici=np.array(tenuti), nitidezza=np.array(nit_tenuti),
             nitidezza_tutti=tutte, ogni=OGNI)  # quali fotogrammi abbiamo tenuto e quanto erano nitidi, per controllarli dopo
    guadagno = np.median(np.array(nit_tenuti) / np.array([tutte[k // OGNI * OGNI:k // OGNI * OGNI + OGNI].mean() for k in tenuti]))   # nitidezza di ogni tenuto diviso la media del suo gruppo (il gruppo di 1485 va da 1480 a 1489), poi la mediana
    print(f"{nome}: {i} fotogrammi letti, {len(tenuti)} tenuti in {cartella}/ "
          f"(nitidezza dei tenuti: mediana {guadagno:.2f} volte la media del loro gruppo)")   # sopra 1 = scegliere il piu' nitido e' servito