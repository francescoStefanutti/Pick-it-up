"""
metro.py - porta il modello COLMAP di stanza2 in metri, usando il tavolo misurato come righello.

Perche': COLMAP ricostruisce la stanza a meno di una scala (unita' arbitrarie) e con assi orientati a caso. SMPL, e quindi l'avatar, e' in metri: 
con la stanza in metri l'avatar entra con scala 1, e tutte le distanze (margini, errori, sollevamento) si leggono direttamente in centimetri.

Come: i quattro angoli del tavolo, cliccati in alcune foto, si triangolano in 3D (unita' di COLMAP); poi si cerca la similitudine (scala, rotazione, traslazione) 
che li porta sulle loro posizioni misurate col metro, e la si applica a tutto il modello: telecamere e punti.

Riferimento finale (guardando il tavolo come nella prima foto di A):
  - origine nell'angolo del piano davanti a destra (AD);
  - asse x lungo il lato corto (l1) verso il fondo, asse y lungo il lato lungo (l2) verso sinistra, z in su;
  - piano del tavolo a z = 0, pavimento a z = -ALTEZZA; unita': metri.
  Angoli: AD (0, 0), FD (l1, 0), AS (0, l2), FS (l1, l2)   (A/F = avanti/fondo, D/S = destra/sinistra).

Passi:
  1. Triangolazione: ogni angolo, cliccato in 3-5 foto raddrizzate (CLIC), diventa un punto 3D con la DLT. Controllo: distanza in pixel tra il punto riproiettato e ogni clic.
  2. Umeyama: similitudine x_metri = s R x_colmap + t dagli angoli triangolati a quelli misurati.
     Controlli: scarto di ogni angolo in cm, lati e diagonali in cm, rapporto l2/l1 (non dipende dalla scala, quindi controlla la forma del rettangolo ricostruito).
  3. Controlli indipendenti con i punti 3D di COLMAP (non usati per la similitudine): 
     i punti del tavolo devono stare a z ~ 0, quelli del pavimento a -ALTEZZA, e attorno a ogni oggetto ci devono essere punti dove l'abbiamo misurato.
  4. Uscite:
     - data/<SEQ>/colmap/metrico/: lo stesso modello COLMAP (cameras.txt, images.txt, points3D.txt) in metri;
     - export/<SEQ>_riferimento.npz: la similitudine e le misure (tavolo, pavimento, oggetti), per gli altri script;
     - output/progetto/riferimento/metro.png: tavolo e oggetti misurati proiettati su due foto, per controllo a occhio.

Ingressi: il modello raddrizzato di progetto.colmap.congiunto (telecamere PINHOLE, foto senza distorsione).

Uso (ambiente cv, dalla cartella ml-hugs), dopo progetto.colmap.congiunto:
    python -m progetto.riferimento.metro
"""
import os
import shutil

import imageio.v2 as imageio
import matplotlib.pyplot as plt
import numpy as np

SEQ = "stanza2"
MODELLO = f"data/{SEQ}/colmap/raddrizzate/sparse"   # la ricostruzione di colmap raddrizzata da congiunto.py (camera di tipo pinhole)
IMMAGINI = f"data/{SEQ}/colmap/raddrizzate/images"  # i fotogrammi raddrizzatti che arrivano da congiunto.py
USCITA = f"data/{SEQ}/colmap/metrico"

# misure col metro, in cm
L1 = 49.3          # lato corto del tavolo
L2 = 129.0         # lato lungo del tavolo
ALTEZZA = 74.0     # dal pavimento alla superficie del piano
# oggetti: centro della base (x lungo l1 dal bordo davanti, y lungo l2 dal bordo destro) e dimensioni
# (lungo x, lungo y, altezza); la scatola e il flacone hanno il lato lungo parallelo a l2
OGGETTI = {"scatola":   {"centro": (21.0, 29.7),  "dimensioni": (9.0, 10.6, 8.6)},
           "borraccia": {"centro": (21.0, 64.5),  "dimensioni": (7.0, 7.0, 26.4)},
           "flacone":   {"centro": (21.0, 99.3),  "dimensioni": (5.8, 9.5, 22.3)}}
ANGOLI = {"AD": (0.0, 0.0), "FD": (49.3, 0.0), "AS": (0.0, 129.0), "FS": (49.3, 129.0)}

# angoli del piano del tavolo cliccati (u, v) nelle immagini raddrizzate di A. dai click triangoleremo le posizioni in 3d dei vari angoli
CLIC = {"AS": {"A/00000.png": (62, 1010), "A/02983.png": (130, 951), "A/02880.png": (4, 893),
               "A/00449.png": (45, 718), "A/03120.png": (482, 841)},
        "AD": {"A/00000.png": (1053, 1016), "A/02983.png": (832, 1388), "A/02880.png": (944, 1138),
               "A/00449.png": (456, 1475), "A/03120.png": (210, 1557)},
        "FS": {"A/00000.png": (178, 903), "A/02983.png": (445, 887), "A/00604.png": (1012, 700),
               "A/03120.png": (867, 835)},
        "FD": {"A/00000.png": (985, 903), "A/00604.png": (727, 1505), "A/00693.png": (368, 1305)}}
VISTE_CONTROLLO = ["A/00000.png", "A/00604.png"]

# COLMAP salva le rotazioni come quaternioni (4 numeri), mentre per i calcoli servono matrici 3 × 3, quindi servono due funzioni di conversione.

# funzione per andare da quaternione a matrice di rotazione
def rotazione(q):
    w, x, y, z = q
    return np.array([[1 - 2 * (y * y + z * z), 2 * (x * y - z * w), 2 * (x * z + y * w)],
                     [2 * (x * y + z * w), 1 - 2 * (x * x + z * z), 2 * (y * z - x * w)],
                     [2 * (x * z - y * w), 2 * (y * z + x * w), 1 - 2 * (x * x + y * y)]])

#funzione per passare da matrice di rotazione a quaternione
def quaternione(R):
    w = np.sqrt(max(1 + np.trace(R), 1e-12)) / 2
    q = np.array([w, (R[2, 1] - R[1, 2]) / (4 * w), (R[0, 2] - R[2, 0]) / (4 * w), (R[1, 0] - R[0, 1]) / (4 * w)])
    return q / np.linalg.norm(q)


#  ------- lettura e traduzione dei dati di colmap, da testo a variabili usabili --------

# il file cameras.txt di colmap ha struttura:
#   CAMERA_ID, MODEL, WIDTH, HEIGHT, PARAMS[]
#      1      PINHOLE  1080   1928   1580.2 1580.2 540.1 964.3
camere = {}     # creo un dizionario vuoto
for r in [l.split() for l in open(f"{MODELLO}/cameras.txt") if not l.startswith("#")]:       # apro file e leggo riga alla volta (solo quelle che non sono commentate e quindi iniziano con #). split spezza la riga dove ci sono spazi
    fx, fy, cx, cy = map(float, r[4:8])   # prende gli elementi dal 4 al 7 e li salva come parametri, convertendoli comme float da testo
    camere[int(r[0])] = np.array([[fx, 0, cx], [0, fy, cy], [0, 0, 1]])         # int(r[0]) converte il numero della telecamera ("1") in intero, e diventa la chiave. il valore invece è la matrice K costruita con i parametri

# il file images.txt di colmap ha struttura:
#   IMAGE_ID, QW,  QX,   QY,  QZ,  TX,  TY, TZ,  CAMERA_ID,                             NAME POINTS2D[] as (X, Y, POINT3D_ID)
#      1     0.71 0.02 -0.70 0.03 1.25 0.40 3.10      1       A/00000.png                512.3 801.7 1024 633.0 410.2 -1 ...
#Prima riga (la "testa"): numero della foto, quaternione (4 numeri), traslazione (3 numeri), numero della telecamera, nome.
#Seconda riga: tutti i punti 2D trovati nella foto, a gruppi di tre: x, y e il numero del punto 3D corrispondente (−1 se non corrisponde a nessuno).
righe = [l.rstrip("\n") for l in open(f"{MODELLO}/images.txt") if not l.startswith("#")]        # Come prima legge il file saltando i commenti. Stavolta non spezza le righe: con rstrip("\n") toglie solo il carattere "a capo"
teste, punti2d = righe[::2], righe[1::2]           # separa i due tipi di righe
viste = {}                                         # dizionario che avrà struttura: nome -> (K, R, t): x_cam = R x + t (tutto ciò che serve per proiettare in quella foto)
for r in teste:
    r = r.split()       #Scorre le teste e spezza ognuna sugli spazi
    viste[r[9]] = (camere[int(r[8])], rotazione(list(map(float, r[1:5]))), np.array(list(map(float, r[5:8]))))      # si prende tramite id la K dal dizionario di prima, la rotazione convertita poi in matrice, la traslazione

# il file points3D.txt di colmap ha struttura:
#   POINT3D_ID, X,    Y,   Z,   R,  G,  B, ERROR,    TRACK[] as (IMAGE_ID, POINT2D_IDX)
#     1024     0.82 -0.31 2.95 143 120  98 0.41             1 17 2 23 5 40
p3 = [l.split() for l in open(f"{MODELLO}/points3D.txt") if not l.startswith("#")]      # Legge le righe senza commenti e le spezza
xyz = np.array([[float(v) for v in r[1:4]] for r in p3])            # Per ogni riga r prende r[1:4], cioè X, Y, Z, li converte in decimali, e mette tutto in un array numpy. xyz è una matrice con una riga per punto e 3 colonne

# Dopo la lettura del modello sono in memoria:
#   camere    numero della telecamera -> matrice K (focali e centro, in pixel); una per A e una per B
#   teste     prima riga di ogni foto in images.txt (numero, quaternione, traslazione, telecamera, nome),  tenuta per riscriverla in metri nel passo 4
#   punti2d   seconda riga di ogni foto in images.txt (punti 2D e punti 3D corrispondenti), copiata identica nel passo 4
#   viste     nome della foto -> (K, R, t), con x_cam = R x + t (t non e' la posizione del telefono: C = -R^T t)
#   p3        righe di points3D.txt spezzate, per riscriverle nel passo 4 con le coordinate in metri
#   xyz       coordinate dei punti 3D in unita' di COLMAP, una riga per punto (N x 3)


# calcola dove cade il punto 3D triangolato in quella foto;
def proietta(nome, X):
    K, R, t = viste[nome]
    q = (X @ R.T + t) @ K.T
    return q[:, :2] / q[:, 2:]


# ---------- 1. triangolazione DLT degli angoli ----------
angoli_c = {}     # Un dizionario vuoto per i risultati: nome dell'angolo → punto 3D in unità di COLMAP
print("1. angoli triangolati (scarto di riproiezione per vista, px)")
for nome_angolo, clic in CLIC.items():                # Scorre i quattro angoli.
    A = []                                            # A è una lista vuota che raccoglierà le equazioni
    for nome, (u, v) in clic.items():                 # Per ogni foto in cui l'angolo è cliccato prende i pixel del clic, u e v
        K, R, t = viste[nome]                         # prende dal dizionario viste la telecamera di quella foto: K, R, t;
        P = K @ np.hstack([R, t[:, None]])            # costruisce la matrice di proiezione 3x4
        A += [u * P[2] - P[0], v * P[2] - P[1]]       # le due equazioni di quel click che dicono coordinata pixel da coordinata 3d   u = P0 X / P2 X, v = P1 X / P2 X
    
    X = np.linalg.svd(np.array(A))[2][-1]             # Qui si risolve il sistema di tutte le equazioni di tutti i punti
    # Il sistema da risolvere è A · X = 0.
    # La soluzione X = 0 non serve (non è un punto). Si cerca allora un vettore X di lunghezza 1 che renda A · X il più piccolo possibile.
    # La SVD dà proprio questo: scompone A in U, S, Vᵀ, e l'ultima riga di Vᵀ è il vettore che A "schiaccia" di più. [2] prende Vᵀ (il terzo risultato della SVD), [-1] la sua ultima riga.
    angoli_c[nome_angolo] = X[:3] / X[3]              # X è in coordinate omogenee quindi dividiamo per w
    scarti = [np.linalg.norm(proietta(n, angoli_c[nome_angolo][None])[0] - np.array(uv)) for n, uv in clic.items()]  #     # controllo: dopo aver trovato posizione 3d di angolo, lo riproietto in 2d e misuro distanza da pixel
    print(f"   {nome_angolo}: {len(clic)} viste, scarti {np.round(scarti, 1)}")


# ---------- 2. Umeyama verso le misure ----------
# ora ho sia i punti triangolati in unità di colmap che quelli misurati rispetto a sis di riferimento scelto
# dobbiamo cerca la trasformazione che porta i primi sui secondi: x_metri = s · R · x_colmap + t
nomi_angoli = list(ANGOLI)                                        # lista ordinata degli angoli
A = np.array([angoli_c[n] for n in nomi_angoli])                  # i quattro angoli triangolati, una riga per angolo, in unità di COLMAP
B = np.array([[ANGOLI[n][0], ANGOLI[n][1], 0.0] for n in nomi_angoli]) / 100     # gli stessi angoli come li vogliamo, cioè le coordinate di ANGOLI in cm con z = 0 aggiunta, divise per 100 per passare in metri.
ma, mb = A.mean(0), B.mean(0)                                     # trovo baricentri. Lavorando con A - ma e B - mb, cioè i punti visti dal proprio centro, la traslazione sparisce dal problema: restano solo rotazione e scala.
U, S, Vt = np.linalg.svd((B - mb).T @ (A - ma) / len(A))          # svd di matrice di covarianza incrociata
D = np.eye(3); D[2, 2] = np.sign(np.linalg.det(U @ Vt))           # impedisco le riflessioni
Ru = U @ D @ Vt                                                   # calcolo rotazione come  U · Vᵀ 
s = np.trace(np.diag(S) @ D) / ((A - ma) ** 2).sum(1).mean()      # La scala è un rapporto tra la somma dei valori di S (quanto i punti di B "si estendono" lungo le direzioni di A, una volta ruotati) e la dispersione dei punti di A (la distanza media al quadrato dal loro centro).
tu = mb - s * Ru @ ma                                             # La traslazione: ora che rotazione e scala sono note, è quella che porta il centro di A, scalato e ruotato, sul centro di B.
metri = lambda X: s * X @ Ru.T + tu                               # metri è una piccola funzione che applica la similitudine a qualsiasi insieme di punti
angoli_m = metri(A)                                               # applichiamo subito la funzione agli angoli triangolati: angoli_m sono gli angoli in metri, da confrontare con le misure.

# controllo angoli
print(f"2. similitudine: 1 unita' di COLMAP = {100 * s:.2f} cm")  # Stampa la scala trovata
for n, a, b in zip(nomi_angoli, angoli_m, B):   # zip scorre insieme i tre elenchi: nome, angolo trasformato, angolo misurato. Per ognuno stampa le due posizioni in cm e la distanza tra loro.
    print(f"   {n}: triangolato {np.round(a * 100, 1)} cm, misurato {np.round(b * 100, 1)} cm, "f"scarto {np.linalg.norm(a - b) * 100:.1f} cm")
# controllo lati e diagonali
lato = lambda p, q: np.linalg.norm(angoli_c[p] - angoli_c[q]) * s * 100   # la distanza tra due angoli triangolati, moltiplicata per la scala e per 100, cioè la lunghezza di quel lato in cm
print(f"   lati (cm): l1 davanti {lato('AD', 'FD'):.1f} e a sinistra {lato('AS', 'FS'):.1f} (misurato {L1:.1f}); "f"l2 davanti {lato('AD', 'AS'):.1f} e dietro {lato('FD', 'FS'):.1f} (misurato {L2:.1f})")
print(f"   diagonali (cm): {lato('AD', 'FS'):.1f} e {lato('FD', 'AS'):.1f} (rettangolo misurato: {np.hypot(L1, L2):.1f})")
# controllo forma
# Divide la somma dei due lati lunghi per la somma dei due lati corti. In questa divisione la scala s compare sopra e sotto, quindi si semplifica: il rapporto dipende solo dalla triangolazione, non da Umeyama
# distinguere due tipi di problema:
# rapporto giusto, lati sbagliati tutti nella stessa proporzione (sbagliata la scala)
# rapporto sbagliato: la forma stessa del rettangolo ricostruito non torna
print(f"   rapporto l2/l1 (senza scala): {(lato('AD', 'AS') + lato('FD', 'FS')) / (lato('AD', 'FD') + lato('AS', 'FS')):.3f} "f"(misurato {L2 / L1:.3f})")


# ---------- 3. controlli con i punti sparsi ----------
# la trasformazione è stata calcolata solo con i 4 angoli del tavolo. Ora la si applica a tutti i punti 3D di COLMAP e si guarda se finiscono dove devono.
P = metri(xyz)                    # trasformo tutti punti di colmap in metri

#controllo piano del tavolo
sul_tavolo = ((P[:, 0] > 0.02) & (P[:, 0] < L1 / 100 - 0.02) & (P[:, 1] > 0.02) & (P[:, 1] < L2 / 100 - 0.02) & (np.abs(P[:, 2]) < 0.03)) # maschera vero falso che dice lle condizioni per cui un punto è sul tavolo
vicini = P[sul_tavolo]            # punti sul tavolo
for _ in range(3):                # troviamo il vero piano passante per quei punti ai minimi quadrati
    c = vicini.mean(0)            # centro dei punti
    n = np.linalg.svd(vicini - c, full_matrices=False)[2][-1]   # normale del piano con svd (prendo direzione di minor variazione)
    n = n if n[2] > 0 else -n     # per avere normale sempre verso l'alto
    d = (vicini - c) @ n          # distanza di ogni punto dal piano
    vicini = vicini[np.abs(d) < 2.5 * d.std() + 1e-9]   # tengo solo punti a distanza definita
# stampo inclinazione (l'angolo tra la normale trovata e l'asse z), che deve essere vicina a zero, e l'altezza del piano al centro, che deve essere vicino a 0
print(f"3. piano del tavolo dai punti sparsi ({len(vicini)} punti): {np.degrees(np.arccos(n[2])):.2f} gradi da z, "f"altezza al centro {c[2] * 1000:+.1f} mm")

# controllo il pavimento
sotto = P[(P[:, 2] < -ALTEZZA / 100 + 0.10) & (P[:, 2] > -ALTEZZA / 100 - 0.10) & (np.linalg.norm(P[:, :2] - [L1 / 200, L2 / 200], axis=1) < 2.0)]  # punti che devono stare sul pavimento (a circa -74c, di altezza e distanza orizzontale di meno di 2,)
# Stampa la mediana delle altezze di questi punti, in cm. deve venire circa -74cm
print(f"   pavimento: mediana delle altezze dei punti entro 10 cm da -{ALTEZZA:.0f} cm ({len(sotto)} punti): "f"{np.median(sotto[:, 2]) * 100:.1f} cm")

# controllo oggetti
for nome, o in OGGETTI.items():
    cx, cy = o["centro"]; dx, dy, h = o["dimensioni"]  # per ognuno dei tre oggetti, prende il centro misurato (in cm) e le dimensioni.
    # solo il centro: l'altezza dai punti sparsi non e' affidabile (punti spuri sopra gli oggetti), la misura localizza.py
    attorno = P[(np.linalg.norm(P[:, :2] - [cx / 100, cy / 100], axis=1) < 0.12) & (P[:, 2] > 0.01) & (P[:, 2] < h / 100)]      #  i punti che dovrebbero stare sull'oggetto (distanza su x < 12, sopra il tavolo di 1cm, sotto altezza oggetto)
    if len(attorno):                # se ci sono punti che soddisfano le condizioni definite
        m = np.median(attorno, 0)   # ne calcola la mediana
        # stampa x e y in cm accanto a quelli misurati. Se l'oggetto è stato misurato bene e la trasformazione è giusta, i due centri devono essere vicini,
        print(f"   {nome}: {len(attorno)} punti sopra il tavolo entro 12 cm e sotto la sua altezza; centro (mediana) "f"x {m[0] * 100:.1f}, y {m[1] * 100:.1f} cm (misurato {cx:.1f}, {cy:.1f})")


# ---------- 4. uscite ----------
# ora che la trasformazione è trovata e controllata, la si applica davvero e si scrivono i risultati su disco.
# Una telecamera di COLMAP dice come passare da un punto del mondo al sistema della telecamera.  Serve la telecamera che faccia lo stesso lavoro partendo da x_m.
os.makedirs(USCITA, exist_ok=True)                               # Crea la cartella colmap/metrico/
shutil.copy(f"{MODELLO}/cameras.txt", f"{USCITA}/cameras.txt")   # copia cameras.txt così com'è: le K restano uguali

# riscrive camera in formato metri
with open(f"{USCITA}/images.txt", "w") as f:                     # Apre in scrittura il nuovo images.txt
    f.write(f"# Immagini di {MODELLO} portate in metri da progetto/riferimento/metro.py\n")  # ci mette in testa un commento che dice da dove viene. COLMAP e i nostri lettori saltano le righe con #
    for testa, pt in zip(teste, punti2d):                        # Scorre le foto, con le due righe di ognuna insieme
        r = testa.split()
        _, R, t = viste[r[9]]                                    # Dalla testa prende il nome (r[9]) e con il nome recupera dal dizionario viste la sua R e la sua t.
        # telecamere: x_cam = R x_c + t, con x_c = Ru^T (x_m - tu) / s; moltiplicando la telecamera per s (la proiezione non cambia): R' = R Ru^T, t' = s t - R' tu
        # parametri della nuova camera colmap metrica
        R2 = R @ Ru.T
        t2 = s * t - R2 @ tu
        f.write(" ".join([r[0], *[str(float(v)) for v in quaternione(R2)], *[str(float(v)) for v in t2], r[8], r[9]]) + "\n" + pt + "\n")   # Riscrive la foto nel formato di COLMAP (numero foto, rotazione, traslazione, telecamera e nome)

# riscrive punti in formato metri
with open(f"{USCITA}/points3D.txt", "w") as f:                   # Apre in scrittura il nuovo points3d.txt
    f.write(f"# Punti di {MODELLO} portati in metri da progetto/riferimento/metro.py\n")    # commento come prima
    for r, X in zip(p3, P):
        f.write(" ".join([r[0], *[str(float(v)) for v in X], *r[4:]]) + "\n")               # r[0]: il numero, uguale,le coordinate in metri, r[4:]: tutto il resto della riga originale

# Salva in un archivio .npz tutto quello che gli altri script devono sapere, ognuno con il suo nome
np.savez(f"export/{SEQ}_riferimento.npz", 
         scala=s, rotazione=Ru, traslazione=tu, cm_per_unita=100.0, cm_per_unita_colmap=100 * s,      # TRASLAZIONE: s, Ru, tu (nel caso servisse portare in metri qualcos'altro di COLMAP); nel mondo nuovo 1 unità = 100 cm, quanto valeva un'unità del COLMAP originale, 
         angoli=angoli_m, nomi_angoli=np.array(nomi_angoli), normale_tavolo=np.array([0, 0, 1.0]), punto_tavolo=np.zeros(3), quota_pavimento=-ALTEZZA / 100,  lato_corto=L1 / 100, lato_lungo=L2 / 100,  # TAVOLO e PAVIMENTO
         oggetti=np.array(list(OGGETTI)), centri_oggetti=np.array([[o["centro"][0] / 100, o["centro"][1] / 100, 0] for o in OGGETTI.values()]),          dimensioni_oggetti=np.array([o["dimensioni"] for o in OGGETTI.values()]) / 100) # OGGETTI
print(f"4. modello in metri in {USCITA}/, riferimento in export/{SEQ}_riferimento.npz")



# immagine di controllo: angoli misurati (rettangolo) e oggetti misurati (scatole) proiettati
fig, riquadri = plt.subplots(1, len(VISTE_CONTROLLO), figsize=(8 * len(VISTE_CONTROLLO), 14))
for riquadro, nome in zip(riquadri, VISTE_CONTROLLO):
    K, R, t = viste[nome]
    R2, t2 = R @ Ru.T, s * t - R @ Ru.T @ tu                          # telecamera in metri
    pr = lambda X: (lambda q: q[:, :2] / q[:, 2:])((X @ R2.T + t2) @ K.T)
    riquadro.imshow(imageio.imread(f"{IMMAGINI}/{nome}"))
    giro = B[[0, 1, 3, 2, 0]]                                         # AD, FD, FS, AS, AD
    riquadro.plot(*pr(giro).T, c="magenta", lw=1.5)
    for nome_angolo, clic in CLIC.items():
        if nome in clic:
            riquadro.scatter(*clic[nome], s=60, facecolors="none", edgecolors="cyan")
    for o in OGGETTI.values():
        (cx, cy), (dx, dy, h) = o["centro"], o["dimensioni"]
        base = np.array([[cx + a * dx / 2, cy + b * dy / 2, z] for z in (0, h) for a, b in [(1, 1), (1, -1), (-1, -1), (-1, 1)]]) / 100
        for i, j in [(0, 1), (1, 2), (2, 3), (3, 0), (4, 5), (5, 6), (6, 7), (7, 4), (0, 4), (1, 5), (2, 6), (3, 7)]:
            riquadro.plot(*pr(base[[i, j]]).T, c="yellow", lw=1)
    riquadro.set_title(f"{nome}: tavolo misurato (magenta), clic (ciano), oggetti misurati (giallo)")
    riquadro.axis("off")
os.makedirs("output/progetto/riferimento", exist_ok=True)
plt.savefig("output/progetto/riferimento/metro.png", bbox_inches="tight", dpi=60)
print("immagine: output/progetto/riferimento/metro.png")
