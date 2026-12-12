"""
sequenza.py - le pose dello scheletro per l'animazione: avvicinamento, pausa al contatto, sollevamento
(IK, gradino 3a). Solo lo scheletro SMPL, senza caricare HUGS; le gaussiane le veste veste.py.

1. posa di presa con la cinematica inversa (IK): si cercano le rotazioni di braccio destro e spina che portano
   la mano sul punto di presa, correggendole un po' alla volta con Adam; la perdita e' la distanza mano-bersaglio
   (in metri) piu' una penalita' per quanto la posa si allontana da quella iniziale, cosi' resta naturale;
2. avvicinamento: da posa iniziale a posa di presa, con il tempo "addolcito" (parte e arriva piano: 3s^2 - 2s^3).
   Ogni posa e' un'IK verso un bersaglio che va dalla mano iniziale al punto di presa lungo un arco che sale di
   ALZATA_CM a meta' strada, (1 - s) inizio + s presa + ALZATA sin(pi s) su; la posa di riferimento e' lo slerp
   (interpolazione delle rotazioni) tra posa iniziale e posa di presa. Con il solo slerp (fino al 2 dicembre) la
   mano passava bassa sopra il tavolo e le dita lo attraversavano fino a 9 cm. Anche l'ultima posa e' un'IK dalla
   precedente, e diventa la posa di presa di pausa e sollevamento (la posa del punto 1 resta solo come fine dello
   slerp). Fino al 3 dicembre l'ultima posa era sostituita dalla posa del punto 1 e l'IK usava il passo 0,02: la mano
   restava ferma (~1 cm per posa) ma girava di 17-35 gradi a posa nelle ultime quattro, cioe' lo scatto al contatto;
3. pausa: la mano resta ferma sul bersaglio. `contatto` = indice della prima posa a contatto (t0 del trasporto);
4. sollevamento: il bersaglio sale lungo la normale del tavolo; a ogni posa l'IK riparte dalla precedente e
   regolarizza verso la posa di presa, e tiene ferma la mano: termine LAMBDA_MANO ||R_mano - R_mano(contatto)||^2
   (Frobenius). Senza, il polso ruotava di ~33 gradi e l'oggetto con lui, mostrandolo da angoli mai ripresi (fondo,
   lati di sbieco), dove le gaussiane non sono vincolate da nessuna foto e l'oggetto sembra storcersi.
Tavolo (dal 2 dicembre): in ogni IK una penalita' LAMBDA_TAVOLO * somma max(0, MARGINE_TAVOLO - h)^2 sui vertici
SMPL di avambraccio, polso e mano destri che stanno sopra il rettangolo del tavolo (h = altezza sul piano). Cosi'
al contatto l'IK gira il polso invece di infilare le dita nel tavolo (prima: 2,3 cm sotto con la scatola).
Durate in secondi: il numero di pose viene da FPS. Salva anche articolazioni e rotazione della mano di ogni posa
(serviranno al trasporto dell'oggetto).

Uso (ambiente hugs, dalla cartella ml-hugs), dopo posiziona.py e localizza.py (scena in metri, scala 1):
    python -m progetto.trasporto.sequenza
"""
import os

import matplotlib.pyplot as plt
import numpy as np
import torch
from scipy.spatial.transform import Rotation, Slerp

from hugs.cfg.constants import SMPL_PATH
from hugs.models.modules.smpl_layer import SMPL

SEQ = "stanza2"
FOTOGRAMMA = 0                           # numero nei nomi dei file: scheletro di posiziona.py (f000)
BRACCIO = [14, 17, 19, 21]               # clavicola, spalla, gomito, polso destri
SCHIENA = [3, 6, 9]                      # spina: permette all'avatar di chinarsi sul tavolo
ARTICOLAZIONI = BRACCIO + SCHIENA        # le articolazioni che l'IK puo' ruotare
LAMBDA_BRACCIO, LAMBDA_SCHIENA = 1e-3, 1e-2   # quanto "costa" allontanarsi dalla posa di riferimento (m^2 per rad^2): ruotare di 1 rad costa come avere la mano a ~3 cm (braccio) o ~10 cm (schiena) dal bersaglio, quindi il corpo usa prima il braccio e si china solo se non basta
PORTATA = 0.9                            # bersaglio comodo entro il 90% della lunghezza del braccio
PASSI_PRESA, PASSI_SOLLEVAMENTO, PASSO_ADAM = 500, 100, 0.02   # correzioni di Adam per la posa di presa e per ogni posa del sollevamento, e quanto grande ognuna
PASSO_ADAM_FINE = 0.005                  # avvicinamento e sollevamento: si parte da una posa gia' quasi giusta, e Adam muove ogni
                                         # rotazione di circa lr a ogni correzione anche quando il gradiente e' piccolo; con 0,02
                                         # la mano scattava di 3-5 cm tra pausa e sollevamento, e nelle ultime pose
                                         # dell'avvicinamento il braccio girava di 20-35 gradi a posa con la mano quasi ferma
FPS = 15                                 # pose al secondo (15 per le prove, 25 nel video finale)
DURATA_AVVICINAMENTO, PAUSA, DURATA_SOLLEVAMENTO = 2.0, 0.5, 1.5    # secondi
SOLLEVAMENTO_CM = 20.0                   # di quanto sale la mano con l'oggetto
MEZZA_MANO_CM = 2.0                      # l'IK porta li' l'articolazione della mano: il bersaglio sta fuori dall'oggetto
LAMBDA_MANO = float(os.environ.get("LAMBDA_MANO", 0.1))   # sollevamento: peso della rotazione della mano (||dR||^2 ~ 2 theta^2: 5 gradi costano come la mano a ~4 cm)
LAMBDA_PRESA = float(os.environ.get("LAMBDA_PRESA", 0.1))  # presa: peso dell'orientamento della mano verso quello voluto (palmo verso l'oggetto, dita orizzontali)
SPALLA, GOMITO, MANO = 17, 19, 23        # numeri delle articolazioni usate per nome piu' avanti
LAMBDA_TAVOLO = 10.0                     # peso della penalita' del tavolo (m^-2): 1 cm sotto costa come la mano a ~3 cm dal bersaglio
MARGINE_TAVOLO_CM = 0.5                  # la mano deve restare almeno cosi' sopra il piano
ALZATA_CM = 15.0                         # di quanto sale l'arco dell'avvicinamento a meta' strada
PASSI_AVVICINAMENTO = 300                # correzioni di Adam per ogni posa dell'avvicinamento (passo piccolo: ne servono di piu')

scheletro = np.load(f"export/{SEQ}_smpl_f{FOTOGRAMMA:03d}.npz")    # lo scheletro dell'avatar nella scena, da posiziona.py
loc = np.load(f"export/{SEQ}_localizzazione.npz")                  # punto di presa, tavolo e scala, da localizza.py
su, p_tavolo = loc["normale_tavolo"], loc["punto_tavolo"]          # il "su" e' la normale del tavolo; p_tavolo e' un punto del piano
bersaglio = loc["punto_presa"] - loc["avvicinamento"] * MEZZA_MANO_CM / float(loc["cm_per_unita"]) # bersaglio: punto di presa spostato verso l'esterno dell'oggetto (-avvicinamento) di mezza mano, se no l'articolazione della mano finisce sulla superficie e meta' mano entra nell'oggetto
scala = float(scheletro["scala"])                                  # unita' della scena per metro: 1, scena in metri (posiziona.py); e' lo smpl_scale con cui HUGS mette in posa l'avatar
smpl = SMPL(SMPL_PATH)                                             # stesso modello usato in posiziona.py
forma = torch.from_numpy(scheletro["forma"]).float()[None]         # forma e orientamento non cambiano durante l'animazione
orientamento = torch.from_numpy(scheletro["orientamento"]).float()[None]
posa0 = torch.from_numpy(scheletro["posa"]).float().view(23, 3)    # la posa iniziale, una riga per articolazione: riga j-1 = articolazione j
righe = torch.tensor([j - 1 for j in ARTICOLAZIONI])               # righe delle articolazioni che si muovono
lam = torch.tensor([LAMBDA_SCHIENA if j in SCHIENA else LAMBDA_BRACCIO for j in ARTICOLAZIONI])[:, None]   # il lambda di ogni articolazione
# vertici di avambraccio, polso e mano destri: quelli che seguono per piu' di meta' le articolazioni 19, 21, 23
VERTICI_MANO = torch.from_numpy(np.where(smpl.lbs_weights[:, [GOMITO, 21, MANO]].sum(1).numpy() > 0.5)[0])
rif = np.load(f"export/{SEQ}_riferimento.npz")                    # il tavolo nel riferimento del metro: x in [0, lato corto],
LATI_TAVOLO = float(rif["lato_corto"]), float(rif["lato_lungo"])  # y in [0, lato lungo]
su_t, p_tavolo_t = torch.from_numpy(su).float(), torch.from_numpy(p_tavolo).float()


def sotto_il_tavolo(V):
    """Penalita' del tavolo (in m^2): per ogni vertice di VERTICI_MANO che sta sopra il rettangolo del tavolo,
    quanto scende sotto MARGINE_TAVOLO_CM dal piano, al quadrato. V sono i vertici del corpo nella scena."""
    v = V[VERTICI_MANO]
    h = (v - p_tavolo_t) @ su_t / scala                                       # altezza sul piano, in metri
    sopra = (v[:, 0] > 0) & (v[:, 0] < LATI_TAVOLO[0]) & (v[:, 1] > 0) & (v[:, 1] < LATI_TAVOLO[1])
    return (torch.relu(MARGINE_TAVOLO_CM / 100 - h)[sopra] ** 2).sum()


def altezza_minima_mano(V):
    """Il punto piu' basso (cm sul piano) di avambraccio, polso e mano sopra il rettangolo del tavolo (inf se nessuno)."""
    v = V[VERTICI_MANO].detach().numpy()
    sopra = (v[:, 0] > 0) & (v[:, 0] < LATI_TAVOLO[0]) & (v[:, 1] > 0) & (v[:, 1] < LATI_TAVOLO[1])
    return ((v[sopra] - p_tavolo) @ su * 100 / scala).min() if sopra.any() else np.inf


# Cinematica diretta: data una posa, dove stanno le articolazioni nella scena. Si usa la stessa formula di HUGS
# (SMPL in metri, prime 24 articolazioni, x scala, + spostamento), cosi' lo scheletro coincide con le gaussiane
# messe in posa da HUGS. Restituisce anche le trasformazioni rigide A di ogni articolazione: la rotazione della
# mano serve al trasporto dell'oggetto. Resta tutto in PyTorch (niente .detach()), cosi' l'IK puo' calcolare il gradiente.
def scheletro_nella_scena(posa, spostamento):
    """Articolazioni (24 x 3), trasformazioni rigide (24 x 4 x 4) e vertici (6890 x 3) nella posa, come HUGS:
    scala * SMPL + spostamento."""
    uscita = smpl(betas=forma, body_pose=posa.reshape(1, 69), global_orient=orientamento) # il modello SMPL calcola il corpo nella posa data, in metri, con il bacino nell'origine
    t = torch.from_numpy(spostamento).float()
    return uscita.joints[0, :24] * scala + t, uscita.A[0], uscita.vertices[0] * scala + t # restituisce: le 24 articolazioni, una matrice 4 × 4: la trasformazione rigida (rotazione + traslazione) che porta quella parte del corpo dalla posa a riposo alla posa attuale.


# Cinematica inversa (IK): si cercano le rotazioni delle ARTICOLAZIONI che portano la mano sul bersaglio. Non c'e'
# una formula diretta, quindi si procede per correzioni: a ogni passo si calcola la mano con scheletro_nella_scena,
# la perdita (distanza^2 mano-bersaglio + lambda x distanza^2 dalla posa di riferimento) e il suo gradiente, e Adam
# corregge un po' le rotazioni. E' una funzione perche' serve molte volte (posa di presa e ogni posa del sollevamento):
# `partenza` e' la posa da cui Adam comincia, `riferimento` quella da cui la posa non deve allontanarsi troppo.
def ik(bersaglio, partenza, riferimento, spostamento, passi, rotazione_mano=None, passo=PASSO_ADAM, peso_presa=0.0):
    """Rotazioni di ARTICOLAZIONI che portano la mano sul bersaglio: Adam parte da `partenza` e la perdita
    tiene la posa vicina a `riferimento`; se c'e' rotazione_mano (3 x 3), anche l'orientamento della mano resta
    vicino a quello; con peso_presa > 0 la mano si gira verso ROTAZIONE_PRESA (peso_presa x LAMBDA_PRESA).
    Restituisce la posa completa (23 x 3)."""
    theta = partenza[righe].clone().requires_grad_(True)            # le incognite: PyTorch ne segue i calcoli
    ottimizzatore = torch.optim.Adam([theta], lr=passo)
    for _ in range(passi):
        J, A, V = scheletro_nella_scena(partenza.index_put((righe,), theta), spostamento)   # posa di partenza con le righe di ARTICOLAZIONI sostituite
        errore = (J[MANO] - torch.from_numpy(bersaglio).float()) / scala                  # mano - bersaglio, in metri
        perdita = (errore ** 2).sum() + (lam * (theta - riferimento[righe]) ** 2).sum()   # distanza^2 della mano + quanto ci si allontana dal riferimento
        perdita = perdita + LAMBDA_TAVOLO * sotto_il_tavolo(V)                          # niente mano dentro il tavolo
        if rotazione_mano is not None:                                                   # la mano non deve girare
            perdita = perdita + LAMBDA_MANO * ((A[MANO, :3, :3] - rotazione_mano) ** 2).sum()
        if peso_presa > 0:                                                               # la mano si gira per la presa
            perdita = perdita + peso_presa * LAMBDA_PRESA * ((A[MANO, :3, :3] - ROTAZIONE_PRESA) ** 2).sum()
        ottimizzatore.zero_grad()                                  # cancella i gradienti del passo prima
        perdita.backward()                                          # calcola i gradienti
        ottimizzatore.step()                                        # corregge theta
    return partenza.index_put((righe,), theta).detach()


# 1. posa di presa: prima, se il bersaglio e' troppo lontano in orizzontale, si avvicina tutto l'avatar; poi l'IK
spostamento0 = scheletro["spostamento"]                            # dove sta il corpo nel fotogramma
J0 = scheletro_nella_scena(posa0, spostamento0)[0].detach().numpy()   # scheletro nella posa iniziale
braccio = sum(np.linalg.norm(J0[a] - J0[b]) for a, b in [(17, 19), (19, 21), (21, 23)])  # lunghezza del braccio: spalla->gomito, gomito->polso, polso->mano
d = bersaglio - J0[SPALLA]                                         # vettore spalla -> bersaglio
orizzontale = d - (d @ su) * su                                    # la sua parte orizzontale: d meno la parte verticale
dist_orizz = np.linalg.norm(orizzontale)
spostamento_avatar = max(dist_orizz - PORTATA * braccio, 0) * orizzontale / dist_orizz   # quanto avanzare per avere il bersaglio al limite della portata comoda
spostamento_presa = spostamento0 + spostamento_avatar              # dove sta il corpo nella posa di presa
# orientamento voluto della mano alla presa (dall'11 dicembre). Senza, l'IK lasciava la mano come nella posa iniziale:
# piatta, palmo verso il tavolo, dita in avanti e in basso, e le dita attraversavano l'oggetto. Ora: palmo verso
# l'oggetto (lungo la direzione di avvicinamento) e dita orizzontali, dall'avatar verso l'oggetto; SMPL non ha dita
# mobili, quindi la mano resta tesa e appoggiata di lato, tangente all'oggetto.
# Nella posa a riposo di SMPL la mano destra ha le dita verso -x e il palmo verso -y; la rotazione A della mano porta
# questi assi nel mondo, quindi la rotazione voluta ha colonne -dita, -palmo e il loro prodotto vettoriale.
dita = bersaglio - J0[0]                                           # dal bacino dell'avatar all'oggetto...
dita = dita - (dita @ su) * su                                     # ...solo la parte orizzontale
dita /= np.linalg.norm(dita)
palmo = loc["avvicinamento"] - (loc["avvicinamento"] @ su) * su    # il palmo guarda l'oggetto: direzione di avvicinamento,
palmo = palmo - (palmo @ dita) * dita                              # orizzontale e perpendicolare alle dita
palmo /= np.linalg.norm(palmo)
ROTAZIONE_PRESA = torch.from_numpy(np.stack([-dita, -palmo, np.cross(-dita, -palmo)], axis=1)).float()
posa_presa1 = ik(bersaglio, posa0, posa0, spostamento_presa, PASSI_PRESA, peso_presa=1.0)   # primo passaggio: parte dalla posa iniziale e resta vicino a lei (posa naturale, mano a qualche cm)
# secondo passaggio, regolarizzato verso se stesso: la mano arriva davvero sul bersaglio, cosi' il sollevamento
# (regolarizzato verso la posa di presa) non parte con uno scatto
posa_presa = ik(bersaglio, posa_presa1, posa_presa1, spostamento_presa, PASSI_PRESA, peso_presa=1.0)
cm = float(loc["cm_per_unita"])                     # cm per unita': 100, scena in metri (da localizza.py)
for nome, p in [("primo", posa_presa1), ("secondo", posa_presa)]:  # quanto e' lontana la mano dal bersaglio dopo ogni passaggio
    mano = scheletro_nella_scena(p, spostamento_presa)[0][MANO].detach().numpy()
    print(f"posa di presa, {nome} passaggio: mano a {np.linalg.norm(mano - bersaglio) * cm:.1f} cm dal bersaglio")
for j in ARTICOLAZIONI:                                            # quanto ha cambiato il secondo passaggio, articolazione per articolazione
    giro = (Rotation.from_rotvec(posa_presa1[j - 1].numpy()).inv() * Rotation.from_rotvec(posa_presa[j - 1].numpy())).magnitude()
    print(f"  secondo passaggio: articolazione {j:2d} ruotata di {np.degrees(giro):4.1f} gradi")
# il gomito destro si piega attorno al suo asse y locale: una y negativa vorrebbe dire piegato al contrario
print(f"gomito destro (asse-angolo locale): iniziale {np.round(posa0[GOMITO - 1].numpy(), 2)}, "
      f"primo {np.round(posa_presa1[GOMITO - 1].numpy(), 2)}, secondo {np.round(posa_presa[GOMITO - 1].numpy(), 2)}")

# 2-4. la sequenza: avvicinamento (slerp addolcito), pausa al contatto, sollevamento con IK ripetuta
n_avv, n_pausa, n_soll = [round(FPS * durata) for durata in (DURATA_AVVICINAMENTO, PAUSA, DURATA_SOLLEVAMENTO)]   # pose di ogni fase: secondi x pose al secondo
# per ogni articolazione che si muove, l'interpolazione tra la sua rotazione iniziale (s = 0) e quella di presa (s = 1)
interpolazioni = [Slerp([0, 1], Rotation.from_rotvec(np.stack([posa0[j - 1].numpy(), posa_presa[j - 1].numpy()])))
                  for j in ARTICOLAZIONI]
pose, spostamenti, bersagli, fasi = [], [], [], []                 # per ogni posa: la posa, dove sta il corpo, dove deve stare la mano, la fase
mano_inizio = J0[MANO]                                             # dove parte la mano (posa iniziale)
posa = posa0
for k in range(n_avv):                                             # 2. avvicinamento
    s = k / (n_avv - 1)                                            # da 0 (inizio) a 1 (presa)
    s = 3 * s ** 2 - 2 * s ** 3                                    # tempo addolcito: parte e arriva piano
    spostamento = spostamento0 + s * spostamento_avatar            # anche il corpo avanza con lo stesso s
    b = (1 - s) * mano_inizio + s * bersaglio + ALZATA_CM / cm * np.sin(np.pi * s) * su   # l'arco: sale a meta' strada
    if k == 0:
        posa = posa0                                               # prima posa: quella iniziale
    else:
        riferimento = posa0.clone()
        riferimento[righe] = torch.from_numpy(np.stack([r([s]).as_rotvec()[0] for r in interpolazioni])).float()   # slerp al punto s
        posa = ik(b, posa, riferimento, spostamento, PASSI_AVVICINAMENTO, passo=PASSO_ADAM_FINE,
                  peso_presa=s)                                    # parte dalla posa precedente; la mano si gira man mano (peso s)
    pose.append(posa), spostamenti.append(spostamento), bersagli.append(b), fasi.append("avvicinamento")
posa_presa = posa                                                  # la posa di presa e' quella a cui arriva l'avvicinamento:
                                                                   # niente salto verso la soluzione del punto 1
contatto = n_avv - 1                                               # prima posa con la mano sul bersaglio
for _ in range(n_pausa):                                           # 3. pausa: la posa di presa ripetuta
    pose.append(posa_presa), spostamenti.append(spostamento_presa), bersagli.append(bersaglio), fasi.append("pausa")
salita = SOLLEVAMENTO_CM / float(loc["cm_per_unita"]) * su         # spostamento totale del bersaglio, in unita', verso l'alto
posa = posa_presa
J_presa, A_presa, _ = scheletro_nella_scena(posa_presa, spostamento_presa)
rotazione_presa = A_presa[MANO, :3, :3].detach()                   # orientamento della mano al contatto
mano_presa = J_presa[MANO].detach().numpy()                        # dove e' davvero la mano al contatto: con oggetti bassi
                                                                   # resta un po' sopra il bersaglio (le dita non entrano nel tavolo)
for k in range(1, n_soll + 1):                                     # 4. sollevamento
    b = mano_presa + k / n_soll * salita                           # il bersaglio sale un po' a ogni posa, da dove e' la mano
    posa = ik(b, posa, posa_presa, spostamento_presa, PASSI_SOLLEVAMENTO, rotazione_presa, PASSO_ADAM_FINE)   # parte dalla posa precedente, resta vicina alla posa di presa, mano che non gira
    pose.append(posa), spostamenti.append(spostamento_presa), bersagli.append(b), fasi.append("sollevamento")

# articolazioni e rotazione della mano di ogni posa, e controlli
scheletri = [scheletro_nella_scena(p, t) for p, t in zip(pose, spostamenti)]   # lo scheletro di ogni posa
articolazioni = np.stack([J.detach().numpy() for J, _, _ in scheletri])        # (pose x 24 x 3)
rotazioni_mano = np.stack([A[MANO, :3, :3].detach().numpy() for _, A, _ in scheletri])   # rotazione della mano in ogni posa: servira' a far ruotare l'oggetto con lei
distanze = np.linalg.norm(articolazioni[:, MANO] - np.array(bersagli), axis=1) * cm   # mano - bersaglio in ogni posa, in cm
passi = np.linalg.norm(np.diff(articolazioni[:, MANO], axis=0), axis=1) * cm   # passo k = da posa k a posa k+1: quanto si muove la mano (scatti)
fine_pausa = contatto + n_pausa
altezze = np.array([altezza_minima_mano(V) for _, _, V in scheletri])   # punto piu' basso di avambraccio e mano sopra il tavolo, in ogni posa
fasi = np.array(fasi)
print(f"{len(pose)} pose a {FPS} fps: {n_avv} avvicinamento, {n_pausa} pausa, {n_soll} sollevamento; contatto = posa {contatto}")
print(f"avatar spostato di {np.linalg.norm(spostamento_avatar) * cm:.0f} cm; mano al contatto a {distanze[contatto]:.1f} cm dal bersaglio")
print(f"punto piu' basso di avambraccio e mano sopra il tavolo: avvicinamento {altezze[:contatto].min():.1f} cm, "
      f"contatto {altezze[contatto]:.1f} cm, sollevamento {altezze[fine_pausa:].min():.1f} cm"
      + ("  <-- SOTTO IL TAVOLO" if altezze.min() < 0 else ""))
print(f"sollevamento: mano dal bersaglio in media {distanze[fasi == 'sollevamento'].mean():.1f} cm, "
      f"al massimo {distanze[fasi == 'sollevamento'].max():.1f} cm; alla fine a {distanze[-1]:.1f} cm")
print(f"spostamento della mano tra pose consecutive (cm): avvicinamento max {passi[:contatto].max():.1f}, "
      f"pausa max {passi[contatto:fine_pausa].max():.1f}, passaggio pausa->sollevamento {passi[fine_pausa]:.1f}, "
      f"sollevamento max {passi[fine_pausa + 1:].max():.1f}")
giri = [np.degrees(np.arccos(np.clip((np.trace(r @ rotazioni_mano[contatto].T) - 1) / 2, -1, 1))) for r in rotazioni_mano[contatto:]]
print(f"rotazione della mano dal contatto: al massimo {max(giri):.1f} gradi, alla fine {giri[-1]:.1f} (LAMBDA_MANO {LAMBDA_MANO})")
angolo = lambda a, b: np.degrees(np.arccos(np.clip(a @ b, -1, 1)))
R_contatto = rotazioni_mano[contatto]
print(f"mano al contatto (LAMBDA_PRESA {LAMBDA_PRESA}): palmo a {angolo(R_contatto @ [0, -1, 0], palmo):.0f} gradi "
      f"dalla direzione dell'oggetto, dita a {angolo(R_contatto @ [-1, 0, 0], dita):.0f} gradi da quelle volute; "
      f"scarto totale dalla rotazione voluta {np.degrees(np.arccos(np.clip((np.trace(R_contatto @ ROTAZIONE_PRESA.numpy().T) - 1) / 2, -1, 1))):.0f} gradi")
# tutto quello che serve a veste.py (pose, spostamenti, forma, orientamento, scala) e al trasporto (contatto, articolazioni, rotazioni della mano)
np.savez(f"export/{SEQ}_sequenza_f{FOTOGRAMMA:03d}.npz", pose=torch.stack(pose).reshape(-1, 69).numpy(),
         spostamenti=np.array(spostamenti), bersagli=np.array(bersagli), fasi=fasi, contatto=contatto, fps=FPS,
         articolazioni=articolazioni, rotazioni_mano=rotazioni_mano, orientamento=scheletro["orientamento"],
         forma=scheletro["forma"], scala=scala, fotogramma=FOTOGRAMMA)

# immagine: vista di lato con alcuni scheletri della sequenza (colore = tempo) e il percorso della mano
parents = smpl.parents.numpy()                                     # il "padre" di ogni articolazione, per disegnare le ossa
lato = orizzontale / dist_orizz                                    # orizzontale, verso l'oggetto
x, y = (articolazioni - p_tavolo) @ lato * cm, (articolazioni - p_tavolo) @ su * cm   # coordinate di lato in cm: verso l'oggetto e sopra il tavolo
colori = plt.cm.viridis(np.linspace(0, 1, len(pose)))
plt.figure(figsize=(8, 8))
for k in list(range(0, len(pose), 8)) + [contatto, len(pose) - 1]:   # una posa ogni 8, piu' il contatto e l'ultima
    for j in range(1, 24):
        plt.plot([x[k, j], x[k, parents[j]]], [y[k, j], y[k, parents[j]]], c=colori[k], lw=1.5)
plt.plot(x[:, MANO], y[:, MANO], "r.-", ms=3, label="mano")
bx, by = (np.array(bersagli) - p_tavolo) @ lato * cm, (np.array(bersagli) - p_tavolo) @ su * cm
plt.plot(bx, by, "k*", ms=6, label="bersagli")
plt.axhline(0, c="gray")                                           # il piano del tavolo
plt.gca().set_aspect("equal")
plt.xlabel("cm, in orizzontale verso l'oggetto")
plt.ylabel("cm sopra il tavolo")
plt.legend()
plt.title("sequenza (viola = inizio, giallo = fine)")
os.makedirs("output/progetto/trasporto", exist_ok=True)
plt.savefig(f"output/progetto/trasporto/sequenza_{SEQ}_f{FOTOGRAMMA:03d}.png", bbox_inches="tight", dpi=80)
print(f"salvati export/{SEQ}_sequenza_f{FOTOGRAMMA:03d}.npz e output/progetto/trasporto/sequenza_{SEQ}_f{FOTOGRAMMA:03d}.png")