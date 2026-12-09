"""
congiunto.py - un solo COLMAP con le immagini dei due video (A stanza con gli oggetti, B tavolo vuoto): scena e
tavolo vuoto nascono nello stesso sistema di riferimento, senza allineamenti dopo.

Passi (pycolmap con CUDA, ambiente colmap):
  1. estrazione dei punti SIFT sulla GPU; una telecamera per cartella (A e B: stesso telefono, ma la messa a fuoco
     puo' cambiare la focale), modello SIMPLE_RADIAL (focale, centro, una distorsione radiale);
  2. abbinamento sequenziale: ogni immagine con le OVERLAP successive (piu' quelle a distanza 2, 4, 8, ...), e ogni
     PERIODO immagini una ricerca con il vocabolario delle VICINE immagini piu' simili, per chiudere i giri della
     stessa ripresa e per collegare A con B. Abbinamento guidato e verifica geometrica (matrice fondamentale);
  3. ricostruzione incrementale (telecamere e punti 3D);
  4. immagini raddrizzate (telecamere PINHOLE, niente distorsione: quelle che usano gsplat e i nostri script)
     e modello in testo.
Controlli stampati: modelli trovati, immagini registrate per cartella, errore di riproiezione.

Uso (ambiente colmap, dalla cartella ml-hugs), dopo progetto.riprese.estrai_fotogrammi:
    python -m progetto.colmap.congiunto
"""
import os
import time

import pycolmap

SEQ = "stanza2"
IMMAGINI = f"data/{SEQ}/immagini"             # cartella con due sottocartelle, A/ e B/, con le foto già estratte dai video
USCITA = f"data/{SEQ}/colmap"
VOCABOLARIO = "data/colmap/vocab_tree_faiss_flickr100K_words256K.bin"   # Il vocabolario trova, per una foto, le 50 più simili in tutto l'insieme (VICINE = 50), anche se sono lontane nel tempo o stanno nell'altro video. il vocabolario non è addestrato sulle nostre foto
PUNTI_MAX = 8192                              # punti SIFT al massimo per immagine
OVERLAP, PERIODO, VICINE = 10, 10, 50

os.makedirs(USCITA, exist_ok=True)
db = f"{USCITA}/database.db"        # è il file dove COLMAP salva punti e abbinamenti.
if os.path.exists(db):
    os.remove(db)                   # Se esiste già lo cancella, così ogni lancio riparte da zero e non mescola risultati vecchi e nuovi.
nomi = [f"{v}/{f}" for v in ("A", "B") for f in sorted(os.listdir(f"{IMMAGINI}/{v}"))]   # è l'elenco delle foto: prima tutte quelle di A, poi quelle di B, ciascun gruppo in ordine di nome, cioè in ordine di tempo. L'ordine conta, perché l'abbinamento "sequenziale" del passo 2 confronta ogni foto con quelle che la seguono nell'elenco.
print(f"{len(nomi)} immagini")

# 1. estrazione con metodo sift: apre ogni foto e cerca i punti caratteristici. per ognuno salva poi la posizione e il descrittore
inizio = time.time()
estrazione = pycolmap.FeatureExtractionOptions() # per settare opzioni di sift sul come cercare i èunti
estrazione.use_gpu = True                        # per fare girare su gpu
estrazione.sift.max_num_features = PUNTI_MAX     # max punti caratteristici
lettore = pycolmap.ImageReaderOptions()          # per dire come leggere le foto e che telecamera assegnare a ognuna.
lettore.camera_model = "SIMPLE_RADIAL"           # modello della telecamera che COLMAP dovrà stimare.
# chiamata 
pycolmap.extract_features(db, IMMAGINI, image_names=nomi, camera_mode=pycolmap.CameraMode.PER_FOLDER, reader_options=lettore, extraction_options=estrazione, device=pycolmap.Device.cuda)
# per camera in colmap si intende: 
# descriver com'è fatto l'obiettivo: focale, centro dell'immagine, distorsione. È la matrice K.
# in questo caso abbiamo detto di creare una telecamera per cartella. COLMAP guarda la parte prima della / (A o B) e crea due telecamere, una per A e una per B, con diversa focale
print(f"1. estrazione: {time.time() - inizio:.0f} s")

# 2. abbinamento sequenziale con chiusura dei giri. 
# dopo il blocco 1 ogni foto ha i suoi punti caratteristici, ma le foto non sono ancora collegate tra loro. Questo blocco crea i collegamenti: decide quali coppie di foto confrontare e, per ognuna, quali punti delle due foto sono lo stesso punto della stanza.
inizio = time.time()
# prima regola confronto
coppie = pycolmap.SequentialPairingOptions() # invece che confrontare tutte le foto con tute, confronta solo le foto vicine nel tempo
coppie.overlap = OVERLAP                     # confronta ogni foto con le 10 che la seguono nell'elenco
coppie.quadratic_overlap = True              # ogni tanto qualche salto più lungo.
# seconda regola confronto
coppie.loop_detection = True                 # si confrontano anche le foto simili, ovunque siano
coppie.loop_detection_period = PERIODO       # ogni 10 foto (PERIODO) se ne prende l'impronta (le "parole visive")
coppie.loop_detection_num_images = VICINE    # si cercano le 50 foto più simili in tutto l'elenco (VICINE)
coppie.vocab_tree_path = VOCABOLARIO         # si sfrutta il dizionario per trovare le vicine
# come confrontare una coppia una volta trovata
abbinamento = pycolmap.FeatureMatchingOptions() # per definire impostanzioni abbinamento
abbinamento.use_gpu = True
abbinamento.guided_matching = True  # di base colmap già usa somiglianza descrittori e controllo geometria (matrice fondamentale con ransac), qui aggiunge anche la ricerca guidata solo sulla linea epipolare
# chiamata finale abbinamento
pycolmap.match_sequential(db, matching_options=abbinamento, pairing_options=coppie, device=pycolmap.Device.cuda)
print(f"2. abbinamento: {time.time() - inizio:.0f} s")

# 3. ricostruzione incrementale
# COLMAP ha ora la rete di collegamenti tra le foto. Da questa rete costruisce la ricostruzione vera: dove stava il telefono in ogni foto e dove stanno i punti nella stanza.
inizio = time.time()
modelli = pycolmap.incremental_mapping(db, IMMAGINI, f"{USCITA}/sparse") # unica chiamata, dentro c'è tutta la structure from motion
# Parte da due foto con molti punti in comune, Dagli abbinamenti ricava come la seconda telecamera è spostata e ruotata rispetto alla prima, e triangola i primi punti 3D: il punto è dove si incontrano i due raggi.
# Aggiunge una foto alla volta. Sceglie una foto che vede molti punti già ricostruiti eonoscendo dove stanno quei punti in 3D e dove appaiono nella foto, calcola dove stava il telefono e Poi triangola i punti nuovi che quella foto vede insieme alle altre.
print(f"3. ricostruzione: {time.time() - inizio:.0f} s, {len(modelli)} modelli")
#controlli
for k, m in modelli.items():
    registrate = [m.images[i].name for i in m.reg_image_ids()]   # Per ogni modello (k è il numero, m la ricostruzione) prende i nomi delle foto registrate, cioè quelle per cui COLMAP è riuscito a calcolare la posizione del telefono.
    print(f"   modello {k}: A {sum(n.startswith('A/') for n in registrate)}, B {sum(n.startswith('B/') for n in registrate)} " 
          f"immagini registrate, {m.num_points3D()} punti, errore medio {m.compute_mean_reprojection_error():.2f} px, " # Quante foto di A e quante di B ha registrato, Quanti punti 3D, L'errore medio di riproiezione
          f"{m.num_cameras()} telecamere")  # quante telecamere
k = max(modelli, key=lambda k: modelli[k].num_reg_images())        # Se i modelli sono più di uno, tiene quello con più foto registrate. max scorre i numeri dei modelli e, con key, li confronta per numero di foto registrate
print(f"   si tiene il modello {k}")

# 4. raddrizzamento e modello in testo
# telecamera che ha distorsione: nelle foto originali le linee dritte vicino ai bordi sono leggermente curve. gsplat e i nostri script usano invece il modello pinhole puro del capitolo A della teoria,
inizio = time.time()
pycolmap.undistort_images(f"{USCITA}/raddrizzate", f"{USCITA}/sparse/{k}", IMMAGINI) # Per ogni foto COLMAP conosce la distorsione stimata (il coefficiente k della telecamera SIMPLE_RADIAL). Calcola allora dove ogni pixel sarebbe caduto con un obiettivo perfetto e ricrea l'immagine cos.
# corregge sia le foto (raddrizzate) che il modello (sparse). il modello ha ora tipo pinhole
raddrizzato = pycolmap.Reconstruction(f"{USCITA}/raddrizzate/sparse") # COLMAP salva i modelli in un formato binario, compatto ma illeggibile senza la sua libreria, queste righe lo lo riscrivono in test
raddrizzato.write_text(f"{USCITA}/raddrizzate/sparse")
modelli[k].write_text(f"{USCITA}/sparse/{k}")
# controllo finale
# ci devono essere due telecamere, A e B, con focali simili ma non per forza identiche: stesso telefono, messa a fuoco forse un po' diversa;
# il centro dovrebbe stare vicino al centro dell'immagine (circa metà larghezza e metà altezza). Se fosse molto spostato, la stima della telecamera sarebbe sospetta.
print(f"4. raddrizzamento: {time.time() - inizio:.0f} s -> {USCITA}/raddrizzate/ (images/, sparse/ in testo)")
for c in raddrizzato.cameras.values():
    print(f"   telecamera {c.camera_id}: {c.model.name} {c.width}x{c.height}, parametri {c.params.round(1)}")
