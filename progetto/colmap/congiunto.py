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
IMMAGINI = f"data/{SEQ}/immagini"                  # sottocartelle A e B
USCITA = f"data/{SEQ}/colmap"
VOCABOLARIO = "data/colmap/vocab_tree_faiss_flickr100K_words256K.bin"
PUNTI_MAX = 8192                                   # punti SIFT al massimo per immagine
OVERLAP, PERIODO, VICINE = 10, 10, 50

os.makedirs(USCITA, exist_ok=True)
db = f"{USCITA}/database.db"
if os.path.exists(db):
    os.remove(db)                                  # si riparte sempre da zero
nomi = [f"{v}/{f}" for v in ("A", "B") for f in sorted(os.listdir(f"{IMMAGINI}/{v}"))]   # A poi B, in ordine di tempo
print(f"{len(nomi)} immagini")

# 1. estrazione
inizio = time.time()
estrazione = pycolmap.FeatureExtractionOptions()
estrazione.use_gpu = True
estrazione.sift.max_num_features = PUNTI_MAX
lettore = pycolmap.ImageReaderOptions()
lettore.camera_model = "SIMPLE_RADIAL"
pycolmap.extract_features(db, IMMAGINI, image_names=nomi, camera_mode=pycolmap.CameraMode.PER_FOLDER,
                          reader_options=lettore, extraction_options=estrazione, device=pycolmap.Device.cuda)
print(f"1. estrazione: {time.time() - inizio:.0f} s")

# 2. abbinamento sequenziale con chiusura dei giri
inizio = time.time()
coppie = pycolmap.SequentialPairingOptions()
coppie.overlap = OVERLAP
coppie.quadratic_overlap = True
coppie.loop_detection = True
coppie.loop_detection_period = PERIODO
coppie.loop_detection_num_images = VICINE
coppie.vocab_tree_path = VOCABOLARIO
abbinamento = pycolmap.FeatureMatchingOptions()
abbinamento.use_gpu = True
abbinamento.guided_matching = True
pycolmap.match_sequential(db, matching_options=abbinamento, pairing_options=coppie, device=pycolmap.Device.cuda)
print(f"2. abbinamento: {time.time() - inizio:.0f} s")

# 3. ricostruzione incrementale
inizio = time.time()
modelli = pycolmap.incremental_mapping(db, IMMAGINI, f"{USCITA}/sparse")
print(f"3. ricostruzione: {time.time() - inizio:.0f} s, {len(modelli)} modelli")
for k, m in modelli.items():
    registrate = [m.images[i].name for i in m.reg_image_ids()]
    print(f"   modello {k}: A {sum(n.startswith('A/') for n in registrate)}, B {sum(n.startswith('B/') for n in registrate)} "
          f"immagini registrate, {m.num_points3D()} punti, errore medio {m.compute_mean_reprojection_error():.2f} px, "
          f"{m.num_cameras()} telecamere")
k = max(modelli, key=lambda k: modelli[k].num_reg_images())              # il modello piu' grande
print(f"   si tiene il modello {k}")

# 4. raddrizzamento e modello in testo
inizio = time.time()
pycolmap.undistort_images(f"{USCITA}/raddrizzate", f"{USCITA}/sparse/{k}", IMMAGINI)
raddrizzato = pycolmap.Reconstruction(f"{USCITA}/raddrizzate/sparse")
raddrizzato.write_text(f"{USCITA}/raddrizzate/sparse")
modelli[k].write_text(f"{USCITA}/sparse/{k}")
print(f"4. raddrizzamento: {time.time() - inizio:.0f} s -> {USCITA}/raddrizzate/ (images/, sparse/ in testo)")
for c in raddrizzato.cameras.values():
    print(f"   telecamera {c.camera_id}: {c.model.name} {c.width}x{c.height}, parametri {c.params.round(1)}")
