"""
congiunto.py - a single COLMAP with the images of both videos (A room with the objects, B empty table): scene and
empty table are born in the same reference frame, with no alignment afterwards.

Steps (pycolmap with CUDA, colmap environment):
  1. extraction of the SIFT points on the GPU; one camera per folder (A and B: same phone, but the focus
     can change the focal length), SIMPLE_RADIAL model (focal length, centre, one radial distortion);
  2. sequential matching: each image with the next OVERLAP ones (plus those at distance 2, 4, 8, ...), and every
     PERIODO images a vocabulary search for the VICINE most similar images, to close the loops of the
     same recording and to link A with B. Guided matching and geometric verification (fundamental matrix);
  3. incremental reconstruction (cameras and 3D points);
  4. undistorted images (PINHOLE cameras, no distortion: the ones used by gsplat and our scripts)
     and model in text format.
Printed checks: models found, registered images per folder, reprojection error.

Usage (colmap environment, from the ml-hugs folder), after progetto.riprese.estrai_fotogrammi:
    python -m progetto.colmap.congiunto
"""
import os
import time

import pycolmap

SEQ = "stanza2"
IMMAGINI = f"data/{SEQ}/immagini"             # folder with two subfolders, A/ and B/, with the photos already extracted from the videos
USCITA = f"data/{SEQ}/colmap"
VOCABOLARIO = "data/colmap/vocab_tree_faiss_flickr100K_words256K.bin"   # For a photo, the vocabulary finds the 50 most similar ones in the whole set (VICINE = 50), even if they are far in time or belong to the other video. The vocabulary is not trained on our photos
PUNTI_MAX = 8192                              # maximum SIFT points per image
OVERLAP, PERIODO, VICINE = 10, 10, 50

os.makedirs(USCITA, exist_ok=True)
db = f"{USCITA}/database.db"        # the file where COLMAP saves points and matches.
if os.path.exists(db):
    os.remove(db)                   # If it already exists it is deleted, so every run starts from scratch and does not mix old and new results.
nomi = [f"{v}/{f}" for v in ("A", "B") for f in sorted(os.listdir(f"{IMMAGINI}/{v}"))]   # the list of photos: first all those of A, then those of B, each group in name order, i.e. in time order. The order matters, because the "sequential" matching of step 2 compares each photo with the ones that follow it in the list.
print(f"{len(nomi)} immagini")

# 1. SIFT extraction: opens each photo and looks for keypoints; for each one it saves the position and the descriptor
inizio = time.time()
estrazione = pycolmap.FeatureExtractionOptions() # to set the SIFT options on how to look for the points
estrazione.use_gpu = True                        # to run on the GPU
estrazione.sift.max_num_features = PUNTI_MAX     # max keypoints
lettore = pycolmap.ImageReaderOptions()          # to say how to read the photos and which camera to assign to each one.
lettore.camera_model = "SIMPLE_RADIAL"           # camera model that COLMAP will have to estimate.
# call
pycolmap.extract_features(db, IMMAGINI, image_names=nomi, camera_mode=pycolmap.CameraMode.PER_FOLDER, reader_options=lettore, extraction_options=estrazione, device=pycolmap.Device.cuda)
# in COLMAP a camera means:
# describing what the lens is like: focal length, image centre, distortion. It is the matrix K.
# here we asked for one camera per folder. COLMAP looks at the part before the / (A or B) and creates two cameras, one for A and one for B, with different focal lengths
print(f"1. estrazione: {time.time() - inizio:.0f} s")

# 2. sequential matching with loop closure.
# after block 1 each photo has its keypoints, but the photos are not yet linked to each other. This block creates the links: it decides which pairs of photos to compare and, for each pair, which points of the two photos are the same point of the room.
inizio = time.time()
# first comparison rule
coppie = pycolmap.SequentialPairingOptions() # instead of comparing every photo with every other, compare only photos that are close in time
coppie.overlap = OVERLAP                     # compare each photo with the 10 that follow it in the list
coppie.quadratic_overlap = True              # every now and then some longer jumps.
# second comparison rule
coppie.loop_detection = True                 # similar photos are compared too, wherever they are
coppie.loop_detection_period = PERIODO       # every 10 photos (PERIODO) one takes its fingerprint (the "visual words")
coppie.loop_detection_num_images = VICINE    # the 50 most similar photos in the whole list are searched (VICINE)
coppie.vocab_tree_path = VOCABOLARIO         # the vocabulary is used to find the neighbours
# how to compare a pair once it is found
abbinamento = pycolmap.FeatureMatchingOptions() # to set the matching options
abbinamento.use_gpu = True
abbinamento.guided_matching = True  # by default COLMAP already uses descriptor similarity and a geometric check (fundamental matrix with RANSAC); here we also add the guided search only along the epipolar line
# final matching call
pycolmap.match_sequential(db, matching_options=abbinamento, pairing_options=coppie, device=pycolmap.Device.cuda)
print(f"2. abbinamento: {time.time() - inizio:.0f} s")

# 3. incremental reconstruction
# COLMAP now has the network of links between the photos. From this network it builds the actual reconstruction: where the phone was in each photo and where the points are in the room.
inizio = time.time()
modelli = pycolmap.incremental_mapping(db, IMMAGINI, f"{USCITA}/sparse") # a single call, the whole structure from motion is inside
# It starts from two photos with many points in common. From the matches it obtains how the second camera is moved and rotated with respect to the first, and triangulates the first 3D points: the point is where the two rays meet.
# It adds one photo at a time. It picks a photo that sees many already reconstructed points; knowing where those points are in 3D and where they appear in the photo, it computes where the phone was, and then triangulates the new points that this photo sees together with the others.
print(f"3. ricostruzione: {time.time() - inizio:.0f} s, {len(modelli)} modelli")
# checks
for k, m in modelli.items():
    registrate = [m.images[i].name for i in m.reg_image_ids()]   # For each model (k is the number, m the reconstruction) it takes the names of the registered photos, i.e. those for which COLMAP managed to compute the position of the phone.
    print(f"   modello {k}: A {sum(n.startswith('A/') for n in registrate)}, B {sum(n.startswith('B/') for n in registrate)} " 
          f"immagini registrate, {m.num_points3D()} punti, errore medio {m.compute_mean_reprojection_error():.2f} px, " # How many photos of A and how many of B were registered, how many 3D points, the mean reprojection error
          f"{m.num_cameras()} telecamere")  # how many cameras
k = max(modelli, key=lambda k: modelli[k].num_reg_images())        # If there is more than one model, it keeps the one with the most registered photos. max runs over the model numbers and, with key, compares them by number of registered photos
print(f"   si tiene il modello {k}")

# 4. undistortion and model in text format
# camera with distortion: in the original photos straight lines near the borders are slightly curved. gsplat and our scripts instead use the pure pinhole model of chapter A of the theory,
inizio = time.time()
pycolmap.undistort_images(f"{USCITA}/raddrizzate", f"{USCITA}/sparse/{k}", IMMAGINI) # For each photo COLMAP knows the estimated distortion (the k coefficient of the SIMPLE_RADIAL camera). It then computes where each pixel would have fallen with a perfect lens and rebuilds the image accordingly.
# it corrects both the photos (undistorted) and the model (sparse). The model now has the pinhole type
raddrizzato = pycolmap.Reconstruction(f"{USCITA}/raddrizzate/sparse") # COLMAP saves the models in a binary format, compact but unreadable without its library; these lines rewrite it as text
raddrizzato.write_text(f"{USCITA}/raddrizzate/sparse")
modelli[k].write_text(f"{USCITA}/sparse/{k}")
# final check
# there must be two cameras, A and B, with similar but not necessarily identical focal lengths: same phone, maybe slightly different focus;
# the centre should be close to the image centre (about half width and half height). If it were far off, the camera estimate would be suspicious.
print(f"4. raddrizzamento: {time.time() - inizio:.0f} s -> {USCITA}/raddrizzate/ (images/, sparse/ in testo)")
for c in raddrizzato.cameras.values():
    print(f"   telecamera {c.camera_id}: {c.model.name} {c.width}x{c.height}, parametri {c.params.round(1)}")
