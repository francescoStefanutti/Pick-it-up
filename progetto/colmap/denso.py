"""
denso.py - dense COLMAP (patch match stereo, on the GPU) for the images of one stanza2 folder: depth
maps for the _denso variant of addestra_scena.py (initial points, depth loss).

Workspace data/<SEQ>/colmap/denso: undistorted images and model in metres (links), so the
depths already come out in metres. Steps:
  1. neighbour views chosen by hand: for each image of the folder the VICINE images of the SAME folder with the most
     COLMAP points in common (the images of B have the empty table: as neighbours of A they would give wrong
     depths around the objects);
  2. photometric pass on all the images of the folder (images reduced to LATO_MAX pixels on the long side);
  3. geometric pass (consistency between the depths of the neighbours, with filtering) on one image every OGNI, the ones
     that addestra_scena.py uses for the initial points.
Outputs: stereo/depth_maps/<folder>/<name>.photometric.bin and .geometric.bin (COLMAP format).

Usage (colmap environment, from the ml-hugs folder; needs the GPU), after progetto.riferimento.metro:
    python -m progetto.colmap.denso
"""
import os
import time

import pycolmap

SEQ = "stanza2"
CARTELLA = os.environ.get("CARTELLA", "A")      # we work only on folder A because folder B has the empty table, so we would compare against wrong depths
LATO_MAX = 1000          # PatchMatch works on photos reduced to 1000 px on the long side (faster)
VICINE = 10              # neighbour views per image (to compare with)
OGNI = 4                 # geometric pass: one image every OGNI (like OGNI in addestra_scena.py)
c = f"data/{SEQ}/colmap" # short name for the COLMAP folder
W = f"{c}/denso"         # the workspace (W stands for workspace)

# workspace: links to the undistorted images and to the model in metres
# a workspace is needed because COLMAP's PatchMatch expects a folder with a fixed structure:
os.makedirs(f"{W}/stereo", exist_ok=True)       # creates the stereo folder
 # instead of copying thousands of images it creates two symlinks
for nome, sorgente in [("images", "../raddrizzate/images"), ("sparse", "../metrico")]:      # images points to the undistorted photos (COLMAP wants pinhole cameras), sparse points to the metric model so the output is in metres
    if not os.path.exists(f"{W}/{nome}"):
        os.symlink(sorgente, f"{W}/{nome}") 
for sotto in ("depth_maps", "normal_maps", "consistency_graphs"):       # creates the three output subfolders
    os.makedirs(f"{W}/stereo/{sotto}/{CARTELLA}", exist_ok=True)

# 1. the choice of the neighbour views
# Goal: for each photo of A find the 10 photos of A that see the same area the most.
# Criterion: two photos are as similar as the number of 3D points they both see.
nomi = {int(r[0]): r[9] for r in [l.split() for l in open(f"{c}/metrico/images.txt") if not l.startswith("#")][::2]}        # takes the image name
mie = {i for i, n in nomi.items() if n.startswith(f"{CARTELLA}/")}  # only the photos of folder A are kept
comuni = {i: {} for i in mie}                          # An empty table is prepared: for each photo, a dictionary that will say "with photo b I have N points in common".
for l in open(f"{c}/metrico/points3D.txt"):                     # loop over the COLMAP points
    if l.startswith("#"):
        continue
    traccia = sorted({int(x) for x in l.split()[8::2]} & mie)   # takes only the IDs of the photos that see the point, and so builds the list of photos of A that see this point.
    # I want to count how many times two photos see the same point.
    for a in traccia:   
        for b in traccia:       # I take two different photos of the track
            if a != b:
                comuni[a][b] = comuni[a].get(b, 0) + 1      # I add that they share a point
ordinate = sorted(mie, key=lambda i: nomi[i])               # The IDs are sorted by name
vicine = {i: sorted(comuni[i], key=comuni[i].get, reverse=True)[:VICINE] for i in ordinate}   # puts the other photos in order of points in common, highest first, and keeps the first 10.


def scrivi_cfg(riferimenti, percorso):          # references: for which photos to compute the depth. It changes between the two passes.
    """patch-match.cfg: for each reference image, its name and the list of its neighbours."""
    with open(percorso, "w") as f:
        for i in riferimenti:
            f.write(f"{nomi[i]}\n{', '.join(nomi[j] for j in vicine[i])}\n")


opzioni = pycolmap.PatchMatchOptions()          # The object is created with all the default PatchMatch settings.
opzioni.max_image_size = LATO_MAX               # Only the size is changed: the photos are reduced to 1000 px on the long side

# 2. photometric pass on all of them
scrivi_cfg(ordinate, f"{W}/stereo/patch-match.cfg")     # references = ALL the photos of A
opzioni.geom_consistency = False                        # comparison using only colour similarity
inizio = time.time()
pycolmap.patch_match_stereo(W, options=opzioni, config_path=f"{W}/stereo/patch-match.cfg")      # the actual computation, on the GPU:
print(f"2. fotometrica: {len(ordinate)} immagini in {time.time() - inizio:.0f} s")

# 3. geometric pass on one every OGNI
scrivi_cfg(ordinate[::OGNI], f"{W}/stereo/patch-match-geometrica.cfg")      # references: one photo every 4, in video order
opzioni.geom_consistency = True                         # besides the colours it checks that the depth of the pixel, projected into the neighbour, is consistent
opzioni.filter = True                                   # at the end it deletes the pixels that are not confirmed by enough neighbours
inizio = time.time()
pycolmap.patch_match_stereo(W, options=opzioni, config_path=f"{W}/stereo/patch-match-geometrica.cfg")
print(f"3. geometrica: {len(ordinate[::OGNI])} immagini in {time.time() - inizio:.0f} s")
fatte = [n for n in os.listdir(f"{W}/stereo/depth_maps/{CARTELLA}") if n.endswith(".geometric.bin")]
print(f"mappe geometriche in {W}/stereo/depth_maps/{CARTELLA}/: {len(fatte)}")
