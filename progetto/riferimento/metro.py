"""
metro.py - brings the COLMAP model of stanza2 to metres, using the measured table as a ruler.

Why: COLMAP reconstructs the room up to a scale (arbitrary units) and with randomly oriented axes. SMPL, and therefore the avatar, is in metres:
with the room in metres the avatar goes in with scale 1, and all distances (margins, errors, lift) can be read directly in centimetres.

How: the four corners of the table, clicked in a few photos, are triangulated in 3D (COLMAP units); then we look for the similarity (scale, rotation, translation)
that brings them onto their positions measured with the tape, and it is applied to the whole model: cameras and points.

Final reference frame (looking at the table as in the first photo of A):
  - origin at the front right corner of the top (AD);
  - x axis along the short side (l1) towards the back, y axis along the long side (l2) towards the left, z up;
  - table top at z = 0, floor at z = -ALTEZZA; units: metres.
  Corners: AD (0, 0), FD (l1, 0), AS (0, l2), FS (l1, l2)   (A/F = front/back, D/S = right/left).

Steps:
  1. Triangulation: each corner, clicked in 3-5 undistorted photos (CLIC), becomes a 3D point with the DLT. Check: distance in pixels between the reprojected point and each click.
  2. Umeyama: similarity x_metres = s R x_colmap + t from the triangulated corners to the measured ones.
     Checks: residual of each corner in cm, sides and diagonals in cm, ratio l2/l1 (it does not depend on the scale, so it checks the shape of the reconstructed rectangle).
  3. Independent checks with the COLMAP 3D points (not used for the similarity):
     the table points must be at z ~ 0, the floor ones at -ALTEZZA, and around each object there must be points where we measured it.
  4. Outputs:
     - data/<SEQ>/colmap/metrico/: the same COLMAP model (cameras.txt, images.txt, points3D.txt) in metres;
     - export/<SEQ>_riferimento.npz: the similarity and the measurements (table, floor, objects), for the other scripts;
     - output/progetto/riferimento/metro.png: measured table and objects projected on two photos, for a visual check.

Inputs: the undistorted model of progetto.colmap.congiunto (PINHOLE cameras, photos without distortion).

Usage (cv environment, from the ml-hugs folder), after progetto.colmap.congiunto:
    python -m progetto.riferimento.metro
"""
import os
import shutil

import imageio.v2 as imageio
import matplotlib.pyplot as plt
import numpy as np

SEQ = "stanza2"
MODELLO = f"data/{SEQ}/colmap/raddrizzate/sparse"   # the undistorted COLMAP reconstruction from congiunto.py (pinhole camera)
IMMAGINI = f"data/{SEQ}/colmap/raddrizzate/images"  # the undistorted frames coming from congiunto.py
USCITA = f"data/{SEQ}/colmap/metrico"

# tape-measure measurements, in cm
L1 = 49.3          # short side of the table
L2 = 129.0         # long side of the table
ALTEZZA = 74.0     # from the floor to the surface of the top
# objects: centre of the base (x along l1 from the front edge, y along l2 from the right edge) and sizes
# (along x, along y, height); the box and the bottle have the long side parallel to l2
OGGETTI = {"scatola":   {"centro": (21.0, 29.7),  "dimensioni": (9.0, 10.6, 8.6)},
           "borraccia": {"centro": (21.0, 64.5),  "dimensioni": (7.0, 7.0, 26.4)},
           "flacone":   {"centro": (21.0, 99.3),  "dimensioni": (5.8, 9.5, 22.3)}}
ANGOLI = {"AD": (0.0, 0.0), "FD": (49.3, 0.0), "AS": (0.0, 129.0), "FS": (49.3, 129.0)}

# corners of the table top clicked (u, v) in the undistorted images of A. From the clicks we will triangulate the 3D positions of the corners
CLIC = {"AS": {"A/00000.png": (62, 1010), "A/02983.png": (130, 951), "A/02880.png": (4, 893),
               "A/00449.png": (45, 718), "A/03120.png": (482, 841)},
        "AD": {"A/00000.png": (1053, 1016), "A/02983.png": (832, 1388), "A/02880.png": (944, 1138),
               "A/00449.png": (456, 1475), "A/03120.png": (210, 1557)},
        "FS": {"A/00000.png": (178, 903), "A/02983.png": (445, 887), "A/00604.png": (1012, 700),
               "A/03120.png": (867, 835)},
        "FD": {"A/00000.png": (985, 903), "A/00604.png": (727, 1505), "A/00693.png": (368, 1305)}}
VISTE_CONTROLLO = ["A/00000.png", "A/00604.png"]

# COLMAP saves the rotations as quaternions (4 numbers), while the computations need 3 × 3 matrices, so two conversion functions are needed.

# function from quaternion to rotation matrix
def rotazione(q):
    w, x, y, z = q
    return np.array([[1 - 2 * (y * y + z * z), 2 * (x * y - z * w), 2 * (x * z + y * w)],
                     [2 * (x * y + z * w), 1 - 2 * (x * x + z * z), 2 * (y * z - x * w)],
                     [2 * (x * z - y * w), 2 * (y * z + x * w), 1 - 2 * (x * x + y * y)]])

#function from rotation matrix to quaternion
def quaternione(R):
    w = np.sqrt(max(1 + np.trace(R), 1e-12)) / 2
    q = np.array([w, (R[2, 1] - R[1, 2]) / (4 * w), (R[0, 2] - R[2, 0]) / (4 * w), (R[1, 0] - R[0, 1]) / (4 * w)])
    return q / np.linalg.norm(q)


#  ------- reading and translating the COLMAP data, from text to usable variables --------

# the COLMAP file cameras.txt has the structure:
#   CAMERA_ID, MODEL, WIDTH, HEIGHT, PARAMS[]
#      1      PINHOLE  1080   1928   1580.2 1580.2 540.1 964.3
camere = {}     # I create an empty dictionary
for r in [l.split() for l in open(f"{MODELLO}/cameras.txt") if not l.startswith("#")]:       # open the file and read one line at a time (only those that are not comments, i.e. that do not start with #). split breaks the line at the spaces
    fx, fy, cx, cy = map(float, r[4:8])   # takes elements 4 to 7 and saves them as parameters, converting them from text to float
    camere[int(r[0])] = np.array([[fx, 0, cx], [0, fy, cy], [0, 0, 1]])         # int(r[0]) converts the camera number ("1") to an integer, and it becomes the key. The value is the matrix K built from the parameters

# the COLMAP file images.txt has the structure:
#   IMAGE_ID, QW,  QX,   QY,  QZ,  TX,  TY, TZ,  CAMERA_ID,                             NAME POINTS2D[] as (X, Y, POINT3D_ID)
#      1     0.71 0.02 -0.70 0.03 1.25 0.40 3.10      1       A/00000.png                512.3 801.7 1024 633.0 410.2 -1 ...
#First line (the "head"): photo number, quaternion (4 numbers), translation (3 numbers), camera number, name.
#Second line: all the 2D points found in the photo, in groups of three: x, y and the number of the corresponding 3D point (−1 if it corresponds to none).
righe = [l.rstrip("\n") for l in open(f"{MODELLO}/images.txt") if not l.startswith("#")]        # As before it reads the file skipping the comments. This time it does not split the lines: with rstrip("\n") it only removes the newline character
teste, punti2d = righe[::2], righe[1::2]           # separates the two kinds of lines
viste = {}                                         # dictionary with structure: name -> (K, R, t): x_cam = R x + t (everything needed to project into that photo)
for r in teste:
    r = r.split()       #Runs over the heads and splits each one at the spaces
    viste[r[9]] = (camere[int(r[8])], rotazione(list(map(float, r[1:5]))), np.array(list(map(float, r[5:8]))))      # take via the id the K from the previous dictionary, the rotation then converted to a matrix, the translation

# the COLMAP file points3D.txt has the structure:
#   POINT3D_ID, X,    Y,   Z,   R,  G,  B, ERROR,    TRACK[] as (IMAGE_ID, POINT2D_IDX)
#     1024     0.82 -0.31 2.95 143 120  98 0.41             1 17 2 23 5 40
p3 = [l.split() for l in open(f"{MODELLO}/points3D.txt") if not l.startswith("#")]      # Reads the lines without comments and splits them
xyz = np.array([[float(v) for v in r[1:4]] for r in p3])            # For each line r it takes r[1:4], i.e. X, Y, Z, converts them to decimals, and puts everything in a numpy array. xyz is a matrix with one row per point and 3 columns

# After reading the model, in memory there are:
#   camere    camera number -> matrix K (focal lengths and centre, in pixels); one for A and one for B
#   teste     first line of each photo in images.txt (number, quaternion, translation, camera, name), kept to rewrite it in metres in step 4
#   punti2d   second line of each photo in images.txt (2D points and corresponding 3D points), copied unchanged in step 4
#   viste     photo name -> (K, R, t), with x_cam = R x + t (t is not the position of the phone: C = -R^T t)
#   p3        lines of points3D.txt split, to rewrite them in step 4 with the coordinates in metres
#   xyz       coordinates of the 3D points in COLMAP units, one row per point (N x 3)


# computes where the triangulated 3D point falls in that photo;
def proietta(nome, X):
    K, R, t = viste[nome]
    q = (X @ R.T + t) @ K.T
    return q[:, :2] / q[:, 2:]


# ---------- 1. DLT triangulation of the corners ----------
angoli_c = {}     # An empty dictionary for the results: corner name → 3D point in COLMAP units
print("1. angoli triangolati (scarto di riproiezione per vista, px)")
for nome_angolo, clic in CLIC.items():                # Runs over the four corners.
    A = []                                            # A is an empty list that will collect the equations
    for nome, (u, v) in clic.items():                 # For each photo in which the corner is clicked it takes the pixels of the click, u and v
        K, R, t = viste[nome]                         # takes from the viste dictionary the camera of that photo: K, R, t;
        P = K @ np.hstack([R, t[:, None]])            # builds the 3x4 projection matrix
        A += [u * P[2] - P[0], v * P[2] - P[1]]       # the two equations of that click that give the pixel coordinate from the 3D coordinate   u = P0 X / P2 X, v = P1 X / P2 X
    
    X = np.linalg.svd(np.array(A))[2][-1]             # Here the system of all the equations of all the points is solved
    # The system to solve is A · X = 0.
    # The solution X = 0 is useless (it is not a point). So we look for a vector X of length 1 that makes A · X as small as possible.
    # The SVD gives exactly this: it decomposes A into U, S, Vᵀ, and the last row of Vᵀ is the vector that A "squashes" the most. [2] takes Vᵀ (the third output of the SVD), [-1] its last row.
    angoli_c[nome_angolo] = X[:3] / X[3]              # X is in homogeneous coordinates, so we divide by w
    scarti = [np.linalg.norm(proietta(n, angoli_c[nome_angolo][None])[0] - np.array(uv)) for n, uv in clic.items()]  #     # check: after finding the 3D position of the corner, I reproject it to 2D and measure the distance from the pixel
    print(f"   {nome_angolo}: {len(clic)} viste, scarti {np.round(scarti, 1)}")


# ---------- 2. Umeyama towards the measurements ----------
# now I have both the triangulated points in COLMAP units and the ones measured in the chosen reference frame
# we must find the transformation that brings the former onto the latter: x_metres = s · R · x_colmap + t
nomi_angoli = list(ANGOLI)                                        # ordered list of the corners
A = np.array([angoli_c[n] for n in nomi_angoli])                  # the four triangulated corners, one row per corner, in COLMAP units
B = np.array([[ANGOLI[n][0], ANGOLI[n][1], 0.0] for n in nomi_angoli]) / 100     # the same corners as we want them, i.e. the coordinates of ANGOLI in cm with z = 0 added, divided by 100 to get metres.
ma, mb = A.mean(0), B.mean(0)                                     # find the centroids. Working with A - ma and B - mb, i.e. the points seen from their own centre, the translation disappears from the problem: only rotation and scale remain.
U, S, Vt = np.linalg.svd((B - mb).T @ (A - ma) / len(A))          # SVD of the cross-covariance matrix
D = np.eye(3); D[2, 2] = np.sign(np.linalg.det(U @ Vt))           # prevent reflections
Ru = U @ D @ Vt                                                   # rotation computed as  U · Vᵀ
s = np.trace(np.diag(S) @ D) / ((A - ma) ** 2).sum(1).mean()      # The scale is a ratio between the sum of the values of S (how much the points of B "extend" along the directions of A, once rotated) and the spread of the points of A (the mean squared distance from their centre).
tu = mb - s * Ru @ ma                                             # The translation: now that rotation and scale are known, it is the one that brings the centre of A, scaled and rotated, onto the centre of B.
metri = lambda X: s * X @ Ru.T + tu                               # metri is a small function that applies the similarity to any set of points
angoli_m = metri(A)                                               # we immediately apply the function to the triangulated corners: angoli_m are the corners in metres, to compare with the measurements.

# corner check
print(f"2. similitudine: 1 unita' di COLMAP = {100 * s:.2f} cm")  # Prints the scale found
for n, a, b in zip(nomi_angoli, angoli_m, B):   # zip runs over the three lists together: name, transformed corner, measured corner. For each it prints the two positions in cm and the distance between them.
    print(f"   {n}: triangolato {np.round(a * 100, 1)} cm, misurato {np.round(b * 100, 1)} cm, "f"scarto {np.linalg.norm(a - b) * 100:.1f} cm")
# check of sides and diagonals
lato = lambda p, q: np.linalg.norm(angoli_c[p] - angoli_c[q]) * s * 100   # the distance between two triangulated corners, multiplied by the scale and by 100, i.e. the length of that side in cm
print(f"   lati (cm): l1 davanti {lato('AD', 'FD'):.1f} e a sinistra {lato('AS', 'FS'):.1f} (misurato {L1:.1f}); "f"l2 davanti {lato('AD', 'AS'):.1f} e dietro {lato('FD', 'FS'):.1f} (misurato {L2:.1f})")
print(f"   diagonali (cm): {lato('AD', 'FS'):.1f} e {lato('FD', 'AS'):.1f} (rettangolo misurato: {np.hypot(L1, L2):.1f})")
# shape check
# Divides the sum of the two long sides by the sum of the two short sides. In this division the scale s appears above and below, so it cancels: the ratio depends only on the triangulation, not on Umeyama
# to distinguish two kinds of problem:
# right ratio, sides all wrong in the same proportion (the scale is wrong)
# wrong ratio: the very shape of the reconstructed rectangle is off
print(f"   rapporto l2/l1 (senza scala): {(lato('AD', 'AS') + lato('FD', 'FS')) / (lato('AD', 'FD') + lato('AS', 'FS')):.3f} "f"(misurato {L2 / L1:.3f})")


# ---------- 3. checks with the sparse points ----------
# the transformation was computed only with the 4 corners of the table. Now it is applied to all the COLMAP 3D points and we check whether they end up where they should.
P = metri(xyz)                    # transform all the COLMAP points to metres

#check of the table plane
sul_tavolo = ((P[:, 0] > 0.02) & (P[:, 0] < L1 / 100 - 0.02) & (P[:, 1] > 0.02) & (P[:, 1] < L2 / 100 - 0.02) & (np.abs(P[:, 2]) < 0.03)) # true/false mask with the conditions for a point to be on the table
vicini = P[sul_tavolo]            # points on the table
for _ in range(3):                # find the real plane through those points by least squares
    c = vicini.mean(0)            # centre of the points
    n = np.linalg.svd(vicini - c, full_matrices=False)[2][-1]   # normal of the plane with SVD (take the direction of least variation)
    n = n if n[2] > 0 else -n     # to always have the normal pointing up
    d = (vicini - c) @ n          # distance of each point from the plane
    vicini = vicini[np.abs(d) < 2.5 * d.std() + 1e-9]   # keep only points within a set distance
# print the tilt (the angle between the normal found and the z axis), which must be close to zero, and the height of the plane at the centre, which must be close to 0
print(f"3. piano del tavolo dai punti sparsi ({len(vicini)} punti): {np.degrees(np.arccos(n[2])):.2f} gradi da z, "f"altezza al centro {c[2] * 1000:+.1f} mm")

# check of the floor
sotto = P[(P[:, 2] < -ALTEZZA / 100 + 0.10) & (P[:, 2] > -ALTEZZA / 100 - 0.10) & (np.linalg.norm(P[:, :2] - [L1 / 200, L2 / 200], axis=1) < 2.0)]  # points that should be on the floor (at about -74 cm height and with a horizontal distance of less than 2)
# Prints the median of the heights of these points, in cm. It should be about -74 cm
print(f"   pavimento: mediana delle altezze dei punti entro 10 cm da -{ALTEZZA:.0f} cm ({len(sotto)} punti): "f"{np.median(sotto[:, 2]) * 100:.1f} cm")

# check of the objects
for nome, o in OGGETTI.items():
    cx, cy = o["centro"]; dx, dy, h = o["dimensioni"]  # for each of the three objects, it takes the measured centre (in cm) and the sizes.
    # centre only: the height from the sparse points is not reliable (spurious points above the objects), localizza.py measures it
    attorno = P[(np.linalg.norm(P[:, :2] - [cx / 100, cy / 100], axis=1) < 0.12) & (P[:, 2] > 0.01) & (P[:, 2] < h / 100)]      #  the points that should be on the object (distance on x < 12, 1 cm above the table, below the object height)
    if len(attorno):                # if there are points that satisfy the defined conditions
        m = np.median(attorno, 0)   # computes their median
        # prints x and y in cm next to the measured ones. If the object was measured well and the transformation is right, the two centres must be close,
        print(f"   {nome}: {len(attorno)} punti sopra il tavolo entro 12 cm e sotto la sua altezza; centro (mediana) "f"x {m[0] * 100:.1f}, y {m[1] * 100:.1f} cm (misurato {cx:.1f}, {cy:.1f})")


# ---------- 4. outputs ----------
# now that the transformation has been found and checked, it is actually applied and the results are written to disk.
# A COLMAP camera says how to go from a world point to the camera frame. We need the camera that does the same job starting from x_m.
os.makedirs(USCITA, exist_ok=True)                               # Creates the folder colmap/metrico/
shutil.copy(f"{MODELLO}/cameras.txt", f"{USCITA}/cameras.txt")   # copies cameras.txt as it is: the K matrices stay the same

# rewrites the cameras in metres
with open(f"{USCITA}/images.txt", "w") as f:                     # Opens the new images.txt for writing
    f.write(f"# Immagini di {MODELLO} portate in metri da progetto/riferimento/metro.py\n")  # puts at the top a comment that says where it comes from. COLMAP and our readers skip the lines with #
    for testa, pt in zip(teste, punti2d):                        # Runs over the photos, with the two lines of each together
        r = testa.split()
        _, R, t = viste[r[9]]                                    # From the head it takes the name (r[9]) and with the name it gets its R and t from the viste dictionary.
        # cameras: x_cam = R x_c + t, with x_c = Ru^T (x_m - tu) / s; multiplying the camera by s (the projection does not change): R' = R Ru^T, t' = s t - R' tu
        # parameters of the new metric COLMAP camera
        R2 = R @ Ru.T
        t2 = s * t - R2 @ tu
        f.write(" ".join([r[0], *[str(float(v)) for v in quaternione(R2)], *[str(float(v)) for v in t2], r[8], r[9]]) + "\n" + pt + "\n")   # Rewrites the photo in COLMAP format (photo number, rotation, translation, camera and name)

# rewrites the points in metres
with open(f"{USCITA}/points3D.txt", "w") as f:                   # Opens the new points3d.txt for writing
    f.write(f"# Punti di {MODELLO} portati in metri da progetto/riferimento/metro.py\n")    # comment as before
    for r, X in zip(p3, P):
        f.write(" ".join([r[0], *[str(float(v)) for v in X], *r[4:]]) + "\n")               # r[0]: the number, unchanged, the coordinates in metres, r[4:]: all the rest of the original line

# Saves in an .npz archive everything the other scripts need to know, each with its own name
np.savez(f"export/{SEQ}_riferimento.npz", 
         scala=s, rotazione=Ru, traslazione=tu, cm_per_unita=100.0, cm_per_unita_colmap=100 * s,      # TRANSFORMATION: s, Ru, tu (in case something else from COLMAP has to be brought to metres); in the new world 1 unit = 100 cm, how much a unit of the original COLMAP was worth,
         angoli=angoli_m, nomi_angoli=np.array(nomi_angoli), normale_tavolo=np.array([0, 0, 1.0]), punto_tavolo=np.zeros(3), quota_pavimento=-ALTEZZA / 100,  lato_corto=L1 / 100, lato_lungo=L2 / 100,  # TABLE and FLOOR
         oggetti=np.array(list(OGGETTI)), centri_oggetti=np.array([[o["centro"][0] / 100, o["centro"][1] / 100, 0] for o in OGGETTI.values()]),          dimensioni_oggetti=np.array([o["dimensioni"] for o in OGGETTI.values()]) / 100) # OBJECTS
print(f"4. modello in metri in {USCITA}/, riferimento in export/{SEQ}_riferimento.npz")



# check image: measured corners (rectangle) and measured objects (boxes) projected
fig, riquadri = plt.subplots(1, len(VISTE_CONTROLLO), figsize=(8 * len(VISTE_CONTROLLO), 14))
for riquadro, nome in zip(riquadri, VISTE_CONTROLLO):
    K, R, t = viste[nome]
    R2, t2 = R @ Ru.T, s * t - R @ Ru.T @ tu                          # camera in metres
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
