"""
localizza.py - where the selected object is, how it is oriented, what it rests on and where to grab it.

It starts from the idea of Ludovica's localizzazione.py (cleaning with the median, centre, axes with PCA,
check drawing) and brings it from COLMAP points to Gaussians. A Gaussian has two things more
than a point: the opacity (how visible it is) and the shape Sigma_i (it is a small cloud).

Steps:
  A. cleaning; centre and covariance weighted by opacity, with the shape of each Gaussian
  B. supporting plane (the table) with RANSAC: its normal is "up"
  C. upright axes: vertical = table normal, the two horizontal ones by PCA on the plane
  D. grasp point on the right side of the object as seen by the person, at half height

The scene is already in metres (metro.py), so 1 unit = 100 cm; the cameras come from COLMAP in metres
(progetto/comune/colmap_metrico.py); the person is the avatar placed in the scene by posiziona.py (pelvis of the skeleton).

Usage (cv environment, from the ml-hugs folder):
    python -m progetto.localizzazione.localizza
"""
import os

import matplotlib
matplotlib.use("Agg")
import imageio.v2 as imageio
import matplotlib.pyplot as plt
import numpy as np
import torch

from progetto.comune.colmap_metrico import IMMAGINI, viste_metriche
from progetto.comune.render_gsplat import covariances

SEQ = "stanza2"
VISTA = "A/00000.png"      # photo of A for the check drawing

cm_per_unita = 100.0       # scene in metres (metro.py)
scena = np.load(f"export/{SEQ}_scena_gsplat_A_denso.npz")
scelti = np.load(f"export/{SEQ}_selezione.npy")   # one true/false entry for each Gaussian of the scene: the Gaussians chosen by the vote

# Gaussians of the object
xyz = scena["scene_xyz"][scelti]                # object centres
opacita = scena["scene_opacity"][scelti, 0]     # opacity
scale = np.abs(scena["scene_scales"][scelti])   # sizes; abs because Gaussians can have negative scales, but we need the absolute value for the computations
rotq = scena["scene_rotq"][scelti]              # rotation

# ---------------------------------------------------------------------------------------------
# A1. cleaning: drop the almost transparent ones, then those far from the median.
tieni = opacita >= 0.1                      # keep only the non-transparent ones
mediano = np.median(xyz[tieni], axis=0)     
d = np.linalg.norm(xyz - mediano, axis=1)
tieni &= d < 3 * np.median(d[tieni])        # keep the Gaussians at a distance less than 3 times the typical one
# This cleaning removes the far, isolated intruders. It does not remove those attached to the object: the next steps are needed for that

# ---------------------------------------------------------------------------------------------
# B. the table
# B1. approximate "up" from the cameras: whoever films holds the phone upright. The camera y axis points down in the image, so its "up" in the world is -(row 1 of R).
su_tel = np.mean([-R[1] for _, _, R, _ in viste_metriche("A/")], axis=0)   # for each camera of A take -(row 1 of R), then average
su_tel /= np.linalg.norm(su_tel)

# B2. RANSAC will compute the plane afterwards; to make its job easier we first compute plausible candidates:
#     solid Gaussians of the scene, not of the object, around the base of the object
h_ogg = (xyz[tieni] - mediano) @ su_tel                                    # height of the object Gaussians: dot product between the Gaussian positions relative to the median and the "up" vector
fondo, cima = np.percentile(h_ogg, [2, 98])                                # remove outliers
r_ogg = np.percentile(np.linalg.norm(xyz[tieni] - mediano - np.outer(h_ogg, su_tel), axis=1), 98)  # keep only the horizontal part by removing the vertical part just computed
tutte = scena["scene_xyz"] - mediano                                        # same computations as above but for all the Gaussians, so we can compare
h = tutte @ su_tel                                                          # height of each Gaussian
r = np.linalg.norm(tutte - np.outer(h, su_tel), axis=1)                     # horizontal distance
cand = scena["scene_xyz"][~scelti & (scena["scene_opacity"][:, 0] > 0.5)                    # the table Gaussians: they do not belong to the object, they are not semi-transparent
                          & (np.abs(h - fondo) < 0.5 * (cima - fondo)) & (r < 8 * r_ogg)]   # they are at the height of the bottom of the object, and at a distance less than 8 radii

# B3. RANSAC: many planes through 3 random points; among the almost horizontal ones, the one with the most nearby candidates wins
tol = 0.03 * max(cima - fondo, 2 * r_ogg)                          # tolerance under which a point is "close to the plane"
rng = np.random.default_rng(0)
migliori = None
for _ in range(300):
    a, b, c = cand[rng.choice(len(cand), 3, replace=False)]        # takes three random points among the candidates
    n = np.cross(b - a, c - a)                                     # normal of the plane through a, b, c
    if np.linalg.norm(n) == 0:                                     # skip if they are aligned on a line
        continue
    n /= np.linalg.norm(n)
    if abs(n @ su_tel) < np.cos(np.radians(30)):                   # discard planes that are too tilted
        continue
    vicini = np.abs((cand - a) @ n) < tol                          # the inliers have a distance below the tolerance
    if migliori is None or vicini.sum() > migliori.sum():          # update, keeping the plane with the largest number of inliers
        migliori = vicini
assert migliori is not None, "nessun piano d'appoggio trovato"
# plane refined with all the inliers: it passes through their mean, normal = direction of minimum spread
p_tavolo = cand[migliori].mean(axis=0)                             # centroid
normale = np.linalg.svd(cand[migliori] - p_tavolo, full_matrices=False)[2][-1]    # SVD to compute the direction of minimum spread, i.e. the normal of the table
if normale @ su_tel < 0:
    normale = -normale                                             # orient the normal upwards
dispersione_tavolo = np.std((cand[migliori] - p_tavolo) @ normale)  # how much the table Gaussians deviate from the plane (noise), used by rimuovi.py

# B4. drop the object Gaussians that lie on the table or below it
tieni &= (xyz - p_tavolo) @ normale > 2 * tol           # the dot product tells whether a Gaussian is above or below the table. Keep only those higher than twice the tolerance
xyz, opacita, scale, rotq = xyz[tieni], opacita[tieni], scale[tieni], rotq[tieni]     # apply the final mask and get the clean Gaussians of the object
print(f"{scelti.sum()} gaussiane scelte, {len(xyz)} dopo la pulizia; "f"tavolo: {migliori.sum()} gaussiane, {np.degrees(np.arccos(normale @ su_tel)):.1f} gradi dal 'su' delle telecamere")

# ---------------------------------------------------------------------------------------------
# A2. centre weighted by opacity: the more visible Gaussians count more
w = opacita / opacita.sum()       # opacity weights
centro = w @ xyz                  # opacity-weighted centre

# covariance of the object = spread of the centres + shape of each Gaussian (Sigma_i = R S^2 R^T)
sigma = covariances(torch.from_numpy(scale), torch.from_numpy(rotq)).numpy()     # how wide each Gaussian is
dist = xyz - centro
C = (w[:, None] * dist).T @ dist + (w[:, None, None] * sigma).sum(axis=0)        # covariance  Σ wᵢ (μᵢ − c)(μᵢ − c)ᵀ  +  Σ wᵢ Σᵢ -> total extent = how spread the centres are  +  how wide, on average, each small cloud is

# ---------------------------------------------------------------------------------------------
# C. upright axes: the vertical one is the table normal; the two horizontal ones come from the PCA of the covariance flattened onto the horizontal plane
P = np.eye(3) - np.outer(normale, normale)                                  # removes the vertical component
_, vettori = np.linalg.eigh(P @ C @ P)                                      # P C P is the covariance of the object "flattened" onto the table plane; take its eigenvectors and discard the eigenvalues
asse1 = vettori[:, -1] - (vettori[:, -1] @ normale) * normale               # longest eigenvector; for safety remove the vertical component even though it should already be zero
asse1 /= np.linalg.norm(asse1)
asse2 = np.cross(normale, asse1)                                            # the other horizontal axis, computed as the perpendicular
assi = np.stack([asse1, asse2, normale], axis=1)                            # axes of the object. Columns: long, short, up

# size along each axis: from 2% to 98% of the positions; vertically we start from the table
coord = dist @ assi                                                         # coordinates of the Gaussians in the new system of axes
lo, hi = np.percentile(coord, [2, 98], axis=0)                              # to discard outliers
lo[2] = (p_tavolo - centro) @ normale                                       # lo[2] is the lower vertical end. Instead of the 2% of the Gaussians, it is set at the height of the table relative to the centre
dimensioni = hi - lo                                                        # sizes of the bounding box around the object
centro_scatola = centro + assi @ ((lo + hi) / 2)                            # at half height above the table

# ---------------------------------------------------------------------------------------------
# D. grasp point: the grasp is on the RIGHT side of the object as seen by the person. We move in the right direction = (person -> object) x up.
centro_persona = np.load(f"export/{SEQ}_smpl_f000.npz")["articolazioni"][0]     # pelvis of the avatar, from posiziona.py
verso = centro_persona - centro_scatola                                     # direction from the box to the person
verso -= (verso @ normale) * normale                                        # horizontal part only
verso /= np.linalg.norm(verso)
verso = np.cross(-verso, normale)                                           # right of the person looking at the object
if min(dimensioni[:2]) > 0.85 * max(dimensioni[:2]):                        # if the object is round (similar sizes along the two horizontal axes)
    t = dimensioni[:2].mean() / 2                                           # then the distance is the radius
else:
    l = np.abs(assi[:, :2].T @ verso)                                       # the dot product gives the components of the direction vector along the axes
    t = min(dimensioni[0] / 2 / max(l[0], 1e-9), dimensioni[1] / 2 / max(l[1], 1e-9)) # a border is reached when the component exceeds half the size along that axis
punto_presa = centro_scatola + t * verso                                    # exact grasp point
avvicinamento = -verso                                                      # the direction from which the hand approaches the object. Used by the animation

print("centro:", np.round(centro_scatola, 2), " dimensioni (cm):", np.round(dimensioni * cm_per_unita),
      " punto di presa:", np.round(punto_presa, 2),
      f" scala: 1 unita' = {cm_per_unita:.1f} cm; rumore del tavolo: {dispersione_tavolo * cm_per_unita:.2f} cm")
np.savez(f"export/{SEQ}_localizzazione.npz", centro=centro, centro_scatola=centro_scatola, assi=assi,
         dimensioni=dimensioni, normale_tavolo=normale, punto_tavolo=p_tavolo,
         cm_per_unita=cm_per_unita, dispersione_tavolo=dispersione_tavolo,
         punto_presa=punto_presa, avvicinamento=avvicinamento)

# ---------------------------------------------------------------------------------------------
# check: axes (red, green = horizontal; blue = up) and grasp (magenta) drawn on a photo
nome, K, Rv, tv = next(v for v in viste_metriche() if v[0] == VISTA)
V = np.eye(4); V[:3, :3], V[:3, 3] = Rv, tv
foto = imageio.imread(f"{IMMAGINI}/{nome}")
lungo = max(dimensioni)
estremi = np.vstack([centro_scatola, centro_scatola + (assi * dimensioni / 2).T,
                     punto_presa + verso * 0.5 * lungo, punto_presa])
p = estremi @ V[:3, :3].T + V[:3, 3]                                        # world -> camera
u = K[0, 0] * p[:, 0] / p[:, 2] + K[0, 2]                                   # camera -> pixel
v = K[1, 1] * p[:, 1] / p[:, 2] + K[1, 2]
plt.imshow(foto)
for k, colore in enumerate(["red", "lime", "blue"]):
    plt.plot([u[0], u[k + 1]], [v[0], v[k + 1]], c=colore, lw=2)
plt.plot([u[4], u[5]], [v[4], v[5]], c="magenta", lw=2)
plt.scatter(u[5], v[5], s=120, c="magenta", marker="*")
os.makedirs("output/progetto/localizzazione", exist_ok=True)
plt.savefig(f"output/progetto/localizzazione/localizzazione_{SEQ}.png")