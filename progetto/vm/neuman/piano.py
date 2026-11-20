"""Quale piano sceglie export_alignment.py (passo 9 di NeuMan) sulla scena stanza, prima di lanciarlo.

Stessa chiamata di NeuMan, pcd.segment_plane(0.02, 3, 1000), ripetuta 20 volte (RANSAC e' casuale). Per ogni piano:
punti, normale, distanza media delle telecamere, estensione. Poi un secondo piano sui punti rimasti. Infine i piedi:
per alcuni fotogrammi il pixel piu' basso della maschera della persona, la profondita' densa di COLMAP poco sotto,
il punto 3D e la sua distanza dai piani.
"""
import glob
import os

import torch  # prima di open3d, come in export_alignment.py: carica la libstdc++ di conda
import imageio
import numpy as np
import open3d as o3d

O = "/data/stanza/output"


def leggi_punti():
    p = [l.split() for l in open(f"{O}/sparse/points3D.txt") if not l.startswith("#")]
    return np.array([[float(v) for v in r[1:4]] for r in p])


def leggi_telecamere():
    cam = [l.split() for l in open(f"{O}/sparse/cameras.txt") if not l.startswith("#")][0]
    fx, fy, cx, cy = map(float, cam[4:8])
    righe = [l.split() for l in open(f"{O}/sparse/images.txt") if not l.startswith("#")][::2]
    pose = {}
    for r in righe:
        qw, qx, qy, qz, tx, ty, tz = map(float, r[1:8])
        R = np.array([[1 - 2 * (qy * qy + qz * qz), 2 * (qx * qy - qz * qw), 2 * (qx * qz + qy * qw)],
                      [2 * (qx * qy + qz * qw), 1 - 2 * (qx * qx + qz * qz), 2 * (qy * qz - qx * qw)],
                      [2 * (qx * qz - qy * qw), 2 * (qy * qz + qx * qw), 1 - 2 * (qx * qx + qy * qy)]])
        pose[r[9]] = (R, np.array([tx, ty, tz]))
    return (fx, fy, cx, cy), pose


def leggi_profondita(nome):
    with open(f"{O}/depth_maps/{nome}.geometric.bin", "rb") as f:
        intest = b""
        while intest.count(b"&") < 3:
            intest += f.read(1)
        w, h, c = map(int, intest.decode().split("&")[:3])
        d = np.fromfile(f, np.float32)
    return d.reshape((w, h, c), order="F").transpose(1, 0, 2).squeeze()


def piano(punti):
    pcd = o3d.geometry.PointCloud()
    pcd.points = o3d.utility.Vector3dVector(punti)
    modello, inl = pcd.segment_plane(0.02, 3, 1000)
    modello = np.array(modello)
    return modello / np.linalg.norm(modello[:3]), np.array(inl)


punti = leggi_punti()
(fx, fy, cx, cy), pose = leggi_telecamere()
centri = np.array([-R.T @ t for R, t in pose.values()])
print(f"{len(punti)} punti sparsi, {len(pose)} telecamere")

risultati = []
for _ in range(20):
    m, inl = piano(punti)
    if np.mean(centri @ m[:3] + m[3]) < 0:      # normale verso le telecamere, per confrontare i piani
        m = -m
    risultati.append((m, len(inl)))
print("20 ripetizioni di segment_plane(0.02, 3, 1000):")
gruppi = []
for m, n in risultati:
    for g in gruppi:
        if abs(g[0][:3] @ m[:3]) > 0.98 and abs(g[0][3] - m[3]) < 0.05:
            g[1].append(n); break
    else:
        gruppi.append((m, [n]))
for m, ns in gruppi:
    print(f"  {len(ns)}/20 volte: normale {np.round(m[:3], 3)}, d {m[3]:.3f}, punti {min(ns)}-{max(ns)}")

piani = {}
m1, inl1 = piano(punti)
resto = np.setdiff1d(np.arange(len(punti)), inl1)
m2, inl2 = piano(punti[resto])
for nome, m, sel in (("primo", m1, punti[inl1]), ("secondo", m2, punti[resto][inl2])):
    if np.mean(centri @ m[:3] + m[3]) < 0:
        m = -m
    piani[nome] = m
    q = sel - sel.mean(0)
    _, _, Vt = np.linalg.svd(q, full_matrices=False)
    est = np.ptp(q @ Vt[:2].T, axis=0)
    print(f"piano {nome}: {len(sel)} punti, normale {np.round(m[:3], 3)}, d {m[3]:.3f}, "
          f"telecamere a {np.mean(centri @ m[:3] + m[3]):.3f} in media, estensione {est[0]:.2f} x {est[1]:.2f}")
print(f"angolo tra le normali: {np.degrees(np.arccos(abs(piani['primo'][:3] @ piani['secondo'][:3]))):.1f} gradi")

print("piedi (punto del pavimento 6 px sotto il pixel piu' basso della maschera):")
for nome in ["00000.png", "00020.png", "00040.png", "00060.png", "00090.png", "00110.png", "00120.png"]:
    maschera = imageio.imread(f"{O}/segmentations/{nome}.png") == 0
    d = leggi_profondita(nome)
    righe = np.where(maschera.any(1))[0]
    v = righe.max()
    u = int(np.median(np.where(maschera[v])[0]))
    vv = min(v + 6, d.shape[0] - 1)
    z = d[vv, u]
    if v >= maschera.shape[0] - 3 or z <= 0:
        print(f"  {nome}: piedi fuori dall'immagine o profondita' mancante"); continue
    R, t = pose[nome]
    X = R.T @ (np.array([(u - cx) / fx * z, (vv - cy) / fy * z, z]) - t)
    dist = {k: X @ m[:3] + m[3] for k, m in piani.items()}
    print(f"  {nome}: pixel ({u}, {vv}), distanza dal primo piano {dist['primo']:+.3f}, dal secondo {dist['secondo']:+.3f}")
