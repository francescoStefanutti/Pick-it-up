"""Riporta il modello COLMAP con le immagini nuove nel sistema di riferimento del modello vecchio.
Similitudine (Umeyama) tra i centri delle telecamere delle immagini vecchie nel modello nuovo e nel modello vecchio,
applicata a tutte le telecamere e a tutti i punti; poi tiene solo le immagini nuove, le rinomina 00000.png, ...
in ordine di tempo e salva la tabella nome nuovo -> immagine estratta -> fotogramma del video.
Uso: python riallinea.py VECCHIO_TXT NUOVO_TXT USCITA_TXT SCELTI_JSON TABELLA_JSON [DA_ESCLUDERE.txt]"""
import json, os, sys
import numpy as np

def leggi(cartella):
    righe = [l.rstrip("\n") for l in open(f"{cartella}/images.txt") if not l.startswith("#")]
    img = {}
    for a, b in zip(righe[::2], righe[1::2]):
        v = a.split(); img[v[9]] = (v, b)
    return img

def R_da_q(q):
    w, x, y, z = q
    return np.array([[1-2*(y*y+z*z), 2*(x*y-z*w), 2*(x*z+y*w)], [2*(x*y+z*w), 1-2*(x*x+z*z), 2*(y*z-x*w)], [2*(x*z-y*w), 2*(y*z+x*w), 1-2*(x*x+y*y)]])

def q_da_R(R):
    w = np.sqrt(max(0, 1 + R[0, 0] + R[1, 1] + R[2, 2])) / 2
    x = np.copysign(np.sqrt(max(0, 1 + R[0, 0] - R[1, 1] - R[2, 2])) / 2, R[2, 1] - R[1, 2])
    y = np.copysign(np.sqrt(max(0, 1 - R[0, 0] + R[1, 1] - R[2, 2])) / 2, R[0, 2] - R[2, 0])
    z = np.copysign(np.sqrt(max(0, 1 - R[0, 0] - R[1, 1] + R[2, 2])) / 2, R[1, 0] - R[0, 1])
    return np.array([w, x, y, z])

def centro(v):
    R = R_da_q(np.array(v[1:5], float)); t = np.array(v[5:8], float)
    return -R.T @ t

vecchio, nuovo, uscita, scelti, tabella = sys.argv[1:6]
V, N = leggi(vecchio), leggi(nuovo)
comuni = sorted(set(V) & set(N))
A = np.array([centro(N[k][0]) for k in comuni]); B = np.array([centro(V[k][0]) for k in comuni])
ma, mb = A.mean(0), B.mean(0); a, b = A - ma, B - mb
U, S, Vt = np.linalg.svd(b.T @ a / len(A)); D = np.eye(3); D[2, 2] = np.sign(np.linalg.det(U @ Vt))
Ru = U @ D @ Vt; s = np.trace(np.diag(S) @ D) / (a ** 2).sum(1).mean(); tu = mb - s * Ru @ ma
res = np.linalg.norm(s * A @ Ru.T + tu - B, axis=1)
print(f"Umeyama su {len(comuni)} immagini vecchie: scala {s:.5f}, scarto medio {res.mean():.4f}, massimo {res.max():.4f} unita'")
escludi = set(open(sys.argv[6]).read().split()) if len(sys.argv) > 6 else set()   # es. immagini senza persona
nuove = sorted(k for k in N if k.startswith("nuove/") and os.path.basename(k) not in escludi)
estratte = json.load(open(scelti))
os.makedirs(uscita, exist_ok=True)
tab, righe = [], []
for j, k in enumerate(nuove):
    v, punti2d = N[k]
    R = R_da_q(np.array(v[1:5], float)); t = np.array(v[5:8], float)
    R2 = R @ Ru.T; t2 = s * t - R2 @ tu
    q = q_da_R(R2)
    nome = f"{j:05d}.png"
    i_estr = int(os.path.basename(k)[:-4])
    tab.append({"nuovo": nome, "estratta": os.path.basename(k), "fotogramma_video": estratte[i_estr]["fotogramma_video"]})
    righe.append((v[0], " ".join([v[0]] + [f"{x:.12g}" for x in q] + [f"{x:.12g}" for x in t2] + [v[8], nome]), punti2d))
tenute = {r[0] for r in righe}
punti_tenuti = set()
with open(f"{uscita}/points3D.txt", "w") as f:
    for l in open(f"{nuovo}/points3D.txt"):
        if l.startswith("#"):
            continue
        v = l.split(); X = s * Ru @ np.array(v[1:4], float) + tu
        traccia = [(v[8 + 2 * i], v[9 + 2 * i]) for i in range((len(v) - 8) // 2) if v[8 + 2 * i] in tenute]
        if len(traccia) >= 2:
            f.write(" ".join([v[0]] + [f"{x:.12g}" for x in X] + v[4:8] + [x for p in traccia for x in p]) + "\n")
            punti_tenuti.add(v[0])
with open(f"{uscita}/images.txt", "w") as f:              # punti 2D che puntano a punti tolti -> -1
    for _, a, b in righe:
        p = b.split()
        for i in range(2, len(p), 3):
            if p[i] not in punti_tenuti:
                p[i] = "-1"
        f.write(a + "\n" + " ".join(p) + "\n")
os.system(f"cp {nuovo}/cameras.txt {uscita}/")
json.dump(tab, open(tabella, "w"), indent=1)
print(f"immagini nuove registrate: {len(nuove)} su {len(estratte)}; modello in {uscita}")
