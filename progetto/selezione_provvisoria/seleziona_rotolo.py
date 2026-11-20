"""
seleziona_rotolo.py - selezione provvisoria di un oggetto cilindrico (il rotolo) dalle misure vere.

Serve finche' non arriva la selezione di Ludovica (voto sulle maschere di SAM 2). Stesso formato di uscita:
un vero/falso per ogni gaussiana della scena (export/<SEQ>_selezione.npy), nello stesso ordine.

Passi:
  1. senza clic (CLIC vuoto): salva le foto dei fotogrammi FOTOGRAMMI per cliccare il centro del foro del rotolo
     (centro della faccia di sopra) e si ferma;
  2. con i clic: triangola il punto 3D della cima con le due telecamere (metodo lineare, DLT) e controlla l'errore
     di riproiezione in pixel;
  3. piano del tavolo attorno al rotolo: gaussiane solide in una corona attorno all'asse, all'altezza prevista del
     tavolo (ALTEZZA_CM sotto la cima); piano ai minimi quadrati, la normale e' l'asse del cilindro;
  4. cilindro con le misure vere piu' MARGINE_CM (raggio e cima), dal tavolo in su: si tengono le gaussiane dentro,
     senza lo strato del tavolo (da 1 cm sopra il piano);
  5. immagine di controllo da due viste: gaussiane scelte in rosso e contorno del cilindro.
cm -> unita' della scena con la mediana di smpl_scale (SMPL e' in metri).

Uso (ambiente cv, dalla cartella ml-hugs):
    python -m progetto.selezione_provvisoria.seleziona_rotolo
"""
import os
import sys

import imageio.v2 as imageio
import matplotlib.pyplot as plt
import numpy as np
import torch

from progetto.comune.render_gsplat import camera_from_npz, gaussians_from_npz, render

SEQ = "stanza"
FOTOGRAMMI = [30, 120]          # due viste molto diverse in cui il rotolo si vede bene
CLIC = {30: (168, 724), 120: (569, 647)}   # pixel del centro del foro (faccia di sopra), letti con Paint
DIAMETRO_CM, ALTEZZA_CM = 15.0, 19.5
MARGINE_CM = 2.0
STRATO_TAVOLO_CM = 1.0          # le gaussiane piu' basse di cosi' sopra il piano sono del tavolo
BIANCO = torch.ones(3, device="cuda")
os.makedirs("output/progetto/selezione", exist_ok=True)
foto = {i: np.load(f"export/{SEQ}_fotogrammi/{i:05d}.npz") for i in FOTOGRAMMI}

# 1. senza clic: le immagini da cliccare
if not CLIC:
    for i in FOTOGRAMMI:
        imageio.imwrite(f"output/progetto/selezione/clic_{i:05d}.png", foto[i]["image"])
    print("immagini salvate in output/progetto/selezione/clic_NNNNN.png: cliccare il centro del foro del rotolo,")
    print("scrivere i pixel in CLIC = {30: (x, y), 120: (x, y)} e rilanciare")
    sys.exit()

scala = float(np.median(np.load(f"data/neuman/dataset/{SEQ}/4d_humans/smpl_optimized_aligned_scale.npz")["scale"]))
cm = scala / 100                # unita' della scena per 1 cm

# 2. triangolazione: per ogni vista P = K [R | t]; il punto X soddisfa u P3.X = P1.X e v P3.X = P2.X
camere = {i: camera_from_npz(foto[i]) for i in FOTOGRAMMI}
righe = []
for i in FOTOGRAMMI:
    V, K = camere[i]["viewmat"].cpu().numpy(), camere[i]["K"].cpu().numpy()
    P = K @ V[:3]
    x, y = CLIC[i][0] + 0.5, CLIC[i][1] + 0.5         # pixel di Paint (angolo in alto a sinistra) -> centro del pixel
    righe += [x * P[2] - P[0], y * P[2] - P[1]]
X = np.linalg.svd(np.array(righe))[2][-1]
cima = X[:3] / X[3]
for i in FOTOGRAMMI:
    V, K = camere[i]["viewmat"].cpu().numpy(), camere[i]["K"].cpu().numpy()
    p = K @ (V[:3, :3] @ cima + V[:3, 3])
    errore = np.hypot(p[0] / p[2] - 0.5 - CLIC[i][0], p[1] / p[2] - 0.5 - CLIC[i][1])
    print(f"fotogramma {i}: punto riproiettato a {errore:.1f} pixel dal clic")

# 3. piano del tavolo attorno al rotolo; "su" provvisorio dalle telecamere (chi filma tiene il telefono dritto)
su = np.mean([-camera_from_npz(np.load(f"export/{SEQ}_fotogrammi/{f}"))["viewmat"][1, :3].cpu().numpy()
              for f in sorted(os.listdir(f"export/{SEQ}_fotogrammi"))], axis=0)
su /= np.linalg.norm(su)
scena = np.load(f"export/{SEQ}_scena.npz")
xyz, opacita = scena["scene_xyz"], scena["scene_opacity"][:, 0]
rel = xyz - cima
h = rel @ su
r = np.linalg.norm(rel - np.outer(h, su), axis=1)
corona = ((r > (DIAMETRO_CM / 2 + 3) * cm) & (r < 30 * cm) & (np.abs(h + ALTEZZA_CM * cm) < 4 * cm)
          & (opacita > 0.5))
punti = xyz[corona]
for giro in range(3):                                   # piano ai minimi quadrati, poi via i punti lontani e di nuovo
    p0 = punti.mean(0)
    n = np.linalg.svd(punti - p0, full_matrices=False)[2][-1]
    d = (punti - p0) @ n
    punti = punti[np.abs(d) < 2.5 * d.std()]
n = n if n @ su > 0 else -n
altezza = (cima - p0) @ n
print(f"tavolo: {corona.sum()} gaussiane nella corona, {len(punti)} nel piano; inclinazione dal 'su' delle "
      f"telecamere {np.degrees(np.arccos(n @ su)):.1f} gradi")
print(f"altezza della cima sopra il tavolo: {altezza / cm:.1f} cm (metro: {ALTEZZA_CM} cm)")

# 4. cilindro: asse lungo la normale del tavolo, base sul piano sotto la cima
base = cima - altezza * n
rel = xyz - base
h = rel @ n
r = np.linalg.norm(rel - np.outer(h, n), axis=1)
scelti = (r <= (DIAMETRO_CM / 2 + MARGINE_CM) * cm) & (h >= STRATO_TAVOLO_CM * cm) & (h <= (ALTEZZA_CM + MARGINE_CM) * cm)
np.save(f"export/{SEQ}_selezione.npy", scelti)
np.savez(f"export/{SEQ}_selezione_rotolo.npz", cima=cima, base=base, normale=n, clic=np.array([CLIC[i] for i in FOTOGRAMMI]),
         fotogrammi=np.array(FOTOGRAMMI), cm_per_unita=1 / cm)
print(f"scelte {scelti.sum()} gaussiane su {len(xyz)} -> export/{SEQ}_selezione.npy")

# 5. controllo: gaussiane scelte in rosso e contorno del cilindro, nelle due viste
g = gaussians_from_npz(scena, "scene")
C0 = 0.28209479177387814
g["shs"][torch.from_numpy(scelti).cuda(), 0] = torch.tensor([(1 - 0.5) / C0, -0.5 / C0, -0.5 / C0], device="cuda")
g["shs"][torch.from_numpy(scelti).cuda(), 1:] = 0
e1 = np.cross(n, [1, 0, 0]); e1 /= np.linalg.norm(e1); e2 = np.cross(n, e1)
ang = np.linspace(0, 2 * np.pi, 60)
raggio = (DIAMETRO_CM / 2 + MARGINE_CM) * cm
cerchio = raggio * (np.outer(np.cos(ang), e1) + np.outer(np.sin(ang), e2))
fig, riquadri = plt.subplots(1, 2, figsize=(12, 8))
for riquadro, i in zip(riquadri, FOTOGRAMMI):
    img = render([g], camere[i], BIANCO, int(scena["scene_sh_degree"]))[0].cpu().numpy()
    V, K = camere[i]["viewmat"].cpu().numpy(), camere[i]["K"].cpu().numpy()
    def pixel(P):
        q = P @ V[:3, :3].T + V[:3, 3]
        return K[0, 0] * q[:, 0] / q[:, 2] + K[0, 2] - 0.5, K[1, 1] * q[:, 1] / q[:, 2] + K[1, 2] - 0.5
    riquadro.imshow(img)
    for alto in (0, (ALTEZZA_CM + MARGINE_CM) * cm):
        riquadro.plot(*pixel(base + alto * n + cerchio), c="cyan", lw=1.5)
    u, v = pixel(np.array([cima]))
    riquadro.scatter(u, v, c="yellow", s=60, marker="x")
    uc, vc = pixel(base + cerchio)
    lato = 4 * (uc.max() - uc.min())
    riquadro.set_xlim(u[0] - lato, u[0] + lato); riquadro.set_ylim(v[0] + 1.5 * lato, v[0] - lato)
    riquadro.set_title(f"fotogramma {i}")
    riquadro.axis("off")
fig.suptitle("gaussiane scelte in rosso, cilindro in azzurro, clic triangolato in giallo")
plt.savefig("output/progetto/selezione/selezione_rotolo.png", bbox_inches="tight", dpi=90)
print("immagine di controllo: output/progetto/selezione/selezione_rotolo.png")
