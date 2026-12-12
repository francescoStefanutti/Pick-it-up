"""
posiziona.py - mette l'avatar della persona (video C) in piedi nella scena di stanza2, davanti all'oggetto da prendere.
Scrive lo scheletro SMPL nelle coordinate della scena, che poi leggono sequenza.py e veste.py.

L'avatar viene da un altro video (C), con un altro mondo; la scena (A) e' gia' in metri (riferimento di metro.py: origine
nell'angolo AD del tavolo, x lungo il lato corto verso il fondo, y lungo il lato lungo verso sinistra, z in su, tavolo
a z = 0, pavimento a quota_pavimento). SMPL e' in metri, quindi qui smpl_scale = 1 e lo spostamento e' in metri.

1. posa del corpo (le 23 articolazioni) del fotogramma FOTOGRAMMA_C di C, come l'ha ottimizzata HUGS (pose_NNNNNN.pth,
   nostra correzione 8), e forma (betas) dello stesso addestramento;
2. orientamento: SMPL ha y in su e guarda verso +z; lo ruotiamo perche' y vada sulla z della scena e lo sguardo verso
   l'oggetto, in orizzontale. LATO "fondo" (predefinito): l'avatar sta dietro il tavolo, tra il tavolo e la lavagna
   (parete a x ~ 1,75 m dai punti di COLMAP), e guarda verso -x, cioe' verso le telecamere di A: si vedono viso,
   mano e oggetto. Dal lato x < 0 starebbe di spalle tra telecamera e tavolo e coprirebbe l'oggetto;
3. posizione: bacino a DISTANZA dal bordo lungo del tavolo, all'altezza (y) dell'oggetto; piedi sul pavimento
   (il vertice piu' basso a quota_pavimento). L'oggetto e' quello selezionato (export/<SEQ>_selezione.npy, dai voti):
   centro = mediana dei centri delle gaussiane scelte, robusta ai pochi frammenti sbagliati. Non si usa
   localizza.py perche' questa la legge l'avatar per scegliere il lato della presa: prima posiziona, poi localizza.
Controllo: la sagoma SMPL proiettata, con le telecamere di COLMAP in metri, su VISTE foto di A, insieme al contorno
del tavolo e all'impronta dell'oggetto.

Uso (ambiente hugs, dalla cartella ml-hugs):
    python -m progetto.trasporto.posiziona
"""
import os

import cv2
import numpy as np
import torch
from omegaconf import OmegaConf
from scipy.spatial.transform import Rotation

from hugs.cfg.constants import SMPL_PATH
from hugs.models.modules.smpl_layer import SMPL
from hugs.utils.rotations import rotation_6d_to_axis_angle
from progetto.comune.colmap_metrico import IMMAGINI, proietta, viste_metriche

SEQ = "stanza2"
FOTOGRAMMA = 0                                # numero dei file di uscita (stanza2 non ha un fotogramma della persona)
POSE_C = "output/pretrained_models/persona_10000"          # addestramento su C da cui si prende la posa (pose_PASSO.pth)
PASSO = os.environ.get("PASSO", "010000")
MODELLO = os.environ.get("MODELLO", "output/pretrained_models/persona_nuova")   # avatar che verra' vestito (veste.py): da qui la forma
                                                         # del corpo. Dal 12 dicembre il nostro dal video C orizzontale (prima citron degli autori)
FOTOGRAMMA_C = int(os.environ.get("FOTOGRAMMA_C", 10))      # fotogramma di C da cui si prende la posa (10: di fronte, braccia giu')
DISTANZA = float(os.environ.get("DISTANZA", 0.30))         # metri tra bordo del tavolo e bacino
LATO = os.environ.get("LATO", "fondo")      # "fondo": dietro il tavolo (x > lato corto), di fronte alle telecamere di A;
                                            # "davanti": dal lato delle telecamere (x < 0), di spalle, copre il tavolo
N_FOTOGRAMMI_C = 251                                        # fotogrammi del video C
VISTE = 3
USCITA = "output/progetto/trasporto"
os.makedirs(USCITA, exist_ok=True)

rif = np.load(f"export/{SEQ}_riferimento.npz")
pavimento = float(rif["quota_pavimento"])
# oggetto selezionato: solo i centri delle gaussiane (np.load di un .npz legge un campo alla volta, non tutta la scena)
scelte = np.load(f"export/{SEQ}_scena_gsplat_A_denso.npz")["scene_xyz"][np.load(f"export/{SEQ}_selezione.npy")]
centro_ogg = np.append(np.median(scelte[:, :2], axis=0), 0.0)                # sul piano del tavolo (z = 0), come il metro
dim_ogg = np.percentile(scelte, 95, axis=0) - np.percentile(scelte, 5, axis=0)   # ingombro, per il disegno di controllo

# 1. posa e forma dall'addestramento di HUGS. Fotogrammi di addestramento = tutti tranne quelli di validazione e test
# (2, 7, 12, ...: get_data_splits in hugs/datasets/neuman.py), nello stesso ordine crescente.
addestramento = [i for i in range(N_FOTOGRAMMI_C) if i % 5 != 2]
k = addestramento.index(FOTOGRAMMA_C)
pose = torch.load(f"{POSE_C}/ckpt/pose_{PASSO}.pth", map_location="cpu")
posa = rotation_6d_to_axis_angle(pose["body_pose"][k].reshape(-1, 6)).reshape(69).numpy()
# forma: quella del corpo su cui e' stato imparato l'avatar (le gaussiane stanno su quello scheletro). Per un nostro
# addestramento e' nel file delle pose; per i modelli degli autori di HUGS (output/pretrained_models/<seq>) e' quella
# che HUGS legge dal dataset (4d_humans/, uguale in tutti i fotogrammi)
if os.path.exists(f"{MODELLO}/ckpt/pose_{PASSO}.pth"):
    forma = torch.load(f"{MODELLO}/ckpt/pose_{PASSO}.pth", map_location="cpu")["betas"].numpy()
else:
    seq_modello = OmegaConf.load(f"{MODELLO}/config_train.yaml").dataset.seq
    forma = np.load(f"data/neuman/dataset/{seq_modello}/4d_humans/smpl_optimized_aligned_scale.npz")["betas"][0]

# 2. orientamento: colonne di R = dove vanno gli assi di SMPL (x a sinistra del corpo, y in su, z davanti)
avanti = np.array([-1.0 if LATO == "fondo" else 1.0, 0.0, 0.0])      # verso l'oggetto
su = np.array([0.0, 0.0, 1.0])
R = np.stack([np.cross(su, avanti), su, avanti], axis=1)
orientamento = Rotation.from_matrix(R).as_rotvec()

# 3. posizione: SMPL con l'orientamento, poi lo spostamento che mette il bacino davanti all'oggetto e i piedi a terra
smpl = SMPL(SMPL_PATH)
in_lotto = lambda x: torch.from_numpy(np.asarray(x)).float()[None]
uscita = smpl(betas=in_lotto(forma), body_pose=in_lotto(posa), global_orient=in_lotto(orientamento))
vertici0 = uscita.vertices[0].detach().numpy()
articolazioni0 = uscita.joints[0, :24].detach().numpy()
bordo = float(rif["lato_corto"]) if LATO == "fondo" else 0.0          # bordo lungo del tavolo dal lato dell'avatar
bacino = np.array([bordo - avanti[0] * DISTANZA, centro_ogg[1]])
spostamento = np.array([bacino[0] - articolazioni0[0, 0], bacino[1] - articolazioni0[0, 1],
                        pavimento - vertici0[:, 2].min()])
vertici, articolazioni = vertici0 + spostamento, articolazioni0 + spostamento
np.savez(f"export/{SEQ}_smpl_f{FOTOGRAMMA:03d}.npz", articolazioni=articolazioni, orientamento=orientamento,
         posa=posa, forma=forma, spostamento=spostamento, scala=1.0, fotogramma=FOTOGRAMMA_C)

altezza = vertici[:, 2].max() - vertici[:, 2].min()
print(f"posa del fotogramma {FOTOGRAMMA_C} di C ({POSE_C}, passo {PASSO}), forma di {MODELLO}; avatar alto {altezza * 100:.1f} cm")
print(f"bacino in ({articolazioni[0, 0]:.3f}, {articolazioni[0, 1]:.3f}, {articolazioni[0, 2]:.3f}) m; "
      f"oggetto selezionato ({len(scelte)} gaussiane) in ({centro_ogg[0]:.3f}, {centro_ogg[1]:.3f}); mano destra a "
      f"{np.linalg.norm(articolazioni[23, :2] - centro_ogg[:2]) * 100:.1f} cm in orizzontale dall'oggetto")
print(f"distanza minima del corpo dal bordo del tavolo: {np.min(avanti[0] * (bordo - vertici[:, 0])) * 100:.1f} cm")


# controllo: sagoma proiettata su foto di A
viste = viste_metriche("A/")
dentro = []
for nome, K, Rcw, t in viste:
    uv, z = proietta(vertici, K, Rcw, t)
    L, A = 2 * K[0, 2], 2 * K[1, 2]
    if (z > 0.3).all() and (uv[:, 0] > 0).all() and (uv[:, 0] < L).all() and (uv[:, 1] > 0).all() and (uv[:, 1] < A).all():
        dentro.append((nome, K, Rcw, t))
print(f"viste di A che inquadrano tutto l'avatar: {len(dentro)} su {len(viste)}")
# viste il piu' possibile diverse: la prima, poi ogni volta quella con il centro piu' lontano dalle gia' scelte
centri = np.array([-Rcw.T @ t for _, _, Rcw, t in dentro])
scelte = [0]
while len(scelte) < min(VISTE, len(dentro)):
    d = np.min(np.linalg.norm(centri[:, None] - centri[scelte][None], axis=2), axis=1)
    scelte.append(int(d.argmax()))
angoli = rif["angoli"]
impronta = centro_ogg + np.array([[np.cos(a) * dim_ogg[0] / 2, np.sin(a) * dim_ogg[1] / 2, 0]
                                  for a in np.linspace(0, 2 * np.pi, 24)])
immagini = []
for i in scelte:
    nome, K, Rcw, t = dentro[i]
    img = cv2.imread(f"{IMMAGINI}/{nome}")
    sag = np.zeros(img.shape[:2], np.uint8)
    uv, _ = proietta(vertici, K, Rcw, t)
    for tr in np.round(uv[smpl.faces.astype(np.int64)] * 4).astype(np.int32):
        cv2.fillConvexPoly(sag, tr, 1, shift=2)
    img[sag > 0] = (0.5 * img[sag > 0] + [0, 0, 127]).astype(np.uint8)
    tav, _ = proietta(angoli[[0, 1, 3, 2]], K, Rcw, t)
    cv2.polylines(img, [tav.round().astype(np.int32)], True, (0, 255, 0), 3)
    imp, _ = proietta(impronta, K, Rcw, t)
    cv2.polylines(img, [imp.round().astype(np.int32)], True, (255, 255, 0), 3)
    for j in (0, 23):
        p, _ = proietta(articolazioni[j:j + 1], K, Rcw, t)
        cv2.circle(img, tuple(p[0].round().astype(int)), 10, (0, 255, 255), -1)
    cv2.putText(img, nome, (20, 60), cv2.FONT_HERSHEY_SIMPLEX, 2, (255, 255, 255), 4)
    immagini.append(cv2.resize(img, (img.shape[1] // 2, img.shape[0] // 2)))
h = min(x.shape[0] for x in immagini)
cv2.imwrite(f"{USCITA}/posiziona_{SEQ}.jpg", np.concatenate([x[:h] for x in immagini], 1), [cv2.IMWRITE_JPEG_QUALITY, 85])
print(f"salvati export/{SEQ}_smpl_f{FOTOGRAMMA:03d}.npz e {USCITA}/posiziona_{SEQ}.jpg "
      f"(rosso: avatar; verde: tavolo; azzurro: oggetto; gialli: bacino e mano destra)")
