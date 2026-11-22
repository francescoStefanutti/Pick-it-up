"""Maschere della persona con Detectron2, come demo.py di NeuMan (stessa rete e stesso modello: Mask R-CNN X101,
soglia 0,5, la prima persona trovata), ma senza fermarsi se in un'immagine non c'e' nessuna persona: in quel caso
maschera tutta bianca (niente da togliere). Uscita come NeuMan: 0 = persona, 255 = resto, salvata due volte
(NOME e NOME.png). Uso (container neuman, ambiente ROMP): python maschere_d2.py CARTELLA_IMMAGINI CARTELLA_USCITA"""
import glob, os, sys
import imageio, numpy as np
from detectron2.config import get_cfg
from detectron2.data.detection_utils import read_image
from detectron2.engine import DefaultPredictor

D2 = "/neuman/preprocess/detectron2"
PESI = f"{D2}/demo/model_final_2d9806.pkl"
if not os.path.isfile(PESI):
    os.system(f"wget -q https://dl.fbaipublicfiles.com/detectron2/COCO-InstanceSegmentation/mask_rcnn_X_101_32x8d_FPN_3x/139653917/model_final_2d9806.pkl -O {PESI}")
cfg = get_cfg()
cfg.merge_from_file(f"{D2}/configs/COCO-InstanceSegmentation/mask_rcnn_X_101_32x8d_FPN_3x.yaml")
cfg.MODEL.WEIGHTS = PESI
cfg.MODEL.RETINANET.SCORE_THRESH_TEST = cfg.MODEL.ROI_HEADS.SCORE_THRESH_TEST = 0.5
cfg.MODEL.PANOPTIC_FPN.COMBINE.INSTANCES_CONFIDENCE_THRESH = 0.5
import torch
cfg.MODEL.DEVICE = "cuda" if torch.cuda.is_available() else "cpu"     # senza GPU gira (piano) sulla CPU
cfg.freeze()
rete = DefaultPredictor(cfg)
entrata, uscita = sys.argv[1], sys.argv[2]
os.makedirs(uscita, exist_ok=True)
senza = []
print(f"dispositivo: {cfg.MODEL.DEVICE}", flush=True)
for n, p in enumerate(sorted(glob.glob(f"{entrata}/*.png"))):
    if n % 50 == 0:
        print(f"{n} immagini", flush=True)
    ist = rete(read_image(p, format="BGR"))["instances"]
    persone = (ist.pred_classes == 0).nonzero()
    if len(persone) == 0:
        m = np.full(ist.image_size, 255, np.uint8); senza.append(os.path.basename(p))
    else:
        m = ((1 - ist[persone[0].item()].pred_masks[0].cpu().numpy().astype(np.uint8)) * 255)
    for nome in (os.path.basename(p), os.path.basename(p) + ".png"):
        imageio.imwrite(f"{uscita}/{nome}", m)
open(f"{uscita}/senza_persona.txt", "w").write("\n".join(senza) + "\n")
print(f"{entrata}: maschere in {uscita}; immagini senza persona: {senza}")
