import os

os.environ["PYTORCH_ENABLE_MPS_FALLBACK"] = "1"

import shutil

import matplotlib.pyplot as plt
import numpy as np
import torch
from PIL import Image
from sam2.sam2_video_predictor import SAM2VideoPredictor

ESTENSIONI = (".jpg", ".jpeg", ".png")


def prepara_frames(cartella_foto, cartella_frames, passo=1):
    nomi = sorted(f for f in os.listdir(cartella_foto) if f.lower().endswith(ESTENSIONI))[::passo]

    shutil.rmtree(cartella_frames, ignore_errors=True)
    os.makedirs(cartella_frames)

    for i, nome in enumerate(nomi):
        origine = os.path.join(cartella_foto, nome)
        destinazione = os.path.join(cartella_frames, f"{i:05d}.jpg")
        if nome.lower().endswith((".jpg", ".jpeg")):
            shutil.copy(origine, destinazione)
        else:
            Image.open(origine).convert("RGB").save(destinazione, quality=95)

    return nomi


def clicca(percorso):
    plt.imshow(Image.open(percorso))
    plt.title("Clicca sull'oggetto")
    punto = plt.ginput(1, timeout=0)
    plt.close()
    return punto[0]


def calcola_maschere(cartella_frames, nomi, u, v, cartella_maschere, device="mps"):
    predictor = SAM2VideoPredictor.from_pretrained("facebook/sam2.1-hiera-tiny", device=device)

    shutil.rmtree(cartella_maschere, ignore_errors=True)
    os.makedirs(cartella_maschere)

    with torch.inference_mode():
        state = predictor.init_state(video_path=cartella_frames)
        predictor.add_new_points_or_box(
            inference_state=state,
            frame_idx=0,
            obj_id=1,
            points=np.array([[u, v]], dtype=np.float32),
            labels=np.array([1], dtype=np.int32),
        )
        for frame_idx, _, logits in predictor.propagate_in_video(state):
            maschera = (logits[0, 0] > 0).cpu().numpy()
            nome = os.path.splitext(nomi[frame_idx])[0] + ".png"
            Image.fromarray(maschera.astype(np.uint8) * 255).save(os.path.join(cartella_maschere, nome))


cartella_foto = os.path.expanduser("~/Downloads/pacchetto_stanza2/immagini/A")

nomi = prepara_frames(cartella_foto, "stanza/frames", passo=4)
u, v = clicca("stanza/frames/00000.jpg")
print(f"clic: u={u:.0f}, v={v:.0f}")
calcola_maschere("stanza/frames", nomi, u, v, "stanza/masks")