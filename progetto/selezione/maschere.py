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


def clicca_e_conferma(predictor, state, percorso, frame_idx=0):
    """Finestra sulla prima foto: clic sull'oggetto, SAM 2 mostra subito la maschera di quella foto (in rosso).
    Invio = va bene; un altro clic = riprova. Per oggetti piccoli: lente della barra in alto per ingrandire, poi
    ridisattivarla (i clic con la lente attiva non contano)."""
    fig, ax = plt.subplots(figsize=(7, 12))
    foto = np.array(Image.open(percorso).convert("RGB"))
    ax.imshow(foto)
    ax.set_title("Clicca sull'oggetto (lente per ingrandire)")
    scelta = {}

    def al_clic(evento):
        if evento.inaxes is not ax or evento.button != 1 or fig.canvas.toolbar.mode:
            return
        u, v = evento.xdata, evento.ydata
        if frame_idx == 0:
            predictor.reset_state(state)                # dimentica il clic precedente
        # su un'altra foto il nuovo clic sostituisce solo quello della stessa foto (clear_old_points), il primo resta
        _, _, logits = predictor.add_new_points_or_box(
            inference_state=state, frame_idx=frame_idx, obj_id=1,
            points=np.array([[u, v]], dtype=np.float32), labels=np.array([1], dtype=np.int32))
        maschera = (logits[0, 0] > 0).cpu().numpy()
        for immagine in ax.images[1:]:                  # toglie la maschera disegnata prima
            immagine.remove()
        for punto in ax.lines:
            punto.remove()
        rosso = np.zeros((*maschera.shape, 4))
        rosso[maschera] = [1, 0, 0, 0.5]
        ax.imshow(rosso)
        ax.plot(u, v, "y+", ms=15, mew=2)
        ax.set_title("Invio = va bene, nuovo clic = riprova")
        fig.canvas.draw_idle()
        scelta["punto"] = (u, v)

    def al_tasto(evento):
        if evento.key == "enter" and "punto" in scelta:
            plt.close(fig)

    fig.canvas.mpl_connect("button_press_event", al_clic)
    fig.canvas.mpl_connect("key_press_event", al_tasto)
    plt.show()
    if "punto" not in scelta:
        raise SystemExit("nessun clic confermato: finestra chiusa")
    return scelta["punto"]


def calcola_maschere(cartella_frames, nomi, cartella_maschere, device="mps", secondo=None):
    predictor = SAM2VideoPredictor.from_pretrained("facebook/sam2.1-hiera-tiny", device=device)

    with torch.inference_mode():
        state = predictor.init_state(video_path=cartella_frames)
        u, v = clicca_e_conferma(predictor, state, f"{cartella_frames}/00000.jpg")
        print(f"clic: u={u:.0f}, v={v:.0f}")
        if secondo:                                     # secondo clic dove l'oggetto rientra dopo essere uscito
            i = nomi.index(secondo + ".png")             # SAM 2 da solo non lo ritrova piu'
            u, v = clicca_e_conferma(predictor, state, f"{cartella_frames}/{i:05d}.jpg", frame_idx=i)
            print(f"secondo clic su {secondo}: u={u:.0f}, v={v:.0f}")
        shutil.rmtree(cartella_maschere, ignore_errors=True)
        os.makedirs(cartella_maschere)
        for frame_idx, _, logits in predictor.propagate_in_video(state):
            maschera = (logits[0, 0] > 0).cpu().numpy()
            nome = os.path.splitext(nomi[frame_idx])[0] + ".png"
            Image.fromarray(maschera.astype(np.uint8) * 255).save(os.path.join(cartella_maschere, nome))


# Uso, dalla cartella ml-hugs:
#     sul Mac:  PACCHETTO=~/Downloads/pacchetto_stanza2 OGGETTO=borraccia python -m progetto.selezione.maschere
#     sul PC:   DISPOSITIVO=cuda OGGETTO=borraccia python -m progetto.selezione.maschere   (ambiente sam2)
# Si clicca sulla prima foto di A (00000), la stessa vista con cui comincia il video (progetto/trasporto/video.py).
# Le maschere vanno in data/stanza2/maschere/<OGGETTO>/, dove le leggono i tre voti.
# SECONDO_CLIC=<foto di A, es. 02087> (facoltativo): secondo clic su quella foto, per un oggetto che esce
# dall'inquadratura e rientra (la scatola: SAM 2 la perde da 01448 in poi).
PACCHETTO = os.path.expanduser(os.environ.get("PACCHETTO", "export/pacchetto_stanza2"))
OGGETTO = os.environ.get("OGGETTO", "borraccia")
SECONDO_CLIC = os.environ.get("SECONDO_CLIC")
DISPOSITIVO = os.environ.get("DISPOSITIVO", "mps")      # "mps" sul Mac, "cuda" sul PC con la GPU NVIDIA
cartella_foto = f"{PACCHETTO}/immagini/A"
cartella_frames = f"data/stanza2/maschere/frames_{OGGETTO}"      # copie temporanee in jpg per SAM 2

nomi = prepara_frames(cartella_foto, cartella_frames, passo=4)
calcola_maschere(cartella_frames, nomi, f"data/stanza2/maschere/{OGGETTO}", device=DISPOSITIVO, secondo=SECONDO_CLIC)
