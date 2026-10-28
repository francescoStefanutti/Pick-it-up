# Contesto per Claude Code

## Il progetto

Progetto di fine corso di Computer Vision (master), in due persone, circa 7 settimane.
Titolo di lavoro: **"L'avatar prende l'oggetto cliccato"**.

Da un video ricostruiamo con le gaussiane (Gaussian splatting) una stanza con un tavolo, alcuni oggetti e una persona.
L'utente clicca un oggetto in un fotogramma e l'avatar della persona lo prende dal tavolo e lo solleva.

Il cuore valutato dal professore è la parte di **visione**:
1. selezione 3D delle gaussiane dell'oggetto a partire dalle maschere 2D di SAM 2 (tre metodi: voto semplice, voto con visibilità, voto pesato sul modello di FlashSplat);
2. localizzazione (PCA sulle gaussiane: centro, dimensioni, asse, punto di presa);
3. rimozione dell'oggetto e riempimento del tavolo con una ripresa del tavolo vuoto;
4. valutazione (IoU della selezione, errore di posizione in cm, PSNR/SSIM/LPIPS del tavolo dopo la rimozione).

L'avatar viene da **HUGS** (Apple, CVPR 2024), usato quasi così com'è. Il movimento del braccio (IK) e il trasporto dell'oggetto
(μ → Rμ + t, Σ → RΣRᵀ, trasformazione relativa al momento del contatto, solo colore base) sono parti piccole.

## Ambiente

- Windows con **WSL2, distribuzione `Ubuntu-22.04`** (c'è anche un `Ubuntu` 24.04 da NON usare per HUGS).
- GPU: **NVIDIA RTX 4060 Laptop, 8 GB**. Driver Windows recente (supporta CUDA 13).
- Toolkit CUDA **11.7** in `/usr/local/cuda-11.7`, gcc 11.4.
- Nel `~/.bashrc`: `CUDA_HOME`, `PATH` e `LD_LIBRARY_PATH` per CUDA 11.7, più `/usr/lib/wsl/lib` in `LD_LIBRARY_PATH`
  (senza, cuDNN non trova `libcuda.so` e il processo si blocca).
- Ambiente conda **`hugs`**: Python 3.8, PyTorch 1.13.1 + CUDA 11.7, rasterizzatore Inria `diff-gaussian-rasterization`
  e `simple-knn`, compilati con `TORCH_CUDA_ARCH_LIST="8.6+PTX"` (CUDA 11.7 non conosce la serie 40).
- Ambiente conda **`cv`**: da creare. Python e PyTorch recenti, gsplat, più avanti SAM 2. Qui va tutto il nostro codice.
  I due ambienti comunicano tramite file `.npz`.

## Repository

- Cartella: `~/ml-hugs`, clone di `apple/ml-hugs`. Remote `origin` = Apple (diventerà `upstream` quando aggiungiamo il nostro GitHub).
- Lavoriamo sul ramo **`progetto`**.
- `data/`, `output/`, `export/`, `*.pth`, `*.npz`, `*.mp4`, `*.bak` sono in `.gitignore`.
  **Mai committare** dati, modelli o file di SMPL e AMASS: le loro licenze vietano la ridistribuzione.
- Il nostro codice nuovo va in una cartella separata **`progetto/`** (gli script di esportazione già fatti sono in `scripts/`).

## Dati presenti

- `data/smpl/`: `SMPL_NEUTRAL.pkl`, `SMPL_MALE.pkl`, `SMPL_FEMALE.pkl` (versione 1.1.0) e `smpl_uv.obj`.
- `data/neuman/dataset/`: bike, citron, jogging, lab, parkinglot, seattle.
- `data/SFU/`, `data/MPI_mosh/`: sequenze AMASS per le animazioni.
- `output/pretrained_models/<seq>/`: `human_final.pth`, `scene_final.pth`, `config_train.yaml`.

## Correzioni già fatte a HUGS

1. `hugs/trainer/gs_trainer.py`, righe 212, 604, 691: in valutazione `train_dataset` non esiste e il dataset non ha `.betas`;
   la forma del corpo si legge da `(train_dataset o val_dataset).cached_data[0]['betas']`. (Commit sul ramo `progetto`.)
2. `output/pretrained_models/lab/config_train.yaml`: `human.name` da `hugs_triplane` (nome interno) a `hugs_trimlp`.
   Va fatto anche per le altre sequenze se le usiamo. (Non tracciato da git; copia in `.bak`.)
3. Installato `ffmpeg` per creare i video.

Valutazione di `lab` con i modelli pre-addestrati: PSNR 26,0 / SSIM 0,92 / LPIPS 0,07 (immagine intera),
PSNR 18,8 / SSIM 0,76 / LPIPS 0,15 (solo persona). Animazione con AMASS funzionante.

## Esportazione delle gaussiane (fatta)

`scripts/export_utils.py` + `scripts/export_gaussians.py` (copia di `evaluate.py` che chiama l'esportazione).
Lancio: `conda activate hugs && python scripts/export_gaussians.py -o output/pretrained_models/lab`.
Produce `export/lab_f000.npz` e `export/lab_f005.npz` (fotogrammi 0 e 5 della validazione).

Contenuto di ogni `.npz`:
- `human_*` e `scene_*`: `xyz` (N,3), `scales` (N,3), `rotq` (N,4, quaternioni wxyz), `opacity` (N,1), `shs` (N,16,3), `sh_degree`.
  Valori **già attivati** (scale non in log, opacità già passata dalla sigmoide). Le scale della persona possono essere
  negative: irrilevante per il rendering (compaiono al quadrato), ma usare il valore assoluto nei nostri calcoli.
- Persona: ~531k gaussiane, `sh_degree` 0. Scena: ~2,13M gaussiane, `sh_degree` 3, sfondo con gaussiane enormi e lontane.
- HUGS disegna persona + scena con il grado della persona (0): **l'immagine di riferimento usa solo il colore base**.
- `cam_*`: `fovx`, `fovy`, `image_width` (1276), `image_height` (717), `world_view_transform` (mondo→telecamera **trasposta**,
  convenzione Inria), `full_proj_transform`, `camera_center`.
- `bg_color` (bianco), `hugs_render` (3,H,W) in [0,1].

Conversione per gsplat: `viewmat = world_view_transform.T`; `fx = W / (2·tan(fovx/2))`, `fy = H / (2·tan(fovy/2))`
(entrambe ~1100), `cx = W/2`, `cy = H/2`; sfondo bianco; `sh_degree=0` per confrontare con HUGS.

## Compito attuale: tappa 2, seconda parte

1. Creare l'ambiente `cv` con PyTorch recente e **gsplat** compatibili con la 4060 e con WSL.
   Scegliere versioni che non richiedano di ricompilare con CUDA 11.7 (preferire wheel precompilate) e verificare prima di installare.
2. Scrivere `progetto/render_gsplat.py`: legge un `.npz`, unisce persona e scena, disegna con gsplat dalla stessa telecamera,
   salva l'immagine e calcola il PSNR rispetto a `hugs_render`.
3. Disegnare anche solo la scena e solo la persona; restituire anche la **profondità** (servirà per il voto con visibilità).
4. Bonus: confronto scena con grado 0 contro grado 3; persona nelle due pose (f000 e f005).

**Superato se:** immagine quasi identica a quella di HUGS (PSNR tra le due sopra ~35-40 dB), rendering separati e profondità funzionanti.

## Fuori programma, per ora

- Il preprocessing dei video di NeuMan (Docker) è su CUDA 10.2 e **non gira sulla 4060**. Non tentare di aggiornarlo
  se non viene chiesto esplicitamente: stiamo cercando una GPU più vecchia (RTX 20xx, GTX 10xx, T4, V100).
- Addestramento di HUGS da zero su `lab`: da lanciare con `train.anim_interval=100000` per non rifare l'animazione ogni 1000 passi.

## Regole di lavoro

- **Rispondi in italiano.**
- **Prima di modificare un file o installare qualcosa, spiega in due righe cosa fai e perché**, poi chiedi conferma.
  Chi lavora deve poter spiegare tutto all'esame: niente modifiche "magiche".
- Tocca il codice di HUGS solo se necessario; ogni modifica a HUGS va annotata qui e in `NOTE.md`.
- Prima di modifiche rischiose, assicurati che lo stato attuale sia committato. Fai commit piccoli con messaggi chiari.
- Non installare nulla fuori dagli ambienti conda senza chiedere; chiedi prima di scaricare file di più di 1 GB.
- **Alla fine di ogni compito aggiungi una voce in fondo a `NOTE.md`**, in questo formato:

  ```
  ## AAAA-MM-GG · Titolo breve
  - Cosa: ...
  - Perché: ...
  - File toccati: ...
  - Problemi e soluzioni: ...
  - Prossimo passo: ...
  ```

  Tieni le voci brevi (5-10 righe). Se cambia qualcosa di stabile (ambiente, correzioni, formato dei file), aggiorna anche questo `CLAUDE.md`.
