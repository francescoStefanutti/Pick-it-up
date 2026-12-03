# Contesto per Claude Code

> Se lavori con Ludovica (Mac), leggi prima `progetto/STATO.md`: stato aggiornato, la sua parte e i dati che servono.
> Il resto di questo file descrive il computer di Francesco (WSL, CUDA 11.7).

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

## Ambiente (computer di Francesco)

Ludovica lavora su un Mac (SAM 2 con `device="mps"`).

- Windows con **WSL2, distribuzione `Ubuntu-22.04`** (c'è anche un `Ubuntu` 24.04 da NON usare per HUGS).
- GPU: **NVIDIA RTX 4060 Laptop, 8 GB**. Driver Windows recente (supporta CUDA 13).
- Toolkit CUDA **11.7** in `/usr/local/cuda-11.7`, gcc 11.4.
- Nel `~/.bashrc`: `CUDA_HOME`, `PATH` e `LD_LIBRARY_PATH` per CUDA 11.7, più `/usr/lib/wsl/lib` in `LD_LIBRARY_PATH`
  (senza, cuDNN non trova `libcuda.so` e il processo si blocca).
- Ambiente conda **`hugs`**: Python 3.8, PyTorch 1.13.1 + CUDA 11.7, rasterizzatore Inria `diff-gaussian-rasterization`
  e `simple-knn`, compilati con `TORCH_CUDA_ARCH_LIST="8.6+PTX"` (CUDA 11.7 non conosce la serie 40).
- Ambiente conda **`cv`**: Python 3.10, PyTorch 2.4.1 + CUDA 12.4 (librerie CUDA dentro le wheel di pip, non usa la 11.7),
  **gsplat 1.5.3 precompilato** (`pt24cu124`: le wheel precompilate si fermano a torch 2.4; contengono sm_86, che gira
  sulla 4060 sm_89), imageio, matplotlib. Qui va tutto il nostro codice. I due ambienti comunicano tramite file `.npz`.
  Per ricrearlo:
  ```
  conda create -n cv python=3.10 -y && conda activate cv
  pip install torch==2.4.1 torchvision==0.19.1 --index-url https://download.pytorch.org/whl/cu124
  pip install 'https://github.com/nerfstudio-project/gsplat/releases/download/v1.5.3/gsplat-1.5.3%2Bpt24cu124-cp310-cp310-linux_x86_64.whl' imageio matplotlib
  ```
- Ambiente conda **`sam2`** (2 dicembre): Python 3.10, torch 2.5.1 + CUDA 12.4, SAM 2 da git con
  `SAM2_BUILD_CUDA=0` (l'avviso su `_C` mancante e' innocuo), matplotlib, huggingface_hub. Solo per `maschere.py`
  (`DISPOSITIVO=cuda`); sul Mac di Ludovica resta `mps`.

## Repository

- Cartella: `~/ml-hugs`, clone di `apple/ml-hugs`.
- Remote `origin` = nostro repository **privato** `https://github.com/francescoStefanutti/gaussian-splatting-hugs`
  (ramo predefinito `progetto`, c'è anche `main` di Apple); `upstream` = Apple.
  Per clonare: `git clone --recursive <indirizzo>` (scarica anche i submodule del rasterizzatore).
  Login da WSL con il gestore delle credenziali di Git per Windows (`credential.helper` in `~/.gitconfig`).
- Ramo comune **`progetto`**; ognuno lavora sui propri branch e li unisce con una Pull Request (vedi "Divisione del
  lavoro e branch"). Attenzione: c'è anche la cartella `progetto/`, nei comandi git usare `--` se serve.
- `data/`, `output/`, `export/`, `*.pth`, `*.npz`, `*.mp4`, `*.bak` sono in `.gitignore`.
  **Mai committare** dati, modelli o file di SMPL e AMASS: le loro licenze vietano la ridistribuzione.
- **Nei commit e nelle PR niente righe `Co-Authored-By` o altre attribuzioni a Claude**: il repository deve risultare
  solo del gruppo.
- `README.md` è il nostro, **in inglese**; quello originale di HUGS è `README_HUGS.md`. Note (`CLAUDE.md`, `NOTE.md`,
  `COMPITO.md`) in italiano.
- **Lingua degli script (dal 15 novembre):** gli script di Francesco sono **interamente in italiano**: docstring, commenti,
  nomi delle variabili, messaggi stampati e anche i nomi dei campi nei `.npz` che scrivono e leggono solo loro (per esempio
  `export/<seq>_localizzazione.npz`, `export/<seq>_smpl_fNNN.npz`, `export/<seq>_ik_fNNN.npz`). Restano **in inglese** solo
  i campi dei file letti da HUGS (`4d_humans/`) o dagli script comuni in inglese (`render_gsplat.py`, `esportazione/`:
  `human_*`, `scene_*`, `cam_*`). Il codice già scritto in inglese (`comune/`, `esportazione/`, `dati/`, `neuman/`) resta
  com'è finché non si riscrive.
- Il nostro codice è il pacchetto Python **`progetto/`**, una sottocartella per fase: `comune/` (funzioni condivise),
  `esportazione/` (ambiente `hugs`), `dati/`, `selezione/`, `localizzazione/`, `rimozione/`, `valutazione/`,
  `trasporto/` (IK del braccio e trasporto dell'oggetto, ambiente `hugs`), più `neuman/` (Dockerfile del preprocessing).
  Niente `__init__.py` (tolti il 2 dicembre, tranne `selezione/` di Ludovica): con `python -m` funziona lo stesso
  (namespace package); a cosa serve ogni cartella e' scritto in `progetto/STATO.md`.
  Il codice di HUGS (`hugs/`, `scripts/`, ...) resta com'è.
- Tutto si lancia **dalla cartella principale con `python -m`** (es. `python -m progetto.dati.prepara_pacchetto`);
  import tra cartelle: `from progetto.comune.render_gsplat import render`. Gli script di Ludovica per ora no (vedi sotto).

## Divisione del lavoro e branch

- **Ludovica** (la compagna): selezione 3D. Branch `ludovica-selezione`, cartella `progetto/selezione/`.
  Copia di sola lettura del suo branch in `~/ml-hugs-ludovica` (git worktree): non modificarla.
- **Francesco** (questo computer): localizzazione, poi rimozione e riempimento, poi IK e trasporto.
  Un branch per argomento (`localizzazione`, poi `rimozione`, `trasporto`), creato da `progetto`,
  unito in `progetto` con una Pull Request.
- **Contratto tra selezione e il resto:** la selezione produce un array booleano `.npy` lungo quanto
  le gaussiane del file di scena (`export/lab_scena.npz`), nello stesso ordine. Finché la sua selezione
  non lavora sulle gaussiane, usiamo una selezione provvisoria a scatola.

## Dati presenti

- `data/smpl/`: `SMPL_NEUTRAL.pkl`, `SMPL_MALE.pkl`, `SMPL_FEMALE.pkl` (versione 1.1.0) e `smpl_uv.obj`.
- `data/neuman/dataset/`: bike, citron, jogging, lab, parkinglot, seattle; **`stanza`** (il nostro video, NeuMan fatto
  sulla VM il 18 novembre, `4d_humans/` da `neuman_a_hugs.py` con `excluded_frames.txt` = 74–84), `stanza_congiunto/sparse/0/`
  (COLMAP di principale + tavolo vuoto, 238 immagini, 2 telecamere), `stanza_log_vm/` (log e script della VM).
  Scala di `stanza`: 2,39 unità per metro (1 unità ≈ 42 cm), da `smpl_scale` per fotogramma.
  **Da usare per `stanza`:** persona = modello 2, `output/pretrained_models/stanza_transl/` (export in
  `export/stanza_transl/`); scena = `export/stanza_scena_gsplat_v2.npz` (gsplat, `progetto/scena/addestra_scena.py`,
  persona mascherata), non la scena di HUGS (ha le gambe della persona ferme accanto al tavolo). Altri modelli tenuti
  per confronto: `stanza/` (passo 10.000), `stanza_piu/` (369 fotogrammi, non migliore). Pacchetto della prova nel
  bucket `gs://project-bb123540-8764-40b7-81a-risultati-neuman`, da cancellare dopo la consegna (16 dicembre).
  Script per una VM nuova in `progetto/vm/` (vedi il suo `LEGGIMI.md`).
- `data/SFU/`, `data/MPI_mosh/`: sequenze AMASS per le animazioni.
- `output/pretrained_models/<seq>/`: `human_final.pth`, `scene_final.pth`, `config_train.yaml`.

## Correzioni già fatte a HUGS

1. `hugs/trainer/gs_trainer.py`, righe 212, 604, 691: in valutazione `train_dataset` non esiste e il dataset non ha `.betas`;
   la forma del corpo si legge da `(train_dataset o val_dataset).cached_data[0]['betas']`. (Commit sul ramo `progetto`.)
2. `output/pretrained_models/lab/config_train.yaml`: `human.name` da `hugs_triplane` (nome interno) a `hugs_trimlp`.
   Va fatto anche per le altre sequenze se le usiamo. (Non tracciato da git; copia in `.bak`.)
3. Installato `ffmpeg` per creare i video.
4. `hugs/datasets/neuman.py` (branch `conversione`): rami `stanza` in `mocap_path`, `alignment`, `rendering_caps`;
   dopo `get_data_splits` toglie da addestramento e validazione i fotogrammi di `4d_humans/excluded_frames.txt`, se c'è.
5. `hugs/models/hugs_trimlp.py`, riga 690 (branch `conversione`): la traslazione per fotogramma entrava nell'ottimizzatore
   solo se `self.betas.requires_grad` (mai vero): corretto in `self.transl.requires_grad`, così `optim_trans: true`
   ottimizza davvero la traslazione. HUGS non ottimizza mai la scala; posa e orientamento sì (`optim_pose`).
6. `hugs/datasets/neuman.py`, `load_data_to_cuda` e `__getitem__` (branch `conversione`): immagini e maschere tenute
   sulla GPU in uint8 e riportate in float [0, 1] quando si leggono (valori identici, 4 volte meno memoria), per
   addestrare su ~300 fotogrammi con la T4. Nota: HUGS non salva nel checkpoint le pose ottimizzate per fotogramma.
7. `hugs/datasets/neuman.py` (24 novembre, stanza2): rami `persona` in `mocap_path` (ChaCha, solo per il dataset di
   animazione che HUGS crea comunque) e `rendering_caps` (orbita attorno al primo fotogramma).
8. `hugs/trainer/gs_trainer.py`, `save_ckpt` (24 novembre): accanto a `human_NNNNNN.pth` salva `pose_NNNNNN.pth` con
   `body_pose`, `global_orient` (rotazioni 6D, come le tiene HUGS), `transl` e `betas` per fotogramma di addestramento.
9. `hugs/trainer/gs_trainer.py`, `validate` (25 novembre): in modalità `human` le metriche di HUGS confrontano l'avatar
   su sfondo nero con la foto intera (PSNR ~6, senza significato); aggiunto `HUGS_MASCHERA_PSNR`, solo sui pixel
   della maschera della persona.
10. `hugs/models/hugs_trimlp.py`, `densify_and_prune` (25 novembre): sopra `max_n_gaussians` HUGS non densifica, quindi
   `densification_postfix` non azzera `xyz_gradient_accum`, `denom` e `max_radii2D`; i raggi crescevano per sempre e la
   potatura "raggio > 20 px" toglieva quasi tutto (527.600 → 19.000 gaussiane al passo 12.000). Ora sopra il limite
   si azzerano come sotto.

Valutazione di `lab` con i modelli pre-addestrati: PSNR 26,0 / SSIM 0,92 / LPIPS 0,07 (immagine intera),
PSNR 18,8 / SSIM 0,76 / LPIPS 0,15 (solo persona). Animazione con AMASS funzionante.

## Esportazione delle gaussiane (fatta)

`progetto/esportazione/export_utils.py` + `progetto/esportazione/export_gaussians.py` (copia di `evaluate.py` che chiama l'esportazione).
Lancio: `conda activate hugs && python -m progetto.esportazione.export_gaussians -o output/pretrained_models/lab`.
Produce `export/lab_f000.npz` e `export/lab_f005.npz`: indici 0 e 5 della validazione di HUGS, cioè
**fotogrammi 2 e 27 del video** (`lab` ha 103 fotogrammi; HUGS valida su 2, 7, …, 47, la terza lista di `get_data_splits`).
Con `--frames` (e `--step 2`; prima si chiamavano `--fotogrammi` e `--passo`) produce invece `export/lab_scena.npz` e `export/lab_fotogrammi/NNNNN.npz`
(vedi "Pacchetto per la selezione 3D").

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

Da sapere sui dati esportati (verificato con gsplat):
- **I quaternioni della persona non hanno norma 1** (min ~0,59, vengono dallo skinning) e il rasterizzatore di HUGS non li
  normalizza (`forward.cu`, `computeCov3D`). gsplat invece normalizza: per riprodurre HUGS si calcola Σ = R·S²·Rᵀ con la
  formula di Inria sul quaternione così com'è e la si passa con `covars=` (funzione `covariances` in `progetto/comune/render_gsplat.py`).
- Altri parametri per riprodurre Inria: `near_plane=0.2`, `eps2d=0.3`.
- **La scena ha i coefficienti SH di grado 1-3 tutti a zero**: in pratica solo colore base anche se `sh_degree` vale 3.
- Scala: viene da `smpl_scale` di HUGS (SMPL è in metri, la scena no): nel fotogramma 0 vale 8,377, quindi
  **1 unità ≈ 11,9 cm**; varia del ±7% tra i fotogrammi (8,23–9,44), quindi va presa quella del fotogramma usato.
  Coerente con la persona alta ~14 unità.
- Persona a ~30 unità dalla telecamera, scena con mediana ~50. Tra f000 e f005 cambiano sia la telecamera sia la posizione
  della persona (~27 unità).

## Rendering con gsplat (fatto)

`progetto/comune/render_gsplat.py` (ambiente `cv`): `python -m progetto.comune.render_gsplat export/lab_f000.npz export/lab_f005.npz --bonus`.
Funzioni riusabili: `load_npz`, `gaussians_from_npz`, `camera_from_npz`, `render` (colore, profondità attesa, alpha),
`covariances`, `psnr`.
Immagini e profondità (`.npz` con `depth` e `alpha`) in `output/progetto/`.
PSNR rispetto a HUGS: 59,96 dB (f000), 59,61 dB (f005); con quaternioni normalizzati 45,9 / 58,1 dB.
gsplat 1.5.3 con `packed=True` rifiuta `backgrounds`: lo sfondo si compone a mano, `rgb + (1 − alpha)·bg`.

## Pacchetto per la selezione 3D (fatto)

Dati per i tre metodi di voto, da **mandare a parte** (Drive o simili), non su GitHub.
1. `conda activate hugs && python -m progetto.esportazione.export_gaussians -o output/pretrained_models/lab --frames`:
   scena una volta (`lab_scena.npz`, 114 MB, solo colore base) e, per 57 fotogrammi (uno ogni 2 più i 10 di
   validazione di HUGS), telecamera, immagine vera e persona nella posa del fotogramma (`lab_fotogrammi/`, 1,8 GB,
   file intermedi). Il dataset di HUGS dà solo i fotogrammi delle sue liste: `_frame_data` sostituisce per un attimo `val_split`.
2. `conda activate cv && python -m progetto.dati.prepara_pacchetto`: profondità (persona + scena) e opacità della persona
   con gsplat → `export/pacchetto_lab/` e `export/pacchetto_lab.zip` (212 MB). Contenuto e convenzioni in
   `progetto/dati/LEGGIMI_pacchetto.md` (copiato nel pacchetto come `LEGGIMI.md`).

Oggetto di prova proposto: la cassa grigia vicino alle tende (vicina, grande, isolata; non si vede nei fotogrammi 18-36).

## Lavoro di Ludovica (branch `ludovica-selezione`, stato al 13 novembre)

Prototipo della selezione sulla scena `counter` di Mip-NeRF 360, sui **punti sparsi di COLMAP**
(non ancora sulle gaussiane). Script lanciati dalla loro cartella, percorsi scritti nel codice, sviluppati
su Mac (`device="mps"` per SAM 2).

| Script | Cosa fa | Uscita |
|---|---|---|
| `converti.py` | modello COLMAP da binario a testo (pycolmap) | `counter/sparse_txt/` |
| `colmap_io.py` | legge telecamere e punti di COLMAP; `load_views` dà per ogni foto una `Camera` con `proj(p)` → (x, y, w), P = K[R \| t], K riscalata a `images_4` | lista di viste |
| `proiezione_veloce.py` | pixel (u, v) di ogni punto e `seen` (davanti alla telecamera e dentro l'immagine; non controlla le occlusioni) | u, v, seen |
| `maschere.py` | un clic sulla prima foto, SAM 2.1 tiny propaga la maschera a una foto ogni 3 | `counter/masks/<nome foto>.png` |
| `voto.py` | voto semplice: scelto se cade nella maschera in ≥ 50% delle viste che lo inquadrano, e almeno 5 | `counter/scelti.npy` |
| `voto_visibilita.py` | voto con visibilità: z-buffer fatto con i punti a celle 4×4 pixel, vota solo se profondità < 1,05 × minimo della cella | `counter/scelti.npy` (sovrascrive) |
| `localizzazione.py` | pulizia con la mediana (distanza > 3 × mediana), centro = media, asse = autovettore più grande, disegno su 3 foto | solo stampe e grafici |
| `prova_proiezione.py` | controllo visivo della proiezione | solo grafico |

Note:
- In `voto.py` mancano `visibili = np.zeros(...)` e `dentro = np.zeros(...)` prima del ciclo (bug).
- Prossimi passi suoi: voto sui centri delle gaussiane, profondità da `render([scena])` di gsplat
  per il voto con visibilità, poi voto pesato (FlashSplat, trucco del gradiente).
- Per usare le sue funzioni sui nostri export: `camera_from_colmap(K, viewmat[:3, :3], viewmat[:3, 3])`,
  con K e `viewmat` da `camera_from_npz`, dà una `Camera` compatibile.
- La localizzazione la porta avanti Francesco, partendo dalle idee del suo `localizzazione.py`.

## Compito attuale

**Cambio di piano (23 novembre): nuova sequenza `stanza2`** con riprese separate; `stanza` resta com'è come base
funzionante (non toccarla). Motivo: avatar di `stanza` impreciso (pose di ROMP, persona piccola o coperta dal tavolo) e
residui della persona nella scena (piedi fantasma).
- Video in `data/riprese/` (non in git): `A_stanza.mp4` (stanza con gli oggetti, nessuna persona), `B_tavolo_vuoto.mp4`
  (stessa sessione, senza oggetti), `C_persona.mp4` (persona da vicino, da girare). Xiaomi 13, 4K verticali, 30 fps,
  esposizione e bilanciamento del bianco automatici. Oggetti in A: borraccia, flacone, scatola di gessetti (nessun
  rotolo). Nei primi piani c'è l'ombra di chi filma sul tavolo. Controllo completo in `NOTE.md` (23 novembre).
- Workflow: 1. un COLMAP con A e B insieme (stesso mondo, niente `allinea_tavolo.py`); 2. riferimento metrico dagli
  angoli del tavolo triangolati + Umeyama verso le misure col metro (origine nell'angolo di riferimento, z in su);
  3. gsplat della scena da A e del tavolo vuoto da B; 4. selezione, `localizza.py`, `rimuovi.py`, `riempi.py`;
  5. NeuMan + HUGS su C sulla VM, solo per l'avatar; 6. script nuovo che mette l'avatar nella scena (stessa uscita di
  `articolazioni.py`), poi `sequenza.py`, `veste.py`, `video.py`. Piano dettagliato dei punti 1–3 in `NOTE.md`.

Prima del cambio: la catena su `stanza` con il modello 2 e la scena gsplat v2 (selezione, localizzazione, rimozione,
riempimento fino al gradino 3, animazione). La VM `neuman-t4` è stata cancellata il 20 novembre.

**Avatar di stanza2 (25 novembre): per ora citron degli autori** (`output/pretrained_models/citron`), finche' non ne
abbiamo uno nostro migliore: i nostri su C (passo 10.000, triplane 512) hanno viso impastato, citron nella stessa scena
e' nitido. Catena di stanza2: posiziona → localizza → rimuovi → riempi → sequenza → veste → video.

**Codice pulito (1 dicembre, branch `pulizia`):** un solo percorso per stanza2, senza `SEQ` dall'ambiente ne' rami
`METRICO`; tolti gli script solo di `stanza`/`lab` (selezione a scatola, rotolo, `allinea_tavolo.py`,
`articolazioni.py`, `ik.py`, pacchetto di lab) e le sorgenti `neuman`/`tavolo_vuoto` di `addestra_scena.py`. Lo stato
di prima e' l'etichetta git `prima-pulizia`. Restano `persona/` e `neuman/` (servono per un avatar nostro dal video C).
Il 2 dicembre: tolto anche `export_gaussians.py` (export di lab/stanza da HUGS) ed `export_utils.py` ridotto a
`_human` e `_put_gaussians` (le usa `veste.py`), in italiano; `render_gsplat.py` in italiano e senza il controllo su
lab. Alcuni vecchi script in `progetto/vm/` (stanza, "piu'") non girano piu': si recuperano da `prima-pulizia`. I commenti di Francesco negli script
non si cambiano, salvo quelli sulla vecchia pipeline.

**Catena completa (2-3 dicembre):** `bash progetto/clicca_e_anima.sh <nome>` (`MASCHERE_PRONTE=1` salta il clic):
clic con conferma della maschera su A/00000 (sam2) → voto con visibilita' → `export/stanza2_selezione.npy` (si ferma se
vuota) → posiziona (avatar davanti al centro della selezione) → localizza, rimuovi, riempi → sequenza, veste → video.
Video: parte da A/00000 e gira rigidamente di 35° verso destra attorno a un perno sull'asse ottico. Localizza: piano
RANSAC con candidati entro 8 raggi, presa sul lato destro dell'oggetto visto dalla persona. Rimuovi: zona del tavolo
vuoto allargata di 6 cm. Sequenza: penalita' se la mano scende sotto il tavolo, avvicinamento ad arco (15 cm).
Avvicinamento con passo di Adam 0,005 (3 dicembre): niente piu' scatto della mano al contatto.

In parallelo: IK del braccio, branch `trasporto`: vedi `progetto/trasporto/COMPITO_IK.md`.

## Fuori programma, per ora

- Preprocessing dei video di NeuMan (Docker, CUDA 10.2): in `progetto/neuman/` c'è un `Dockerfile` corretto
  (commit 673867c; differenze dall'originale in `Dockerfile.diff`: immagine da `nvcr.io`, conda 23.11, `mkl<2024.1`,
  `mmdet==2.25.0`). L'immagine si costruisce (13,1 GB compressa, ~49 GB su disco) ed è verificata senza GPU:
  i tre ambienti (ROMP, open-mmlab, neuman_env) importano le librerie principali e COLMAP 3.7 risponde.
  **Il preprocessing non gira sulla 4060** (CUDA 10.2 non supporta le serie 30/40): va lanciato su una GPU più vecchia.
  **Fatto il 18 novembre su `stanza`** sulla VM `neuman-t4` (Google Cloud, europe-west4-c, T4), con tre correzioni:
  architetture CUDA 6.1;7.0;7.5 e `numpy<1.24` nel Dockerfile; `progetto/neuman/export_alignment.py` (pavimento =
  piano orizzontale più basso, una persona per fotogramma; si copia al posto dell'originale nel container);
  `progetto/neuman/smpl.diff` (10 componenti di forma con SMPL 1.1.0). Dettagli in `NOTE.md`.
  Non modificare il Dockerfile se non viene chiesto esplicitamente.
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
