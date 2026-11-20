# Note tecniche del progetto

Diario tecnico tenuto accanto al codice. Una voce per compito, in fondo al file.
Il diario condiviso più leggibile è il documento "Diario di lavoro: progetto Gaussian splatting".

## 2026-10-27 · Ambiente WSL e installazione di HUGS
- Cosa: importato Ubuntu 22.04 in WSL2; installati toolkit CUDA 11.7, gcc 11, Miniconda; creato l'ambiente `hugs` con `TORCH_CUDA_ARCH_LIST="8.6+PTX"`.
- Perché: HUGS è testato su Ubuntu 22.04 con CUDA 11.7; l'Ubuntu 24.04 già presente ha gcc 13 e problemi con CUDA 11.x.
- File toccati: `~/.bashrc` (variabili CUDA).
- Problemi e soluzioni: 22.04 non disponibile da `wsl --install` né dallo Store → immagine ufficiale e `wsl --import`.
- Prossimo passo: dati e valutazione.

## 2026-10-27 · Dati e valutazione dei modelli pre-addestrati
- Cosa: scaricati SMPL 1.1.0 (rinominati), dataset NeuMan, modelli pre-addestrati, AMASS (SFU, MoSh); valutato `lab`.
- Perché: verificare che rendering e animazione di HUGS girino sulla 4060.
- File toccati: `hugs/trainer/gs_trainer.py` (righe 212, 604, 691), `output/pretrained_models/lab/config_train.yaml`, `~/.bashrc`.
- Problemi e soluzioni: bug di `betas` in valutazione → `cached_data[0]['betas']`; nome modello `hugs_triplane` → `hugs_trimlp`; `libcuda.so` non trovata → `/usr/lib/wsl/lib` in `LD_LIBRARY_PATH`; `ffmpeg` mancante → installato.
- Risultati: PSNR 26,0 / SSIM 0,92 / LPIPS 0,07 (intera); 18,8 / 0,76 / 0,15 (persona). Video di animazione corretto.
- Prossimo passo: esportare le gaussiane.

## 2026-10-28 · Git e esportazione delle gaussiane
- Cosa: ramo `progetto` con `.gitignore` per dati e modelli; scritti `scripts/export_utils.py` e `scripts/export_gaussians.py`; esportati i fotogrammi 0 e 5 di `lab` in `export/`.
- Perché: il nostro codice (selezione, riempimento, trasporto) lavora sulle liste di gaussiane, in un ambiente moderno separato.
- File toccati: `.gitignore`, `scripts/export_utils.py`, `scripts/export_gaussians.py`.
- Problemi e soluzioni: nessuno. Verificato che i valori escono già attivati; HUGS disegna tutto con il grado dei colori della persona (0).
- Prossimo passo: ambiente `cv` con gsplat e `progetto/render_gsplat.py`.

## 2026-10-28 · Ambiente cv e rendering con gsplat
- Cosa: ambiente `cv` (Python 3.10, torch 2.4.1+cu124, gsplat 1.5.3 precompilato `pt24cu124`, imageio, matplotlib); `progetto/render_gsplat.py` (persona+scena, solo scena, solo persona, profondità, PSNR rispetto a HUGS).
- Perché: verificare che il nostro renderer riproduca HUGS prima di costruirci sopra selezione e rimozione.
- File toccati: `progetto/render_gsplat.py` (nuovo); immagini in `output/progetto/`.
- Risultati: PSNR rispetto a HUGS 59,96 dB (f000), 59,61 dB (f005); ~80 ms a immagine.
- Problemi e soluzioni: quaternioni della persona non di norma 1 e non normalizzati da Inria → Σ con la formula Inria passata a gsplat con `covars` (normalizzando: 45,9 dB); `near_plane=0.2` come Inria; `backgrounds` rifiutato con `packed=True` → sfondo composto a mano; wheel senza sm_89, gira il binario sm_86.
- Osservazioni: scena con SH di grado 1-3 tutti a zero; persona alta ~14 unità → 1 unità ≈ 12 cm; tra f000 e f005 la persona si sposta di ~27 unità e la telecamera cambia.
- Prossimo passo: SAM 2 (con `--no-deps` su torch 2.4.1) e selezione 3D con voto semplice.

## 2026-11-04 · Pacchetto di dati per la selezione 3D
- Cosa: `export_gaussians.py --fotogrammi` (hugs) esporta la scena una volta e telecamera, immagine e persona di 57 fotogrammi; `progetto/prepara_pacchetto.py` (cv) calcola profondità e opacità della persona con gsplat e crea `export/pacchetto_lab.zip` (212 MB) con `LEGGIMI.md`.
- Perché: per i metodi di voto servono scena, telecamere, immagini vere e profondità di molti fotogrammi; sono dati, quindi si mandano a parte e non su GitHub.
- File toccati: `scripts/export_utils.py`, `scripts/export_gaussians.py`, `progetto/render_gsplat.py` (`gaussians_from_npz`); nuovi `progetto/prepara_pacchetto.py`, `progetto/LEGGIMI_pacchetto.md`.
- Problemi e soluzioni: f000/f005 sono i fotogrammi 2 e 27 del video, non 0 e 5 (HUGS valida sulla terza lista di `get_data_splits`), verificato con il PSNR sulle immagini vere; il dataset di HUGS dà solo i fotogrammi delle sue liste → `val_split` sostituita per un attimo.
- Verifiche: immagini identiche agli originali; profondità del fotogramma 2 uguale a quella di f000 (a meno del float16); 99,5% dei centri della persona sui suoi pixel; contorni allineati alle immagini vere.
- Prossimo passo: mandare lo zip; confermare l'oggetto di prova (proposta: cassa grigia vicino alle tende).

## 2026-11-11 · Repository GitHub
- Cosa: repository privato `francescoStefanutti/gaussian-splatting-hugs`; `origin` punta lì, Apple è diventato `upstream`; inviati `progetto` (ramo predefinito) e `main`.
- Perché: condividere il codice nel gruppo. I dati restano fuori (licenze e dimensioni) e si passano a parte.
- File toccati: `~/.gitconfig` (`credential.helper` = gestore delle credenziali di Git per Windows), `CLAUDE.md`.
- Problemi e soluzioni: nessuno; login dal browser una volta sola. Privato e non fork, perché il fork di un repository pubblico è per forza pubblico.
- Prossimo passo: invitare la compagna di gruppo come collaboratrice; lei clona con `git clone --recursive`.

## 2026-11-11 · Commit senza coautore, README e nuova struttura
- Cosa: tolte le righe `Co-Authored-By: Claude` dai 4 commit già inviati (solo messaggi, codice identico) e invio forzato; nuovo `README.md` in inglese (quello di HUGS ora è `README_HUGS.md`); `progetto/` diventa un pacchetto con una sottocartella per fase.
- Perché: il repository deve risultare solo del gruppo; un README che spieghi il progetto; con due persone che aggiungono codice serve una cartella per parte e funzioni condivise importabili.
- File toccati: spostati `scripts/export_*.py` → `progetto/esportazione/`, `render_gsplat.py` → `progetto/comune/`, `prepara_pacchetto.py` e `LEGGIMI_pacchetto.md` → `progetto/dati/`; nuovi `__init__.py`, `README.md`; `CLAUDE.md`.
- Problemi e soluzioni: `progetto` è sia ramo sia cartella → nei comandi git serve `--`. Si lancia tutto con `python -m` dalla cartella principale.
- Verifiche: esportazione caricata nell'ambiente `hugs`; rendering ancora a 59,96 dB; pacchetto rigenerato con il LEGGIMI aggiornato.
- Prossimo passo: invitare la compagna di gruppo e mandarle lo zip; poi selezione 3D.

## 2026-11-13 · CLAUDE.md con la divisione del lavoro
- Cosa: aggiunte a `CLAUDE.md` le sezioni "Divisione del lavoro e branch" e "Lavoro di Ludovica"; "Compito attuale" ora rimanda a `progetto/localizzazione/COMPITO.md`; corrette le parti superate (branch per argomento con PR, commenti del codice in inglese, opzioni `--frames`/`--step`, Dockerfile di NeuMan, Mac di Ludovica).
- Perché: con due persone su branch diversi il contesto comune deve dire chi fa cosa e qual è il contratto tra la selezione e il resto.
- File toccati: `CLAUDE.md`, `NOTE.md`; aggiunto `progetto/localizzazione/COMPITO.md`.
- Problemi e soluzioni: nessuno. `--fotogrammi` è ancora citato in `README.md`, nella docstring di `prepara_pacchetto.py` e in `LEGGIMI_pacchetto.md`.
- Prossimo passo: passo 1 di `COMPITO.md`, selezione provvisoria a scatola.

## 2026-11-13 · Selezione provvisoria a scatola (localizzazione, passo 1)
- Cosa: `progetto/localizzazione/selezione_scatola.py`: clic sulla foto (o `--pixel`), profondità della sola scena (mediana 5×5 attorno al clic), retroproiezione `X = Rᵀ(z·K⁻¹[u, v, 1] − t)`, cubo allineato agli assi del mondo, maschera in `export/lab_selezione_scatola.npy`, immagine di controllo da due telecamere in `output/progetto/localizzazione/`.
- Perché: la localizzazione ha bisogno di un oggetto selezionato prima che la selezione di Ludovica lavori sulle gaussiane.
- File toccati: `progetto/localizzazione/selezione_scatola.py` (nuovo).
- Problemi e soluzioni: il punto cliccato sta sulla faccia davanti dell'oggetto, quindi un cubo centrato lì sarebbe per metà nell'aria → centro spostato di mezzo lato dietro la superficie lungo il raggio (`--side 5`, `--shift 1`, entrambi parametri).
- Risultati: cassa grigia, fotogramma 0, pixel (1000, 550): profondità 27,1, errore di riproiezione 0 px, 4302 gaussiane (2423 con opacità > 0,5). Prende anche pezzi di tenda, del rotolo sul pavimento e del pavimento: li toglierà la pulizia del passo 2.
- Osservazione: in `lab` la telecamera quasi solo ruota (centri entro ~13×11 unità, ~1,5 m): la cassa si vede al massimo da 8° di differenza (fotogramma 58) e il suo retro mai. La profondità degli oggetti è poco vincolata: conta per i voti di Ludovica e per le dimensioni al passo 2.
- Prossimo passo: passo 2, `progetto/localizzazione/localizza.py`.

## 2026-11-14 · Localizzazione sulle gaussiane
- Cosa: `progetto/localizzazione/localizza.py`, versione lineare scritta da Francesco. Pulizia (opacità ≥ 0,1, poi distanza dalla mediana come Ludovica); piano d'appoggio con RANSAC ("su" iniziale dalle telecamere, solo piani entro 30°) e via le gaussiane sul tavolo; centro e covarianza pesati con l'opacità, con Σᵢ; assi dritti (verticale = normale del tavolo, orizzontali con la PCA sul piano); dimensioni con i percentili 2–98; punto di presa sul lato verso la persona. Salva `export/lab_localizzazione.npz` e un'immagine di controllo.
- Perché: la localizzazione del prototipo di Ludovica portata dai punti di COLMAP alle gaussiane. Con la PCA 3D gli assi si inclinavano verso gli scarti della selezione a cubo (rotolo, tenda).
- File toccati: `progetto/localizzazione/localizza.py` (nuovo).
- Risultati (cassa grigia, selezione a cubo): 2914 gaussiane dopo la pulizia; tavolo a 9,2° dal "su" delle telecamere; scatola 63 × 55 × 61 cm (con la PCA 3D era 78 × 71 × 39 cm, storta). Con la base 55/63 > 0,85 la cassa è trattata come oggetto tondo nel calcolo della presa.
- Problemi e soluzioni: la prima versione era troppo complessa da spiegare → riscritta a gradini, la bozza è stata cancellata. Idee della bozza da riprendere: salvare la selezione pulita (servirà alla rimozione), scala dall'altezza della persona (per il nostro video), filtro delle gaussiane enormi e scatola orientata disegnata su più viste.
- Prossimo passo: provarla con la selezione di Ludovica appena lavora sulle gaussiane; poi PR di `localizzazione` in `progetto` e rimozione.

## 2026-11-14 · IK, gradino 0: come HUGS mette in posa la persona
- Cosa: letti `hugs/models/hugs_trimlp.py` (`forward`), `hugs/models/modules/smpl_layer.py`, `modules/lbs.py` e `_human`; nessun codice. Decisa la cartella `progetto/trasporto/` (senza `__init__.py`) al posto di `progetto/avatar/`.
- Perché: base per l'IK del braccio destro.
- File toccati: `CLAUDE.md` (struttura, scala, compito attuale), `README.md` (struttura); tolto `progetto/avatar/`; aggiunto `progetto/trasporto/COMPITO_IK.md`.
- Risultati: lo scheletro è `trainer.human_gs.smpl` (SMPL neutro). `forward` non restituisce le articolazioni: si ottengono chiamando `smpl(...)`, `joints[0, :24]` (le altre 21 sono viso, piedi, polpastrelli). Ordine: SMPL in metri (`global_orient` ruota attorno al bacino) → × `smpl_scale` → + `transl`; le gaussiane seguono le stesse trasformazioni. `body_pose` = asse-angolo, 69 = 23 × 3, articolazione j in [3(j−1), 3j); il gradiente passa (serve `requires_grad` e niente `no_grad`).
- Problemi e soluzioni: `smpl_scale` cambia per fotogramma (8,23–9,44): 1 unità ≈ 11,9 cm nel fotogramma 0.
- Prossimo passo: gradino 1, `progetto/trasporto/articolazioni.py`.

## 2026-11-14 · Conversione NeuMan → HUGS (neuman_a_hugs.py)
- Cosa: `progetto/neuman/neuman_a_hugs.py` (ambiente `hugs`, solo `SEQ`): dalle uscite di NeuMan (`smpl_output_optimized.pkl`, `alignments.npy`, `segmentations/`) scrive i due file che HUGS legge in `4d_humans/` (`smpl_optimized_aligned_scale.npz`, `sam_segmentations/`). Se `4d_humans/` esiste già, come in `lab`, scrive in `4d_humans_neuman/`.
- Perché: far girare HUGS sul nostro video usando solo il preprocessing Docker di NeuMan.
- File toccati: `progetto/neuman/neuman_a_hugs.py` (nuovo); `/data` e `/export` in `.git/info/exclude` (i collegamenti della worktree non sono coperti da `data/` ed `export/` di `.gitignore`).
- Problemi e soluzioni: SMPL ruota attorno al bacino, l'allineamento di NeuMan attorno all'origine → `transl = t + s·(R − I)·J0`, verificata su `lab` (errore 6·10⁻⁶ unità rispetto alla ricetta di NeuMan). Maschere invertite (Detectron2: 255 = sfondo). Una sola forma del corpo: mediana dei `betas` (in `lab` variano al massimo di 0,04).
- Risultati su `lab`: 103 fotogrammi, scala 7,90–8,58, M similitudine esatta; stessi campi e forme dei file veri.
- Prossimo passo: `confronta_conversione.py`; poi addestrare HUGS su `lab` con i dati convertiti.

## 2026-11-14 · Confronto della conversione su lab (confronta_conversione.py)
- Cosa: `progetto/neuman/confronta_conversione.py` (ambiente `hugs`): per ogni fotogramma scale, distanza dei bacini e distanza media delle 24 articolazioni (cm) tra `4d_humans/` (4D-Humans) e `4d_humans_neuman/` (convertito), IoU delle maschere; immagine con i due scheletri sui fotogrammi migliore, mediano e peggiore (telecamere da COLMAP con `NeuManReader.read_captures`).
- Perché: capire quanto il SMPL di NeuMan differisce da quello con cui HUGS è stato addestrato.
- File toccati: `progetto/neuman/confronta_conversione.py` (nuovo).
- Risultati: scala NeuMan/4D-Humans mediana 0,959 (estremo 0,878); bacini 6,8 cm in mediana (max 21,1); articolazioni 8,5 cm (max 26,2, fotogramma 28, di profilo); IoU maschere 0,926 (min 0,844). La differenza sta soprattutto lungo la linea di vista (bacini: 6,0 cm in profondità contro 3,5 cm di traverso; fotogramma 28: 21,0 contro 2,2): le due stime spiegano la foto allo stesso modo ma non concordano sulla distanza. La conversione in sé è esatta.
- Problemi e soluzioni: HUGS crea sempre il dataset di animazione e `mocap_path(seq)` (`hugs/datasets/neuman.py:62`) accetta solo le sei sequenze di NeuMan (guarda `os.path.basename(seq)`); per il nostro video servirà un ramo in più lì (modifica a HUGS, da annotare).
- Prossimo passo, prova di addestramento (da fare più tardi):
  1. sequenza `data/neuman/dataset_neuman/lab/` con collegamenti a tutto il contenuto di `data/neuman/dataset/lab/` tranne `4d_humans`, e `4d_humans` → `../../dataset/lab/4d_humans_neuman`;
  2. due addestramenti con lo stesso comando, per un confronto alla pari: `python main.py --cfg_file cfg_files/release/neuman/hugs_human_scene.yaml dataset.seq=lab train.anim_interval=100000` (dati veri) e lo stesso con `dataset.seq=../dataset_neuman/lab` (dati convertiti; il nome finale resta `lab`, quindi `mocap_path` funziona senza toccare HUGS);
  3. valutazione di entrambi con `python scripts/evaluate.py -o <cartella dell'addestramento>` e confronto di PSNR/SSIM/LPIPS (immagine intera e solo persona) tra loro e con il modello pre-addestrato (26,0 / 0,92 / 0,07 e 18,8 / 0,76 / 0,15); per le metriche "solo persona" usare le stesse maschere per i due modelli.

## 2026-11-16 · Addestramento completo su lab con i dati convertiti: interrotto per memoria
- Cosa: lanciato in `tmux` (sessione `addestramento`) `main.py` con `dataset.seq=../dataset_neuman/lab`, `train.anim_interval=100000`, `train.save_ckpt_interval=5000`, `exp_name=dati_neuman`; fermato al passo 3540 di 14.999, nessun checkpoint (il primo era al 5000).
- Perché: provare la conversione con un addestramento vero.
- File toccati: nessuno (solo `output/`, ignorato da git).
- Risultati: validazione al passo 3000 con i dati convertiti: immagine intera PSNR 25,26 / SSIM 0,89 / LPIPS 0,10; persona 18,83 / 0,74 / 0,20 (pre-addestrato con dati veri a 15.000 passi: 26,0 / 0,92 / 0,07 e 18,8 / 0,76 / 0,15). La conversione sembra funzionare.
- Problemi e soluzioni: ~3,4 passi/s fino al passo ~3200, poi 6,4 s per passo (stima 20 h). La scena era a 1,2–1,4 milioni di gaussiane e da 3000 cresce anche la persona: GPU 7,3 GB su 8 e BAR1 piena → la memoria della scheda finisce e il driver di Windows usa la RAM del sistema invece di dare errore. Va rilanciato con un limite alle gaussiane, lo stesso anche per il confronto con i dati veri.
- Prossimo passo: rilancio da `~/ml-hugs-conversione`, ambiente `hugs`, in `tmux`:
  `python -u main.py --cfg_file cfg_files/release/neuman/hugs_human_scene.yaml --cfg_id 0 dataset.seq=../dataset_neuman/lab train.anim_interval=100000 train.save_ckpt_interval=5000 scene.max_n_gaussians=1000000 human.max_n_gaussians=262144 exp_name=dati_neuman_limite 2>&1 | tee output/addestramento_dati_neuman_limite.log`
  e controllare che resti sopra ~3 passi/s dopo il passo 3200.

## Misure della scena stanza (17 novembre)
Prese con il metro sul tavolo della scena `stanza` (video principale e tavolo vuoto).
- Riferimento: angolo in basso a destra del tavolo, visto dal lato dove sta la persona. x = distanza dal bordo
  corto destro (verso sinistra), y = distanza dal bordo lungo vicino alla persona (verso l'interno).
  Distanze misurate **al centro** degli oggetti.
- Tavolo: 130 cm (lunghezza) × 85 cm (larghezza, **da rimisurare**: dal modello risulta circa 65 cm). Altezza dal
  pavimento: **da misurare**.

| Oggetto | x (cm) | y (cm) | Dimensioni (cm) |
|---|---|---|---|
| 1. libro | 27,5 | 33,5 | 12,7 × 4,6 × 19,5 (in piedi, alto 19,5) |
| 2. rotolo | 67,5 | 32,5 | diametro 15, altezza 19,5 |
| 3. powerbank | 99,5 | 30,5 | 15,5 × 2 × 7,2 |

- Quale oggetto è quale: riconosciuto nei fotogrammi del momento fermo finale (`raw_720p/00112`–`00123`). La
  telecamera guarda il tavolo dal lato corto; la persona sta sul lato lungo, guarda verso il tavolo e ha la destra
  verso la telecamera, quindi il bordo corto destro è quello vicino alla telecamera. Dal più vicino al più lontano:
  libro (blu scuro, in piedi), rotolo bianco, powerbank (nero, in piedi, mezzo nascosto dietro il rotolo).
- Da confermare: quale lato del powerbank è l'altezza (nei fotogrammi finali sembra in piedi, quindi alto 15,5).
- **Controllo della scala con il metro (18 novembre)**, sul modello COLMAP di NeuMan con 2,39 unità per metro (mediana
  del passo 9): piano del tavolo dai punti densi (profondità di COLMAP ogni 3 fotogrammi, persona esclusa, entro 0,03
  unità dal piano), griglia di 2 cm, componente più grande, percentili 1–99.
  Lunghezza 2,98 unità = **125 cm** (metro 130, −4%); larghezza 1,50 unità = **63 cm** (metro 85: misura da rifare);
  altezza dal pavimento 1,72 unità = **72 cm**; powerbank–rotolo ≈ 34 cm (metro 32), powerbank dal bordo corto ≈ 31
  cm (metro 30,5). Rotolo e powerbank risultano a 31–35 cm da entrambi i bordi lunghi: il piano è largo circa 65 cm.
  Scala tenuta: **2,39 unità per metro** (1 unità ≈ 42 cm).

## 2026-11-18 · Preprocessing NeuMan di stanza sulla VM (T4)
- Cosa: VM `neuman-t4` (europe-west4-c, n1-standard-4, T4 16 GB, disco 200 GB, ~0,59 $/h), Docker + toolkit NVIDIA,
  immagine `neuman` dal nostro Dockerfile (1 h 26 min, 51 GB). NeuMan sui 124 fotogrammi di `stanza` senza il passo 7
  (profondità monoculare: `res101.pth` non si scarica più); COLMAP sparso congiunto principale + tavolo vuoto.
- Perché: il preprocessing di NeuMan richiede CUDA 10.2, che non gira sulla 4060.
- File toccati: `progetto/neuman/Dockerfile` (+ `Dockerfile.diff`), `export_alignment.py` + `export_alignment.diff`
  (nuovi), `smpl.diff` (nuovo).
- Problemi e soluzioni:
  1. detectron2 compilato senza CUDA (in `docker build` non c'è GPU) → `FORCE_CUDA=1`, `TORCH_CUDA_ARCH_LIST` e
     `CUDA_ARCHS` di COLMAP fissati a 6.1;7.0;7.5;
  2. ROMP si fermava: numpy 1.24 non ha più `np.int` → `numpy<1.24` nell'ambiente `ROMP`;
  3. passo 9: `segment_plane` prendeva una parete (19 volte su 20) → `export_alignment.py` modificato: piano
     orizzontale più basso tra 8 estratti; nel fotogramma 77 ROMP trova due persone → si tiene quella con più
     articolazioni nella maschera;
  4. passo 10: SMPL 1.1.0 ha 300 componenti di forma, NeuMan ne usa 10 → `models/smpl.py` tiene le prime 10
     (in git solo il diff, per la licenza);
  5. errore mio: la catena automatica cercava "Bad reconstruction" anche nei comandi stampati e si è fermata per
     2 ore → `grep -x`.
- Risultati: un modello COLMAP con tutte le 124 immagini; persona trovata in tutti i fotogrammi (maschere buone);
  scala 1,91–2,62, mediana 2,39 unità per metro; **fotogrammi 74–84 sbagliati** (solo le gambe dietro il tavolo,
  scala 11–20% troppo piccola); COLMAP congiunto: 238/238 immagini, 2 telecamere, errore 1,13 px.
  Sul PC: `data/neuman/dataset/stanza/` (2,4 GB), `stanza_congiunto/sparse/0/`, `stanza_log_vm/` (log e script).
- Prossimo passo: addestrare HUGS su `stanza` sulla stessa VM.

## 2026-11-18 · HUGS su stanza: fotogrammi esclusi e rami in neuman.py
- Cosa: `neuman_a_hugs.py` con `SEQ = "stanza"` e `EXCLUDED_FRAMES = 74–84`, scritti in
  `4d_humans/excluded_frames.txt`; `hugs/datasets/neuman.py` li toglie da addestramento e validazione se il file c'è
  (addestramento 99 → 90 fotogrammi, validazione 12, invariata). Rami `stanza` in `mocap_path` (ChaCha come `lab`),
  `alignment` (asse verticale di AMASS sulla normale del pavimento, scala 2,39, avatar sotto il bacino della
  persona del fotogramma 120) e `rendering_caps` (orbita di ~17 cm attorno al fotogramma 120).
- Perché: HUGS crea sempre il dataset di animazione e conosce solo le sei sequenze di NeuMan; i fotogrammi 74–84
  hanno SMPL nel posto sbagliato.
- File toccati: `progetto/neuman/neuman_a_hugs.py`, `hugs/datasets/neuman.py` (modifica a HUGS, in `CLAUDE.md`).
- Problemi e soluzioni: rilanciando `neuman_a_hugs.py`, siccome `4d_humans/` esisteva già, ha scritto in
  `4d_humans_neuman/` (regola pensata per `lab`): file identici, spostato `excluded_frames.txt` e cancellata la copia.
- Prossimo passo: ambiente `hugs` sulla VM, prova corta, addestramento completo.

## 2026-11-18 · HUGS su stanza sulla VM e quinta correzione a HUGS
- Cosa: ambiente conda `hugs` sulla VM (Miniconda, PyTorch 1.13.1 + CUDA 11.7, compilatore CUDA 11.7 nell'ambiente,
  estensioni per la 7.5; servono anche `build-essential`, `libgl1`, `ffmpeg` e `mkl<2024.1`). Prova corta (600 passi):
  ~3 passi/s, 5,9 GB. Addestramento completo: crollato al passo ~14.500 per memoria (picco 14,9 GB su 15,4; scena
  2,1 M gaussiane, persona 450 k); usato il checkpoint 10.000 (`output/pretrained_models/stanza/`): PSNR 21,03 / SSIM
  0,83 / LPIPS 0,20 (intera), 17,01 / 0,66 / 0,33 (persona). Export: `export/stanza_f000/f005/scena.npz`,
  `stanza_fotogrammi/` (68). Tavolo vuoto: immagini raddrizzate (PINHOLE) in `stanza_congiunto/raddrizzate/`.
- Perché: modello di stanza per selezione, localizzazione, rimozione e animazione.
- File toccati: `hugs/models/hugs_trimlp.py` riga 690 (**quinta correzione a HUGS**): la traslazione per fotogramma
  entrava nell'ottimizzatore solo se `self.betas.requires_grad` (mai vero, `optim_betas: false`) → `self.transl`.
  Il log lo mostrava: tra i parametri solo `global_orient` e `body_pose`. Vale anche per `lab` e i modelli di Apple.
- Problemi e soluzioni: lo script scriveva "codice di uscita 0" anche dopo il crollo (`$?` letto dopo `$(date)`);
  il controllo dal PC non ha visto la fine (GPU ferma ~1 h 40 min) → la VM scrive un file di stato, il PC lo legge
  ogni 2 minuti e annota ogni lettura.
- Prossimo passo: rilancio `completo_transl` (15.000 passi, `PYTORCH_CUDA_ALLOC_CONF=max_split_size_mb:128`,
  checkpoint ogni 2.500); in parallelo `progetto/scena/addestra_scena.py` (scena con gsplat su tutti i 124 fotogrammi).

## 2026-11-19 · Secondo addestramento di HUGS e scena con gsplat (notte, sulla VM)
- Cosa: HUGS `completo_transl` (traslazione per fotogramma ottimizzata, 15.000 passi, `max_split_size_mb:128`,
  checkpoint ogni 2.500): arrivato in fondo (picco 14,9 GB). Validazione finale: PSNR 21,01 / SSIM 0,834 / LPIPS 0,178
  (intera), 16,89 / 0,661 / 0,303 (persona); il primo modello (passo 10.000) dava 21,03 / 0,827 / 0,200 e
  17,01 / 0,656 / 0,331. Scena con `progetto/scena/addestra_scena.py` (ambiente `cv` sulla VM, 112 fotogrammi
  compresi 74–84, 12 di validazione tenuti fuori): 30.000 passi in ~55 min, 1,86 M gaussiane, 4,2 GB; fuori dalla
  persona sui 12 di validazione PSNR 30,31 / SSIM 0,960 contro 27,14 / 0,933 della scena di HUGS (solo colore base).
- Perché: migliorare la qualità; la scena serve pulita per selezione, rimozione e riempimento.
- File toccati: `progetto/scena/addestra_scena.py` (nuovo: maschera della persona, punti iniziali sparsi + profondità
  dense, checkpoint con tutto lo stato e ripresa). Sul PC: `output/pretrained_models/stanza_transl/`,
  `export/stanza_transl/` (export del secondo modello), `export/stanza_scena_gsplat.npz`, `output/progetto/scena/`,
  log in `data/neuman/dataset/stanza_log_vm/notte/`. Il primo modello resta in `pretrained_models/stanza/` ed `export/`.
- Problemi e soluzioni: la traslazione ottimizzata migliora poco: la validazione di HUGS usa le pose di NeuMan
  (non ottimizzate), quindi il limite della persona sono le stime di SMPL. Lo script della scena girava sul PC e
  l'abbiamo spostato sulla VM (PC spento la notte): fermato al passo 6.000, ripartito da zero.
- Prossimo passo: scegliere il modello HUGS da usare; la scena gsplat al posto di quella di HUGS nei nostri script;
  splat del tavolo vuoto (stesso script sulle immagini raddrizzate di `stanza_congiunto`); cancellare la VM.

## 2026-11-19 · Gambe ferme nella scena di HUGS e scena gsplat v2
- Cosa: nel video di animazione di HUGS restano gambe e scarpe ferme accanto al tavolo: sono nella **scena** di HUGS
  (la persona sta ferma nello stesso punto nei fotogrammi 0–8 e 111–123, la scena non è mascherata e impara le
  gambe dove la persona di HUGS non le copre). La scena gsplat v1 (maschera 8 px) era pulita ma con una macchia
  semitrasparente ai piedi. **v2**: `MARGINE_PX = 20` e `MARGINE_SOTTO_PX = 40` (maschera allungata in basso per
  scarpe e ombra), uscita `export/stanza_scena_gsplat_v2.npz` (1,80 M gaussiane, ~55 min sulla T4).
- Risultati (12 fotogrammi di validazione, stessi pixel per tutte, fuori dalla maschera v2): HUGS 28,41 / 0,940;
  v1 31,47 / 0,965; **v2 31,56 / 0,964**. Numeri uguali tra v1 e v2; nelle immagini (fotogrammi 0, 60, 120,
  `output/progetto/scena/confronto_v1_v2.png`) la v2 non ha più le parti scure delle gambe, resta un'ombra chiara
  e trasparente dove stavano i piedi.
- File toccati: `progetto/scena/addestra_scena.py` (`VERSIONE`, `MARGINE_SOTTO_PX`, checkpoint per versione).
- Prossimo passo: usare la scena v2 con la persona di HUGS; pulizia in 3D (gaussiane nel volume di SMPL dei
  fotogrammi fermi) di riserva, se l'ombra ai piedi si vede nell'animazione.

## 2026-11-20 · Prova con più fotogrammi (369) e chiusura della VM
- Cosa: dal video principale il fotogramma più nitido ogni 10 (370), registrati nel modello COLMAP esistente di
  stanza (stessa telecamera, `image_registrator` + bundle adjustment leggero, poi Umeyama sui 124 vecchi: scarto medio
  0,0082 unità ≈ 0,3 cm, massimo 0,105 ≈ 4,4 cm; 369/370 registrati), passi 5–10 di NeuMan, esclusione automatica per
  scala (±8% dalla mediana: 44 esclusi, tra cui 221–255 = primi piani del tavolo), HUGS `piu_fotogrammi` su 258
  fotogrammi. Modello in `output/pretrained_models/stanza_piu/` (passo 12.500), dati in `data/neuman/dataset_piu/stanza/`.
- Perché: provare a migliorare l'avatar (piedi, dettagli) con più viste.
- File toccati: `hugs/datasets/neuman.py` (sesta correzione: immagini e maschere in uint8 sulla GPU; poi corretta per i
  dati di animazione, che non hanno `rgb`), `progetto/vm/` (tutti gli script usati sulla VM).
- Problemi e soluzioni: (1) container senza GPU dopo `apt install` → `docker restart`; (2) controllo sul PC fermo con il
  PC in sospensione → mini VM di controllo e2-micro (`regia.sh`); (3) T4 esaurita → fasi su CPU senza GPU, poi T4;
  (4) la V100 non funziona con il driver "open" dell'immagine (~6,5 $ persi con la VM ferma); (5) HUGS ha esaurito la
  memoria al passo 13.200 (persona 493 k gaussiane, scena 2,16 M) → checkpoint 12.500; (6) `KeyError: 'rgb'` nella
  valutazione per la sesta correzione (corretto). Pacchetto nel bucket `gs://project-bb123540-8764-40b7-81a-risultati-neuman`
  (da tenere fino al 16 dicembre). Costo totale della VM 18–20 novembre: ~28 $.
- Risultati: confronto sugli stessi 68 fotogrammi del video (`output/progetto/persona/video_persona_m2_contro_piu.mp4`,
  `canonico_m2_contro_piu.mp4`): modello nuovo e modello 2 quasi uguali; piedi deboli in entrambi, scritte della
  maglietta meno leggibili nel nuovo. **Conclusione: il limite non è il numero di fotogrammi ma la precisione delle
  pose di ROMP.** Si tiene il modello 2 (`stanza_transl`) con la scena `stanza_scena_gsplat_v2.npz`.
- Prossimo passo: la catena su stanza (selezione, localizzazione, rimozione, animazione); 4D-Humans solo se avanza tempo.

## Piano 4D-Humans (da fare solo se avanza tempo)
Idea: stesse immagini e stesso COLMAP di stanza (124 fotogrammi, o i 369 di `dataset_piu`), pose di SMPL stimate da
4D-Humans (HMR 2.0 + tracciamento PHALP) invece che da ROMP + ottimizzazione di NeuMan. Il resto non cambia.
1. **Installazione** (sul PC se possibile, la 4060 dovrebbe bastare per la sola stima; altrimenti la T4): ambiente conda
   nuovo (Python 3.10, PyTorch 2.x), repository 4D-Humans con PHALP, detectron2, pyrender (rendering senza schermo:
   `PYOPENGL_PLATFORM=egl`), modelli scaricati (alcuni GB) e `SMPL_NEUTRAL.pkl` dove li cerca. Stima: 0,5–1 giorno.
2. **Stima delle pose** sui fotogrammi raddrizzati (`data/neuman/dataset/stanza/images`): per ogni fotogramma SMPL
   (`global_orient`, `body_pose`, `betas`) e traslazione nel sistema della telecamera con la focale fittizia di
   HMR 2.0; tenere solo la persona tracciata (un solo id). Stima: ~30 min di calcolo.
3. **Conversione verso `4d_humans/smpl_optimized_aligned_scale.npz`** (lo script di Apple non è pubblico):
   a. focale: riportare la traslazione dalla focale fittizia a quella vera di COLMAP (`sparse/cameras.txt`);
   b. dal sistema della telecamera al mondo con la posa COLMAP del fotogramma (`images.txt`);
   c. scala come in `progetto/neuman/export_alignment.py`: raggio dal centro della telecamera alle articolazioni, il
      punto più basso sul piano del pavimento (piano orizzontale più basso, `trova_pavimento`); poi mediana per
      fotogramma ed esclusione dei fotogrammi fuori dal ±8% (`esclusi_scala.py`);
   d. `transl = t + s (R - I) J0` e `global_orient` composto come in `neuman_a_hugs.py`; maschere come oggi.
   Controlli: piedi sul pavimento (foglio come `foglio_piedi.png`), vertici dentro le maschere, confronto con le pose
   di NeuMan sugli stessi fotogrammi. Stima: 1–1,5 giorni.
4. **Addestramento di HUGS sulla T4** con `progetto/vm/addestra_hugs.sh` (15.000 passi, ~2,5 h, ~1,5 $) e confronto con
   il modello 2 con `progetto/vm/piu/video_confronto_piu.py` e `controlli/canonico_video.py`. Stima: mezza giornata.
Totale: 2,5–3,5 giorni di lavoro e ~3–5 $ di VM. Su `lab` 4D-Humans non aveva dato una persona migliore (vedi
2026-11-16): provarlo solo se la persona nell'animazione finale si vede troppo male.
