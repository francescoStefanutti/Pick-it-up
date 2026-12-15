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
- File toccati: `~/.gitconfig` (`credential.helper` = gestore delle credenziali di Git per Windows), `CONTESTO.md`.
- Problemi e soluzioni: nessuno; login dal browser una volta sola. Privato e non fork, perché il fork di un repository pubblico è per forza pubblico.
- Prossimo passo: invitare la compagna di gruppo come collaboratrice; lei clona con `git clone --recursive`.

## 2026-11-11 · README e nuova struttura
- Cosa: nuovo `README.md` in inglese (quello di HUGS ora è `README_HUGS.md`); `progetto/` diventa un pacchetto con una sottocartella per fase.
- Perché: un README che spieghi il progetto; con due persone che aggiungono codice serve una cartella per parte e funzioni condivise importabili.
- File toccati: spostati `scripts/export_*.py` → `progetto/esportazione/`, `render_gsplat.py` → `progetto/comune/`, `prepara_pacchetto.py` e `LEGGIMI_pacchetto.md` → `progetto/dati/`; nuovi `__init__.py`, `README.md`; `CONTESTO.md`.
- Problemi e soluzioni: `progetto` è sia ramo sia cartella → nei comandi git serve `--`. Si lancia tutto con `python -m` dalla cartella principale.
- Verifiche: esportazione caricata nell'ambiente `hugs`; rendering ancora a 59,96 dB; pacchetto rigenerato con il LEGGIMI aggiornato.
- Prossimo passo: invitare la compagna di gruppo e mandarle lo zip; poi selezione 3D.

## 2026-11-13 · CONTESTO.md con la divisione del lavoro
- Cosa: aggiunte a `CONTESTO.md` le sezioni "Divisione del lavoro e branch" e "Lavoro di Ludovica"; "Compito attuale" ora rimanda a `progetto/localizzazione/COMPITO.md`; corrette le parti superate (branch per argomento con PR, commenti del codice in inglese, opzioni `--frames`/`--step`, Dockerfile di NeuMan, Mac di Ludovica).
- Perché: con due persone su branch diversi il contesto comune deve dire chi fa cosa e qual è il contratto tra la selezione e il resto.
- File toccati: `CONTESTO.md`, `NOTE.md`; aggiunto `progetto/localizzazione/COMPITO.md`.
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
- File toccati: `CONTESTO.md` (struttura, scala, compito attuale), `README.md` (struttura); tolto `progetto/avatar/`; aggiunto `progetto/trasporto/COMPITO_IK.md`.
- Risultati: lo scheletro è `trainer.human_gs.smpl` (SMPL neutro). `forward` non restituisce le articolazioni: si ottengono chiamando `smpl(...)`, `joints[0, :24]` (le altre 21 sono viso, piedi, polpastrelli). Ordine: SMPL in metri (`global_orient` ruota attorno al bacino) → × `smpl_scale` → + `transl`; le gaussiane seguono le stesse trasformazioni. `body_pose` = asse-angolo, 69 = 23 × 3, articolazione j in [3(j−1), 3j); il gradiente passa (serve `requires_grad` e niente `no_grad`).
- Problemi e soluzioni: `smpl_scale` cambia per fotogramma (8,23–9,44): 1 unità ≈ 11,9 cm nel fotogramma 0.
- Prossimo passo: gradino 1, `progetto/trasporto/articolazioni.py`.

## 2026-11-14 · IK, gradino 1: articolazioni di un fotogramma
- Cosa: `progetto/trasporto/articolazioni.py` (ambiente `hugs`, lineare): legge i parametri SMPL del fotogramma da `4d_humans/smpl_optimized_aligned_scale.npz` (gli stessi di HUGS), calcola le 24 articolazioni con lo SMPL di HUGS, poi × `smpl_scale` + `transl`; salva `export/lab_smpl_f000.npz` (articolazioni + parametri) e un'immagine con lo scheletro sulla foto.
- Perché: l'IK ha bisogno delle articolazioni nelle coordinate della scena; HUGS non le restituisce.
- File toccati: `progetto/trasporto/articolazioni.py` (nuovo).
- Problemi e soluzioni: niente modello di HUGS (si carica in pochi secondi); la telecamera si calcola nello script perché nell'ambiente `hugs` non c'è gsplat. `SEQ` e `FRAME` costanti, scala dal fotogramma: vale anche per il nostro video, se c'è `4d_humans/` (vedi il problema del preprocessing).
- Risultati: fotogramma 0, 1 unità = 11,9 cm; braccio destro (14, 17, 19, 21, 23) con una gaussiana della persona a ≤ 1 cm e centro delle gaussiane vicine a 1–4 cm; scheletro allineato alla persona nella foto. Il test con le distanze prova scala e traslazione, non la posizione anatomica esatta: il controllo con i pesi di skinning va al gradino 2.
- Prossimo passo: gradino 2, `ik.py`.

## 2026-11-14 · IK, gradino 2a: braccio e tronco verso il punto di presa
- Cosa: `progetto/trasporto/ik.py` (ambiente `hugs`, solo lo scheletro): Adam sulle rotazioni di clavicola, spalla, gomito e polso destri [14, 17, 19, 21] e della spina [3, 6, 9] (costante `JOINTS`); perdita = distanza mano–punto di presa in metri² + λ·|θ − θ₀|² (λ braccio 1e-3, spina 1e-2). Se il bersaglio è oltre il 90% del braccio in orizzontale, sposta l'avatar con `transl`. Salva `export/lab_ik_f056.npz` e un'immagine (foto + vista di lato). Fotogramma di partenza 56: `FRAME = 56` in `articolazioni.py`, `FOTO = 56` in `localizza.py`.
- Perché: portare la mano dell'avatar sull'oggetto.
- File toccati: `progetto/trasporto/ik.py` (nuovo); costanti in `progetto/trasporto/articolazioni.py` e `progetto/localizzazione/localizza.py`.
- Risultati su `lab`: bersaglio 103 cm sotto la spalla e 32 cm in orizzontale (nessuno spostamento); mano a 4,3 cm dal bersaglio; spina 59° + 27° + 19°; gomito quasi dritto ma non piegato al contrario (componente y 0,75 → 0,03).
- Problemi e soluzioni: nel fotogramma 0 l'oggetto stava alla sinistra della persona e le braccia erano incrociate → fotogramma 56 (oggetto a destra, braccio disteso). Distanza in metri (÷ `smpl_scale`) perché i pesi valgano per qualsiasi scena. **Su `lab` la posa è forzata**: la cassa è sul pavimento e, senza anche e ginocchia, l'avatar arriva giù solo piegando la spina. **`LAMBDA_SPINE` andrà tarato sul nostro video**, con l'oggetto sul tavolo.
- Prossimo passo: parte 2b, gaussiane della persona nella nuova posa con `_human` e rendering con gsplat.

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

## 2026-11-15 · Script in italiano e regola sulla lingua
- Cosa: `articolazioni.py` e `ik.py` tradotti in italiano (docstring, commenti, variabili, stampe), `np.savez` di `ik.py` spostato subito dopo il calcolo di `J1`; `localizza.py` con commenti più estesi e la variabile `centro_persona`. In `CONTESTO.md` la regola nuova: script in italiano, nomi dei campi dei `.npz` in inglese.
- Perché: poter spiegare ogni riga all'esame.
- File toccati: `progetto/trasporto/articolazioni.py`, `progetto/trasporto/ik.py`, `progetto/localizzazione/localizza.py`, `CONTESTO.md`.
- Problemi e soluzioni: la modifica a `localizza.py` era stata fatta nella worktree `~/ml-hugs-conversione` (branch `conversione`, dove `FOTO = 0`): portata su `trasporto` tenendo `FOTO = 56`. Rilanciati i tre script: `lab_smpl_f056.npz`, `lab_localizzazione.npz` e `lab_ik_f056.npz` identici ai precedenti (differenza 0 in ogni campo); mano ancora a 4,3 cm dal bersaglio.
- Da decidere: i campi salvati da `localizza.py` (`centro`, `punto_presa`, `normale_tavolo`, …) sono in italiano, contro la regola nuova; rinominarli vuol dire cambiare anche la lettura in `ik.py`.
- Prossimo passo: gradino 2b, gaussiane nella posa dell'IK e rendering.

## 2026-11-15 · Campi in italiano nei .npz dell'IK
- Cosa: regola sulla lingua aggiornata in `CONTESTO.md` (script interamente in italiano, anche i campi dei `.npz` che scriviamo e leggiamo solo noi; in inglese restano i campi letti da HUGS o dagli script comuni: `4d_humans/`, `human_*`, `scene_*`, `cam_*`). In `articolazioni.py` e `ik.py` i campi salvati diventano `articolazioni`, `orientamento`, `posa`, `forma`, `spostamento`, `scala`, `fotogramma`, `bersaglio`, `spostamento_avatar`; in `ik.py` la variabile `avvicinamento` diventa `spostamento_avatar`. I campi di `localizza.py` restano in italiano come sono.
- Perché: un'unica lingua nei nostri script e nei file che si passano.
- File toccati: `CONTESTO.md`, `progetto/trasporto/articolazioni.py`, `progetto/trasporto/ik.py`. Nella worktree `conversione` ripristinati con `git restore` `localizza.py` e `__init__.py`.
- Problemi e soluzioni: nessuno. Rilanciati i due script: `lab_smpl_f056.npz` e `lab_ik_f056.npz` hanno gli stessi valori di prima (differenza 0 campo per campo); mano a 4,3 cm.
- Prossimo passo: gradino 2b (`presa.py`, `disegna_presa.py`).

## 2026-11-15 · IK, gradino 2b: gaussiane nella posa di presa
- Cosa: `progetto/trasporto/presa.py` (ambiente `hugs`): carica HUGS come `export_gaussians.py` (checkpoint cercati in `MODELLO` o `MODELLO/ckpt/`), prende i dati del fotogramma con `_frame_data`, sostituisce posa e spostamento con quelli di `lab_ik_f056.npz` e mette in posa le gaussiane con `_human`; salva `export/lab_presa_f056.npz` con `human_*` e `cam_*`. `progetto/trasporto/disegna_presa.py` (ambiente `cv`): persona originale e in presa nella scena, con gsplat, dai fotogrammi 56 e 84; immagine `output/progetto/trasporto/presa_f056.png`.
- Perché: vedere l'avatar vero (le gaussiane di HUGS), non solo lo scheletro, arrivare sull'oggetto.
- File toccati: `progetto/trasporto/presa.py`, `progetto/trasporto/disegna_presa.py` (nuovi).
- Risultati: parametri del fotogramma di HUGS identici a quelli di `articolazioni.py` (differenza 0); 13.670 gaussiane cucite a mano e polso destri, il loro centro a 3,2 cm dal punto di presa e a 1,9 cm dalla mano dello scheletro (la più vicina a 0,2 cm). Nell'immagine l'avatar si china e tocca la cassa da entrambe le telecamere, senza deformazioni evidenti.
- Problemi e soluzioni: nessuno. Il fotogramma 84 è quello esportato che vede la persona del 56 dalla direzione più diversa (14°): in `lab` la telecamera ruota più che spostarsi.
- Prossimo passo: gradino 3, animazione (dalla posa iniziale a quella di presa, poi sollevamento).

## Da sistemare prima della consegna
Il prodotto finale è l'animazione: l'avatar si avvicina, prende l'oggetto e lo solleva, mentre il tavolo sotto
l'oggetto è ricostruito. Ogni script va pensato per quello. Alcuni script, o parti di script, servono solo come
verifica durante lo sviluppo: andranno tolti o trasformati nella versione definitiva (per ora non si tocca niente).
- `progetto/neuman/confronta_conversione.py`: solo confronto con i dati originali di NeuMan.
- ~~`progetto/trasporto/disegna_presa.py`~~ e ~~`progetto/trasporto/presa.py`~~: tolti il 22 novembre (sostituiti da
  `video.py` e `veste.py`; restano nella storia di git).
- `progetto/trasporto/ik.py`: la catena non lo usa più (`sequenza.py` contiene la stessa IK); utile come controllo
  veloce della posa di presa.
- Controlli dentro gli script (immagini di controllo in `articolazioni.py`, `ik.py`, `localizza.py`): da tenere finché
  sviluppiamo, poi da valutare uno per uno.

## 2026-11-16 · localizza.py: scala da smpl_scale e rumore del tavolo
- Cosa: tolto `CM_PER_UNITA = 12` scritto a mano: la scala si calcola da `smpl_scale` del fotogramma `FOTO` (`100 / scala`, come in `articolazioni.py`). `localizza.py` salva anche `cm_per_unita` e `dispersione_tavolo` (deviazione standard della distanza dal piano delle gaussiane del tavolo trovate dal RANSAC) in `export/<SEQ>_localizzazione.npz`.
- Perché: niente valori tarati su `lab`; `rimuovi.py` e gli script successivi prendono scala e rumore del piano da qui.
- File toccati: `progetto/localizzazione/localizza.py`.
- Problemi e soluzioni: committato su `trasporto` e non su `localizzazione`, perché la versione aggiornata di `localizza.py` (FOTO = 56, commenti, `centro_persona`) esiste solo su `trasporto`. Su `lab`: 1 unità = 11,8 cm (fotogramma 56), rumore del tavolo 1,51 cm; geometria invariata, `ik.py` ancora a 4,3 cm.
- Prossimo passo: `rimuovi.py` sul branch `rimozione`.

## 2026-11-16 · Rimozione dell'oggetto (rimuovi.py)
- Cosa: `progetto/rimozione/rimuovi.py` (ambiente `cv`): (a) via le gaussiane selezionate; (b) via le non selezionate dentro la scatola di `localizza.py` allargata di `MARGINE_CM` (3 cm per lato e in alto) e sopra lo strato del tavolo; (c) zona da riempire = volume della scatola allargata dallo strato del tavolo (± `N_SIGMA` = 2 volte il rumore del piano) alla cima. Salva `export/<SEQ>_scena_senza_oggetto.npz` (campi `scene_*`, la legge `render_gsplat`) ed `export/<SEQ>_zona_da_riempire.npz` (gaussiane del tavolo da sostituire, gaussiane tolte, limiti del volume, scala); immagine prima/dopo da due telecamere con il contorno della zona.
- Perché: togliere l'oggetto e preparare il riempimento con la ripresa del tavolo vuoto.
- File toccati: `progetto/rimozione/rimuovi.py` (nuovo).
- Risultati su `lab`: margine 3 cm, strato ±3,0 cm; tolte 4302 (a) + 6317 (b); 10463 gaussiane del pavimento da sostituire.
- Problemi e soluzioni: prima versione con margine in percentuale e strato relativo all'altezza dell'oggetto, tarati male per oggetti piccoli su un tavolo → margine in cm, strato dal rumore del piano, zona come volume. Dove c'era la cassa resta una macchia: gaussiane dietro la cassa, fuori dalla scatola, mai viste dalle telecamere. È un problema di riprese: sul nostro video gireremo tutto intorno al tavolo. La scatola di `lab` è spostata verso il rotolo per colpa della selezione provvisoria.
- Prossimo passo: `riempi.py`, con la ripresa del tavolo vuoto allineata.

## 2026-11-16 · Animazione, gradino 3a: sequenza delle pose (sequenza.py)
- Cosa: `progetto/trasporto/sequenza.py` (ambiente `hugs`, solo lo scheletro): posa di presa con l'IK di `ik.py` più un secondo passaggio regolarizzato verso se stesso; avvicinamento con slerp delle rotazioni e tempo addolcito (3s² − 2s³); pausa al contatto; sollevamento di `SOLLEVAMENTO_CM` lungo la normale del tavolo con IK ripetuta, regolarizzata verso la posa di presa. Durate in secondi (`FPS`, `DURATA_AVVICINAMENTO`, `PAUSA`, `DURATA_SOLLEVAMENTO`). Bersaglio = punto di presa spostato verso l'esterno di `MEZZA_MANO_CM` (2 cm) lungo −`avvicinamento`. Salva `export/<SEQ>_sequenza_fNNN.npz` (`pose`, `spostamenti`, `bersagli`, `fasi`, `contatto`, `fps`, `articolazioni`, `rotazioni_mano`, …) e la vista di lato.
- Perché: le pose dell'animazione finale (avvicinamento, presa, sollevamento); `contatto`, articolazioni e rotazioni della mano serviranno al trasporto.
- File toccati: `progetto/trasporto/sequenza.py` (nuovo).
- Risultati su `lab` (FPS = 15 per le prove, 25 nel video finale): 60 pose (30 + 8 + 22), contatto alla posa 29, mano a 0,5 cm dal bersaglio; altezza minima della mano 30,5 cm sopra il tavolo; spostamento massimo della mano tra pose consecutive 3,2 cm (avvicinamento), 0,4 cm tra pausa e sollevamento.
- Problemi e soluzioni: con la sola IK di `ik.py` (mano a 4 cm) il sollevamento partiva con uno scatto di 3 cm → secondo passaggio di IK. Il gomito destro va oltre il dritto di circa 1° (y = −0,02): accettato; se sul nostro video peggiora, si aggiunge una penalità sulla y negativa del gomito. I mezzi secondi si arrotondano al pari (7,5 → 8 pose).
- Prossimo passo: gradino 3b, `veste.py`.

## 2026-11-16 · Animazione, gradino 3b: gaussiane per ogni posa (veste.py)
- Cosa: `progetto/trasporto/veste.py` (ambiente `hugs`): carica HUGS una volta, legge una volta i dati del fotogramma con `_frame_data` e per ogni posa di `export/<SEQ>_sequenza_fNNN.npz` sostituisce posa e spostamento e chiama `_human`; salva `export/<SEQ>_sequenza_fNNN/PPP.npz` con `human_*` (solo colore base) e `cam_*`.
- Perché: è la versione definitiva di `presa.py` (una posa → tutte le pose), come da promemoria per la consegna.
- File toccati: `progetto/trasporto/veste.py` (nuovo).
- Risultati su `lab`: 60 pose in 48 s, 1,7 GB. La posa 0 è identica alla persona esportata del fotogramma 56 (differenza 0).
- Problemi e soluzioni: nessuno.
- Prossimo passo: gradino 3c, `video.py`.

## 2026-11-16 · Animazione, gradino 3c: video (video.py)
- Cosa: `progetto/trasporto/video.py` (ambiente `cv`): per ogni posa la persona di `veste.py` più la scena (`SCENA`, costante), disegnate con `render` dalla telecamera del fotogramma `VISTA`; immagini ritagliate a dimensioni pari e unite con `ffmpeg` (`libx264`, `-pix_fmt yuv420p`) in `output/progetto/trasporto/animazione_<SEQ>_fNNN_vistaNNN.mp4`.
- Perché: il prodotto finale è l'animazione.
- File toccati: `progetto/trasporto/video.py` (nuovo).
- Risultati su `lab`: 60 immagini, 4,0 s a 15 fps, 1276 × 716; l'avatar si china, tocca la cassa, solleva la mano di 20 cm; nessuno strappo visibile nelle gaussiane.
- Problemi e soluzioni: altezza 717 dispari → ritaglio di un pixel. La cassa resta ferma: manca il trasporto. Per il video finale `FPS = 25` in `sequenza.py`, poi rilanciare `sequenza.py`, `veste.py`, `video.py`.
- Prossimo passo: trasporto dell'oggetto con la mano (μ → Rμ + t, Σ → RΣRᵀ dal contatto), con `SCENA` = scena senza oggetto.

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
- File toccati: `progetto/neuman/neuman_a_hugs.py`, `hugs/datasets/neuman.py` (modifica a HUGS, in `CONTESTO.md`).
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

## 2026-11-20 · Catena su stanza: selezione provvisoria del rotolo, localizzazione, rimozione
- Cosa: per `stanza` gli script leggono `export/stanza_scena.npz` e `export/stanza_fotogrammi/`, che ora sono
  collegamenti simbolici alla scena gsplat v2 (`stanza_scena_gsplat_v2.npz`) e agli export del modello 2
  (`stanza_transl/`); gli export del modello 1 sono in `export/stanza_m1/`. `cm_per_unita` dalla mediana di
  `smpl_scale` (2,39 unità per metro, 1 unità = 41,9 cm). Nuovo `progetto/selezione_provvisoria/seleziona_rotolo.py`:
  due clic sul centro del foro (fotogrammi 30 e 120), triangolazione, piano del tavolo attorno, cilindro con le
  misure vere + 2 cm → `export/stanza_selezione.npy` (nome generico, come la selezione del voto). Nuovo
  `progetto/localizzazione/confronta_metro.py`: bordi del tavolo dalla scena e distanze del centro come col metro.
  `rimuovi.py` salva anche `export/stanza_oggetto.npz` (le gaussiane tolte, per il trasporto).
- Perché: applicare localizzazione e rimozione alla scena vera.
- File toccati: `progetto/localizzazione/localizza.py` (SEQ, FOTO = 120, mediana, `_selezione.npy`),
  `progetto/rimozione/rimuovi.py` (SEQ, VISTE = [30, 120], `_selezione.npy`, `_oggetto.npz`), i due script nuovi.
- Risultati: clic triangolati a 0,9 e 0,7 px; cima del rotolo 20,2 cm sopra il tavolo (metro 19,5); 25.935 gaussiane
  scelte. Localizzazione: 14,0 × 13,1 × 19,9 cm (metro: diametro 15, altezza 19,5), centro a 0,3 cm dall'asse dei clic,
  rumore del tavolo 0,33 cm. **Errore di posizione rispetto al metro: x 63,9 contro 67,5 cm, y 29,8 contro 32,5 cm,
  4,5 cm in tutto** (circa il 3% viene dalla scala: il tavolo dalla scena misura 126 × 64 cm). Rimozione: 25.935 + 804
  gaussiane tolte, strato del tavolo ±0,65 cm, 1.876 gaussiane del tavolo da sostituire; il rotolo sparisce, sotto
  resta la macchia della zona mai vista (da riempire con il tavolo vuoto).
- Prossimo passo: decidere l'animazione (trasporto del rotolo); riempimento con lo splat del tavolo vuoto.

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
  valutazione per la sesta correzione (corretto). Pacchetto nel bucket del progetto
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

## 2026-11-22 · Animazione su stanza (merge, IK, sequenza, trasporto) e nucleo dell'oggetto
- Cosa: merge di `trasporto` e poi di `conversione` in `rimozione` (servono le correzioni di HUGS per `stanza`).
  Animazione su `stanza`, fotogramma 120, modello `stanza_transl`: articolazioni (braccio a 0,3–0,5 cm dalle
  gaussiane), IK (mano a 1,0 cm dal punto di presa, avatar avvicinato di 20 cm), sequenza (60 pose, contatto alla 29,
  sollevamento di 20 cm), `veste.py`, e in `video.py` il trasporto del rotolo con la mano dal contatto
  (μ → R(μ − p_c) + p_k, q → q_R q, solo colore base) nella scena senza oggetto; persona con SH fino al grado 3.
- Perché: il prodotto finale è l'animazione sulla scena vera.
- File toccati: `progetto/trasporto/*.py` (costanti; `articolazioni.py`: `VICINO_CM = 12` invece di 1 unità, che era
  tarato su `lab`; `sequenza.py`: cm dalla mediana), `progetto/trasporto/video.py` (trasporto),
  `progetto/rimozione/rimuovi.py` (passo d: nucleo dell'oggetto).
- Problemi e soluzioni: con il rotolo si spostavano ~1.400 gaussiane del tavolo attorno alla base (874 dalla selezione
  provvisoria, 555 dalla parte b di `rimuovi.py`, strato del tavolo di soli ±0,65 cm). Ora `rimuovi.py` toglie come
  prima, ma in `stanza_oggetto.npz` mette solo il nucleo: dentro la scatola dell'oggetto + 1 cm e più di 1,5 cm sopra
  il tavolo (23.861 gaussiane; 2.878 tolte e non trasportate). Restano visibili, accettati per ora: il rotolo si
  inclina durante il sollevamento (segue la rotazione del polso), i piedi fantasma della scena v2, la macchia sotto il
  rotolo (da riempire).
- Prossimo passo: riempimento con lo splat del tavolo vuoto.

## 2026-11-23 · Cambio di piano: riprese separate (stanza2) e controllo dei video A e B
- Cosa: nuova sequenza `stanza2`; `stanza` resta com'è come base funzionante. Scena senza persone da `A_stanza.mp4`,
  tavolo vuoto da `B_tavolo_vuoto.mp4` (stessa sessione), persona da un video dedicato `C_persona.mp4` (da girare).
  Avatar messo nella scena da noi: SMPL è in metri, servono solo scala, pavimento, posizione e posa di partenza.
  Workflow: 1. un COLMAP con A e B insieme (stesso mondo, `allinea_tavolo.py` non serve); 2. riferimento metrico con
  gli angoli del tavolo triangolati e Umeyama verso le misure col metro (origine nell'angolo di riferimento, z in su);
  3. gsplat della scena da A e del tavolo vuoto da B; 4. selezione, `localizza.py`, `rimuovi.py`, `riempi.py`;
  5. NeuMan + HUGS su C sulla VM, solo per l'avatar; 6. script nuovo per posizionare l'avatar (stessa uscita di
  `articolazioni.py`), poi `sequenza.py`, `veste.py`, `video.py`.
- Perché: l'avatar di `stanza` non soddisfa (pose di ROMP imprecise, persona piccola o coperta dal tavolo) e nella
  scena restano residui della persona (piedi fantasma).
- Controllo dei video (in `data/riprese/`, non in `data/riprese/nuove/`; script di prova non nel repository,
  fogli in `output/progetto/riprese/anteprima_A.jpg` e `anteprima_B.jpg`):
  - tutti e due: Xiaomi 13, H.264 3840x2160 con rotazione di 90° (cioè verticali 2160x3840), 30 fps (frequenza
    leggermente variabile, media 30,003), 62 Mbit/s; A 135,1 s, 4054 fotogrammi, 1,06 GB; B 92,5 s, 2776, 0,73 GB;
  - nitidezza (varianza del laplaciano a 1080x1920, rispetto alla mediana di 0,5 s): nessun fotogramma o tratto mosso;
    la nitidezza assoluta dipende dal contenuto (muro bianco basso, primi piani alti);
  - luminosità: nessun salto tra fotogrammi consecutivi (massimo 0,9 livelli su 255), ma esposizione e bilanciamento
    del bianco automatici: luminosità media 113–209 e tinta R/B 1,02–1,24 a seconda della vista (più calda verso le
    finestre). Dalla stessa vista A e B coincidono (inizio e fine: R/B 1,12 / 1,11 / 1,11, luminosità ~125);
  - persone: nessuna persona, piede o riflesso nei fogli e negli ingrandimenti (finestre comprese); però nei primi
    piani c'è **l'ombra morbida di chi filma** sul tavolo (bordo dritto che si sposta con il telefono), chiara in A
    tra ~59 e 68 s attorno alla scatola, probabile anche nei primi piani di B (60–80 s);
  - oggetti in A: borraccia verde, flacone bianco, scatola di gessetti; **nessun rotolo**.
- Prossimo passo: piano dei punti 1–3 (sotto), misure col metro dal gruppo.
- Piano proposto per i punti 1–3 (tutto sul PC, niente VM; da approvare):
  0. `progetto/riprese/estrai_fotogrammi.py` (cv, nuovo): il fotogramma più nitido ogni 10 (3 al secondo, ~400 da A
     e ~280 da B), a 1080x1920, in `data/stanza2/immagini/A/` e `B/`. ~10 min.
  1. `progetto/colmap/congiunto.py` (nuovo, ambiente conda nuovo `colmap` con `pycolmap` da pip, per non toccare numpy
     di `cv`): estrazione SIFT, accoppiamento esaustivo, mapper, raddrizzamento in PINHOLE, modello in testo, in
     `data/stanza2/colmap/`. Una telecamera per cartella. Su CPU (22 core): ~30–90 min da misurare; se troppo lento,
     COLMAP per Windows con CUDA. Controlli: tutte le immagini registrate, un modello solo, errore < 1,5 px.
  2. `progetto/riferimento/metro.py` (cv, nuovo): clic sugli angoli del tavolo in due viste (costanti `CLIC` come in
     `seleziona_rotolo.py`), triangolazione DLT, Umeyama verso le misure in cm; il modello COLMAP si porta **in metri**
     (origine nell'angolo di riferimento, z in su), così l'avatar SMPL non ha bisogno di scala e `cm_per_unita` = 100.
     Pavimento: piano orizzontale dai punti più bassi, controllato con l'altezza del tavolo misurata. Uscite:
     `data/stanza2/colmap/metrico/` e `export/stanza2_riferimento.npz`. Controlli: scarto degli angoli in cm, lati e
     diagonali del tavolo, angolo tra la normale del tavolo e z.
  3. `progetto/scena/addestra_scena.py`: sorgente nuova `"colmap"` (modello in testo + cartella A o B, nessuna
     maschera, una vista ogni 8 per la valutazione, immagini a 720x1280). Uscite `export/stanza2_scena.npz` e
     `export/stanza2_tavolo_vuoto.npz`, ~30–40 min ciascuna. Poi `progetto/scena/esporta_camere.py` (nuovo): le
     telecamere nel formato `cam_*` di `export/<SEQ>_fotogrammi/NNNNN.npz` per gli script a valle. Con le unità in
     metri `near_plane` di `render_gsplat.py` (0,2) va abbassato. Possibile correzione di colore per immagine
     (guadagno e scarto per canale) se esposizione e bilanciamento automatici lasciano macchie.

## 2026-11-23 · stanza2: estrazione dei fotogrammi e tratti con l'ombra
- Cosa: `progetto/riprese/estrai_fotogrammi.py` (nuovo): il fotogramma più nitido ogni 10 (varianza del laplaciano),
  1080x1920, nome = indice nel video. A: 406 immagini, B: 278, in `data/stanza2/immagini/{A,B}/` (1,4 GB, 12 min su CPU).
- Decisioni del gruppo: oggetto = scatola di gessetti (selezione provvisoria a parallelepipedo, misure in arrivo);
  correzione di colore per immagine da subito; COLMAP sequenziale con il vocabolario (niente esaustivo);
  gsplat a 1080x1920 se la memoria basta, altrimenti 720x1280.
- Ombra di chi filma, guardando le immagini estratte: netta in A da 01766 a 02040 (58,9–68,0 s, primi piani della
  scatola); più sfumata nei primi piani di borraccia e flacone (A 68–80 s) e del tavolo vuoto (B 63,5–73,5 s,
  01909–02200). Le immagini con l'ombra restano nel COLMAP (aiutano la registrazione) e si escludono solo
  dall'addestramento di gsplat, dopo aver controllato con le telecamere ricostruite che la scatola resti vista da
  tutti i lati.
- Prossimo passo: ambiente `colmap` (`pycolmap-cuda12` 4.2.1) e prova di velocità su ~60 immagini.

## 2026-11-23 · stanza2: COLMAP congiunto di A e B
- Cosa: ambiente conda nuovo `colmap` (Python 3.10, `pycolmap-cuda12` 4.2.1, numpy 2.2, imageio) e
  `progetto/colmap/congiunto.py`: SIFT sulla GPU (fino a 8.192 punti, senza forma affine e domain size pooling, che
  vanno solo su CPU), una telecamera SIMPLE_RADIAL per cartella, abbinamento sequenziale (10 vicine + quadratico) con
  chiusura dei giri ogni 10 immagini (vocabolario `data/colmap/vocab_tree_faiss_flickr100K_words256K.bin`, 72 MB),
  ricostruzione incrementale, raddrizzamento in PINHOLE e modello in testo in `data/stanza2/colmap/raddrizzate/`.
- Risultato: un solo modello, **684/684 immagini** (A 406, B 278), 218.638 punti, errore medio 0,86 px (mediano per
  punto 0,61), telecamere PINHOLE 1080x1928, f 1555 (A) e 1557,5 (B). Vista dall'alto coerente
  (`output/progetto/riprese/colmap_dall_alto.png`): pareti dritte, giri di A e B attorno al tavolo.
- Tempi: estrazione 50 s, abbinamento 5,5 min, ricostruzione 52 min, raddrizzamento 1 min (totale ~1 h).
- Problemi e soluzioni: la ricostruzione incrementale è quasi sequenziale (in media ~6 thread su 22) e pesante con
  ~1.800–3.000 punti per immagine. Per il video C: 4.096 punti per immagine o la ricostruzione globale (GLOMAP,
  `pycolmap.global_mapping`), molto più veloce.
- Prossimo passo: riferimento metrico (servono le misure col metro); intanto `addestra_scena.py` con la sorgente
  `"colmap"` (lo splat si porta poi in metri con una similitudine esatta).

## 2026-11-24 · stanza2: riferimento metrico (metro.py)
- Misure col metro (fogli A4 21,0x29,7 e A3 29,7x42,0): tavolo l1 = 42 + 7,3 = 49,3 cm, l2 = 3·42 + 3 = 129,0 cm,
  altezza ≈ 42 + 32 = 74 cm (fino alla superficie). Oggetti, centro della base da AD (angolo avanti-destra visto dal
  primo fotogramma di A): scatola (21,0; 29,7), base 9,0 x 10,6 (10,6 lungo l2), alta 8,6; borraccia (21,0; 64,5),
  diametro massimo 7,0, alta 26,4; flacone (21,0; 99,3), ellisse 5,8 x 9,5 (asse lungo lungo l2), alto 22,3.
- Cosa: `progetto/riferimento/metro.py`: 4 angoli del piano cliccati in 3–5 viste di A (lette con griglie ingrandite),
  DLT, Umeyama verso le misure. Riferimento in **metri**: origine AD, x lungo l1 verso il fondo, y lungo l2 verso
  sinistra, z in su; tavolo a z = 0. Uscite: `data/stanza2/colmap/metrico/` (cameras, images, points3D in testo;
  proiezioni identiche all'originale, differenza 1e-3 px) ed `export/stanza2_riferimento.npz`.
- Risultati: 1 unità di COLMAP = 32,78 cm; scarto degli angoli 0,1–0,2 cm; lati 49,2/49,5 e 129,2/128,8 cm,
  diagonali 138,1/138,1 (attese 138,1); **rapporto l2/l1 2,614 contro 2,617 misurato** (controllo indipendente dalla
  scala). Punti sparsi: piano del tavolo a 0,54° da z e +13 mm, pavimento a −76,1 cm (misura "circa" 74); centro dei
  punti attorno agli oggetti entro ~1 cm dalle misure (scatola 20,6/29,3 contro 21,0/29,7).
- Problemi e soluzioni: `repr` con numpy 2 scrive `np.float64(...)` nei file di testo → `str(float(v))`; l'altezza
  degli oggetti dai punti sparsi non è affidabile (punti spuri sopra), tolta dai controlli. Scarto di 16,5 px di AD
  nella vista 03120 (clic poco preciso sullo spessore del piano), senza effetto sul risultato.
- Prossimo passo: `addestra_scena.py` con la sorgente `"colmap"` sul modello in metri.

## 2026-11-24 · stanza2: scene gsplat sulla VM (A e B) e nuvole
- Cosa: VM `scena-t4` (us-central1-b, n1-standard-4 + T4): in Europa e negli USA L4 e T4 esaurite per ore, VM creata
  dal ciclo `progetto/vm/stanza2/crea_vm.sh` (ogni 10 min, L4 poi T4) con `avvio.sh` come script di avvio;
  `catena_scena.sh` in tmux: dati dal bucket, ambiente cv (`installa_cv.sh` ora installa anche Miniconda e tmux),
  A e poi B, risultati nel bucket (CRC32C). Account della VM: `storage.objectAdmin` solo sul bucket.
  A: 3,54 M gaussiane, 90 min, picco 5,8 GB; PSNR 20,09 / SSIM 0,855 (24,78 / 0,888 con colore adattato).
  B: 2,23 M gaussiane, 72 min; PSNR 21,07 / 0,878 (26,49 / 0,900). Guadagno di colore per immagine 0,6–1,16
  (esposizione automatica; i valori bassi tra 47 e 50 s e verso 85 s).
- Problemi e soluzioni: (1) il pacchetto da 1,6 GB caricato a pezzi non ha MD5 nel bucket → controllo con CRC32C;
  (2) tmux lanciato dallo script di avvio viene chiuso da systemd a fine script → catena rilanciata via SSH, `avvio.sh`
  corretto con `systemd-run` (non ancora provato); (3) su richiesta la VM non si spegne da sola: sostituto di
  `shutdown` in `/usr/local/sbin` finché esiste `/home/scena/non_spegnere`.
- Nuvole di A: gaussiane di ~1 cm, spesso opache, a 10–90 cm davanti alle telecamere, soprattutto davanti alla
  lavagna (scura, lucida). Contare le viste che le inquadrano non serve (PSNR peggiora). `progetto/scena/pulisci_scena.py`:
  scavo dello spazio libero con i punti di COLMAP (cella 16 px, più vicine di 0,7 volte il punto osservato in ≥3 viste
  e ≥50% delle provate): tolte 83.568 (2,4%, 800 sul tavolo); PSNR 26,24 → 27,80 (render con near 0,2), viste
  00004 e 00012 pulite, ma alcune viste −4/−5,5 dB (dietro le nuvole non c'è niente di imparato). Dal giro di
  telecamere virtuali attorno al tavolo (1,6 m, occhi a 1,6 m da terra) restano molte nuvole: la pulizia non basta
  per viste lontane dal percorso del telefono.
- B nel volume del riempimento: pulito (11 gaussiane violano lo spazio libero); il piano bianco è "spesso" (gaussiane
  fino a 5–7 cm sopra z = 0, colore del tavolo, alla profondità della superficie).
- Prossimo passo: decidere tra video da viste vicine al percorso registrato (pulite) e riaddestramento di A con
  regolarizzazione (profondità dei punti sparsi + scavo durante l'addestramento).

## 2026-11-24 · stanza2: COLMAP denso e riaddestramento di A contro le nuvole (A_denso)
- Cosa: sulla VM `scena-t4` (tenuta sempre accesa su richiesta): `progetto/colmap/denso.py` (patch match di pycolmap
  sulla GPU, immagini di A ridotte a 560x1000, 10 vicine scelte tra le sole immagini di A per punti in comune;
  fotometrica su 406 in 49 min, geometrica filtrata su 102 in 13 min); `addestra_scena.py` con `VARIANTE=_denso`:
  punti iniziali anche dalle profondità dense, perdita sulla disparità dei punti COLMAP osservati (peso 0,1), scavo
  dello spazio libero ogni 1.000 passi su 40 viste (`gsplat.strategy.ops.remove`); `MAX_GAUSSIANE` facoltativo.
  Catene: `progetto/vm/stanza2/catena_densa.sh`, `catena_addestra_denso.sh`, `riprendi_denso.sh`,
  `catena_confronto.sh`; confronto con `progetto/scena/confronta_scene.py`.
- Risultati (47 viste tenute da parte, render con near 0,2; colore adattato): A 26,24 / SSIM 0,900; A pulita
  (pulisci_scena.py) 27,80 / 0,913; **A_denso 31,97 / 0,941**, vista peggiore 25,6 (prima 12,9). Viste 00004 e
  00012: 36,2 e 35,4. Giro di telecamere virtuali attorno al tavolo: A_denso pulita da tutte le 8 direzioni (piccoli
  resti ai bordi verso le finestre), mentre A e A pulita avevano grandi nuvole. 6,6 M gaussiane, 1,56 GB.
- Problemi e soluzioni: pycolmap sulla VM voleva libSM e libICE (apt); con i punti densi le gaussiane crescevano di
  ~0,5 M ogni 1.000 passi → ripresa dal passo 10.000 con tetto a 7 M, poi memoria esaurita al passo 12.000 (divisione
  delle gaussiane con memoria frammentata) → ripresa dal 10.000 con tetto 6,5 M e `expandable_segments`: 9,8 GB stabili.
- Prossimo passo: scaricare A_denso sul PC (1,56 GB) e usarlo al posto di A pulita; decidere se rifare B allo stesso modo.

## 2026-11-24 · stanza2: catena della persona (video C) sulla VM
- Cosa: `progetto/vm/persona/catena_persona.sh` in tmux sulla VM `scena-t4` (disco portato a 200 GB): codice, Docker
  con la GPU, immagine `neuman` (nostro Dockerfile) e ambiente `hugs` in parallelo, SMPL e ChaCha dal bucket
  (`persona/`); aspetta `persona/C_persona.mp4` nel bucket; fotogrammi 720x1280, il più nitido ogni 15 (2 al secondo)
  o di più per restare sotto 300 (`progetto/persona/estrai_fotogrammi.py`); NeuMan passi 1-4 e 5-10 senza il 7 con le
  nostre correzioni applicate nel container (`correzioni.sh`: `export_alignment.py`, 10 componenti di forma);
  `neuman_a_hugs.py` (ora `SEQ` da ambiente); `progetto/persona/controlla_scala.py` (altezza SMPL contro 177 cm,
  scala di NeuMan); HUGS solo persona (`hugs_human.yaml`, 15.000 passi, spostamento ottimizzato, checkpoint ogni
  2.500, tetto 524.288 poi 262.144, `max_split_size_mb:128`); cartella `output/modello_persona` e
  `persona/risultati_persona.tar` nel bucket.
- Perché: avatar da un video dedicato, ripreso da vicino (cambio di piano del 23 novembre).
- Regole: la VM non si spegne mai da sola (decisione del gruppo); ogni passo riprova da solo e la catena va avanti
  anche se un passo fallisce (elenco in `~/log_persona/falliti.txt`); HUGS riuscito se c'è il checkpoint finale.
- File toccati: HUGS `hugs/datasets/neuman.py` (rami `persona`) e `hugs/trainer/gs_trainer.py` (salva anche le pose
  per fotogramma, `pose_NNNNNN.pth`), annotati in `CONTESTO.md` (correzioni 7 e 8).
- Prossimo passo: caricare il video C nel bucket; controllare scala, render di validazione e pose.

## 2026-11-25 · Persona: scala unica e controllo delle sagome
- Cosa: HUGS fermato al passo 7.000 (PSNR 6,4). La scala di NeuMan crollava a 0,004–0,1 nei fotogrammi 23–67 e 155–190:
  `export_alignment.py` aveva preso come pavimento un piano di 439 punti **sopra** le telecamere (l'unico "orizzontale"
  tra gli 8 estratti; il pavimento vero non è ricostruito come piano). `neuman_a_hugs.py` ora usa una scala unica
  (`SCALA_UNICA`, attiva tranne che per stanza): bacino triangolato dai raggi di tutte le telecamere, scala = distanza
  nella scena / distanza di ROMP in metri, mediana **2,084** (5–95%: 1,92–2,25); ogni allineamento riscalato attorno al
  centro della telecamera (proiezione invariata). Coerente con la stanza: telecamera a 1,47 m da terra, soffitto a 2,7 m.
  Il "gruppo buono" di NeuMan (mediana 1,65) dipendeva dallo stesso piano sbagliato: non usato.
- Controllo: `progetto/persona/controlla_sagome.py`: IoU sagoma SMPL–maschera mediana 0,785, minimo 0,64 → nessun
  fotogramma sotto 0,6; lati: fronte 89, fianco sinistro 57, destro 54, spalle 51 (la telecamera fa due giri).
- HUGS: `validate` calcola anche il PSNR dentro la maschera (correzione 9 in `CONTESTO.md`).
- Problemi e soluzioni: `cv2.fillPoly` con tutti i triangoli insieme lascia buchi (pari-dispari): un triangolo alla volta.
- Prossimo passo: rilanciare HUGS con la nuova conversione.

## 2026-11-25 · Persona: HUGS fermato, controlli sull'avatar, prova con 4D-Humans
- Cosa: HUGS rilanciato con la scala unica e fermato al passo 12.500 (stato in `persona/hugs_persona_12500.tar` nel
  bucket: checkpoint con ottimizzatore, `pose_012500.pth`, config, val, log). `progetto/persona/controlla_addestramento.py`:
  PSNR dentro la maschera sui fotogrammi di addestramento con pose di HUGS, di NeuMan e ottimizzate sul fotogramma
  (avatar fermo). Persona al passo 10.000: 16,1 / 14,95 / 16,9 dB (colore adattato 17,4); modello 2 di stanza:
  — / 14,9 / 17,1 (17,5). Stessi valori: il limite non e' questa sequenza. Avatar ~8% piu' scuro (0,5 dB).
- Difetto di HUGS trovato: oltre `max_n_gaussians` non densifica piu' e quindi non azzera `max_radii2D`; la potatura
  "piu' grandi di 20 px" usa allora i raggi accumulati e toglie quasi tutto (527.600 → 19.000 gaussiane al passo
  12.000, persona vicina alla telecamera). Da correggere prima del prossimo addestramento.
- 4D-Humans (HMR 2.0) sulla VM: ambiente `4dh` (`progetto/vm/persona/installa_4dhumans.sh`: chumpy con
  `--no-build-isolation`, `numpy<2`, apt `libegl1`, `omegaconf`; pesi 2,7 GB in `~/.cache/4DHumans`).
  `progetto/persona/hmr2_pose.py` (riquadro dalle maschere, spostamento ai minimi quadrati sulle articolazioni con la
  focale di COLMAP: la conversione di 4D-Humans presuppone una focale enorme) e `hmr2_a_hugs.py` (mondo di COLMAP,
  scala unica 2,273). `controlla_sagome.py` confronta due serie di pose (VECCHIO, CARTELLA_4D, NOME).
- Risultato: IoU sagoma HMR 2.0 mediana 0,751 contro 0,785 di ROMP + passo 10 di NeuMan; HMR 2.0 meglio solo in
  82 fotogrammi su 251; di fianco il corpo e' ruotato/sporge dietro la schiena anche nella sua telecamera.
- Prossimo passo: decidere (raffinare le pose sulle sagome, oppure tenere ROMP + NeuMan e correggere la potatura).

## 2026-11-25 · Persona: avatar degli autori, curva dei checkpoint, correzione 10; stanza2: avatar nella scena e borraccia
- Confronto (PSNR nella maschera, fotogrammi di addestramento, posa ottimizzata sul fotogramma): bike 21,0 e citron
  21,2 (modelli degli autori) contro persona 16,9; anche i loro avatar ~7% piu' scuri. Persone 3-4 volte piu' piccole
  nell'immagine (250-400 px contro ~1150), quindi confronto non equo. Curva della persona (ottimizzata): 2.500 16,36;
  5.000 16,43; 7.500 16,47; 10.000 16,92. Deciso: si usa il passo 10.000 (`output/pretrained_models/persona_10000/`,
  checkpoint, `pose_010000.pth`, config).
- Correzione 10 di HUGS (`hugs/models/hugs_trimlp.py`, `densify_and_prune`): sopra `max_n_gaussians` azzera
  `xyz_gradient_accum`, `denom`, `max_radii2D` come fa `densification_postfix` sotto il limite. Prova di memoria
  (`progetto/persona/prova_memoria.py`, avatar portato subito a 524.288 gaussiane): triplane 512 su T4 8,5 GB
  allocati, 9,5 riservati. Riaddestramento con triplane 512 in attesa di via.
- stanza2: `progetto/trasporto/posiziona.py` (avatar in piedi dietro il tavolo, posa del fotogramma 10 di C, scala 1
  perche' la scena e' in metri, bacino a 30 cm dal bordo, piedi a -0,74 m; stessi campi di articolazioni.py in
  `export/stanza2_smpl_f000.npz`); dal lato delle telecamere l'avatar copriva il tavolo, dietro c'e' 1,25 m fino alla
  lavagna. `progetto/comune/colmap_metrico.py` (telecamere in metri, senza scipy). Oggetto: borraccia.
  `progetto/localizzazione/selezione_metro.py` (selezione provvisoria: cilindro dalle misure col metro + 3 cm, su
  `A_denso`); `localizza.py` con `SEQ=stanza2`: centro a 1,3 cm dal metro, 5,7 x 5,7 x 27,5 cm (misurata 7 x 26,4),
  tavolo a 1,9 gradi e -1 cm. Non e' una verifica indipendente: la selezione parte dal metro.
- Problemi e soluzioni: lo script di bike/citron aspettava la sessione tmux `controlli`, ma tmux confronta per
  prefisso e trovava `controlli2` (se stesso): fermo un'ora; usare `-t =nome`. Nell'ambiente cv mancano cv2 e scipy.
- Rimozione e riempimento su stanza2 (`SEQ=stanza2` in `rimuovi.py` e `riempi.py`, telecamere con
  `colmap_metrico.camera_gsplat`; tavolo vuoto = splat di B, stesso mondo, niente `allinea_tavolo.py`): tolte 62.867
  gaussiane, oggetto da trasportare 52.164; riempimento con 91 gaussiane di B al posto di 1.124 della macchia, B
  spostato di -5,6 mm, guadagno di colore 0,97. Resta un'ombra leggera grigia nella zona (vista A/00000).
  `riempi.py` su A_denso: 4,5 min e 7,5 GB di RAM sul PC (11 GB in tutto).
- Riaddestramento triplane 512 + correzione 10 lanciato sulla VM (`progetto/vm/persona/catena_512.sh`, tmux `p512`).
- `sequenza.py` con `SEQ=stanza2` (SEQ e FOTOGRAMMA da variabili d'ambiente; `ik.py` non serve alla catena): 60
  pose, mano sul bersaglio (0,0 cm al contatto, max 0,3 cm nel sollevamento), avatar non spostato (si china). Difetto:
  nell'avvicinamento la mano striscia sul piano (1-5 cm sopra il tavolo per ~25 cm).
- `veste.py` con `SEQ=stanza2`: solo il modello della persona (`HUGS_TRIMLP` costruito come in GaussianTrainer, pesi
  di `persona_10000`), niente dataset ne' telecamera nei file; 60 pose in ~1 min sulla 4060 (1,3 GB).
  `video.py` con `SEQ=stanza2`: scena riempita, telecamera `A/00000.png` da COLMAP in metri →
  `output/progetto/trasporto/animazione_stanza2_f000_vistaA_00000.mp4`. **Prima animazione completa di stanza2.**
  Difetti visibili: avatar sfocato e piu' scuro; la borraccia si inclina molto nel sollevamento (segue la rotazione
  del polso, come il rotolo in stanza); ombra residua sotto la borraccia; mano che striscia sul tavolo.
- `video.py`: fino al sollevamento (posa 38) scena originale con l'oggetto al suo posto, poi scena riempita + oggetto
  trasportato (le gaussiane "spesse" di B coprivano la base della borraccia). Al cambio la borraccia perde l'etichetta
  e sbiadisce: `video.py` azzera i coefficienti SH 1-3 dell'oggetto, ma in A_denso pesano piu' del colore base
  (|sh1-3| medio 0,34 contro 0,15). Sotto resta una macchia scura dove stava la base.
- Corretto: `progetto/comune/armoniche.py`, rotazione dei coefficienti SH fino al grado 3 con una matrice 16x16 ai
  minimi quadrati (Y(D) M = Y(D R) su 256 direzioni; basi uguali a gsplat entro 7e-7, errore della rotazione 6e-15);
  `video.py` ruota le SH dell'oggetto invece di azzerarle. `riempi.py`: da B solo fino a 10 cm sopra il piano
  (`ALTEZZA_B_CM`; in stanza2 20 gaussiane di nuvole tra 21 e 30 cm dentro il volume della borraccia) e gaussiane
  appiattite nello strato del piano (Sigma' = P Sigma P + s^2 n n^T, centro entro +/- spessore): 72 gaussiane di B.
  Risultato: borraccia trasportata con etichetta e colore, nessun salto al cambio di scena, macchia sparita.
- Errore e rimedio: un import di prova di `riempi.py` senza SEQ ha riscritto `export/stanza_scena_riempita.npz`;
  ripristinato rilanciando la versione senza appiattimento (stesse 1.776.280 gaussiane).
- Borraccia che "si storceva" nel sollevamento: trasporto verificato esatto (telecamera solidale: differenza 6e-5;
  senza ruotare quaternioni 0,51, senza SH 0,62). Causa: il polso ruotava di 33 gradi (anche in stanza, ma il rotolo
  basso e la scena sfocata lo nascondevano) e la borraccia si vedeva da angoli mai ripresi. `sequenza.py`: nel
  sollevamento l'IK tiene ferma la mano (LAMBDA_MANO 0,1 ||R_mano - R_contatto||^2): rotazione massima 0,2 gradi,
  mano entro 0,5 cm dal bersaglio; borraccia dritta e integra nel video.
- B con il metodo denso in coda al 512 sulla VM: `progetto/vm/stanza2/catena_B_denso.sh` (tmux `b_denso`; aspetta
  `stato_512.txt`, poi `denso.py` e `addestra_scena.py` con `CARTELLA=B VARIANTE=_denso`, tetto 4 M gaussiane,
  `expandable_segments`); stima ~2,5 h, ~1,4 $. Uscita `stanza2/risultati_B_denso.tar` nel bucket.
  Deciso: con B denso il riempimento torna come in origine, senza l'appiattimento e senza il taglio a 10 cm
  (correzioni ad hoc per il B vecchio), da togliere da `riempi.py`.
- Prossimo passo: decidere tra borraccia che resta dritta (solo traslazione, o polso fermo nell'IK), via di passaggio,
  ombra (margine di rimuovi.py); poi l'avatar 512 se migliore.

## 2026-11-25 · stanza2: avatar degli autori (citron) al posto del nostro
- Cosa: `posiziona.py` prende la forma del corpo dal modello scelto (`MODELLO`: dal file delle pose per i nostri
  addestramenti, dal dataset `4d_humans/` per quelli degli autori), la posa resta il fotogramma 10 di C. Catena
  posiziona → sequenza → veste (`MODELLO=output/pretrained_models/citron`) → video, senza addestrare niente.
  Video: `output/progetto/trasporto/animazione_stanza2_citron_vistaA_00000.mp4`; poi rigenerati i file del nostro.
- Risultato: nelle stesse condizioni (stessa scena, telecamera, posa) l'avatar di citron e' nitido (viso, occhiali,
  stampa della maglietta leggibili), il nostro ha viso impastato e stampa sfocata. Il limite non e' HUGS ne' la
  distanza della telecamera: e' il nostro addestramento su C (pose, primi piani, dati).
- Prossimo passo: capire cosa distingue C da citron (qualita' delle pose: IoU delle sagome SMPL sui due dataset;
  dimensione della persona; numero di fotogrammi), prima di altri riaddestramenti.

## 2026-11-25 · Persona: riaddestramento con triplane 512 e correzione 10
- Cosa: `catena_512.sh` sulla VM, stesse impostazioni del primo addestramento + `human.triplane_res=512` + correzione
  10; 15.000 passi in 1 h 55 min. Pacchetto nel bucket: `persona/hugs_persona_512.tar`.
- Risultato: correzione 10 riuscita (553.019 gaussiane alla fine, prima 19.000 al passo 12.000). PSNR nella maschera
  (fotogrammi di addestramento, posa ottimizzata): 10.000 16,90 / 512 16,91; con colore adattato 17,43 / 17,41.
  A occhio il 512 ha contorni e stampa un po' piu' definiti, viso ancora impastato. Confronto:
  `output/progetto/persona/confronto_512/confronto_10000_512.jpg`.
- Problemi e soluzioni: `confronta_avatar.py` usa imageio, che nell'ambiente hugs della VM non c'e': immagine
  composta sul PC (ambiente cv).
- Prossimo passo: insieme al confronto con citron, il limite e' nei dati/pose di C, non nella risoluzione.
- Deciso: per ora l'avatar di stanza2 e' citron (degli autori), finche' non ne abbiamo uno nostro migliore;
  predefinito in `posiziona.py` e `veste.py` (`MODELLO`). I file in `export/stanza2_*` sono ancora quelli del nostro
  avatar 10.000: si rigenerano al prossimo giro della catena.

## 2026-11-25 · B denso e riempimento senza correzioni
- Cosa: B (tavolo vuoto) riaddestrato sulla VM con il metodo di A_denso (`catena_B_denso.sh`): 3.997.199 gaussiane,
  PSNR 22,9 / SSIM 0,915 (29,8 / 0,930 con il colore adattato). `riempi.py` riportato al riempimento senza correzioni:
  via l'appiattimento nello strato del piano e il taglio `ALTEZZA_B_CM`, da B si prende tutto il volume della zona;
  `TAVOLO_VUOTO` di stanza2 = `export/stanza2_scena_gsplat_B_denso.npz`.
- Perché: le due correzioni servivano solo per i difetti del B vecchio (piano spesso, nuvole a 21-30 cm).
- File toccati: `progetto/riempimento/riempi.py`, NOTE.md.
- Problemi e soluzioni: al passo 20.000 disco della VM pieno (194 GB, checkpoint da ~3-5 GB l'uno): cancellati i
  checkpoint intermedi di A, A_denso, B e il 20.000 troncato, ripreso dal 15.000 (`~/riprendi_B_denso.sh` sulla VM =
  catena senza attesa e senza COLMAP denso). Log in `output/progetto/scena/log_B_denso/`.
- Prossimo passo: rilanciare `SEQ=stanza2 riempi.py` (non ancora fatto) e controllare la base della borraccia.

## 2026-11-26 · Documento di stato per Ludovica
- Cosa: `progetto/STATO.md`, per Ludovica: regole del gruppo, come prendere il codice (branch
  `rimozione`), catena di stanza2 passo per passo, risultati, contratto della selezione (`export/stanza2_selezione.npy`
  sulle gaussiane di A_denso), dati da passarle a parte, cose che restano. Rimando in cima a `CONTESTO.md`.
- Perché: Ludovica riprende a lavorare sulla selezione 3D di stanza2.
- File toccati: `progetto/STATO.md`, `CONTESTO.md`, NOTE.md.
- Prossimo passo: passarle i dati (immagini di A, telecamere in metri, A_denso) e decidere come darle le profondità
  (gsplat non gira sul Mac).

## 2026-11-26 · Pacchetto di dati per la selezione su stanza2
- Cosa: `progetto/dati/pacchetto_stanza2.py` → `export/pacchetto_stanza2.zip` (2,07 GB): scena A_denso con solo
  colore base, 406 immagini di A, telecamere in metri (testo di COLMAP), profondità e alpha della scena per ogni vista
  (gsplat, 7 minuti sulla 4060), misure col metro, selezione provvisoria; `LEGGIMI_stanza2.md` con le convenzioni.
- Perché: Ludovica fa la selezione 3D sul Mac, dove gsplat non gira.
- Controllo: la selezione provvisoria proiettata su A/00000 cade sulla borraccia; con la profondità restano visibili
  45.318 gaussiane su 62.661 (il lato davanti).
- File toccati: `progetto/dati/pacchetto_stanza2.py`, `progetto/dati/LEGGIMI_stanza2.md`, `progetto/STATO.md`, NOTE.md.
- Prossimo passo: passarle lo zip (Drive); il voto pesato va provato qui o sulla VM.

## 2026-12-01 · Pulizia del codice: solo stanza2
- Cosa: branch `pulizia` (da `rimozione`, etichetta `prima-pulizia` sullo stato di prima). Tolti `selezione_scatola.py`,
  `confronta_metro.py`, `selezione_provvisoria/`, `allinea_tavolo.py`, `articolazioni.py`, `ik.py` (lo fa gia'
  `sequenza.py`), `prepara_pacchetto.py` e il suo LEGGIMI; in localizza, rimuovi, riempi, sequenza, veste, video
  via `SEQ` dall'ambiente e rami `METRICO`; `addestra_scena.py` solo con la sorgente COLMAP (stesse variabili per la VM).
- Perché: un solo percorso, piu' facile da leggere e spiegare all'esame.
- Controllo: catena rilanciata da localizza a video; localizzazione, oggetto, zona, scena senza oggetto e sequenza
  identiche bit per bit a prima. `riempi.py` rilanciato con B denso (senza correzioni): macchia coperta, 152 gaussiane
  aggiunte, tavolo spostato di -3,5 mm. `addestra_scena.py` solo compilato, non riaddestrato.
- Non toccati: `persona/`, `neuman/`, `esportazione/` (avatar dal video C), `progetto/vm/`, il codice di HUGS, i
  commenti di Francesco (salvati prima in un commit a parte).
- Prossimo passo: selezione di Ludovica, valutazione, PR di `pulizia` verso `progetto`.

## 2026-12-02 · Pulizia: comune/ ed esportazione/
- Cosa: tolti i file `__init__.py` (tranne `selezione/`; descrizioni delle cartelle in STATO.md); `render_gsplat.py`
  in italiano e solo con gaussians_from_npz, covariances, render, camera_from_npz; tolto `export_gaussians.py`;
  `export_utils.py` ridotto a `_human` e `_put_gaussians`, in italiano.
- Perche': solo il codice che usa la catena di stanza2.
- Controllo: render identico bit per bit al vecchio (grado 0 e 3); pose di veste.py identiche bit per bit.
- Problemi: alcuni vecchi script in `progetto/vm/` (addestra_hugs.sh, piu/, controlli/) usano le funzioni tolte e
  non girano piu' (non modificati; recuperabili dall'etichetta `prima-pulizia`).
- Prossimo passo: le altre cartelle (localizzazione, riferimento, riprese, scena, persona).

## 2026-12-03 · Catena dal clic al video e correzioni
- Cosa: ambiente `sam2` sul PC; `maschere.py` con finestra di conferma della maschera; `clicca_e_anima.sh` lancia
  tutta la catena; `posiziona.py` mette l'avatar davanti al centro della selezione (non piu' dal metro); `video.py`
  parte da A/00000 e gira di 35° verso destra; voti adattati al pacchetto di stanza2 (`export/stanza2_selezione_*.npy`).
- Correzioni: `localizza.py` piano RANSAC con candidati entro 8 raggi (piano inclinato sotto il flacone) e presa sul
  lato destro; `rimuovi.py` `MARGINE_TAVOLO_CM = 6` (toppa di B semitrasparente); `sequenza.py` penalita' della mano
  sotto il tavolo, avvicinamento ad arco, sollevamento dalla mano al contatto con passo di Adam piu' piccolo.
- Perché: un clic deve bastare per arrivare al video; la mano bucava il tavolo di 9 cm.
- File toccati: `progetto/clicca_e_anima.sh`, `selezione/{maschere,voto,voto_visibilita,voto_pesato}.py`,
  `trasporto/{posiziona,sequenza,video}.py`, `localizzazione/localizza.py`, `rimozione/rimuovi.py`,
  `riempimento/riempi.py`, CONTESTO.md; tolti gli script vecchi di Ludovica su `counter`.
- Problemi e soluzioni: primo clic sul muro → voto vuoto e crash di posiziona: conferma della maschera e controllo
  nello script. Oltre ~40° di rotazione compare una macchia sul pavimento: arco di 35°.
- Prossimo passo: scatto della mano al contatto; valutazione dei tre voti con gli script di Ludovica.

## 2026-12-03 · Valutazione dei tre voti sulla borraccia
- Cosa: `valutazione.py` e `selezione_pesata.py` di Ludovica adattati al PC (`python -m`, `PACCHETTO`, pesi e
  selezioni in `export/`); centro e dimensioni vere lette da `export/stanza2_riferimento.npz` per nome dell'oggetto;
  stampe ripetute tolte, riepilogo dopo il ciclo. Tre voti rilanciati con le stesse maschere (`maschere/borraccia`).
- Risultati (20 viste tenute da parte, IoU punti / IoU pesato / errore del centro):
  voto 0,951 / 0,906 / 1,3 cm; visibilita' 0,954 / 0,910 / 1,3 cm; pesato 0,665 / 0,907 / 1,3 cm;
  cilindro del metro 0,869 / 0,766 / 1,2 cm. Altezza 26,4 / 26,3 / 28,0 / 28,8 cm (metro 26,4).
- Perché: i file in export/ mescolavano borraccia e scatola; serve un confronto sullo stesso oggetto.
- Problemi: la verita' e' SAM sulle viste tenute da parte, non maschere a mano; l'IoU sui punti penalizza il pesato
  (scarta gaussiane quasi trasparenti), per questo c'e' anche l'IoU pesato.
- File toccati: `progetto/selezione/valutazione.py`, `progetto/selezione/selezione_pesata.py`, NOTE.md.
- Prossimo passo: stessa valutazione su scatola e flacone; scatto della mano al contatto.

## 2026-12-03 · Scatto della mano al contatto
- Cosa: in `sequenza.py` l'avvicinamento usa il passo di Adam 0,005 (`PASSO_ADAM_FINE`, lo stesso del sollevamento)
  con 300 correzioni per posa, e anche l'ultima posa e' un'IK dalla precedente, che diventa la posa di presa.
- Perché: nelle ultime 4 pose la mano si spostava di ~1 cm ma girava di 17-35 gradi a posa (gomito fino a 27):
  Adam con 0,02 vagava tra pose equivalenti, e l'ultima posa era sostituita dalla posa di presa calcolata a parte.
- Risultato (scatola): rotazione della mano al massimo 6 gradi a posa, gomito 4; mano al contatto a 0,5 cm dal
  bersaglio (prima 1,2); mano sempre almeno 0,5 cm sopra il tavolo. sequenza.py ora impiega ~2 minuti.
- Provate e scartate: IK che parte ogni volta dallo slerp (salti fino a 18 cm), termine di continuita' (poco utile).
- File toccati: `progetto/trasporto/sequenza.py`, NOTE.md.
- Prossimo passo: controllare il video; valutazione su scatola e flacone.

## 2026-12-08 · Valutazione dei tre voti su scatola e flacone, secondo clic in maschere.py
- Cosa: tre voti + `valutazione.py` sulla scatola, senza cambiare script; uscite rinominate `export/stanza2_selezione_<voto>_<oggetto>.npy`
  (copiate anche quelle della borraccia), i file comuni rimessi alla borraccia.
- Primo tentativo, scatola (15 viste tenute da parte, IoU punti / IoU pesato / centro): voto 0,964 / 0,907 / 0,6 cm;
  visibilita' 0,963 / 0,906 / 0,6 cm; pesato 0,307 / 0,390 / 0,7 cm. Altezza 9,0 / 8,9 / 11,3 cm (metro 8,6).
- Problemi: le maschere di SAM della scatola sono vuote in 32 viste su 102 (01448-02680) anche dove la scatola si
  vede: il voto pesato somma tutto quel peso in "fuori" e scarta mezza scatola; i voti con soglia al 50% reggono.
  `data/stanza2/maschere/flacone` contiene in realta' la scatola (stessa maschera in 00000): valutazione del flacone tolta.
- File toccati: NOTE.md, `progetto/selezione/maschere.py`.
- Flacone rifatto (clic su A/00000 a u=306, v=936; maschere vuote in 15 viste, dove il flacone e' fuori campo o
  coperto): 18 viste, voto 0,876 / 0,794 / 1,9 cm; visibilita' 0,878 / 0,794 / 1,9 cm; pesato 0,627 / 0,772 / 1,9 cm;
  altezza 22,0 / 21,9 / 22,2 cm (metro 22,3). Vecchie maschere in `maschere/flacone_sbagliata`.
- Scatola con un nuovo clic: di nuovo vuote le stesse 32 viste (SAM 2 la perde, non dipende dal clic).
- Causa: la scatola esce dall'inquadratura in A/01448 e quando rientra (A/01766) SAM 2 tiny non la riprende.
  `maschere.py`: nuova variabile facoltativa `SECONDO_CLIC=<foto di A>`, secondo clic che si aggiunge al primo
  (senza, lo script e' come prima). Con `SECONDO_CLIC=02087`: vuote 17 viste, tutte con la scatola fuori campo.
- Scatola con le nuove maschere (18 viste): voto 0,960 / 0,906 / 0,7 cm; visibilita' 0,963 / 0,910 / 0,6 cm;
  pesato 0,687 / 0,900 / 0,7 cm (prima 0,307 / 0,390); altezza 9,4 / 8,9 / 10,9 cm (metro 8,6).
  Vecchie maschere in `maschere/scatola_vecchia`. File comuni `export/stanza2_selezione_*.npy` = borraccia.
- Prossimo passo: dire a Ludovica della modifica a `maschere.py`; tabella dei tre oggetti nella relazione.

## 2026-12-09 · README aggiornato e file di contesto rinominato
- Cosa: `README.md` (inglese) riscritto per stanza2: dati (video A, B, C), catena, risultati (scena, tabella dei tre
  voti sui tre oggetti), struttura di `progetto/`, tre ambienti, uso di `clicca_e_anima.sh`, cosa manca.
  Il file di contesto ora si chiama `CONTESTO.md`.
- Perché: il README era fermo a lab (export da HUGS, stato di novembre).
- File toccati: README.md, CONTESTO.md, NOTE.md, `progetto/STATO.md`, `progetto/trasporto/COMPITO_IK.md`.
- Problemi e soluzioni: i commit vecchi contengono ancora il nome vecchio del file; deciso di non riscrivere la cronologia.
- Prossimo passo: valutazione della rimozione (PSNR/SSIM/LPIPS contro B), poi aggiornare lo stato nel README.

## 2026-12-09 · Fine della pulizia
- Cosa: tolti `progetto/localizzazione/selezione_metro.py` (selezione provvisoria a cilindro, superata dal voto) e
  `progetto/trasporto/COMPITO_IK.md` (consegna dell'IK su lab, ora dentro `sequenza.py`); il pacchetto non copia piu'
  `selezione_provvisoria.npy`. Aggiornati `progetto/STATO.md` (stato al 9 dicembre, tabella dei tre voti, cosa resta),
  `progetto/dati/LEGGIMI_stanza2.md` e `CONTESTO.md` (contratto su stanza2, lavoro di Ludovica, compito attuale).
- Perché: restavano file e testi della vecchia pipeline. `selezione/__init__.py` era gia' sparito.
- Controllo: nessun file del progetto importa i due tolti (`git grep`); tutti gli script fuori da `vm/` compilano.
- File toccati: i due tolti, `progetto/dati/pacchetto_stanza2.py`, STATO.md, LEGGIMI_stanza2.md, CONTESTO.md, NOTE.md.
- Prossimo passo: valutazione della rimozione; avatar dal nuovo video C sulla VM.

## 2026-12-09 · Ultimi ritocchi e prova finale della catena
- Cosa: tolto `import math` inutile da `addestra_scena.py`; `valutazione.py` prende per default i pesi dell'oggetto
  valutato (`export/stanza2_pesi_<oggetto>.npz`, prima sempre quelli della borraccia); STATO.md: elenco giusto delle
  funzioni di `render_gsplat.py`. `camera_from_npz` resta: la usano due script di controllo in `progetto/vm/`.
- Controllo: valutazione sui tre oggetti senza `PESI=`, stessi numeri; `MASCHERE_PRONTE=1 bash progetto/clicca_e_anima.sh
  borraccia` completa senza errori (31.091 gaussiane dopo la pulizia, mano al contatto a 0,0 cm, video di 4 s).
  I file della catena in export/ ora sono della borraccia.
- File toccati: `progetto/scena/addestra_scena.py`, `progetto/selezione/valutazione.py`, `progetto/STATO.md`, NOTE.md.
- Prossimo passo: PR di `pulizia` verso `progetto`; valutazione della rimozione.

## 2026-12-09 · Pavimento con pochi punti nel video nuovo della persona
- Cosa: in `trova_pavimento` (`progetto/neuman/export_alignment.py`) soglia `min_punti` da 100 a 40 e `n_piani` da 8 a 12; catena della persona rilanciata su `persona-t4` (us-west1-a) dal passo NeuMan 5-10.
- Perché: nel video nuovo (corridoio, pavimento grigio uniforme, pareti bianche) COLMAP trova solo 4.430 punti; il pavimento c'era (piano orizzontale piu' basso, ~6,2 unita' sotto le telecamere) ma con 48 punti veniva scartato, quindi niente `alignments.npy` e tutta la catena dopo falliva.
- File toccati: `progetto/neuman/export_alignment.py`.
- Problemi e soluzioni: con la nuova soglia il pavimento e' il piano 6 (66 punti, 10° dall'orizzontale, quota 6,16).
- Problemi e soluzioni (2): la conversione del primo giro aveva lasciato `4d_humans/` vuota, quindi `neuman_a_hugs.py` ha scritto in `4d_humans_neuman/`: spostata a mano. Il passo `modello` era segnato fatto dal primo giro e la sua ricerca (ultimo percorso in ordine alfabetico) prende `persona_vecchia/`: rifatto a mano con `persona_1/2026-12-09_16-06-19` e ricaricato.
- Risultato: scala SMPL 172 cm contro 177 misurati; HUGS 15.000 passi, PSNR sulla maschera 15,86; avatar nitido (viso e occhiali riconoscibili), qualche alone bianco ai bordi. In `risultati_persona.tar` nel bucket.
- Prossimo passo: provare l'avatar nuovo nella scena di stanza2 al posto di citron; fermare `persona-t4`.

## 2026-12-09 · Avatar nuovo (video C orizzontale) nella scena di stanza2
- Cosa: catena di stanza2 sulla borraccia con `MODELLO=output/pretrained_models/persona_nuova` (HUGS del 9 dicembre) al posto di citron; forma del corpo da `data/neuman/dataset/persona/4d_humans/smpl_optimized_aligned_scale.npz` (copiato dalla VM, lo legge `posiziona.py`).
- Perche': provare il nostro avatar al posto di quello degli autori.
- File toccati: nessuno script; video con citron salvato in `output/progetto/trasporto/animazione_stanza2_f000_citron.mp4` (e immagini in `video_stanza2_f000_citron/`), confronto in `confronto_citron_nuovo.jpg`.
- Problemi e soluzioni: catena invariata (mano al contatto a 0,0 cm, sollevamento entro 0,4 cm); avatar alto 166,6 cm nella posa usata. Aloni bianchi su collo e spalle (sfondo bianco del corridoio), viso un po' deformato sulla bocca; gambe trasparenti sotto il tavolo come con citron.
- Prossimo passo: decidere se rendere persona_nuova il predefinito in `posiziona.py` e `veste.py`; fermare `persona-t4`.

## 2026-12-09 · VM della persona spenta, pronta per un altro video
- Cosa: `persona-t4` (us-west1-a, disco 200 GB) spenta, non cancellata: ha immagine Docker di NeuMan, ambiente `hugs`, SMPL/AMASS e i risultati di oggi. `codice_persona.tar` nel bucket aggiornato con la soglia nuova di `export_alignment.py`. Restano anche `scena-t4` (us-central1-b, spenta) e la copia `scena-t4-copia`.
- Perche': poter rifare l'avatar da un altro video senza ricostruire nulla.
- Come rifare: 1. video nel bucket come `persona/C_persona.mp4` (rinominare prima quello attuale); 2. `gcloud compute instances start persona-t4 --zone us-west1-a` (se manca la T4, snapshot e VM in un'altra zona come oggi); 3. spostare fuori da `~/ml-hugs/output/human/` i vecchi addestramenti (il passo `modello` prende l'ultimo percorso in ordine alfabetico: `persona_vecchia/` vince su `persona/`), e rinominare `~/persona/dati/persona`, `~/ml-hugs/output/modello_persona`, `~/log_persona`; 4. in `~/fatti_persona` tenere solo `docker`, `dati_smpl`, `ambiente_hugs`, `immagine`; 5. `tmux new -d -s persona "bash ~/catena_persona.sh"`; stato in `~/stato_persona.txt`.
- Problemi e soluzioni: se un passo fallisce dopo la conversione, togliere `4d_humans/` incompleta prima di rilanciare (altrimenti `neuman_a_hugs.py` scrive in `4d_humans_neuman/`); dopo un rilancio controllare `output/modello_persona/origine.txt`. Altezza misurata in `progetto/persona/controlla_scala.py` (`ALTEZZA_CM = 177`): cambiarla per un'altra persona.
- Prossimo passo: cancellare VM, dischi, copia e bucket dopo la consegna (16 dicembre).

## 2026-12-11 · Mano che attraversava l'oggetto e aloni bianchi dell'avatar nuovo
- Cosa: `sequenza.py` ha un orientamento voluto della mano alla presa (palmo verso l'oggetto lungo la direzione di avvicinamento, dita orizzontali dall'avatar verso l'oggetto), con peso `LAMBDA_PRESA` (0,1; nell'avvicinamento cresce con s). `veste.py` con `TOGLI_ALONI=1` toglie le gaussiane dell'avatar chiare (luminosita' > 0,6) e poco colorate (max-min < 0,15), decise sulla prima posa. Rifatti sequenza, veste e video della borraccia con `MODELLO=output/pretrained_models/persona_nuova TOGLI_ALONI=1`.
- Perche': l'IK chiedeva solo la posizione della mano, che restava piatta con il palmo verso il tavolo e le dita in avanti e in basso (palmo a 136 gradi dall'alto): le dita attraversavano la borraccia. Gli aloni vengono dalle maschere di NeuMan un po' larghe davanti ai muri bianchi del corridoio del video C.
- File toccati: `progetto/trasporto/sequenza.py`, `progetto/trasporto/veste.py`.
- Problemi e soluzioni: dopo la correzione la mano e' a 0 gradi dall'orientamento voluto, a 0,0 cm dal bersaglio, 0 gaussiane opache dell'avatar dentro il raggio vero della borraccia (3,5 cm; prima 11, fino a 1 cm dentro). Filtro: 4022 gaussiane su 578.396 (0,7%), opacita' mediana 0,03; con soglia 0,45 si perdono le scarpe. Filtro spento per default: la maglietta di citron ha una stampa chiara.
- Prossimo passo: provare la presa sulla scatola e sul flacone; decidere se l'avatar nuovo diventa quello del video finale.

## 2026-12-12 · Presa con la mano girata sui tre oggetti, un video per oggetto
- Cosa: catena completa con `MODELLO=output/pretrained_models/persona_nuova TOGLI_ALONI=1 MASCHERE_PRONTE=1` su scatola, flacone e borraccia; video in `output/progetto/trasporto/animazione_stanza2_<oggetto>.mp4`. L'ultima e' la borraccia, quindi i file comuni in `export/` sono di nuovo della borraccia (video identico a quello di ieri).
- Perche': controllare il vincolo sull'orientamento della mano (`LAMBDA_PRESA`) anche su un oggetto basso (scatola) e su uno non tondo (flacone).
- File toccati: nessuno script.
- Problemi e soluzioni: su tutti e tre la mano arriva a 0 gradi dall'orientamento voluto e nessuna gaussiana opaca dell'avatar entra nella scatola della localizzazione, ne' al contatto ne' alla fine. Scatola: il vincolo del tavolo tiene la mano 1,9 cm sopra il bersaglio (6,8 cm sul tavolo, avambraccio a 0,4 cm dal piano). Flacone e borraccia: mano a 0,0 cm dal bersaglio.
- Prossimo passo: decidere se l'avatar nuovo con `TOGLI_ALONI=1` diventa il predefinito; poi figure teaser, presa e pipeline per la relazione.

## 2026-12-12 · Avatar nuovo predefinito
- Cosa: in `posiziona.py` e `veste.py` il modello predefinito passa da `citron` a `output/pretrained_models/persona_nuova` (nostro, video C orizzontale) e `TOGLI_ALONI` e' acceso per default.
- Perche': sui tre oggetti l'avatar nuovo, senza aloni e con la mano girata, e' buono; e' nostro e non degli autori di HUGS.
- File toccati: `progetto/trasporto/posiziona.py`, `progetto/trasporto/veste.py`, `CONTESTO.md`, `progetto/STATO.md`, `README.md`.
- Problemi e soluzioni: per tornare a citron serve `MODELLO=output/pretrained_models/citron TOGLI_ALONI=0` (il filtro toglierebbe la stampa chiara della sua maglietta).
- Prossimo passo: figure teaser e presa per la relazione con l'avatar nuovo; frase sull'avatar nella relazione (non piu' citron).

## 2026-12-12 · Velo sulla base dell'oggetto appena sollevato (provato, lasciato come limite)
- Cosa: nelle prime pose del sollevamento (38-43, i primi ~5 cm, ~0,4 s) la base dell'oggetto e' velata di bianco. Cause: gaussiane del tavolo sopra lo strato, sia incollate dal tavolo vuoto B (borraccia: 127 tra 0,5 e 5 cm, B li' e' piu' "spesso" che nell'anello attorno) sia della scena A tra 3 e 6 cm dall'oggetto; in piu' il fondo dell'oggetto, mai visto, e' semitrasparente.
- Prove (sulla scatola): "solo piano" (rimuovi.py svuota la zona sopra lo strato, riempi.py incolla da B solo lo strato): velo sparito ma macchia chiara con puntini sul tavolo finale, fino all'ultima posa. "Via di mezzo" (solo la pulizia di A): tavolo pulito ma velo come prima, quindi per la scatola il velo viene soprattutto da B.
- Deciso: si torna alla versione di prima (tavolo finale pulito, velo per ~0,4 s) e lo si scrive come limite nella relazione. Idea non provata: far comparire le gaussiane di B sopra lo strato man mano che la base dell'oggetto le supera (video.py).
- File toccati: nessuno (rimuovi.py, riempi.py e video.py riportati al commit d69f81d); video dei tre oggetti rimessi come prima.
- Prossimo passo: relazione (Removal, Filling, Avatar and transport) e frase sul limite.

## 2026-12-12 · Figure teaser e presa con l'avatar nuovo (relazione)
- Cosa: `output/progetto/figure/0_teaser_en.png` (clic su A/00000 con la maschera di SAM 2, poi fotogrammi 18, 33 e 59 del video della borraccia) e `5_grasp_en.png` (ritagli dei fotogrammi 16, 23, 29, 46, 52, 59 attorno a un punto fisso 8 cm sopra la borraccia, proiettato con la telecamera di `video.py`: si vede la salita).
- Anche `ik_skeleton_stanza2_en.png` (come `ik_skeleton_en.png` della scena vecchia): fotogramma 0 del video con lo scheletro SMPL iniziale (giallo) e al contatto dopo l'IK (azzurro), e vista di lato in cm sopra il tavolo; script `figura_ik_stanza2_en.py` fuori da git.
- Perche': nella relazione c'erano ancora i segnaposto TEASER e GRASP SEQUENCE; le figure vecchie (`0_teaser.png`, `5_presa.png`) erano con citron e in italiano.
- File toccati: solo le due figure; script `figure_teaser_presa_en.py` fuori da git.
- Problemi e soluzioni: lo script va lanciato con `PYTHONPATH` sulla cartella ml-hugs; evitate le pose 38-43 (velo sulla base).
- Prossimo passo: sostituire i segnaposto nel LaTeX.

## 2026-12-15 · Commenti e docstring di progetto/ in inglese
- Cosa: tradotti in inglese commenti (#) e docstring di 31 file .py/.sh di `progetto/` (circa 1.100 voci); restano in italiano nomi delle variabili, messaggi stampati e campi dei `.npz`.
- Perche': richiesta di Francesco, codice leggibile da chi valuta il progetto.
- File toccati: tutti gli script di `progetto/` tranne `progetto/vm/` (non toccata), `selezione/colmap_io.py` e `neuman/neuman_a_hugs.py` (gia' in inglese); `CONTESTO.md` (regola sulla lingua).
- Problemi e soluzioni: sostituzione automatica per riga e colonna (script di servizio fuori da git); controllo che l'AST di ogni file senza docstring sia identico a prima, `py_compile` e `bash -n`: il codice non e' cambiato.
- Prossimo passo: commit su richiesta.

## 2026-12-15 · Pulizia del repository prima della consegna
- Cosa: `CONTESTO.md` tolto dal repository (note di lavoro personali di Francesco: percorsi, VM; resta sul suo PC, escluso in `.git/info/exclude`); README aggiornato (commenti in inglese, l'avatar si sporge sul tavolo, riempimento valutato a occhio, struttura senza `CONTESTO.md`); in `NOTE.md` tolti nome del bucket e riferimenti a file di prova locali; `progetto/STATO.md` senza rimando a `CONTESTO.md`.
- Perché: consegna del 16 dicembre.
- File toccati: `CONTESTO.md` (non piu' tracciato), `README.md`, `NOTE.md`, `progetto/STATO.md`.
- Problemi e soluzioni: chi fa `git pull` si vede cancellare `CONTESTO.md` dalla propria copia: per Ludovica conta `progetto/STATO.md`.
- Prossimo passo: consegna.

## 2026-12-15 · Cartelle e script in inglese
- Cosa: `progetto/` -> `project/`, sottocartelle e script rinominati in inglese con `git mv` (storia conservata); import,
  comandi `python -m`, percorsi nei documenti, README e `STATO.md` aggiornati. Restano in italiano nomi delle variabili,
  messaggi, campi dei `.npz` e cartelle di dati/uscite (`data/stanza2/maschere`, `output/progetto/...`).
  `project/vm/` spostata ma non modificata: i suoi script usano ancora i vecchi percorsi.
- Corrispondenze (cartelle: colmap, comune->common, dati->package, esportazione->avatar_export, localizzazione->localization,
  persona->person, riempimento->filling, riferimento->reference, rimozione->removal, riprese->recordings, scena->scene,
  selezione->selection, trasporto->transport):
  `clicca_e_anima.sh` -> `click_and_animate.sh`
  `colmap/congiunto.py` -> `colmap/joint.py`
  `colmap/denso.py` -> `colmap/dense.py`
  `comune/armoniche.py` -> `common/sh_rotation.py`
  `comune/colmap_metrico.py` -> `common/colmap_metric.py`
  `comune/render_gsplat.py` -> `common/render_gsplat.py`
  `dati/pacchetto_stanza2.py` -> `package/package_stanza2.py`
  `dati/LEGGIMI_stanza2.md` -> `package/README_stanza2.md`
  `esportazione/export_utils.py` -> `avatar_export/export_utils.py`
  `localizzazione/localizza.py` -> `localization/localize.py`
  `neuman/neuman_a_hugs.py` -> `neuman/neuman_to_hugs.py`
  `persona/confronta_avatar.py` -> `person/compare_avatars.py`
  `persona/controlla_addestramento.py` -> `person/check_training.py`
  `persona/controlla_sagome.py` -> `person/check_silhouettes.py`
  `persona/controlla_scala.py` -> `person/check_scale.py`
  `persona/estrai_fotogrammi.py` -> `person/extract_frames.py`
  `riempimento/riempi.py` -> `filling/fill.py`
  `riferimento/metro.py` -> `reference/metric.py`
  `rimozione/rimuovi.py` -> `removal/remove.py`
  `riprese/estrai_fotogrammi.py` -> `recordings/extract_frames.py`
  `scena/addestra_scena.py` -> `scene/train_scene.py`
  `selezione/maschere.py` -> `selection/masks.py`
  `selezione/voto.py` -> `selection/vote.py`
  `selezione/voto_visibilita.py` -> `selection/vote_visibility.py`
  `selezione/voto_pesato.py` -> `selection/vote_weighted.py`
  `selezione/selezione_pesata.py` -> `selection/weighted_selection.py`
  `selezione/valutazione.py` -> `selection/evaluation.py`
  `selezione/proiezione_veloce.py` -> `selection/fast_projection.py`
  `selezione/colmap_io.py` -> `selection/colmap_io.py`
  `trasporto/posiziona.py` -> `transport/place.py`
  `trasporto/sequenza.py` -> `transport/sequence.py`
  `trasporto/veste.py` -> `transport/dress.py`
  `trasporto/video.py` -> `transport/video.py`
- Problemi e soluzioni: `.gitignore` ignora `export/` e `data/` a ogni livello, quindi `esportazione` -> `avatar_export`
  e `dati` -> `package`. Verifica: compilazione, import, catena completa sulla borraccia con `MASCHERE_PRONTE=1`.
- Prossimo passo: dire a Ludovica dei nomi nuovi (il suo branch ha i vecchi percorsi); consegna.
