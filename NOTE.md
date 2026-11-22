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

## 2026-11-15 · Script in italiano e regola sulla lingua
- Cosa: `articolazioni.py` e `ik.py` tradotti in italiano (docstring, commenti, variabili, stampe), `np.savez` di `ik.py` spostato subito dopo il calcolo di `J1`; `localizza.py` con commenti più estesi e la variabile `centro_persona`. In `CLAUDE.md` la regola nuova: script in italiano, nomi dei campi dei `.npz` in inglese.
- Perché: poter spiegare ogni riga all'esame.
- File toccati: `progetto/trasporto/articolazioni.py`, `progetto/trasporto/ik.py`, `progetto/localizzazione/localizza.py`, `CLAUDE.md`.
- Problemi e soluzioni: la modifica a `localizza.py` era stata fatta nella worktree `~/ml-hugs-conversione` (branch `conversione`, dove `FOTO = 0`): portata su `trasporto` tenendo `FOTO = 56`. Rilanciati i tre script: `lab_smpl_f056.npz`, `lab_localizzazione.npz` e `lab_ik_f056.npz` identici ai precedenti (differenza 0 in ogni campo); mano ancora a 4,3 cm dal bersaglio.
- Da decidere: i campi salvati da `localizza.py` (`centro`, `punto_presa`, `normale_tavolo`, …) sono in italiano, contro la regola nuova; rinominarli vuol dire cambiare anche la lettura in `ik.py`.
- Prossimo passo: gradino 2b, gaussiane nella posa dell'IK e rendering.

## 2026-11-15 · Campi in italiano nei .npz dell'IK
- Cosa: regola sulla lingua aggiornata in `CLAUDE.md` (script interamente in italiano, anche i campi dei `.npz` che scriviamo e leggiamo solo noi; in inglese restano i campi letti da HUGS o dagli script comuni: `4d_humans/`, `human_*`, `scene_*`, `cam_*`). In `articolazioni.py` e `ik.py` i campi salvati diventano `articolazioni`, `orientamento`, `posa`, `forma`, `spostamento`, `scala`, `fotogramma`, `bersaglio`, `spostamento_avatar`; in `ik.py` la variabile `avvicinamento` diventa `spostamento_avatar`. I campi di `localizza.py` restano in italiano come sono.
- Perché: un'unica lingua nei nostri script e nei file che si passano.
- File toccati: `CLAUDE.md`, `progetto/trasporto/articolazioni.py`, `progetto/trasporto/ik.py`. Nella worktree `conversione` ripristinati con `git restore` `localizza.py` e `__init__.py`.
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
- `progetto/trasporto/disegna_presa.py`: controllo con un'immagine ferma della posa di presa; la sua logica di disegno
  (persona + scena con `render`) verrà riusata in `video.py`.
- `progetto/trasporto/presa.py`: oggi riveste una sola posa; nell'animazione dovrà rivestire tutte le pose di una
  sequenza, caricando HUGS una sola volta e salvando un `.npz` per posa.
- Controlli dentro gli script (differenza dei parametri e controllo della mano in `presa.py`, immagini di controllo in
  `articolazioni.py`, `ik.py`, `localizza.py`): da tenere finché sviluppiamo, poi da valutare uno per uno.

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
