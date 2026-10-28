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
