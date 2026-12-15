# Script per la VM di Google Cloud

Script usati il 18–20 novembre sulla VM `neuman-t4` (europe-west4-c, n1-standard-4 + T4) per il preprocessing di
NeuMan e gli addestramenti di HUGS su `stanza`. Con questi una VM nuova si prepara in circa un'ora (più ~1,5 ore per
l'immagine Docker di NeuMan, se serve). Dettagli e problemi in `NOTE.md` (18–20 novembre).

## Cose da sapere prima
- **Solo T4.** L'immagine Deep Learning VM (`common-cu129-ubuntu-2204-nvidia-580`) usa il driver NVIDIA "open", che
  funziona solo da Turing in poi: la **V100 e la P4 non partono** (`nvidia-smi` non comunica con il driver).
- **La T4 spesso non c'è** (`ZONE_RESOURCE_POOL_EXHAUSTED`): riprovare ogni 10 minuti. Una VM ferma con la T4 montata
  si riaccende solo se c'è di nuovo una T4: prima di fermarla per molto, togliere la GPU (API `setMachineResources`
  con `"guestAccelerators": []`; `gcloud ... set-machine-resources --accelerator-count=0` non è accettato).
- **Memoria della T4:** HUGS su `stanza` arriva a ~14,9 GB su 15,4 e può fermarsi verso la fine (13.200–14.500 passi):
  checkpoint ogni 2.500 passi e `PYTORCH_CUDA_ALLOC_CONF=max_split_size_mb:128`.
- **Non installare pacchetti con apt mentre un container Docker con la GPU è acceso:** dopo il riavvio dei servizi
  il container perde la GPU (`No CUDA GPUs are available`); basta `docker restart`.
- **Il controllo dal PC si ferma se il PC va in sospensione:** per catene lunghe usare la mini VM di controllo.
- L'account della VM con la GPU può solo leggere i bucket: si carica con il token della mini VM (`carica_bucket.sh`).

## File
| File | Dove gira | Cosa fa |
|---|---|---|
| `installa_hugs.sh` | VM con GPU | pacchetti di sistema, Miniconda, ambiente `hugs` (PyTorch 1.13.1 + CUDA 11.7, estensioni per sm_70/75) |
| `installa_cv.sh` | VM | ambiente `cv` (PyTorch 2.4.1, gsplat 1.5.3: la wheel contiene sm_75) |
| `addestra_hugs.sh SEQ EXP` | VM con GPU, tmux | HUGS 15.000 passi, cartella del modello, export, stato in `~/stato_transl.txt` |
| `regia.sh STATO PACCHETTO` | mini VM di controllo | segue lo stato; a fine catena carica il pacchetto nel bucket (MD5), ferma la VM, toglie la GPU, cancella se stessa; in caso di errore ferma la VM dopo 30 minuti senza `~/non_spegnere` |
| `carica_bucket.sh FILE NOME` | mini VM di controllo | carica un file della VM con GPU nel bucket e confronta l'MD5 |
| `neuman/` | VM, container `neuman` | preprocessing di NeuMan: passi 1–4 (`lancia_passi_1-4.sh`, `passi_1-4.sh`), catena 5–10 + COLMAP congiunto (`catena.sh`, `passi_5-10.sh`, `congiunto.sh`), un passo alla volta (`passo.sh N`), controlli del piano del pavimento (`piano.py`, `piani_orizzontali.py`, `scale.py`) |
| `piu/` | VM | prova con 369 fotogrammi: estrazione (`estrai_nitidi.py`), maschere robuste (`maschere_d2.py`), registrazione nel COLMAP esistente e riallineamento (`coppie.py`, `riallinea.py`), fasi su CPU e su GPU (`catena_cpu.sh`, `catena_gpu.sh`, `passo_piu.sh`), esclusione per scala (`esclusi_scala.py`), confronto con il modello 2 (`mappa.py`, `esporta_persone.py`, `video_confronto_piu.py`), regia solo T4 (`regia_t4.sh`) |
| `controlli/` | VM o PC | avatar canonico (`canonico_esporta.py` in `hugs`, `canonico_disegna.py` e `canonico_video.py` in `cv`), confronti di scene e persona (`confronta_v1_v2.py`, `video_scene.py`, `video_persona.py`) |

Gli script di `piu/` e di `regia.sh` hanno in cima zona, IP interno, progetto e bucket di questa VM: da adattare.

## Costi indicativi (novembre 2026, europe-west4)
VM n1-standard-4 + T4 ~0,59 $/h (senza GPU ~0,21 $/h); disco 200 GB ~0,03 $/h; mini VM e2-micro gratuita (IP
~0,005 $/h); traffico verso il PC ~0,12 $/GB; bucket ~0,02 $/GB al mese. Totale della prova del 18–20 novembre ~28 $.
