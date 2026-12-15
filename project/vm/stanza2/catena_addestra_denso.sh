#!/bin/bash
# Sulla VM (utente scena, in tmux): aspetta la fine del COLMAP denso (catena_densa.sh), poi riaddestra A con la
# variante "_denso" di addestra_scena.py (punti iniziali dalle profondita' dense, perdita sulla profondita' dei punti
# di COLMAP, scavo dello spazio libero ogni 1.000 passi) e carica il risultato nel bucket (CRC32C controllato).
# La VM resta accesa (non_spegnere). Stato in ~/stato_denso.txt e nel bucket (stanza2/stato_denso.txt).
# Uso: tmux new -d -s addestra "bash ~/catena_addestra_denso.sh"
#      ripresa con tetto: tmux new -d -s addestra "RIPRENDI=1 MAX_GAUSSIANE=7000000 bash ~/catena_addestra_denso.sh"
B=gs://project-bb123540-8764-40b7-81a-risultati-neuman/stanza2
stato() { echo "$1 ($(date -u))" | tee -a ~/catena_addestra_denso.log > ~/stato_denso.txt; gcloud storage cp -q ~/stato_denso.txt $B/stato_denso.txt > /dev/null 2>&1; }
crc() { gcloud storage hash "$1" --skip-md5 --format="value(crc32c_hash)"; }
stato "aspetto il COLMAP denso"
until grep -q -E "^(FATTO|ERRORE)" ~/stato_densa.txt 2> /dev/null; do sleep 60; done
grep -q "^FATTO" ~/stato_densa.txt || { stato "ERRORE: il COLMAP denso non e' finito bene"; exit 1; }
cd ~/ml-hugs
source ~/miniconda3/etc/profile.d/conda.sh && conda activate cv
gcloud storage cp -q $B/codice.tar ~/ && tar -xf ~/codice.tar -C ~/ml-hugs || { stato "ERRORE: codice"; exit 1; }
[ -n "$RIPRENDI" ] || rm -rf output/progetto/scena/ckpt_stanza2_A_denso   # RIPRENDI=1: si riparte dall'ultimo checkpoint
stato "addestramento di A (variante _denso)"
nvidia-smi --query-gpu=timestamp,memory.used,memory.total,utilization.gpu --format=csv -l 30 > ~/gpu_A_denso.csv &
SMI=$!
( while true; do { cat ~/stato_denso.txt; grep -E "passo|scavo" ~/addestra_A_denso.log 2> /dev/null | tail -n 3; } > ~/stato_denso_esteso.txt
      gcloud storage cp -q ~/stato_denso_esteso.txt $B/stato_denso.txt > /dev/null 2>&1; sleep 300; done ) &
GIRO=$!
CARTELLA=A VARIANTE=_denso python -u -m progetto.scena.addestra_scena > ~/addestra_A_denso.log 2>&1
CODICE=$?
kill $SMI $GIRO
[ $CODICE -eq 0 ] || { stato "ERRORE: addestramento, codice $CODICE (vedi ~/addestra_A_denso.log)"; exit 1; }
stato "carico i risultati"
tar -cf ~/risultati_A_denso.tar export/stanza2_scena_gsplat_A_denso.npz export/stanza2_correzione_colore_A_denso.npz \
    output/progetto/scena/stanza2_*_gsplat_A_denso.png -C ~ addestra_A_denso.log gpu_A_denso.csv || { stato "ERRORE: pacchetto"; exit 1; }
gcloud storage cp -q ~/risultati_A_denso.tar $B/ && [ "$(crc ~/risultati_A_denso.tar)" = "$(gcloud storage objects describe $B/risultati_A_denso.tar --format='value(crc32c_hash)')" ] \
    || { stato "ERRORE: caricamento nel bucket"; exit 1; }
stato "FATTO: risultati_A_denso.tar nel bucket, CRC32C controllato (la VM resta accesa)"
