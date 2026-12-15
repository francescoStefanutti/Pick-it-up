#!/bin/bash
# Sulla VM (utente scena, in tmux): B (tavolo vuoto) con il metodo di A_denso, in coda al riaddestramento della persona
# con triplane 512 (catena_512.sh: le due cose insieme non stanno nei 15 GB della T4).
#   1. aspetta FATTO in ~/log_persona/stato_512.txt (o che la sessione tmux p512 non ci sia piu');
#   2. COLMAP denso di B (progetto/colmap/denso.py, CARTELLA=B, ambiente colmap);
#   3. addestra_scena.py con CARTELLA=B VARIANTE=_denso (punti densi, perdita di profondita', scavo), con tetto alle
#      gaussiane e expandable_segments da subito (con A erano serviti dopo un esaurimento di memoria);
#   4. risultati nel bucket (stanza2/risultati_B_denso.tar), CRC32C controllato.
# Ogni errore ferma la catena con lo stato in ~/stato_B_denso.txt (anche nel bucket). La VM resta accesa.
# Uso: tmux new -d -s b_denso "bash ~/ml-hugs/progetto/vm/stanza2/catena_B_denso.sh"
B=gs://project-bb123540-8764-40b7-81a-risultati-neuman/stanza2
stato() { echo "$1 ($(date -u))" | tee -a ~/catena_B_denso.log > ~/stato_B_denso.txt; gcloud storage cp -q ~/stato_B_denso.txt $B/stato_B_denso.txt > /dev/null 2>&1; }
crc() { gcloud storage hash "$1" --skip-md5 --format="value(crc32c_hash)"; }
cd ~/ml-hugs
source ~/miniconda3/etc/profile.d/conda.sh

stato "aspetto la fine del riaddestramento 512"
until grep -q "^FATTO" ~/log_persona/stato_512.txt 2> /dev/null || ! tmux has-session -t =p512 2> /dev/null; do sleep 60; done

stato "COLMAP denso di B"
conda activate colmap
CARTELLA=B python -u -m progetto.colmap.denso > ~/denso_B.log 2>&1 || { stato "ERRORE: denso (vedi ~/denso_B.log)"; exit 1; }
conda deactivate

stato "addestramento di B (variante _denso)"
conda activate cv
nvidia-smi --query-gpu=timestamp,memory.used,memory.total,utilization.gpu --format=csv -l 30 > ~/gpu_B_denso.csv &
SMI=$!
PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True MAX_GAUSSIANE=${MAX_GAUSSIANE:-4000000} CARTELLA=B VARIANTE=_denso \
    python -u -m progetto.scena.addestra_scena > ~/addestra_B_denso.log 2>&1
CODICE=$?
kill $SMI
[ $CODICE -eq 0 ] || { stato "ERRORE: addestramento, codice $CODICE (vedi ~/addestra_B_denso.log)"; exit 1; }

stato "carico i risultati"
tar -cf ~/risultati_B_denso.tar export/stanza2_scena_gsplat_B_denso.npz export/stanza2_correzione_colore_B_denso.npz \
    output/progetto/scena/stanza2_*_gsplat_B_denso.png -C ~ addestra_B_denso.log denso_B.log gpu_B_denso.csv \
    || { stato "ERRORE: pacchetto"; exit 1; }
gcloud storage cp -q ~/risultati_B_denso.tar $B/ && [ "$(crc ~/risultati_B_denso.tar)" = "$(gcloud storage objects describe $B/risultati_B_denso.tar --format='value(crc32c_hash)')" ] \
    || { stato "ERRORE: caricamento nel bucket"; exit 1; }
stato "FATTO: risultati_B_denso.tar nel bucket, CRC32C controllato (la VM resta accesa)"
