#!/bin/bash
# Sulla VM (utente scena, in tmux): ambiente colmap e COLMAP denso di A (progetto/colmap/denso.py), poi le mappe di
# profondita' nel bucket. La VM resta accesa (non_spegnere). Stato in ~/stato_densa.txt e nel bucket.
# Uso: tmux new -d -s densa "bash ~/catena_densa.sh"
B=gs://project-bb123540-8764-40b7-81a-risultati-neuman/stanza2
stato() { echo "$1 ($(date -u))" | tee -a ~/catena_densa.log > ~/stato_densa.txt; gcloud storage cp -q ~/stato_densa.txt $B/stato_densa.txt > /dev/null 2>&1; }
cd ~/ml-hugs
stato "aggiorno il codice e installo l'ambiente colmap"
gcloud storage cp -q $B/codice.tar ~/ && tar -xf ~/codice.tar -C ~/ml-hugs || { stato "ERRORE: codice"; exit 1; }
# pycolmap ha bisogno di libSM e libICE, che l'immagine Deep Learning VM non ha
sudo DEBIAN_FRONTEND=noninteractive apt-get install -y -qq libsm6 libice6 > /dev/null 2>&1
source ~/miniconda3/etc/profile.d/conda.sh
if ! conda env list | grep -q "^colmap "; then
    conda create -y -q -n colmap --override-channels -c conda-forge python=3.10 > ~/installa_colmap.log 2>&1 &&
        conda run -n colmap pip install -q pycolmap-cuda12==4.2.1 >> ~/installa_colmap.log 2>&1 || { stato "ERRORE: installazione colmap"; exit 1; }
fi
conda activate colmap
stato "COLMAP denso di A"
python -u -m progetto.colmap.denso > ~/denso_A.log 2>&1 || { stato "ERRORE: denso (vedi ~/denso_A.log)"; exit 1; }
stato "carico le mappe di profondita'"
tar -cf ~/denso_A.tar -C ~/ml-hugs data/stanza2/colmap/denso/stereo/depth_maps/A data/stanza2/colmap/denso/stereo/patch-match.cfg \
    data/stanza2/colmap/denso/stereo/patch-match-geometrica.cfg -C ~ denso_A.log && gcloud storage cp -q ~/denso_A.tar $B/ \
    || { stato "ERRORE: caricamento"; exit 1; }
stato "FATTO: denso di A ($(grep -c geometric ~/denso_A.log) righe), denso_A.tar nel bucket"
