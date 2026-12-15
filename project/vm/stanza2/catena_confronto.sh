#!/bin/bash
# Sulla VM: pulizia della scena A attuale (pulisci_scena.py) e confronto A / A_pulita / A_denso (confronta_scene.py);
# immagini e log nel bucket (stanza2/confronto.tar). Stato in ~/stato_confronto.txt e nel bucket.
B=gs://project-bb123540-8764-40b7-81a-risultati-neuman/stanza2
stato() { echo "$1 ($(date -u))" > ~/stato_confronto.txt; gcloud storage cp -q ~/stato_confronto.txt $B/stato_confronto.txt > /dev/null 2>&1; }
cd ~/ml-hugs && source ~/miniconda3/etc/profile.d/conda.sh && conda activate cv
gcloud storage cp -q $B/codice.tar ~/ && tar -xf ~/codice.tar -C ~/ml-hugs || { stato "ERRORE: codice"; exit 1; }
stato "pulizia di A"
CARTELLA=A python -u -m progetto.scena.pulisci_scena > ~/pulisci_A.log 2>&1 || { stato "ERRORE: pulizia"; exit 1; }
stato "confronto"
SCENE=A,A_pulita,A_denso python -u -m progetto.scena.confronta_scene > ~/confronto.log 2>&1 || { stato "ERRORE: confronto"; exit 1; }
tar -cf ~/confronto.tar output/progetto/scena/stanza2_confronto_*.jpg output/progetto/scena/stanza2_pulizia_A_*.jpg -C ~ pulisci_A.log confronto.log \
    && gcloud storage cp -q ~/confronto.tar $B/ || { stato "ERRORE: caricamento"; exit 1; }
stato "FATTO: confronto.tar nel bucket"
