#!/bin/bash
# Sulla VM: aspetta la fine dei passi 1-4, poi lancia da solo i passi 5-10 di NeuMan (senza il 7)
# e il COLMAP congiunto (principale + tavolo vuoto). Ogni parte ha il suo log in ~/dati.
cd ~/dati
until grep -q "^FINE" stanza_passi_1-4.log; do sleep 60; done
if grep -qx "Bad reconstruction" stanza_passi_1-4.log || [ ! -d stanza/output/segmentations ]; then
    echo "passi 1-4 non riusciti, mi fermo ($(date))"; exit 1
fi
for PARTE in passi_5-10 congiunto; do
    LOG=~/dati/stanza_$PARTE.log
    echo "inizio $(date)" | tee $LOG
    docker run --gpus all --name neuman_$PARTE -v ~/dati:/data -v ~/smplx:/neuman/data/smplx \
        --entrypoint bash neuman /data/$PARTE.sh 2>&1 | tee -a $LOG
    echo "FINE $(date), codice di uscita ${PIPESTATUS[0]}" | tee -a $LOG
done
echo "catena finita ($(date))"
