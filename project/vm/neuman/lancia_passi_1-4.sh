#!/bin/bash
# Sulla VM: avvia il container neuman_stanza (resta dopo la fine, con i modelli scaricati) e salva il log.
LOG=~/dati/stanza_passi_1-4.log
echo "inizio $(date)" | tee $LOG
docker run --gpus all --name neuman_stanza -v ~/dati:/data -v ~/smplx:/neuman/data/smplx \
    --entrypoint bash neuman /data/passi_1-4.sh 2>&1 | tee -a $LOG
echo "FINE $(date), codice di uscita ${PIPESTATUS[0]}" | tee -a $LOG
