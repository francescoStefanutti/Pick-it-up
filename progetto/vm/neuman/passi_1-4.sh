#!/bin/bash
# Dentro il container: genera run.sh di NeuMan per /data/stanza.mp4 e ne esegue solo i passi 1-4
# (fotogrammi, maschere, COLMAP, maschere delle immagini rettificate). Il passo 1 viene saltato da
# gen_run.py perche /data/stanza/raw_720p esiste gia (i fotogrammi piu nitidi scelti sul PC).
cd /neuman/preprocess
touch /data/stanza.mp4                      # gen_run.py controlla solo che il file esista
python gen_run.py --video /data/stanza.mp4 > /dev/null
cp run.sh /data/stanza_run_completo.sh      # tutti e 10 i passi, per riferimento
sed -n "1,/^echo 5\/10/p" run.sh | head -n -2 > /data/stanza_passi_1-4.sh
echo "comandi eseguiti:"; cat /data/stanza_passi_1-4.sh; echo
bash -i /data/stanza_passi_1-4.sh
