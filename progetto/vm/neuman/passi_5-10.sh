#!/bin/bash
# Dentro il container: rigenera run.sh (gen_run.py salta da solo i passi gia' fatti) e ne esegue i passi
# 5-10 senza il 7 (profondita' monoculare: il modello res101.pth non si scarica piu').
cd /neuman/preprocess
python gen_run.py --video /data/stanza.mp4 > /dev/null
awk '/^echo 5\/10/ {p = 1} /^echo 7\/10/ {s = 1} /^echo 8\/10/ {s = 0} p && !s' run.sh > /data/stanza_passi_5-10.sh
echo "comandi eseguiti:"; cat /data/stanza_passi_5-10.sh; echo
bash -i /data/stanza_passi_5-10.sh
