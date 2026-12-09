#!/bin/bash
# Dentro il container neuman_8-10: rigenera run.sh e ne esegue solo il passo N (8, 9 o 10).
# Uso: docker exec neuman_8-10 bash /data/passo.sh N
N=$1
cd /neuman/preprocess
python gen_run.py --video /data/stanza.mp4 > /dev/null
awk -v n="$N" '$0 ~ "^echo " n "/10" {p = 1; next} p && /^echo [0-9]+\/10/ {p = 0} p' run.sh | grep -v "^echo =*$" > /data/stanza_passo_$N.sh
echo "comandi del passo $N:"; cat /data/stanza_passo_$N.sh; echo
bash -i /data/stanza_passo_$N.sh
