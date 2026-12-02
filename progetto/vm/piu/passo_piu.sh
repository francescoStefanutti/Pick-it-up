#!/bin/bash
# Dentro il container neuman_8-10 (gia' corretto: numpy, export_alignment.py, smpl.py): passo N di NeuMan per la
# sequenza /data/piu/stanza_piu. Uso: docker exec neuman_8-10 bash /data/piu_script/passo_piu.sh N
N=$1
cd /neuman/preprocess
python gen_run.py --video /data/piu/stanza_piu.mp4 > /dev/null
awk -v n="$N" '$0 ~ "^echo " n "/10" {p = 1; next} p && /^echo [0-9]+\/10/ {p = 0} p' run.sh | grep -v "^echo =*$" > /data/piu/passo_$N.sh
echo "comandi del passo $N:"; cat /data/piu/passo_$N.sh
bash -i /data/piu/passo_$N.sh
