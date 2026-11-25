#!/bin/bash
# Sulla VM (tmux): riaddestramento di HUGS solo persona con triplane_res 512 e la correzione 10 della potatura, stesse
# impostazioni del primo addestramento (catena_persona.sh, funzione hugs); poi stessa misura sui fotogrammi di
# addestramento per il nuovo modello e per il passo 10.000, immagine foto | 10.000 | 512, tutto nel bucket.
# Ogni passo continua anche se il precedente fallisce; stato in ~/log_persona/stato_512.txt.
B=gs://project-bb123540-8764-40b7-81a-risultati-neuman/persona
L=~/log_persona/p512
mkdir -p $L
stato() { echo "$1 ($(date -u))" > ~/log_persona/stato_512.txt; }
source ~/miniconda3/etc/profile.d/conda.sh && conda activate hugs && cd ~/ml-hugs || exit 1
PRIMO=output/human/neuman/persona/hugs_trimlp/persona_1/2026-11-25_10-09-50
C=output/progetto/persona/confronto_512
F=10,45,120,185,190

stato "addestramento"
nvidia-smi --query-gpu=timestamp,memory.used,memory.total,utilization.gpu --format=csv -l 30 > $L/gpu.csv &
smi=$!
PYTORCH_CUDA_ALLOC_CONF=max_split_size_mb:128 python -u main.py --cfg_file cfg_files/release/neuman/hugs_human.yaml \
    --cfg_id 0 dataset.seq=persona train.num_steps=15000 train.save_ckpt_interval=2500 train.anim_interval=100000 \
    human.optim_trans=true human.max_n_gaussians=524288 human.triplane_res=512 exp_name=persona_512 > $L/hugs.log 2>&1
kill $smi
R=$(dirname $(dirname $(ls -t output/human/neuman/persona/hugs_trimlp/persona_512/*/ckpt/human_015000.pth 2>/dev/null | head -1)))
echo "cartella: $R" >> $L/hugs.log

stato "misura"
CARTELLA=$PRIMO PASSO=010000 NOME=10000 USCITA=$C SALVA=$C FOTOGRAMMI=$F \
    python -u -m progetto.persona.controlla_addestramento > $L/misura_10000.log 2>&1
CARTELLA=$R PASSO=015000 NOME=512 USCITA=$C SALVA=$C FOTOGRAMMI=$F \
    python -u -m progetto.persona.controlla_addestramento > $L/misura_512.log 2>&1
CARTELLA=$C A=10000 B=512 python -m progetto.persona.confronta_avatar > $L/confronto.log 2>&1

stato "carica"
tar -cf ~/hugs_persona_512.tar $R/config_train.yaml $R/ckpt $R/val $R/train.log $C $L 2>/dev/null
gcloud storage cp -q ~/hugs_persona_512.tar $B/ > $L/carica.log 2>&1
stato "FATTO"
