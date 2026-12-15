#!/bin/bash
# Addestramento di HUGS su una sequenza (sulla VM con la T4): 15.000 passi, traslazione per fotogramma ottimizzata
# (quinta correzione), meno frammentazione della memoria, checkpoint ogni 2.500 passi. Poi cartella del modello con
# gli ultimi checkpoint, export (f000/f005 e --frames) e, se l'addestramento non e' arrivato in fondo, evaluate.py.
# Stato in ~/stato_transl.txt: "addestramento", "export", poi FATTO o ERRORE (la regia lo legge).
# Uso (in tmux): bash progetto/vm/addestra_hugs.sh SEQ EXP_NAME   (SEQ come dataset.seq, es. stanza)
SEQ=${1:-stanza}; EXP=${2:-completo_transl}
source ~/miniconda3/etc/profile.d/conda.sh
conda activate hugs
cd ~/ml-hugs
export PYTORCH_CUDA_ALLOC_CONF=max_split_size_mb:128
echo "addestramento ($(date))" > ~/stato_transl.txt
nvidia-smi --query-gpu=timestamp,memory.used,memory.total,utilization.gpu --format=csv -l 30 > ~/addestramento_transl_gpu.csv &
SMI=$!
python -u main.py --cfg_file cfg_files/release/neuman/hugs_human_scene.yaml --cfg_id 0 dataset.seq=$SEQ \
    train.anim_interval=100000 train.save_ckpt_interval=2500 exp_name=$EXP
ADD=$?
kill $SMI
echo "addestramento finito, codice $ADD ($(date))"
A=$(dirname $(find output/human_scene -type d -path "*/$EXP/*/ckpt" | sort | tail -1))/
M=output/modello_$EXP
rm -rf $M export/stanza_f000.npz export/stanza_f005.npz export/stanza_scena.npz export/stanza_fotogrammi
mkdir -p $M export
cp $A/config_train.yaml $M/
H=$(ls $A/ckpt/human_*.pth | sort | tail -1); S=$(ls $A/ckpt/scene_*.pth | sort | tail -1)
echo "checkpoint usati: $H $S"
ln -sf $PWD/$H $M/human_final.pth; ln -sf $PWD/$S $M/scene_final.pth
for f in results_train.json anim_neuman_stanza_final.mp4; do [ -f $A/$f ] && cp $A/$f $M/; done
[ -d $A/val ] && mkdir -p $M/val && cp $A/val/full_final_*.png $M/val/ 2>/dev/null
echo "export (addestramento codice $ADD, $(date))" > ~/stato_transl.txt
PASSI=("progetto.esportazione.export_gaussians -o $M" "progetto.esportazione.export_gaussians -o $M --frames")
[ $ADD -ne 0 ] && PASSI+=("scripts/evaluate.py -o $M")
for P in "${PASSI[@]}"; do
    echo "=== $P ($(date))"
    if [[ $P == scripts/* ]]; then python -u $P; else python -u -m $P; fi
    C=$?
    if [ $C -ne 0 ]; then echo "ERRORE $C in: $P (addestramento codice $ADD, $(date))" | tee ~/stato_transl.txt; exit 1; fi
done
echo "FATTO (addestramento codice $ADD, $(date))" | tee ~/stato_transl.txt
