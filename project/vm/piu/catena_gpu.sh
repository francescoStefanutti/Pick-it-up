#!/bin/bash
# Seconda parte della catena "piu' fotogrammi", sulla VM con la GPU (le fasi 1-4 sono state fatte senza GPU):
# 5 maschere sulle immagini raddrizzate, 6 passi 5-10 di NeuMan, 7 conversione ed esclusione per scala,
# 8 HUGS piu_fotogrammi, 9 export, video e avatar, 10 pacchetto. Stato in ~/stato_piu.txt.
# Spegnimento (stop) SOLO a fine catena riuscita; in caso di errore la VM resta accesa.
ST=~/stato_piu.txt
stato() { echo "$1 ($(date))" > $ST; echo "=== $1 ($(date))"; }
fallito() { echo "ERRORE: $1 ($(date))" | tee $ST; exit 1; }
source ~/miniconda3/etc/profile.d/conda.sh
export PYTHONPATH=$HOME/ml-hugs
W=~/dati/piu; S=~/dati/piu_script; C="docker exec -w /neuman/preprocess neuman_8-10"
O=$W/stanza_piu/output
docker start neuman_8-10 >/dev/null || fallito "docker start neuman_8-10"
$C nvidia-smi -L || fallito "nessuna GPU nel container"

stato "5 maschere sulle immagini raddrizzate"
$C /opt/conda/envs/ROMP/bin/python /data/piu_script/maschere_d2.py /data/piu/stanza_piu/output/images /data/piu/stanza_piu/output/segmentations || fallito "maschere raddrizzate"

for N in 5 6 8 9 10; do
    stato "6 NeuMan passo $N"
    docker exec neuman_8-10 bash /data/piu_script/passo_piu.sh $N > $W/passo_$N.log 2>&1
    grep -a -q "Traceback" $W/passo_$N.log && fallito "NeuMan passo $N (vedi $W/passo_$N.log)"
done
[ -f $O/smpl_output_optimized.pkl ] || fallito "manca smpl_output_optimized.pkl"

stato "7 conversione per HUGS ed esclusione per scala"
D=~/ml-hugs/data/neuman/dataset_piu/stanza; rm -rf $D; mkdir -p $D
for f in images sparse segmentations keypoints densepose alignments.npy smpl_output_optimized.pkl; do ln -s $O/$f $D/$f; done
conda activate hugs
cd ~/ml-hugs
sed 's|^SEQ = "stanza"|SEQ = "../dataset_piu/stanza"|' progetto/neuman/neuman_a_hugs.py > progetto/neuman/neuman_a_hugs_piu.py
python -m progetto.neuman.neuman_a_hugs_piu || fallito "neuman_a_hugs"
python $S/esclusi_scala.py $D | tee $W/esclusi.txt || fallito "esclusi"

stato "8 HUGS piu_fotogrammi"
export PYTORCH_CUDA_ALLOC_CONF=max_split_size_mb:128
nvidia-smi --query-gpu=timestamp,memory.used,memory.total,utilization.gpu --format=csv -l 30 > ~/hugs_piu_gpu.csv &
SMI=$!
python -u main.py --cfg_file cfg_files/release/neuman/hugs_human_scene.yaml --cfg_id 0 dataset.seq=../dataset_piu/stanza \
    train.anim_interval=100000 train.save_ckpt_interval=2500 exp_name=piu_fotogrammi > ~/hugs_piu.log 2>&1
ADD=$?
kill $SMI
echo "HUGS finito con codice $ADD"
A=$(dirname $(find output/human_scene -type d -path "*piu_fotogrammi/*/ckpt" | sort | tail -1))
[ -d "$A" ] || fallito "cartella dell'addestramento non trovata"
M=output/stanza_piu_fotogrammi; rm -rf $M; mkdir -p $M
cp $A/config_train.yaml $M/
ln -sf $PWD/$(ls $A/ckpt/human_*.pth | sort | tail -1) $M/human_final.pth
ln -sf $PWD/$(ls $A/ckpt/scene_*.pth | sort | tail -1) $M/scene_final.pth
cp $A/*.json $A/*.mp4 $M/ 2>/dev/null; [ -d $A/val ] && mkdir -p $M/val && cp $A/val/full_final_*.png $M/val/ 2>/dev/null
[ $ADD -ne 0 ] && { python -u scripts/evaluate.py -o $M > ~/hugs_piu_valutazione.log 2>&1 || fallito "evaluate"; }

stato "9 export, video di confronto e avatar canonico (HUGS codice $ADD)"
conda activate cv
python $S/mappa.py ~/dati/stanza/scelti.json $W/tabella_rinumerazione.json $W/coppie_video.txt || fallito "mappa"
conda activate hugs
python $S/esporta_persone.py $M $W/coppie_video.txt export/piu_persone > ~/esporta_persone.log 2>&1 || fallito "esporta_persone"
python canonico_esporta.py $M /home/franz17/avatar_piu.npz > ~/canonico_piu.log 2>&1 || fallito "canonico_esporta"
conda activate cv
python canonico_disegna.py /home/franz17/avatar_piu.npz /home/franz17/avatar_piu.png >> ~/canonico_piu.log 2>&1 || fallito "canonico_disegna"
python $S/video_confronto_piu.py $W/coppie_video.txt export/piu_persone > ~/video_piu.log 2>&1 || fallito "video"

stato "10 pacchetto"
cd ~
tar -chf ~/risultati_piu.tar --ignore-failed-read \
    ml-hugs/$M/config_train.yaml ml-hugs/$M/human_final.pth ml-hugs/$M/scene_final.pth ml-hugs/$M/*.json ml-hugs/$M/*.mp4 ml-hugs/$M/val \
    ml-hugs/data/neuman/dataset_piu/stanza/4d_humans/smpl_optimized_aligned_scale.npz ml-hugs/data/neuman/dataset_piu/stanza/4d_humans/excluded_frames.txt \
    dati/piu/tabella_rinumerazione.json dati/piu/riallineamento.txt dati/piu/esclusi.txt dati/piu/coppie_video.txt dati/piu/scelti.json \
    dati/piu/stanza_piu/output/sparse dati/piu/stanza_piu/output/alignments.npy dati/piu/stanza_piu/output/smpl_output_optimized.pkl \
    video_persona_piu.mp4 avatar_piu.png avatar_piu.npz hugs_piu.log hugs_piu_gpu.csv catena_cpu.log catena_gpu.log 2>/dev/null
md5sum ~/risultati_piu.tar > ~/risultati_piu.md5
echo "FATTO (HUGS codice $ADD; $(date))" > $ST
[ -f ~/non_spegnere ] && rm -f ~/non_spegnere
echo "fine: la regia carica il pacchetto nel bucket, ferma la VM e toglie la GPU"
