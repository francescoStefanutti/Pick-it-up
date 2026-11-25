#!/bin/bash
# Sulla VM (utente scena, in tmux): la persona di stanza2 dal video C, senza dipendere dal PC e senza fermarsi agli
# errori. Ogni passo riprova da solo (riprova NOME TENTATIVI comando); un passo riuscito lascia ~/fatti_persona/NOME,
# quindi rilanciando la catena i passi gia' fatti si saltano. Se un passo fallisce del tutto la catena va avanti
# con quello che c'e' (per HUGS: l'ultimo checkpoint) e lo scrive nello stato. La VM NON si spegne mai da sola.
#   1. codice dal bucket; Docker con la GPU; in parallelo immagine neuman (nostro Dockerfile) e ambiente hugs;
#      SMPL e movimento AMASS dal bucket;
#   2. aspetta il video persona/C_persona.mp4 nel bucket; fotogrammi 720x1280 (progetto/persona/estrai_fotogrammi.py);
#   3. NeuMan passi 1-4 e 5-10 senza il 7, con le nostre correzioni (correzioni.sh);
#   4. conversione per HUGS (neuman_a_hugs.py) e controllo della scala (progetto/persona/controlla_scala.py);
#   5. HUGS solo persona (hugs_human.yaml): 15.000 passi, spostamento ottimizzato, checkpoint ogni 2.500, tetto di
#      gaussiane (524.288, poi 262.144 se la memoria non basta);
#   6. cartella del modello (ultimi checkpoint, pose, render di validazione, log) e tutto nel bucket.
# Stato in ~/stato_persona.txt e nel bucket (persona/stato_persona.txt, con la coda del log ogni 5 minuti).
# Uso: tmux new -d -s persona "bash ~/catena_persona.sh"
B=gs://project-bb123540-8764-40b7-81a-risultati-neuman/persona
D=~/persona/dati                      # cartella /data del container neuman
L=~/log_persona; F=~/fatti_persona
mkdir -p $L $F $D ~/smplx/smpl
stato() { echo "$1 ($(date -u))" | tee -a $L/catena.log > ~/stato_persona.txt; gcloud storage cp -q ~/stato_persona.txt $B/stato_persona.txt > /dev/null 2>&1; }
riprova() {   # riprova NOME TENTATIVI comando...: 0 se riesce (o era gia' fatto)
    local nome=$1 n=$2; shift 2
    [ -f $F/$nome ] && return 0
    for t in $(seq $n); do
        stato "$nome: tentativo $t di $n"
        echo "=== tentativo $t ($(date -u))" >> $L/$nome.log
        if "$@" >> $L/$nome.log 2>&1; then touch $F/$nome; return 0; fi
        sleep 60
    done
    echo "$nome ($(date -u))" >> $L/falliti.txt
    stato "$nome: FALLITO dopo $n tentativi (vedi $L/$nome.log), vado avanti"
    return 1
}
( while true; do { cat ~/stato_persona.txt; tail -n 3 $L/falliti.txt 2> /dev/null; tail -n 2 $L/hugs.log 2> /dev/null; } > ~/stato_esteso.txt
      gcloud storage cp -q ~/stato_esteso.txt $B/stato_persona.txt > /dev/null 2>&1; sleep 300; done ) &

# ---------- 1. preparazione ----------
codice() { gcloud storage cp -q $B/codice_persona.tar ~/ && mkdir -p ~/ml-hugs && tar -xf ~/codice_persona.tar -C ~/ml-hugs; }
docker_gpu() {
    sudo DEBIAN_FRONTEND=noninteractive apt-get install -y -qq docker.io ffmpeg libsm6 libice6 > /dev/null &&
    sudo nvidia-ctk runtime configure --runtime=docker && sudo systemctl restart docker &&
    sudo docker run --rm --gpus all ubuntu:22.04 nvidia-smi
}
immagine() { cd ~/ml-hugs/progetto/neuman && sudo DOCKER_BUILDKIT=0 docker build -t neuman . && cd ~; }
ambiente_hugs() { cd ~/ml-hugs && bash progetto/vm/installa_hugs.sh; }
dati_smpl() {
    gcloud storage cp -q $B/smpl_amass.tar ~/ && tar -xf ~/smpl_amass.tar -C ~/ml-hugs &&
    cp ~/ml-hugs/data/smpl/SMPL_NEUTRAL.pkl ~/smplx/smpl/SMPL_NEUTRAL.pkl &&
    cp ~/ml-hugs/data/smpl/smpl_uv.obj ~/smplx/smpl_uv.obj          # serve al passo 10 di NeuMan (25 novembre)
}
riprova codice 5 codice
riprova docker 3 docker_gpu
riprova dati_smpl 5 dati_smpl
riprova ambiente_hugs 2 ambiente_hugs &
HUGS_ENV=$!
riprova immagine 2 immagine
wait $HUGS_ENV

# ---------- 2. video e fotogrammi ----------
aspetta_video() {
    until gcloud storage ls $B/C_persona.mp4 > /dev/null 2>&1; do sleep 120; done
    gcloud storage cp -q $B/C_persona.mp4 ~/persona/C_persona.mp4
}
fotogrammi() {
    rm -rf $D/persona && source ~/miniconda3/etc/profile.d/conda.sh && conda activate cv && cd ~/ml-hugs &&
    VIDEO=~/persona/C_persona.mp4 USCITA=$D/persona python -u -m progetto.persona.estrai_fotogrammi && touch $D/persona.mp4
}
stato "aspetto il video C nel bucket ($B/C_persona.mp4)"
riprova video 3 aspetta_video
riprova fotogrammi 3 fotogrammi

# ---------- 3. NeuMan ----------
neuman_1_4() {
    sudo rm -rf $D/persona/recon $D/persona/raw_masks $D/persona/output
    cp ~/ml-hugs/progetto/vm/persona/passi_1-4.sh $D/
    sudo docker run --rm --gpus all -v $D:/data -v ~/smplx:/neuman/data/smplx --entrypoint bash neuman /data/passi_1-4.sh \
        > $L/neuman_1-4_ultimo.log 2>&1
    cat $L/neuman_1-4_ultimo.log
    ! grep -qx "Bad reconstruction" $L/neuman_1-4_ultimo.log && [ -d $D/persona/output/segmentations ] &&
        [ "$(ls $D/persona/output/segmentations | wc -l)" -gt 0 ]
}
neuman_5_10() {
    mkdir -p $D/correzioni && cp ~/ml-hugs/progetto/neuman/export_alignment.py $D/correzioni/ &&
    cp ~/ml-hugs/progetto/vm/persona/correzioni.sh ~/ml-hugs/progetto/vm/persona/passi_5-10.sh $D/ &&
    sudo docker run --rm --gpus all -v $D:/data -v ~/smplx:/neuman/data/smplx --entrypoint bash neuman \
        -c "bash /data/correzioni.sh && bash /data/passi_5-10.sh"
    [ -f $D/persona/output/smpl_output_optimized.pkl ] && [ -f $D/persona/output/alignments.npy ]
}
riprova neuman_1-4 3 neuman_1_4 && riprova neuman_5-10 2 neuman_5_10

# ---------- 4. conversione per HUGS e controllo della scala ----------
conversione() {
    sudo chown -R scena:scena $D && mkdir -p ~/ml-hugs/data/neuman/dataset &&
    ln -sfn $D/persona/output ~/ml-hugs/data/neuman/dataset/persona &&
    source ~/miniconda3/etc/profile.d/conda.sh && conda activate hugs && cd ~/ml-hugs &&
    SEQ=persona python -u -m progetto.neuman.neuman_a_hugs
}
scala() { source ~/miniconda3/etc/profile.d/conda.sh && conda activate hugs && cd ~/ml-hugs && SEQ=persona python -u -m progetto.persona.controlla_scala; }
riprova codice_2 3 codice                 # codice piu' recente, se nel frattempo e' cambiato
riprova conversione 2 conversione
riprova scala 2 scala

# ---------- 5. HUGS solo persona ----------
TENTATIVO=0
hugs() {
    TENTATIVO=$((TENTATIVO + 1))
    local maxg=524288; [ $TENTATIVO -gt 1 ] && maxg=262144     # dopo un errore: meno gaussiane (memoria)
    source ~/miniconda3/etc/profile.d/conda.sh && conda activate hugs && cd ~/ml-hugs || return 1
    nvidia-smi --query-gpu=timestamp,memory.used,memory.total,utilization.gpu --format=csv -l 30 > $L/hugs_gpu_$TENTATIVO.csv &
    local smi=$!
    PYTORCH_CUDA_ALLOC_CONF=max_split_size_mb:128 python -u main.py --cfg_file cfg_files/release/neuman/hugs_human.yaml \
        --cfg_id 0 dataset.seq=persona train.num_steps=15000 train.save_ckpt_interval=2500 train.anim_interval=100000 \
        human.optim_trans=true human.max_n_gaussians=$maxg exp_name=persona_$TENTATIVO > $L/hugs.log 2>&1
    local c=$?
    kill $smi; cp $L/hugs.log $L/hugs_tentativo_$TENTATIVO.log
    # riuscito se c'e' il checkpoint finale, anche se un errore arriva dopo (valutazione, animazione)
    [ -n "$(find output/human -path "*persona_$TENTATIVO/*" -name "human_final.pth" 2> /dev/null)" ] && return 0
    return $c
}
riprova hugs 3 hugs
modello() {   # cartella del modello: l'ultimo addestramento con dei checkpoint, ultimi checkpoint e pose
    cd ~/ml-hugs
    local a=$(dirname "$(find output/human -type d -path "*/persona_*/*/ckpt" | sort | tail -1)")
    [ -n "$a" ] && [ "$a" != "." ] || return 1
    local h=$(ls $a/ckpt/human_*.pth 2> /dev/null | sort | tail -1)
    [ -n "$h" ] || return 1                                         # nessun checkpoint: non e' riuscito
    local m=output/modello_persona
    rm -rf $m && mkdir -p $m && cp $a/config_train.yaml $m/ && cp "$h" $m/human_final.pth &&
    cp $(ls $a/ckpt/pose_*.pth 2> /dev/null | sort | tail -1) $m/pose_final.pth 2> /dev/null
    [ -d $a/val ] && mkdir -p $m/val && cp $a/val/*final* $m/val/ 2> /dev/null
    cp $a/*.json $m/ 2> /dev/null
    echo "modello da $a, checkpoint $h" | tee $m/origine.txt
}
riprova modello 2 modello

# ---------- 6. tutto nel bucket ----------
carica() {
    cd ~/ml-hugs && tar -cf ~/risultati_persona.tar output/modello_persona \
        data/neuman/dataset/persona/4d_humans data/neuman/dataset/persona/controllo_scala.txt \
        data/neuman/dataset/persona/controllo_sagome.txt output/progetto/persona/controllo_sagome.jpg \
        -C $D persona/output/sparse persona/output/smpl_output_optimized.pkl persona/output/alignments.npy \
        persona/output/images persona/output/segmentations persona/fotogrammi_video.txt -C ~ log_persona &&
    gcloud storage cp -q ~/risultati_persona.tar $B/ &&
    [ "$(gcloud storage hash ~/risultati_persona.tar --skip-md5 --format='value(crc32c_hash)')" = \
      "$(gcloud storage objects describe $B/risultati_persona.tar --format='value(crc32c_hash)')" ]
}
riprova carica 3 carica
if [ -s $L/falliti.txt ]; then
    stato "FINITO CON ERRORI: $(tr '\n' ' ' < $L/falliti.txt)(la VM resta accesa)"
else
    stato "FATTO: risultati_persona.tar nel bucket, CRC32C controllato (la VM resta accesa)"
fi
