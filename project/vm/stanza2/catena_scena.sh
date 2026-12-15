#!/bin/bash
# Sulla VM con la GPU (L4 o T4), in tmux: addestra le due scene gsplat di stanza2 (A = stanza con gli oggetti,
# B = tavolo vuoto) e mette i risultati nel bucket. Non dipende dal PC: la VM si spegne da sola.
#   1. dati e codice dal bucket (stanza2/stanza2_dati.tar: progetto/ + modello COLMAP in metri + immagini raddrizzate),
#      ambiente cv (progetto/vm/installa_cv.sh);
#   2. addestramento di A e poi di B (addestra_scena.py, 30.000 passi, 1080x1928, checkpoint ogni 5.000 passi), con
#      la memoria della GPU registrata ogni 30 s; dopo ognuno i risultati vanno subito nel bucket (CRC32C controllato);
#   3. FATTO: la VM si spegne. ERRORE: si spegne dopo 30 minuti, se nessuno crea ~/non_spegnere.
# Stato in ~/stato_scena.txt, copiato nel bucket (stanza2/stato_scena.txt) con la coda del log ogni 5 minuti.
# Sicurezza: spegnimento forzato dopo MAX_ORE ore comunque (si annulla con: sudo shutdown -c).
# Uso: tmux new -d -s scena "bash ~/catena_scena.sh"
B=gs://project-bb123540-8764-40b7-81a-risultati-neuman/stanza2
STATO=~/stato_scena.txt
MAX_ORE=9                     # con la T4 A + B possono richiedere ~5 ore; con la L4 ne basterebbero 6
cd ~

stato() { echo "$1 ($(date -u))" | tee -a ~/catena_scena.log > $STATO; gcloud storage cp -q $STATO $B/stato_scena.txt > /dev/null 2>&1; }
errore() {
    stato "ERRORE: $1"
    sleep 1800
    if [ -f ~/non_spegnere ]; then stato "ERRORE: $1 (resto accesa: c'e' ~/non_spegnere)"; exit 1; fi
    sudo shutdown -h now; exit 1
}
# integrita': CRC32C (i file grandi si caricano a pezzi, "composite", e per questi il bucket non ha l'MD5)
crc() { gcloud storage hash "$1" --skip-md5 --format="value(crc32c_hash)"; }
crc_bucket() { gcloud storage objects describe "$1" --format="value(crc32c_hash)"; }
carica() {   # carica $1 nel bucket come $2 e confronta il CRC32C locale con quello del bucket
    gcloud storage cp -q "$1" "$B/$2" || return 1
    [ -n "$(crc "$1")" ] && [ "$(crc "$1")" = "$(crc_bucket "$B/$2")" ]
}

sudo shutdown -h +$((MAX_ORE * 60)) "spegnimento di sicurezza della catena" 2> /dev/null
( while true; do                                                  # stato e coda del log nel bucket, ogni 5 minuti
      { cat $STATO; tail -n 3 ~/addestra_*.log 2> /dev/null; } > ~/stato_esteso.txt
      gcloud storage cp -q ~/stato_esteso.txt $B/stato_scena.txt > /dev/null 2>&1
      sleep 300
  done ) &

# 1. dati, codice, ambiente
stato "scarico dati e codice"
gcloud storage cp -q $B/stanza2_dati.tar ~/ || errore "download di stanza2_dati.tar"
[ -n "$(crc ~/stanza2_dati.tar)" ] && [ "$(crc ~/stanza2_dati.tar)" = "$(crc_bucket $B/stanza2_dati.tar)" ] \
    || errore "CRC32C di stanza2_dati.tar diverso"
mkdir -p ~/ml-hugs/export && tar -xf ~/stanza2_dati.tar -C ~/ml-hugs && rm ~/stanza2_dati.tar || errore "estrazione"
stato "installo l'ambiente cv"
bash ~/ml-hugs/progetto/vm/installa_cv.sh > ~/installa_cv.log 2>&1 || errore "installazione (vedi ~/installa_cv.log)"
nvidia-smi --query-gpu=name,memory.total,driver_version --format=csv,noheader >> ~/catena_scena.log || errore "nvidia-smi"
source ~/miniconda3/etc/profile.d/conda.sh && conda activate cv
cd ~/ml-hugs

# 2. addestramenti, uno dopo l'altro
for C in A B; do
    stato "addestramento $C"
    nvidia-smi --query-gpu=timestamp,memory.used,memory.total,utilization.gpu --format=csv -l 30 > ~/gpu_$C.csv &
    SMI=$!
    CARTELLA=$C python -u -m progetto.scena.addestra_scena > ~/addestra_$C.log 2>&1
    CODICE=$?
    kill $SMI
    [ $CODICE -eq 0 ] || errore "addestramento $C, codice $CODICE (vedi ~/addestra_$C.log)"
    stato "carico i risultati di $C"
    tar -cf ~/risultati_$C.tar export/stanza2_scena_gsplat_$C.npz export/stanza2_correzione_colore_$C.npz \
        output/progetto/scena/stanza2_*_gsplat_$C.png -C ~ addestra_$C.log gpu_$C.csv || errore "pacchetto di $C"
    carica ~/risultati_$C.tar risultati_$C.tar || errore "caricamento di risultati_$C.tar nel bucket"
done

# 3. fine
carica ~/catena_scena.log catena_scena.log
stato "FATTO: risultati_A.tar e risultati_B.tar nel bucket, CRC32C controllati; spengo"
sudo shutdown -h now
