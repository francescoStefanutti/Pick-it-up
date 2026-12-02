#!/bin/bash
# Sul PC: prova a creare la VM con la GPU finche' non ci riesce (le GPU spesso sono esaurite, STOCKOUT): a ogni giro
# tutte le zone, prima L4 (g2-standard-4) in Europa e negli Stati Uniti, poi T4 (n1-standard-4); un giro ogni
# ATTESA_MIN minuti, al massimo ORE_MAX ore. La VM nasce con avvio.sh come script di avvio: la catena parte da sola,
# quindi appena la VM esiste il PC non serve piu'.
# Uso: bash progetto/vm/stanza2/crea_vm.sh > crea_vm.log 2>&1
ATTESA_MIN=10; ORE_MAX=4
DIR=$(dirname "$0")
L4="europe-west4-c europe-west4-a europe-west4-b europe-west1-b europe-west1-c europe-west2-a europe-west2-b
    europe-west3-a europe-west3-b europe-west6-b europe-west6-c us-central1-a us-central1-b us-central1-c us-east4-a
    us-east4-c us-east1-b us-east1-c us-east1-d us-west1-a us-west1-b us-west1-c us-west4-a us-west4-c"
T4="europe-west4-c europe-west4-a europe-west4-b europe-west1-b europe-west1-c europe-west1-d europe-west2-a
    europe-west2-b europe-west3-b europe-central2-b europe-central2-c us-central1-a us-central1-b us-central1-c
    us-central1-f us-east1-c us-east1-d us-east4-a us-east4-b us-east4-c us-west1-a us-west1-b"
COMUNE="--maintenance-policy=TERMINATE --provisioning-model=STANDARD --image-family=common-cu129-ubuntu-2204-nvidia-580
    --image-project=deeplearning-platform-release --boot-disk-size=100GB --boot-disk-type=pd-balanced --scopes=storage-rw
    --metadata=install-nvidia-driver=True --metadata-from-file=startup-script=$DIR/avvio.sh"
prova() {   # prova NOME ZONA OPZIONI...: 0 se la VM e' creata
    local out; out=$(gcloud compute instances create "$1" --zone="$2" "${@:3}" $COMUNE 2>&1)
    if echo "$out" | grep -q RUNNING; then echo "$(date +%T) CREATA $1 in $2"; return 0; fi
    echo "$(date +%T) $1 $2: $(echo "$out" | grep -o -E "STOCKOUT|not have enough resources|Quota [^.]*|ZONE_RESOURCE_POOL_EXHAUSTED" | head -1)"
    return 1
}
fine=$(( $(date +%s) + ORE_MAX * 3600 ))
while [ $(date +%s) -lt $fine ]; do
    for Z in $L4; do prova scena-l4 $Z --machine-type=g2-standard-4 && exit 0; done
    for Z in $T4; do prova scena-t4 $Z --machine-type=n1-standard-4 --accelerator=type=nvidia-tesla-t4,count=1 && exit 0; done
    echo "$(date +%T) nessuna GPU libera: riprovo tra $ATTESA_MIN minuti"
    sleep $((ATTESA_MIN * 60))
done
echo "$(date +%T) NESSUNA VM CREATA in $ORE_MAX ore"; exit 1
