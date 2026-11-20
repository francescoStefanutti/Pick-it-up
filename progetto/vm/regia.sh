#!/bin/bash
# Sulla mini VM di controllo (e2-micro, account di servizio con compute.instanceAdmin.v1 sul progetto e
# storage.objectAdmin sul bucket): segue la catena sulla VM con la GPU fino alla fine.
# Uso: regia.sh FILE_DI_STATO PACCHETTO   (percorsi sulla VM con la GPU, es. ~/stato_piu.txt ~/risultati_piu.tar)
# - FATTO: carica ~/risultati_piu.tar nel bucket (europe-west4) e confronta l'MD5; poi ferma neuman-t4, toglie la
#   T4 (cosi' si riaccende anche senza GPU) e cancella se stessa. Se il caricamento fallisce: ferma e toglie la T4
#   lo stesso, ma la mini VM resta (per riprovare).
# - ERRORE: se entro 30 minuti nessuno crea ~/non_spegnere su neuman-t4, la ferma e toglie la T4.
Z=europe-west4-c; PR=project-bb123540-8764-40b7-81a; VM=neuman-t4; IP=10.164.0.3   # da adattare a una VM nuova
STATO=${1:-"~/stato_piu.txt"}; PACCHETTO=${2:-"~/risultati_piu.tar"}
SSH="ssh -i $HOME/.ssh/regia -o StrictHostKeyChecking=accept-new -o ConnectTimeout=30 -o BatchMode=yes franz17@$IP"
scrivi() { echo "$(date -u +%T) $1"; echo "$1 ($(date -u))" > ~/stato_regia.txt; }
leggi() { timeout 120 $SSH "cat $STATO 2>/dev/null" 2>/dev/null | tail -1; }
stato_vm() { gcloud compute instances describe $VM --zone=$Z --format="value(status)" 2>/dev/null; }
ferma_e_togli_gpu() {
    gcloud compute instances stop $VM --zone=$Z --quiet > /dev/null 2>&1
    T=$(gcloud auth print-access-token)
    curl -s -X POST -H "Authorization: Bearer $T" -H "Content-Type: application/json" -d '{"guestAccelerators": []}' \
        "https://compute.googleapis.com/compute/v1/projects/$PR/zones/$Z/instances/$VM/setMachineResources" > /dev/null
    sleep 30
    echo "$(date -u +%T) neuman-t4: $(stato_vm), GPU: $(gcloud compute instances describe $VM --zone=$Z --format='value(guestAccelerators)')"
}
scrivi "seguo la catena fino alla fine"
prec=""
while true; do
    s=$(leggi)
    [ -n "$s" ] && [ "$s" != "$prec" ] && { echo "$(date -u +%T) neuman: $s"; prec="$s"; }
    case "$s" in
        FATTO*)
            scrivi "catena finita: carico il pacchetto nel bucket"
            ok=1; for t in 1 2; do ~/carica_bucket.sh "$PACCHETTO" "$(basename $PACCHETTO)" && { ok=0; break; }; done
            ferma_e_togli_gpu
            if [ $ok -eq 0 ]; then
                scrivi "pacchetto nel bucket con MD5 verificato; neuman-t4 ferma senza GPU: cancello la mini VM"
                gcloud compute instances delete regia --zone=us-central1-a --quiet
            else
                scrivi "caricamento nel bucket FALLITO; neuman-t4 ferma senza GPU, la mini VM resta"
            fi
            exit 0;;
        ERRORE*)
            scrivi "ERRORE nella catena: fermo neuman-t4 tra 30 minuti se nessuno crea ~/non_spegnere"
            sleep 1800
            if timeout 120 $SSH "test -f ~/non_spegnere"; then scrivi "trovato ~/non_spegnere: lascio neuman-t4 accesa"; exit 1; fi
            ferma_e_togli_gpu; scrivi "ERRORE nella catena ($s): neuman-t4 ferma senza GPU"; exit 1;;
    esac
    if [ -z "$s" ] && [ "$(stato_vm)" = "TERMINATED" ]; then scrivi "neuman-t4 spenta da sola (ultimo stato: $prec)"; exit 1; fi
    sleep 180
done
