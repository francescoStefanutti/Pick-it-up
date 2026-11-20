#!/bin/bash
# Sulla mini VM "regia": solo T4. Ogni 10 minuti prova ad accendere neuman-t4 (con la T4 gia' montata), fino al
# 20 novembre alle 20:00 ora italiana (19:00 UTC). Se parte, lancia catena_gpu.sh (riprende dalla fase 5) e la segue.
# Regola: se la catena scrive ERRORE e entro 30 minuti su neuman-t4 nessuno crea ~/non_spegnere, ferma la VM.
# A fine catena riuscita neuman-t4 si spegne da sola: la regia controlla e cancella se stessa.
# Se la T4 non si trova entro la scadenza, lascia neuman-t4 ferma e scrive lo stato. Registro ~/regia.log.
Z=europe-west4-c; VM=neuman-t4; IP=10.164.0.3
SCADENZA=$(date -u -d "2026-11-20 19:00" +%s)
SSH="ssh -i $HOME/.ssh/regia -o StrictHostKeyChecking=accept-new -o ConnectTimeout=30 -o BatchMode=yes franz17@$IP"
scrivi() { echo "$(date -u +%T) $1"; echo "$1 ($(date -u))" > ~/stato_regia.txt; }
leggi() { timeout 120 $SSH "cat ~/stato_piu.txt 2>/dev/null" 2>/dev/null | tail -1; }
stato_vm() { gcloud compute instances describe $VM --zone=$Z --format="value(status)" 2>/dev/null; }
scrivi "solo T4: provo ad accendere neuman-t4 ogni 10 minuti fino al 20/11 19:00 UTC"
n=0
while [ "$(stato_vm)" != "RUNNING" ]; do
    [ "$(date +%s)" -ge "$SCADENZA" ] && { scrivi "nessuna T4 entro la scadenza: neuman-t4 resta ferma"; exit 1; }
    n=$((n + 1))
    gcloud compute instances start $VM --zone=$Z --quiet > /dev/null 2>&1
    [ "$(stato_vm)" = "RUNNING" ] && break
    echo "$(date -u +%T) tentativo $n: T4 non disponibile"; sleep 600
done
scrivi "neuman-t4 accesa con la T4 (tentativo $n)"; sleep 60
timeout 300 $SSH 'rm -f ~/non_spegnere; nvidia-smi -L; tmux new-session -d -s gpu "~/catena_gpu.sh > ~/catena_gpu.log 2>&1; exec bash"; sleep 5; tmux ls | grep gpu'
prec=""
while true; do
    s=$(leggi)
    if [ -z "$s" ]; then
        if [ "$(stato_vm)" = "TERMINATED" ]; then
            [[ "$prec" == FATTO* || "$prec" == "10 pacchetto"* ]] && break
            scrivi "neuman-t4 spenta senza FATTO (ultimo stato: $prec)"; exit 1
        fi
    elif [ "$s" != "$prec" ]; then echo "$(date -u +%T) neuman: $s"; prec="$s"; fi
    case "$s" in ERRORE*)
        scrivi "ERRORE nella catena: fermo neuman-t4 tra 30 minuti se nessuno crea ~/non_spegnere"
        sleep 1800
        if timeout 120 $SSH "test -f ~/non_spegnere"; then scrivi "trovato ~/non_spegnere: lascio neuman-t4 accesa"; exit 1; fi
        gcloud compute instances stop $VM --zone=$Z --quiet > /dev/null 2>&1
        scrivi "ERRORE nella catena: neuman-t4 fermata (ultimo stato: $s)"; exit 1;;
    esac
    sleep 180
done
scrivi "catena finita, neuman-t4 ferma: cancello la mini VM"
gcloud compute instances delete regia --zone=us-central1-a --quiet
