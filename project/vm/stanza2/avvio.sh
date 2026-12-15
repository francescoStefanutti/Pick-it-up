#!/bin/bash
# Script di avvio della VM (metadato startup-script, gira come root a ogni accensione): la prima volta crea l'utente
# scena, aspetta che il driver NVIDIA risponda, scarica catena_scena.sh dal bucket e la avvia in tmux come scena.
# Cosi' la catena parte da sola appena la VM esiste, senza collegarsi dal PC. Alle accensioni successive non fa nulla.
B=gs://project-bb123540-8764-40b7-81a-risultati-neuman/stanza2
[ -f /var/lib/catena_avviata ] && exit 0
touch /var/lib/catena_avviata
shutdown -h +600 "sicurezza dello script di avvio"                    # in ogni caso; la catena lo riprogramma
id scena > /dev/null 2>&1 || useradd -m -s /bin/bash scena
echo "scena ALL=(ALL) NOPASSWD:ALL" > /etc/sudoers.d/scena            # serve a shutdown e apt nella catena
for i in $(seq 90); do nvidia-smi > /dev/null 2>&1 && break; sleep 10; done   # driver: al massimo 15 minuti
for i in $(seq 30); do command -v tmux > /dev/null && break; DEBIAN_FRONTEND=noninteractive apt-get install -y -qq tmux \
    > /dev/null 2>&1 || sleep 20; done                                  # apt puo' essere occupato al primo avvio
sudo -u scena -i gcloud storage cp -q $B/catena_scena.sh /home/scena/
# tmux in un servizio a parte che resta attivo: lanciato direttamente da qui, systemd lo chiuderebbe alla fine di
# questo script (tutti i processi dello script di avvio vengono terminati con lui; successo il 24 novembre)
systemd-run --unit=catena-scena --uid=scena --setenv=HOME=/home/scena --working-directory=/home/scena \
    -p RemainAfterExit=yes tmux new -d -s scena "bash /home/scena/catena_scena.sh"
sleep 60
if ! sudo -u scena tmux has-session -t scena 2> /dev/null; then                # la catena non e' partita
    echo "ERRORE: la catena non e' partita ($(date -u))" > /tmp/stato_scena.txt
    sudo -u scena gcloud storage cp -q /tmp/stato_scena.txt $B/stato_scena.txt
    shutdown -h +30 "la catena non e' partita"
fi
