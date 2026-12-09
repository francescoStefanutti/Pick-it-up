#!/bin/bash
# Aspetta il checkpoint del passo 10.000 del riaddestramento di A, poi ferma l'addestramento (memoria della T4) e
# riparte da li' con il tetto di 7 milioni di gaussiane; il log della prima parte resta in addestra_A_denso_parte1.log.
C=~/ml-hugs/output/progetto/scena/ckpt_stanza2_A_denso/passo_010000.pt
until [ -f $C ] && grep -q "checkpoint salvato: passo 10000" ~/addestra_A_denso.log; do sleep 30; done
sleep 20
tmux kill-session -t addestra; sleep 5; pkill -u scena -f "progetto.scena.addestra_scena"; sleep 5
mv ~/addestra_A_denso.log ~/addestra_A_denso_parte1.log
tmux new -d -s addestra "RIPRENDI=1 MAX_GAUSSIANE=7000000 bash ~/catena_addestra_denso.sh"
echo "ripreso dal passo 10000 con il tetto ($(date -u))" >> ~/catena_addestra_denso.log
