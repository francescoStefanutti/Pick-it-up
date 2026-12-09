#!/bin/bash
# clicca_e_anima.sh - tutta la catena di stanza2, dal clic sull'oggetto al video dell'avatar che lo prende.
#
# Uso, dalla cartella ml-hugs:
#     bash progetto/clicca_e_anima.sh <nome dell'oggetto>          es.: bash progetto/clicca_e_anima.sh flacone
#     MASCHERE_PRONTE=1 bash progetto/clicca_e_anima.sh <nome>      salta clic e SAM 2 (maschere gia' in data/stanza2/maschere/<nome>/)
# Il nome serve solo per la cartella delle maschere: l'oggetto e' quello cliccato.
#
# Passi e ambienti conda (i tre ambienti si parlano solo attraverso i file in export/):
#   1. sam2  maschere.py          clic sulla prima foto di A (la vista con cui comincia il video), SAM 2 propaga la
#                                 maschera a una foto ogni 4
#   2. cv    voto_visibilita.py   selezione 3D -> export/stanza2_selezione.npy (contratto della catena)
#   3. hugs  posiziona.py         avatar dietro il tavolo, davanti al centro della selezione
#   4. cv    localizza.py, rimuovi.py, riempi.py
#   5. hugs  sequenza.py, veste.py   pose del braccio e gaussiane dell'avatar in ogni posa
#   6. cv    video.py
set -e
OGGETTO=${1:?"manca il nome dell'oggetto, es.: bash progetto/clicca_e_anima.sh borraccia"}
MASCHERE=data/stanza2/maschere/$OGGETTO

source ~/miniconda3/etc/profile.d/conda.sh
passo() { echo; echo "=== $1 ==="; }

if [ "$MASCHERE_PRONTE" != "1" ]; then
    passo "1. clic e maschere (SAM 2)"
    conda activate sam2
    DISPOSITIVO=cuda OGGETTO=$OGGETTO python -m progetto.selezione.maschere
fi

passo "2. selezione 3D (voto con visibilita')"
conda activate cv
python -m progetto.selezione.voto_visibilita "$MASCHERE"
N=$(python -c "import numpy as np; print(int(np.load('export/stanza2_selezione_visibilita.npy').sum()))")
if [ "$N" -eq 0 ]; then
    echo "il voto non ha scelto nessuna gaussiana: controlla le maschere in $MASCHERE (clic sull'oggetto giusto?)"
    exit 1
fi
cp export/stanza2_selezione_visibilita.npy export/stanza2_selezione.npy

passo "3. avatar davanti all'oggetto"
conda activate hugs
python -m progetto.trasporto.posiziona

passo "4. localizzazione, rimozione, riempimento"
conda activate cv
python -m progetto.localizzazione.localizza
python -m progetto.rimozione.rimuovi
python -m progetto.riempimento.riempi

passo "5. pose e avatar vestito"
conda activate hugs
python -m progetto.trasporto.sequenza
python -m progetto.trasporto.veste

passo "6. video"
conda activate cv
python -m progetto.trasporto.video
