#!/bin/bash
# clicca_e_anima.sh - the whole stanza2 chain, from the click on the object to the video of the avatar picking it up.
#
# Usage, from the ml-hugs folder:
#     bash progetto/clicca_e_anima.sh <object name>                e.g.: bash progetto/clicca_e_anima.sh flacone
#     MASCHERE_PRONTE=1 bash progetto/clicca_e_anima.sh <name>      skips the click and SAM 2 (masks already in data/stanza2/maschere/<name>/)
# The name is only used for the masks folder: the object is the one that is clicked.
#
# Steps and conda environments (the three environments talk to each other only through the files in export/):
#   1. sam2  maschere.py          click on the first photo of A (the view the video starts from), SAM 2 propagates the
#                                 mask to one photo every 4
#   2. cv    voto_visibilita.py   3D selection -> export/stanza2_selezione.npy (contract of the chain)
#   3. hugs  posiziona.py         avatar behind the table, in front of the centre of the selection
#   4. cv    localizza.py, rimuovi.py, riempi.py
#   5. hugs  sequenza.py, veste.py   arm poses and avatar Gaussians in every pose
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
