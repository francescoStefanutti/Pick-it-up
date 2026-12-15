#!/bin/bash
# Sulla VM (utente scena): ambiente conda "4dh" con HMR 2.0 di 4D-Humans (solo la stima della posa per immagine:
# niente rilevatore ViTDet, il riquadro della persona viene dalle maschere di NeuMan; niente tracciamento PHALP).
# Pesi: hmr2_data.tar.gz (circa 2-3 GB) in ~/.cache/4DHumans; SMPL neutro copiato dal nostro data/smpl.
# Uso: bash ~/ml-hugs/progetto/vm/persona/installa_4dhumans.sh > ~/log_persona/installa_4dhumans.log 2>&1
set -e
source ~/miniconda3/etc/profile.d/conda.sh
[ -d ~/4D-Humans ] || git clone -q https://github.com/shubham-goel/4D-Humans.git ~/4D-Humans
if ! conda env list | grep -q "^4dh "; then
    conda create -y -q -n 4dh --override-channels -c conda-forge python=3.10
fi
conda activate 4dh
pip install -q torch==2.1.2 torchvision==0.16.2 --index-url https://download.pytorch.org/whl/cu118
pip install -q --no-build-isolation 'chumpy @ git+https://github.com/mattloper/chumpy'   # non si compila con l'isolamento di pip
cd ~/4D-Humans && pip install -q --no-build-isolation -e . 'numpy<2'   # torch 2.1 non regge numpy 2
python - <<'EOF'
import os, shutil
from hmr2.configs import CACHE_DIR_4DHUMANS
from hmr2.models import download_models, DEFAULT_CHECKPOINT
download_models(CACHE_DIR_4DHUMANS)
d = os.path.join(CACHE_DIR_4DHUMANS, "data/smpl"); os.makedirs(d, exist_ok=True)
shutil.copy(os.path.expanduser("~/ml-hugs/data/smpl/SMPL_NEUTRAL.pkl"), os.path.join(d, "SMPL_NEUTRAL.pkl"))
print("checkpoint:", DEFAULT_CHECKPOINT, os.path.exists(DEFAULT_CHECKPOINT))
EOF
du -sh ~/.cache/4DHumans
python -c "import torch; from hmr2.models import load_hmr2, DEFAULT_CHECKPOINT; m, c = load_hmr2(DEFAULT_CHECKPOINT); print('HMR 2.0 caricato, GPU', torch.cuda.is_available())"
echo FATTO
