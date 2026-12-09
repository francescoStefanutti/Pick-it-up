#!/bin/bash
# Sulla VM: ambiente conda cv come sul PC (Python 3.10, PyTorch 2.4.1 + CUDA 12.4 dalle wheel di pip, gsplat 1.5.3
# precompilato), senza usare la GPU. Su una VM nuova installa prima tmux e Miniconda. Se c'e' l'ambiente hugs (con
# cuobjdump), controlla anche per quali architetture e' compilato gsplat (sm_75 per la T4; la L4 e' sm_89 e usa sm_86).
set -e
command -v tmux > /dev/null || sudo DEBIAN_FRONTEND=noninteractive apt-get install -y -qq tmux > /dev/null
if [ ! -d ~/miniconda3 ]; then
    wget -q https://repo.anaconda.com/miniconda/Miniconda3-py310_24.9.2-0-Linux-x86_64.sh -O ~/miniconda.sh
    bash ~/miniconda.sh -b -p ~/miniconda3 && rm ~/miniconda.sh
fi
source ~/miniconda3/etc/profile.d/conda.sh
conda create -y -n cv --override-channels -c conda-forge python=3.10
conda activate cv
pip install torch==2.4.1 torchvision==0.19.1 --index-url https://download.pytorch.org/whl/cu124
pip install 'https://github.com/nerfstudio-project/gsplat/releases/download/v1.5.3/gsplat-1.5.3%2Bpt24cu124-cp310-cp310-linux_x86_64.whl' imageio matplotlib
python -c "import torch, gsplat; print('torch', torch.__version__, torch.version.cuda, 'gsplat', gsplat.__version__)"
SO=$(python -c "import gsplat, os, glob; print(glob.glob(os.path.dirname(gsplat.__file__) + '/csrc*.so')[0])")
echo "libreria: $SO"
if [ -x ~/miniconda3/envs/hugs/bin/cuobjdump ]; then
    ~/miniconda3/envs/hugs/bin/cuobjdump --list-elf "$SO" | grep -o "sm_[0-9]*" | sort | uniq -c
    ~/miniconda3/envs/hugs/bin/cuobjdump --list-ptx "$SO" | grep -o "sm_[0-9]*" | sort | uniq -c || true
fi
echo "INSTALLAZIONE CV FINITA"
