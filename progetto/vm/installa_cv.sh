#!/bin/bash
# Sulla VM: ambiente conda cv come sul PC (Python 3.10, PyTorch 2.4.1 + CUDA 12.4 dalle wheel di pip, gsplat 1.5.3
# precompilato), senza usare la GPU. Controlla anche per quali architetture e' compilato gsplat (serve la 7.5).
set -e
source ~/miniconda3/etc/profile.d/conda.sh
conda create -y -n cv --override-channels -c conda-forge python=3.10
conda activate cv
pip install torch==2.4.1 torchvision==0.19.1 --index-url https://download.pytorch.org/whl/cu124
pip install 'https://github.com/nerfstudio-project/gsplat/releases/download/v1.5.3/gsplat-1.5.3%2Bpt24cu124-cp310-cp310-linux_x86_64.whl' imageio matplotlib
python -c "import torch, gsplat; print('torch', torch.__version__, torch.version.cuda, 'gsplat', gsplat.__version__)"
SO=$(python -c "import gsplat, os, glob; print(glob.glob(os.path.dirname(gsplat.__file__) + '/csrc*.so')[0])")
echo "libreria: $SO"
~/miniconda3/envs/hugs/bin/cuobjdump --list-elf "$SO" | grep -o "sm_[0-9]*" | sort | uniq -c
~/miniconda3/envs/hugs/bin/cuobjdump --list-ptx "$SO" | grep -o "sm_[0-9]*" | sort | uniq -c || true
echo "INSTALLAZIONE CV FINITA"
