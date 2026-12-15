#!/bin/bash
# Su una VM nuova (immagine Deep Learning VM di Google, Ubuntu 22.04, driver NVIDIA "open" 580: va con la T4,
# NON con V100 o P4): pacchetti di sistema, Miniconda e ambiente conda hugs come sul PC.
# Python 3.8, PyTorch 1.13.1 + CUDA 11.7, compilatore CUDA 11.7 dentro l'ambiente, estensioni di HUGS per
# sm_70 e sm_75. Canali solo pytorch, nvidia e conda-forge (niente canale defaults di Anaconda).
# Problemi gia' incontrati e risolti qui: g++ mancante, libGL mancante per open3d, ffmpeg per i video di HUGS,
# MKL 2024 incompatibile con PyTorch 1.13 (undefined symbol iJIT_NotifyEvent).
# Uso: dalla cartella ml-hugs copiata sulla VM (con submodules/), bash progetto/vm/installa_hugs.sh
set -e
sudo DEBIAN_FRONTEND=noninteractive apt-get install -y -qq build-essential libgl1 libglib2.0-0 ffmpeg tmux > /dev/null
if [ ! -d ~/miniconda3 ]; then
    wget -q https://repo.anaconda.com/miniconda/Miniconda3-py38_23.11.0-2-Linux-x86_64.sh -O ~/miniconda.sh
    bash ~/miniconda.sh -b -p ~/miniconda3 && rm ~/miniconda.sh
fi
source ~/miniconda3/etc/profile.d/conda.sh
C="--override-channels"
conda create -y -n hugs $C -c conda-forge python=3.8
conda activate hugs
conda install -y $C -c pytorch -c nvidia -c conda-forge pytorch==1.13.1 torchvision==0.14.1 torchaudio==0.13.1 pytorch-cuda=11.7
conda install -y $C -c "nvidia/label/cuda-11.7.1" cuda-toolkit
conda install -y $C -c conda-forge "mkl<2024.1"
export CUDA_HOME=$CONDA_PREFIX
pip install fvcore iopath
pip install --no-index --no-cache-dir pytorch3d -f https://dl.fbaipublicfiles.com/pytorch3d/packaging/wheels/py38_cu117_pyt1131/download.html
export TORCH_CUDA_ARCH_LIST="7.0;7.5"
rm -rf submodules/diff-gaussian-rasterization/build submodules/simple-knn/build submodules/*/*.egg-info
pip install --no-build-isolation --no-cache-dir submodules/diff-gaussian-rasterization
pip install --no-build-isolation --no-cache-dir submodules/simple-knn
pip install -r requirements.txt
pip install git+https://github.com/mattloper/chumpy.git
python -c "
import torch, pytorch3d, diff_gaussian_rasterization, simple_knn._C, smplx, open3d
print('torch', torch.__version__, 'cuda', torch.version.cuda, torch.cuda.is_available())"
echo "AMBIENTE hugs PRONTO"
