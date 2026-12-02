# The avatar picks up the clicked object

Final project for the Computer Vision course (Master's degree), by a team of two students.

From a video we reconstruct a room — a table, some objects and a person — with 3D Gaussian Splatting.
The user clicks an object in a frame, and the person's avatar picks it up from the table and lifts it.

The avatar comes from [HUGS: Human Gaussian Splats](https://github.com/apple/ml-hugs) (Apple, CVPR 2024),
used almost unchanged. This repository starts from a copy of `apple/ml-hugs`; our code lives in `progetto/`.
The original HUGS README is kept in [README_HUGS.md](README_HUGS.md).

## Pipeline

The core of the project is the vision part:

1. **3D selection**: from the 2D masks of SAM 2 to the Gaussians of the object, with three methods:
   simple voting, visibility-aware voting, and weighted voting based on the FlashSplat model.
2. **Localization**: PCA on the selected Gaussians, giving center, size, main axis and grasp point.
3. **Removal**: delete the object and fill the table using a capture of the empty table.
4. **Evaluation**: IoU of the selection, position error in cm, PSNR/SSIM/LPIPS of the table after removal.

Smaller parts: the arm motion (inverse kinematics) and the transport of the object
(μ → Rμ + t, Σ → RΣRᵀ, relative to the moment of contact, base color only).

## Repository layout

```
progetto/                 our code: a Python package (folder names and comments are in Italian)
  comune/                 shared code: loading exported .npz files, cameras, rendering with gsplat
  esportazione/           export from HUGS: Gaussians, cameras, images and poses (hugs environment)
  dati/                   data package for the 3D selection: depth maps, images, notes (cv environment)
  selezione/              3D selection (voting methods)
  localizzazione/         localization with PCA
  rimozione/              object removal and table filling
  valutazione/            evaluation metrics
  trasporto/              arm IK and object transport
hugs/ scripts/ cfg_files/ submodules/ main.py
                          HUGS by Apple, unchanged except for small fixes listed in CLAUDE.md
NOTE.md                   development log, one entry per task (Italian)
CLAUDE.md                 project context for Claude Code (Italian)
README_HUGS.md            original HUGS README: installation and data download
```

## Setup

Clone with the submodules (the Gaussian rasterizer used by HUGS):

```bash
git clone --recursive https://github.com/francescoStefanutti/gaussian-splatting-hugs.git
```

We use two conda environments, which exchange data through `.npz` files:

- **`hugs`**: Python 3.8, PyTorch 1.13.1 + CUDA 11.7, plus the rasterizer and `simple-knn` from `submodules/`.
  Follow [README_HUGS.md](README_HUGS.md). On an RTX 40-series GPU compile the extensions with
  `TORCH_CUDA_ARCH_LIST="8.6+PTX"`, because CUDA 11.7 does not know that architecture.
- **`cv`**: our code, with a recent PyTorch and gsplat (prebuilt wheel, no compilation needed):

  ```bash
  conda create -n cv python=3.10 -y && conda activate cv
  pip install torch==2.4.1 torchvision==0.19.1 --index-url https://download.pytorch.org/whl/cu124
  pip install 'https://github.com/nerfstudio-project/gsplat/releases/download/v1.5.3/gsplat-1.5.3%2Bpt24cu124-cp310-cp310-linux_x86_64.whl' imageio matplotlib
  ```

Tested on WSL2 (Ubuntu 22.04) with an RTX 4060 Laptop GPU (8 GB).

## Data (not in this repository)

Their licenses do not allow redistribution, so data and models are never committed
(`data/`, `output/`, `export/`, `*.pth`, `*.npz` are in `.gitignore`). Each team member downloads them:

- **SMPL** v1.1.0 and the UV obj file: register at [smpl.is.tue.mpg.de](https://smpl.is.tue.mpg.de/), then
  put them in `data/smpl/` as described in [README_HUGS.md](README_HUGS.md).
- **NeuMan dataset and HUGS pretrained models**: `bash scripts/prepare_data_models.sh`.
  Then, in `output/pretrained_models/lab/config_train.yaml`, set `human.name: hugs_trimlp`
  (the released file says `hugs_triplane`, an internal name).
- **AMASS** (SFU and MPI_mosh subsets, only for animations): register at [amass.is.tue.mpg.de](https://amass.is.tue.mpg.de/).

The data package for the 3D selection (scene Gaussians, cameras, real images and depth maps for 57 frames of `lab`)
is shared separately; its content is described in [progetto/dati/LEGGIMI_pacchetto.md](progetto/dati/LEGGIMI_pacchetto.md).

## Usage

Run everything from the repository root with `python -m`, so that modules can import each other
(for example `from progetto.comune.render_gsplat import render`).

```bash
# hugs environment: export from the pretrained models
conda activate hugs
python -m progetto.esportazione.export_gaussians -o output/pretrained_models/lab               # frames 2 and 27
python -m progetto.esportazione.export_gaussians -o output/pretrained_models/lab --fotogrammi  # scene + 57 frames

# cv environment: our code
conda activate cv
python -m progetto.comune.render_gsplat export/lab_f000.npz export/lab_f005.npz --bonus  # gsplat vs HUGS
python -m progetto.dati.prepara_pacchetto                                               # data package
```

## Status

- [x] HUGS pretrained models evaluated on `lab` (PSNR 26.0, SSIM 0.92, LPIPS 0.07)
- [x] Gaussians exported from HUGS; gsplat renderer matching HUGS (PSNR ~60 dB), with depth
- [x] Data package for the 3D selection
- [ ] 3D selection: simple, visibility-aware and FlashSplat-weighted voting
- [ ] Localization, removal, evaluation, avatar

## Working together

- Pull before starting (`git pull --rebase`), make small commits with clear messages, push often.
- Each part has its own folder, so we rarely edit the same files; shared functions go in `progetto/comune/`.
- At the end of each task, add an entry at the bottom of `NOTE.md`.
- Never commit data, models or outputs.

## Credits

- [HUGS](https://github.com/apple/ml-hugs) by Apple: see [LICENSE](LICENSE) and [ACKNOWLEDGEMENTS](ACKNOWLEDGEMENTS).
- [3D Gaussian Splatting](https://github.com/graphdeco-inria/gaussian-splatting) rasterizer by Inria (submodule, with its own license).
- [gsplat](https://github.com/nerfstudio-project/gsplat), [SAM 2](https://github.com/facebookresearch/sam2),
  [FlashSplat](https://github.com/florinshen/FlashSplat).
