# The avatar picks up the clicked object

<p align="center"><img src="figure/demo.gif" width="360" alt="Demo: click on the bottle, SAM 2 mask, 3D selection, localization, the avatar grasps and lifts it"></p>

Final project for the Computer Vision course (Master's degree), by a team of two students.

**Report:** [report.pdf](report.pdf)

From phone videos we reconstruct a room — a table with three objects — with 3D Gaussian Splatting.
The user clicks an object in a frame; the object is selected in 3D, measured, removed from the table (the table is
filled in from a second video of the empty table), and a human avatar reaches over the table, grasps it and lifts it.

The avatar comes from [HUGS: Human Gaussian Splats](https://github.com/apple/ml-hugs) (Apple, CVPR 2024),
used almost unchanged. This repository starts from a copy of `apple/ml-hugs`; our code lives in `project/`
(file and folder names, comments and docstrings are in English; variable names, printed messages and notes are in Italian). The original HUGS README is kept in [README_HUGS.md](README_HUGS.md).

## Data

Three videos shot with a phone (4K, 30 fps), not included in the repository:

| Video | Content | Used for |
|---|---|---|
| A | the room with the table and three objects (box, bottle, soap dispenser) | scene Gaussians, selection |
| B | the same table, empty, same session | filling the table after removal |
| C | a person, filmed from all sides | avatar (HUGS) |

A and B are registered together in a single COLMAP model, so they share the same world; the model is brought to
metres with the table, measured with a tape (origin at a table corner, z up).

## Pipeline

```
A, B videos ─► sharpest frames ─► joint COLMAP (A+B) ─► metric scale from the table ─► dense depth (A)
            ─► Gaussian scene of A (gsplat, depth-supervised) and of the empty table B
click on A/00000 ─► SAM 2 masks ─► 3D selection (voting) ─► localization (PCA)
                 ─► removal + filling from B ─► avatar placement, arm IK, transport ─► video
```

The core of the project is the vision part:

1. **3D selection** — SAM 2 propagates the clicked mask to one frame in four; each Gaussian of the scene is then
   labelled with one of three methods: *simple vote* (its center falls in the mask in at least half of the views
   that see it), *visibility-aware vote* (only views where it is not occluded, using rendered depth), and
   *weighted vote* (FlashSplat: contribution of the Gaussian to the pixels inside vs. outside the masks, obtained
   as the gradient of a render with constant colors).
2. **Localization** — table plane with RANSAC, PCA on the cleaned selection: center, size, main axis, grasp point.
3. **Removal and filling** — the object's Gaussians (plus a small margin) are deleted; the table patch underneath,
   never seen in A, is replaced by the Gaussians of the empty-table scene B in the same place.
4. **Evaluation** — IoU of the selection on held-out views, position and size errors against tape measurements;
   the filled table is evaluated qualitatively, from several views.

Smaller parts: the avatar is placed in front of the object, the arm reaches the grasp point with inverse kinematics
(Adam on the SMPL joint rotations), and the object follows the hand
(μ → Rμ + t, Σ → RΣRᵀ, relative to the moment of contact).

## Results

**Scene.** With dense depth supervision the Gaussian scene of A reaches 31.97 dB PSNR on 47 held-out views
(26.24 dB without it; floaters disappear in the views far from the training path).
Metric reference: table corners fit to the tape measurements within 0.1–0.2 cm.

**3D selection** (visibility-aware vote is the one used by the pipeline). IoU on held-out views, against the SAM 2
masks; the weighted IoU weights each Gaussian by its contribution to the rendered images.

| Object | Method | IoU | Weighted IoU | Center error | Height (tape) |
|---|---|---|---|---|---|
| bottle | simple | 0.951 | 0.906 | 1.3 cm | 26.4 (26.4) cm |
| | visibility | **0.954** | **0.910** | 1.3 cm | 26.3 cm |
| | weighted | 0.665 | 0.907 | 1.3 cm | 28.0 cm |
| box | simple | 0.960 | 0.906 | 0.7 cm | 9.4 (8.6) cm |
| | visibility | **0.963** | **0.910** | 0.6 cm | 8.9 cm |
| | weighted | 0.687 | 0.900 | 0.7 cm | 10.9 cm |
| dispenser | simple | 0.876 | 0.794 | 1.9 cm | 22.0 (22.3) cm |
| | visibility | **0.878** | **0.794** | 1.9 cm | 21.9 cm |
| | weighted | 0.627 | 0.772 | 1.9 cm | 22.2 cm |

The weighted vote discards almost transparent Gaussians, which lowers the plain IoU but not the weighted one.
It is also the most sensitive to SAM 2 losing the object: when the box leaves the frame and comes back, a single
click gives empty masks in 32 views and a weighted IoU of 0.39; a second click where the object re-enters fixes it.

## Repository layout

```
project/
  click_and_animate.sh  the whole chain, from the click to the video
  recordings/         sharpest frames from videos A and B
  colmap/             joint COLMAP of A and B; dense depth maps
  reference/          metric scale and reference frame from the measured table
  scene/              Gaussian scenes of A and B with gsplat
  package/            data package for the selection (images, cameras, depth)
  selection/          SAM 2 masks, the three voting methods, evaluation
  localization/       table plane and PCA of the selected object
  removal/            object removal
  filling/            filling the table from the empty-table scene
  transport/          avatar placement, arm IK, object transport, final video
  common/             shared code: gsplat rendering, metric cameras, SH rotation
  avatar_export/      Gaussians of the posed avatar from HUGS
  person/             avatar from video C: frames, checks of scale, silhouettes and training
  neuman/             NeuMan preprocessing (Dockerfile and fixes) and conversion to the HUGS format
  vm/                 scripts for the cloud GPU (T4) used for COLMAP, scene training, NeuMan and HUGS
                      (kept as they ran: they still use the old Italian paths, `progetto/...`)
hugs/ scripts/ cfg_files/ submodules/ main.py
                      HUGS by Apple, with small fixes listed in NOTE.md
NOTE.md               development log, one entry per task (Italian)
README_HUGS.md        original HUGS README
```

## Setup

Clone with the submodules (the Gaussian rasterizer used by HUGS):

```bash
git clone --recursive https://github.com/francescoStefanutti/gaussian-splatting-hugs.git
```

Three conda environments, which exchange data only through files in `export/`:

- **`hugs`**: Python 3.8, PyTorch 1.13.1 + CUDA 11.7, plus the rasterizer and `simple-knn` from `submodules/`.
  Follow [README_HUGS.md](README_HUGS.md). On an RTX 40-series GPU compile the extensions with
  `TORCH_CUDA_ARCH_LIST="8.6+PTX"`, because CUDA 11.7 does not know that architecture.
- **`cv`**: our code, with PyTorch 2.4.1 and gsplat 1.5.3 (prebuilt wheel):

  ```bash
  conda create -n cv python=3.10 -y && conda activate cv
  pip install torch==2.4.1 torchvision==0.19.1 --index-url https://download.pytorch.org/whl/cu124
  pip install 'https://github.com/nerfstudio-project/gsplat/releases/download/v1.5.3/gsplat-1.5.3%2Bpt24cu124-cp310-cp310-linux_x86_64.whl' imageio matplotlib
  ```
- **`sam2`**: Python 3.10, PyTorch 2.5.1, [SAM 2](https://github.com/facebookresearch/sam2) installed from git
  (only for the masks; on a Mac it runs with `DISPOSITIVO=mps`).

Tested on WSL2 (Ubuntu 22.04) with an RTX 4060 Laptop GPU (8 GB); COLMAP, scene training, NeuMan and HUGS training
ran on a Google Cloud VM with a T4 (`project/vm/`).

Data and models are never committed, because of their licenses (`data/`, `output/`, `export/`, `*.pth`, `*.npz`
are in `.gitignore`): SMPL v1.1.0 from [smpl.is.tue.mpg.de](https://smpl.is.tue.mpg.de/), the HUGS pretrained
models with `bash scripts/prepare_data_models.sh`, AMASS from [amass.is.tue.mpg.de](https://amass.is.tue.mpg.de/).

## Usage

Everything runs from the repository root with `python -m`. Once the scene is built, the whole chain is one command:

```bash
bash project/click_and_animate.sh borraccia     # click on the object, confirm the mask, then everything else
```

It runs, switching environment at each step: SAM 2 masks (`sam2`), visibility-aware vote (`cv`), avatar placement
(`hugs`), localization, removal and filling (`cv`), arm poses and posed avatar (`hugs`), video (`cv`).
`MASCHERE_PRONTE=1` reuses existing masks. To evaluate a selection:

```bash
conda activate cv
python -m project.selection.evaluation data/stanza2/maschere/<object> export/stanza2_selezione_visibilita.npy <object>
```

## Status

- [x] Joint COLMAP of A and B, metric reference, dense depth, Gaussian scenes of A and B
- [x] 3D selection with three voting methods, evaluated on three objects
- [x] Localization, removal and filling, avatar IK and transport, final video
- [x] Filling of the table evaluated qualitatively (a quantitative PSNR / SSIM / LPIPS comparison against the
      empty-table video is left as future work)
- [x] Avatar from our own video C (white halos from the background removed; the pretrained HUGS avatar `citron` can
      still be used with `MODELLO=output/pretrained_models/citron TOGLI_ALONI=0`)

## Credits

- [HUGS](https://github.com/apple/ml-hugs) by Apple: see [LICENSE](LICENSE) and [ACKNOWLEDGEMENTS](ACKNOWLEDGEMENTS).
- [3D Gaussian Splatting](https://github.com/graphdeco-inria/gaussian-splatting) rasterizer by Inria (submodule, with its own license).
- [gsplat](https://github.com/nerfstudio-project/gsplat), [SAM 2](https://github.com/facebookresearch/sam2),
  [FlashSplat](https://github.com/florinshen/FlashSplat), [COLMAP](https://colmap.github.io/),
  [NeuMan](https://github.com/apple/ml-neuman), [SMPL](https://smpl.is.tue.mpg.de/).
