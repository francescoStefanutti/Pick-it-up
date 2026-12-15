#!/bin/bash
# Dentro il container: COLMAP sparso su principale + tavolo vuoto insieme, con le stesse opzioni di NeuMan.
# Serve a portare la ripresa del tavolo vuoto nel sistema di riferimento della scena (Umeyama sul PC).
# Maschere: quelle di Detectron2 per il principale (0 = persona), tutte bianche per il tavolo vuoto.
set -e
C=/data/congiunto
mkdir -p $C/images/principale $C/images/tavolo $C/masks/principale $C/masks/tavolo $C/sparse
cp /data/stanza/raw_720p/*.png $C/images/principale/
cp /data/tavolo_vuoto/raw_720p/*.png $C/images/tavolo/
cp /data/stanza/raw_masks/*.png.png $C/masks/principale/
/opt/conda/envs/ROMP/bin/python -c "
import glob, os, imageio, numpy as np
for p in glob.glob('$C/images/tavolo/*.png'):
    h, w = imageio.imread(p).shape[:2]
    imageio.imwrite('$C/masks/tavolo/' + os.path.basename(p) + '.png', np.full((h, w), 255, np.uint8))
"
cd $C
colmap feature_extractor --database_path db.db --image_path images --ImageReader.mask_path masks \
    --ImageReader.camera_model SIMPLE_RADIAL --ImageReader.single_camera_per_folder 1 \
    --SiftExtraction.estimate_affine_shape=true --SiftExtraction.domain_size_pool=true
colmap exhaustive_matcher --database_path db.db --SiftMatching.guided_matching=true
colmap mapper --database_path db.db --image_path images --output_path sparse
echo "modelli trovati: $(ls sparse)"
for m in sparse/*/; do echo "== $m"; colmap model_analyzer --path $m; done
colmap model_converter --input_path sparse/0 --output_path sparse/0 --output_type TXT
