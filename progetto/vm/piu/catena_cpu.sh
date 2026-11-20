#!/bin/bash
# Fasi della catena "piu' fotogrammi" che non richiedono la GPU, sulla VM accesa senza GPU:
# 2 maschere sui fotogrammi nuovi (Detectron2 sulla CPU), 3 registrazione COLMAP (SIFT ed estrazione e
# corrispondenze sulla CPU), 4 riallineamento, rinumerazione e immagini raddrizzate.
# Container senza GPU: neuman_cpu (dall'immagine neuman). In caso di errore la VM resta accesa.
ST=~/stato_piu.txt
stato() { echo "$1 ($(date))" > $ST; echo "=== $1 ($(date))"; }
fallito() { echo "ERRORE: $1 ($(date))" | tee $ST; exit 1; }
source ~/miniconda3/etc/profile.d/conda.sh
W=~/dati/piu; S=~/dati/piu_script
docker rm -f neuman_cpu >/dev/null 2>&1
docker run -d --name neuman_cpu -v ~/dati:/data -w /neuman/preprocess --entrypoint sleep neuman infinity || fallito "container"
C="docker exec -w /neuman/preprocess neuman_cpu"

stato "2 maschere sui fotogrammi nuovi (CPU)"
$C /opt/conda/envs/ROMP/bin/python /data/piu_script/maschere_d2.py /data/piu/raw_720p /data/piu/raw_masks || fallito "maschere"

stato "3 COLMAP: registrazione nel modello esistente (CPU)"
R=$W/colmap; rm -rf $R; mkdir -p $R/images/nuove $R/masks/nuove $R/reg $R/ba $R/ba_txt $R/vecchio_txt
cp ~/dati/stanza/raw_720p/*.png $R/images/ && cp ~/dati/stanza/raw_masks/*.png.png $R/masks/
cp $W/raw_720p/*.png $R/images/nuove/ && cp $W/raw_masks/*.png.png $R/masks/nuove/
cp ~/dati/stanza/recon/db.db $R/db.db
(cd $R/images && ls *.png > $R/vecchie.txt && ls nuove/*.png > $R/nuove.txt)
conda activate cv
python $S/coppie.py $R/vecchie.txt $R/nuove.txt $R/coppie.txt
K="/data/piu/colmap"
$C colmap feature_extractor --database_path $K/db.db --image_path $K/images --image_list_path $K/nuove.txt \
    --ImageReader.mask_path $K/masks --ImageReader.camera_model SIMPLE_RADIAL --ImageReader.existing_camera_id 1 \
    --SiftExtraction.use_gpu 0 --SiftExtraction.estimate_affine_shape=true --SiftExtraction.domain_size_pool=true \
    > $W/colmap_estrazione.log 2>&1 || fallito "feature_extractor"
$C colmap matches_importer --database_path $K/db.db --match_list_path $K/coppie.txt --match_type pairs \
    --SiftMatching.use_gpu 0 --SiftMatching.guided_matching=true > $W/colmap_corrispondenze.log 2>&1 || fallito "matches_importer"
$C colmap image_registrator --database_path $K/db.db --input_path /data/stanza/recon/sparse/0 --output_path $K/reg \
    > $W/colmap_registrazione.log 2>&1 || fallito "image_registrator"
$C colmap bundle_adjuster --input_path $K/reg --output_path $K/ba --BundleAdjustment.max_num_iterations 50 \
    --BundleAdjustment.refine_focal_length 0 --BundleAdjustment.refine_principal_point 0 \
    --BundleAdjustment.refine_extra_params 0 > $W/colmap_ba.log 2>&1 || fallito "bundle_adjuster"
$C colmap model_converter --input_path $K/ba --output_path $K/ba_txt --output_type TXT || fallito "model_converter"
$C colmap model_converter --input_path /data/stanza/recon/sparse/0 --output_path $K/vecchio_txt --output_type TXT

stato "4 riallineamento, rinumerazione e immagini raddrizzate"
python $S/riallinea.py $R/vecchio_txt $R/ba_txt $R/riallineato $W/scelti.json $W/tabella_rinumerazione.json \
    $W/raw_masks/senza_persona.txt | tee $W/riallineamento.txt || fallito "riallineamento"
rm -rf $W/rinumerate; mkdir -p $W/rinumerate
python -c "
import json, shutil
for t in json.load(open('$W/tabella_rinumerazione.json')):
    shutil.copy('$W/raw_720p/' + t['estratta'], '$W/rinumerate/' + t['nuovo'])" || fallito "rinumerazione"
O=$W/stanza_piu/output; rm -rf $W/stanza_piu $W/denso; mkdir -p $W/stanza_piu/raw_720p $W/stanza_piu/raw_masks $O/sparse $W/denso
$C colmap image_undistorter --image_path /data/piu/rinumerate --input_path $K/riallineato --output_path /data/piu/denso \
    --output_type COLMAP > $W/colmap_raddrizza.log 2>&1 || fallito "image_undistorter"
$C colmap model_converter --input_path /data/piu/denso/sparse --output_path /data/piu/stanza_piu/output/sparse --output_type TXT || fallito "converter TXT"
cp -r $W/denso/images $O/images
touch $W/stanza_piu.mp4
docker rm -f neuman_cpu >/dev/null
echo "FASI CPU FATTE ($(date))" > $ST
