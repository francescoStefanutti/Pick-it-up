# Pacchetto di dati di `lab` per la selezione 3D

Preparato con `progetto/esportazione/export_gaussians.py --fotogrammi` (ambiente `hugs`) e `progetto/dati/prepara_pacchetto.py`
(ambiente `cv`). **Non va su GitHub**: contiene dati derivati da NeuMan e dai modelli di HUGS.

## Contenuto

**`scena.npz`**: le gaussiane della scena (~2,13 milioni), una volta sola perché la scena è ferma.
- `scene_xyz` (N,3): centri.
- `scene_opacity` (N,1): opacità in [0,1], già passata dalla sigmoide.
- `scene_scales` (N,3): dimensioni lungo i tre assi propri (deviazioni standard, già esponenziate).
- `scene_rotq` (N,4): orientazione, quaternioni **wxyz** di norma 1.
- `scene_shs` (N,1,3): colore base come coefficiente SH di grado 0; RGB = max(0, 0,5 + 0,2820948 · shs).
  I coefficienti di grado 1-3 nel modello erano tutti nulli e sono stati tolti.
- Comprende lo sfondo: gaussiane enormi e lontane, su una sfera attorno alla stanza.

**`fotogrammi/NNNNN.npz`**, con NNNNN = numero del fotogramma nel video (da 00000 a 00102):
- `viewmat` (4,4): mondo → telecamera, e `K` (3,3): intrinseci, pronti per gsplat.
- `cam_*`: la stessa telecamera nella convenzione Inria di HUGS (`world_view_transform` è `viewmat` trasposta).
- `depth` (H,W), float16: profondità attesa di **persona + scena**, cioè la z in coordinate telecamera
  media pesata dai pesi di fusione. Ha senso dove `alpha` > 0,5.
- `alpha` (H,W): opacità accumulata (quasi 1 ovunque, grazie allo sfondo).
- `alpha_persona` (H,W): opacità della sola persona; > 0,5 = pixel coperti dalla persona.
- `frame`: numero del fotogramma; `split`: `train` (usato per addestrare HUGS), `val` (validazione di HUGS),
  `nessuno` (non usato da HUGS).

**`immagini/NNNNN.png`**: immagine vera del fotogramma, 1276×717, la stessa usata da HUGS.

## Convenzioni

- **Unità**: quelle di COLMAP, non metri. La persona è alta ~14 unità → 1 unità ≈ 12 cm (stima).
- **Telecamera**: convenzione OpenCV/COLMAP, x a destra, y in basso, z in avanti.
  Il punto principale è al centro dell'immagine (HUGS usa solo il campo visivo).
- **Proiettare un centro**: `[x, y, z] = (viewmat @ [xyz, 1])[:3]`, poi `u = K[0,0]·x/z + K[0,2]`,
  `v = K[1,1]·y/z + K[1,2]`. Il punto cade nel pixel di colonna `floor(u)` e riga `floor(v)`; è davanti alla
  telecamera se `z > 0,2` (stessa soglia del rasterizzatore) e dentro l'immagine se `0 ≤ u < W` e `0 ≤ v < H`.
- **Visibilità**: una gaussiana è visibile nel suo pixel se la sua `z` non è molto più grande di `depth` in quel
  pixel (la tolleranza va scelta: `depth` è una media pesata, non la superficie esatta).
- **Fotogrammi**: uno ogni 2 più i 10 di validazione di HUGS (2, 7, …, 47), 57 in tutto. Consiglio: votare con
  gli altri e tenere i 10 `val` da parte per misurare l'IoU della selezione su viste non usate.
- **Ridisegnare**: `progetto/comune/render_gsplat.py` sul GitHub (`gaussians_from_npz`, `camera_from_npz`, `render`).
