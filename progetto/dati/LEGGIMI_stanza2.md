# Pacchetto per la selezione 3D su stanza2

Fatto da `progetto/dati/pacchetto_stanza2.py`. Contesto del progetto in `progetto/STATO.md` del repository (branch
`rimozione`).

## Contenuto

| File | Cosa |
|---|---|
| `scena.npz` | le gaussiane della scena A_denso (6.597.730), **nello stesso ordine** della scena usata dalla catena |
| `immagini/A/NNNNN.png` | 406 immagini di A raddrizzate, 1080 × 1928 (quelle viste da COLMAP) |
| `colmap/` | `cameras.txt`, `images.txt`, `points3D.txt` in formato testo di COLMAP, **in metri** |
| `profondita/A/NNNNN.npz` | `depth` e `alpha` (H, W) float16 della scena vista da quella telecamera |
| `riferimento.npz` | misure col metro (angoli del tavolo, centri degli oggetti) |
| `selezione_provvisoria.npy` | selezione provvisoria della borraccia (cilindro attorno al centro misurato), per confronto |

## Convenzioni

- **Mondo in metri**: origine nell'angolo del piano del tavolo in basso a destra (guardando come nel primo fotogramma
  di A), x lungo il lato corto verso il fondo, y lungo il lato lungo, **z in su**, piano del tavolo a z = 0.
  Centri della base (x, y): scatola (0,21; 0,297), borraccia (0,21; 0,645), flacone (0,21; 0,993).
- **Telecamere**: `images.txt` come in COLMAP, `QW QX QY QZ TX TY TZ CAMERA NOME` (mondo → telecamera,
  x_cam = R x + t), poi una riga con i punti 2D. `cameras.txt`: modello **PINHOLE** `fx fy cx cy`, nessuna
  distorsione. Telecamera 1 = immagini di A; la 2 (B, tavolo vuoto) qui non serve, le sue righe si possono ignorare.
  Proiezione: (u, v) = (fx·X/Z + cx, fy·Y/Z + cy) con (X, Y, Z) = R x + t.
- **`scena.npz`**: `scene_xyz` (N, 3) centri; `scene_scales` (N, 3) scale già attivate (non in log);
  `scene_rotq` (N, 4) quaternioni **wxyz**; `scene_opacity` (N, 1) già passata dalla sigmoide; `scene_shs`
  (N, 1, 3) solo il coefficiente del colore base (colore = 0,5 + 0,2821 · sh); `scene_sh_degree` = 0.
- **Profondità**: `depth` è la profondità attesa lungo l'asse z della telecamera (in metri), media pesata con i pesi
  della composizione, D = Σ wᵢ zᵢ / Σ wᵢ; ha senso solo dove `alpha` è vicino a 1. `alpha` = opacità accumulata.
  Per il voto con visibilità: una gaussiana è visibile in una vista se la sua profondità z ≤ depth(u, v)·(1 + tolleranza).
- La scena contiene gaussiane enormi e lontane (sfondo): conviene limitarsi a quelle vicino al tavolo
  (per esempio |x|, |y| entro qualche metro, z tra −0,8 e 1).

## Cosa consegnare

Un array booleano `.npy` lungo quanto `scene_xyz` (6.597.730), `True` per le gaussiane dell'oggetto, stesso ordine.
Nella catena va in `export/stanza2_selezione.npy` e lo leggono `localizza.py` e `rimuovi.py`.
