# Stato del progetto (26 novembre 2026)

Documento per **Ludovica e per il suo Claude**: cosa è stato fatto, come gira la catena, cosa manca e dove prendere i
dati. Per i dettagli: `CLAUDE.md` (contesto completo, scritto per il computer di Francesco: WSL, CUDA 11.7, percorsi
suoi) e `NOTE.md` (diario giorno per giorno, la voce più recente è in fondo).

## In una riga

Da tre video (stanza con gli oggetti, tavolo vuoto, persona) ricostruiamo la stanza con le gaussiane, togliamo un
oggetto, riempiamo il tavolo e l'avatar HUGS lo prende e lo solleva. **La catena gira già fino al video**, con una
selezione provvisoria dell'oggetto: manca la **selezione 3D vera** (la parte di Ludovica) e la **valutazione**.

## Per Claude (regole del gruppo, valgono anche qui)

- Rispondere **in italiano**; prima di modificare un file o installare qualcosa, spiegare in due righe cosa e perché
  e chiedere conferma (all'esame dobbiamo saper spiegare ogni riga).
- **Mai committare** dati, modelli, `.npz`, `.npy`, `.pth`, video, né file di SMPL/AMASS (licenze). Sono in
  `.gitignore`: non forzarli.
- **Nei commit e nelle PR niente `Co-Authored-By` né altre attribuzioni a Claude.**
- Script in italiano (docstring, commenti, variabili, messaggi); si lanciano dalla cartella principale con
  `python -m progetto.<cartella>.<script>`; import tra cartelle tipo `from progetto.comune.render_gsplat import render`.
- Ludovica lavora sul branch **`ludovica-selezione`**, nella cartella `progetto/selezione/`. Non toccare il codice
  di HUGS (`hugs/`, `scripts/`), `progetto/vm/` né gli script di Francesco senza chiedere; si unisce con una PR verso
  `progetto`.
- Sul Mac: SAM 2 con `device="mps"`. **gsplat e HUGS vogliono CUDA**: non girano sul Mac (vedi "Cosa serve a
  Ludovica").

## Come prendere il codice

Tutto il lavoro recente è sul branch **`rimozione`** (non ancora unito in `progetto`):

```
git fetch origin
git checkout rimozione                 # per leggere/provare la catena
git checkout ludovica-selezione        # per lavorare; per avere gli script nuovi: git merge origin/rimozione
```

## La sequenza finale: `stanza2`

Video in `data/riprese/` (Xiaomi 13, 4K verticali, 30 fps; non in git):
- **A** `A_stanza.mp4`: stanza con gli oggetti sul tavolo, nessuna persona → la scena;
- **B** `B_tavolo_vuoto.mp4`: stessa sessione, tavolo senza oggetti → il riempimento;
- **C** `C_persona.mp4`: la persona da vicino → l'avatar.

Oggetti sul tavolo: **scatola** di gessetti, **borraccia** (quella usata ora), **flacone**.

**Riferimento in metri** (`metro.py`): origine nell'angolo del piano in basso a destra guardando il tavolo come nel
primo fotogramma di A; x lungo il lato corto (0,493 m) verso il fondo, y lungo il lato lungo (1,29 m), **z in su**;
piano del tavolo a z = 0, pavimento a −0,74 m. Centri della base misurati col metro (x, y in m): scatola (0,21; 0,297),
borraccia (0,21; 0,645; diametro 7 cm, alta 26,4 cm), flacone (0,21; 0,993). Lavorando in metri, **la scala è 1**.

### La catena, passo per passo

Ambienti: `cv` (Python 3.10, torch 2.4.1 + CUDA 12.4, gsplat 1.5.3), `hugs` (Python 3.8, torch 1.13.1, HUGS),
`colmap` (pycolmap con CUDA). Le cose pesanti (COLMAP denso, addestramenti) girano sulla VM Google Cloud
`scena-t4` (T4), con gli script in `progetto/vm/`.

| # | Script | Ambiente | Cosa fa | Uscita |
|---|---|---|---|---|
| 1 | `riprese.estrai_fotogrammi` | cv | fotogrammi di A e B, raddrizzati | `data/stanza2/immagini/` |
| 2 | `colmap.congiunto` | colmap | **un solo COLMAP con A e B**: stesso mondo, niente allineamenti | `data/stanza2/colmap/sparse/` |
| 3 | `riferimento.metro` | cv | angoli del tavolo triangolati + Umeyama verso le misure col metro | `data/stanza2/colmap/metrico/`, `export/stanza2_riferimento.npz` |
| 4 | `colmap.denso` + `scena.addestra_scena` (VM) | colmap, cv | COLMAP denso e splat gsplat di A e di B (`VARIANTE=_denso`) | `export/stanza2_scena_gsplat_A_denso.npz`, `..._B_denso.npz` |
| 5 | `localizzazione.selezione_metro` | cv | **selezione provvisoria**: cilindro attorno al centro misurato | `export/stanza2_selezione.npy` |
| 6 | `localizzazione.localizza` | cv | PCA sulle gaussiane scelte: centro, dimensioni, asse, piano d'appoggio, punto di presa | `export/stanza2_localizzazione.npz` |
| 7 | `rimozione.rimuovi` | cv | toglie l'oggetto, salva l'oggetto da trasportare e la zona da riempire | `stanza2_scena_senza_oggetto.npz`, `stanza2_oggetto.npz`, `stanza2_zona_da_riempire.npz` |
| 8 | `riempimento.riempi` | cv | riempie la zona con le gaussiane di B (colore e altezza adattati su un anello attorno) | `export/stanza2_scena_riempita.npz` |
| 9 | `trasporto.posiziona` | hugs | mette l'avatar in piedi dietro il tavolo, davanti all'oggetto | `export/stanza2_smpl_f000.npz` |
| 10 | `trasporto.sequenza` | hugs | pose: avvicinamento, contatto, sollevamento (IK del braccio, mano ferma nel sollevamento) | `export/stanza2_sequenza_f000.npz` |
| 11 | `trasporto.veste` | hugs | gaussiane dell'avatar HUGS per ogni posa | `export/stanza2_sequenza_f000/` |
| 12 | `trasporto.video` | cv | video: scena originale fino al sollevamento, poi scena riempita + oggetto trasportato (μ → Rμ + t, Σ → RΣRᵀ, armoniche ruotate) | `output/progetto/trasporto/animazione_stanza2_*.mp4` |

Dal passo 6 in poi si lancia con `SEQ=stanza2`, per esempio `SEQ=stanza2 python -m progetto.rimozione.rimuovi`
(i rami per la vecchia sequenza `stanza` verranno tolti quando stanza2 è stabile: il codice finale deve avere un
solo percorso).

Funzioni comuni (`progetto/comune/`): `render_gsplat.py` (`load_npz`, `gaussians_from_npz`, `render` → colore,
profondità attesa, alpha), `colmap_metrico.py` (`viste_metriche("A/")` → lista di (nome, K, R, t),
`camera_gsplat(K, R, t)`, `proietta`), `armoniche.py` (rotazione delle armoniche sferiche).

### Risultati di adesso

- Scena A_denso: 6.597.730 gaussiane; B denso: 3.997.199 gaussiane, PSNR 22,9 / SSIM 0,915 (29,8 / 0,930 col colore
  adattato).
- Borraccia localizzata a **1,3 cm** dalla misura col metro; dimensioni 5,7 × 5,7 × 27,5 cm; piano del tavolo stimato
  a 1,85° e −1 cm.
- Rimozione: 62.867 gaussiane tolte, 52.164 nell'oggetto trasportato.
- **Avatar: per ora `citron` degli autori di HUGS** (`output/pretrained_models/citron`, la sua forma con le pose del
  nostro video C): i nostri avatar addestrati su C hanno il viso impastato (PSNR sulla maschera 16,9 dB contro 21,2
  di citron). Il nostro resta in `output/pretrained_models/persona_10000/`.

## Cosa serve a Ludovica: la selezione 3D su stanza2

**Contratto** (non cambia): un array booleano `.npy`, una voce per gaussiana della scena
`export/stanza2_scena_gsplat_A_denso.npz` (campo `scene_xyz`, stesso ordine), `True` = gaussiana dell'oggetto.
Si salva in **`export/stanza2_selezione.npy`**: sostituisce quella provvisoria di `selezione_metro.py`, e
`localizza.py` / `rimuovi.py` la leggono senza altre modifiche.

I tre metodi da fare sulle **gaussiane** (non più sui punti di COLMAP come nel prototipo su `counter`):
1. voto semplice (centri delle gaussiane proiettati nelle maschere di SAM 2);
2. voto con visibilità (serve la profondità della scena da ogni vista: `render` di gsplat, profondità attesa);
3. voto pesato come FlashSplat (peso di ogni gaussiana nel pixel, "trucco del gradiente").

Valutazione da fare: **IoU della selezione** (riferimento: da decidere insieme; quella col metro è solo un cilindro),
errore di posizione in cm (già: `localizza.py` stampa la distanza dalla misura col metro), PSNR/SSIM/LPIPS del tavolo
dopo la rimozione.

Dati da usare (non sono su GitHub: si passano a parte, Drive o il bucket, chiedere a Francesco):
- immagini di A già raddrizzate per COLMAP: `data/stanza2/colmap/raddrizzate/images/A/` (406 PNG, 1080 × 1928, telecamera 1;
  in `B/` le 278 del tavolo vuoto, telecamera 2);
- telecamere in metri, **formato testo di COLMAP** (PINHOLE, come `counter/sparse_txt` del prototipo, quindi
  `colmap_io.py` dovrebbe leggerle così come sono): `data/stanza2/colmap/metrico/` (`cameras.txt`, `images.txt`,
  `points3D.txt`, 202 MB);
- scena: `export/stanza2_scena_gsplat_A_denso.npz` (1,6 GB; campi `scene_xyz`, `scene_scales`, `scene_rotq` wxyz,
  `scene_opacity`, `scene_shs` (N, 16, 3), valori già attivati);
- per controllare: `export/stanza2_riferimento.npz` (misure col metro) e la selezione provvisoria
  `export/stanza2_selezione.npy`.

**Punto da decidere:** sul Mac gsplat non gira, quindi le profondità per il voto con visibilità (e il voto pesato)
vanno calcolate qui o sulla VM. Proposta: un pacchetto per stanza2 come quello fatto per `lab`
(`progetto/dati/prepara_pacchetto.py`), con profondità e alpha della scena per le viste di A scelte per le maschere.

## Cosa resta (in ordine)

1. Rilanciare `riempi.py` con B denso (le correzioni fatte per il B vecchio sono state tolte) e controllare la base
   della borraccia nel video.
2. **Selezione 3D vera** su stanza2 (Ludovica) → sostituisce `stanza2_selezione.npy`, poi si rilancia dal passo 6.
3. Valutazione (IoU, cm, PSNR/SSIM/LPIPS del tavolo).
4. Pulizia: togliere gli script e i rami che servivano solo a `stanza`/`lab`; un solo percorso per stanza2.
5. Facoltativi: punto di passaggio sopra il tavolo nell'avvicinamento della mano (ora la mano striscia sul tavolo),
   un avatar nostro migliore di citron, eventuale applicazione con il clic.
6. PR di `rimozione` (e del lavoro di Ludovica) verso `progetto`. Consegna: 16 dicembre.
