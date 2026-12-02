# Stato del progetto (1 dicembre 2026)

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

Tutto il lavoro recente è sul branch **`pulizia`** (da `rimozione`, con il codice ripulito; non ancora unito in
`progetto`):

```
git fetch origin
git checkout pulizia                   # per leggere/provare la catena
git checkout ludovica-selezione        # per lavorare; per avere gli script nuovi: git merge origin/pulizia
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

Il codice ha **un solo percorso, per stanza2** (1 dicembre): i rami e gli script della vecchia sequenza `stanza` e
di `lab` sono stati tolti (si recuperano dall'etichetta git `prima-pulizia`). Ogni script si lancia senza variabili
d'ambiente, per esempio `python -m progetto.rimozione.rimuovi`. Restano per ora `progetto/persona/` e
`progetto/neuman/`: servono se rifacciamo l'avatar dal video C.

Funzioni comuni (`progetto/comune/`): `render_gsplat.py` (`load_npz`, `gaussians_from_npz`, `render` → colore,
profondità attesa, alpha), `colmap_metrico.py` (`viste_metriche("A/")` → lista di (nome, K, R, t),
`camera_gsplat(K, R, t)`, `proietta`), `armoniche.py` (rotazione delle armoniche sferiche).

### Le cartelle del codice (`progetto/`)

Niente `__init__.py` (tranne in `selezione/`): da Python 3.3 una cartella senza si importa lo stesso (namespace
package), quindi `python -m progetto.<cartella>.<script>` e gli import tra cartelle funzionano uguale.

| Cartella | Cosa contiene |
|---|---|
| `riprese/` | dai video A e B alle immagini per COLMAP e gsplat |
| `colmap/` | COLMAP congiunto di A e B (ambiente colmap) e COLMAP denso |
| `riferimento/` | riferimento in metri: angoli del tavolo triangolati e portati sulle misure col metro (z in su) |
| `scena/` | addestramento gsplat della scena (A) e del tavolo vuoto (B), pulizia e confronto delle scene |
| `localizzazione/` | selezione provvisoria dal metro e localizzazione con la PCA: centro, dimensioni, assi, punto di presa |
| `selezione/` | selezione 3D dalle maschere di SAM 2: voto semplice, con visibilita', pesato (Ludovica) |
| `rimozione/` | rimozione dell'oggetto e zona da riempire |
| `riempimento/` | riempimento della zona con le gaussiane del tavolo vuoto (B) |
| `trasporto/` | avatar nella scena, pose con l'IK del braccio, gaussiane dell'avatar, video con l'oggetto trasportato |
| `comune/` | funzioni condivise: lettura dei .npz, telecamere in metri, rendering con gsplat, rotazione delle armoniche |
| `dati/` | pacchetto di dati per la selezione 3D (profondita', immagini, LEGGIMI) |
| `esportazione/` | `export_utils.py`: gaussiane dell'avatar HUGS in una posa, nel formato dei .npz (le usa `veste.py`) |
| `persona/`, `neuman/` | avatar dal video C: fotogrammi, pose, controlli, NeuMan |
| `vm/` | script per la VM Google Cloud (non modificare) |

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

Dati: **`pacchetto_stanza2.zip`** (2,07 GB, non su GitHub: lo passa Francesco a parte), fatto da
`progetto/dati/pacchetto_stanza2.py`. Contenuto e convenzioni nel suo `LEGGIMI.md` (copia di
`progetto/dati/LEGGIMI_stanza2.md`):
- `scena.npz`: le gaussiane di A_denso, stesso ordine, solo colore base;
- `immagini/A/`: 406 immagini raddrizzate, 1080 × 1928 (per i clic e SAM 2);
- `colmap/`: telecamere **in metri, formato testo di COLMAP** (PINHOLE, come `counter/sparse_txt` del prototipo,
  quindi `colmap_io.py` dovrebbe leggerle così come sono; telecamera 1 = A);
- `profondita/A/`: profondità attesa e opacità della scena per ogni vista, già calcolate con gsplat (sul Mac gsplat
  non gira): servono al voto con visibilità;
- `riferimento.npz` (misure col metro) e `selezione_provvisoria.npy` (per confronto).

Il voto pesato come FlashSplat ha bisogno del rasterizzatore (pesi di ogni gaussiana nei pixel): sul Mac non si
può; il codice si scrive lì e si prova qui o sulla VM.

## Cosa resta (in ordine)

1. **Selezione 3D vera** su stanza2 (Ludovica) → sostituisce `stanza2_selezione.npy`, poi si rilancia dal passo 6.
2. Valutazione (IoU, cm, PSNR/SSIM/LPIPS del tavolo).
3. Facoltativi: punto di passaggio sopra il tavolo nell'avvicinamento della mano (ora la mano striscia sul tavolo),
   un avatar nostro migliore di citron, eventuale applicazione con il clic.
4. PR di `pulizia` (e del lavoro di Ludovica) verso `progetto`. Consegna: 16 dicembre.
