# Stato del progetto (9 dicembre 2026)

Documento per **Ludovica**: cosa è stato fatto, come gira la catena, cosa manca e dove prendere i
dati. Per i dettagli: `CONTESTO.md` (contesto completo, scritto per il computer di Francesco: WSL, CUDA 11.7, percorsi
suoi) e `NOTE.md` (diario giorno per giorno, la voce più recente è in fondo).

## In una riga

Da tre video (stanza con gli oggetti, tavolo vuoto, persona) ricostruiamo la stanza con le gaussiane, togliamo un
oggetto, riempiamo il tavolo e l'avatar HUGS lo prende e lo solleva. **La catena gira dal clic al video** con un
solo comando (`bash progetto/clicca_e_anima.sh <oggetto>`), con la selezione 3D di Ludovica; la selezione e' valutata
sui tre oggetti. Mancano la **valutazione della rimozione** (PSNR/SSIM/LPIPS) e, se si riesce, un avatar nostro.

## Regole del gruppo

- Rispondere **in italiano**; prima di modificare un file o installare qualcosa, spiegare in due righe cosa e perché
  e chiedere conferma (all'esame dobbiamo saper spiegare ogni riga).
- **Mai committare** dati, modelli, `.npz`, `.npy`, `.pth`, video, né file di SMPL/AMASS (licenze). Sono in
  `.gitignore`: non forzarli.
- **Nei commit e nelle PR niente righe `Co-Authored-By`**: il repository deve risultare solo del gruppo.
- Script in italiano (docstring, commenti, variabili, messaggi); si lanciano dalla cartella principale con
  `python -m progetto.<cartella>.<script>`; import tra cartelle tipo `from progetto.comune.render_gsplat import render`.
- Ludovica lavora sul branch **`ludovica-selezione`**, nella cartella `progetto/selezione/`. Non toccare il codice
  di HUGS (`hugs/`, `scripts/`), `progetto/vm/` né gli script di Francesco senza chiedere; si unisce con una PR verso
  `progetto`.
- Sul Mac: SAM 2 con `device="mps"`. **gsplat e HUGS vogliono CUDA**: non girano sul Mac (vedi "Cosa serve a
  Ludovica").

## Come prendere il codice

Tutto il lavoro e' sul branch **`progetto`** (PR #1 del 9 dicembre: `pulizia`, che conteneva `localizzazione`,
`rimozione` e `ludovica-selezione`):

```
git fetch origin
git checkout progetto && git pull                      # per leggere/provare la catena
git checkout ludovica-selezione && git merge origin/progetto   # per continuare sul proprio branch
```

## La sequenza finale: `stanza2`

Video in `data/riprese/` (Xiaomi 13, 4K verticali, 30 fps; non in git):
- **A** `A_stanza.mp4`: stanza con gli oggetti sul tavolo, nessuna persona → la scena;
- **B** `B_tavolo_vuoto.mp4`: stessa sessione, tavolo senza oggetti → il riempimento;
- **C** `C_persona.mp4`: la persona da vicino → l'avatar (9 dicembre: nuovo video orizzontale, a figura intera,
  in prova sulla VM).

Oggetti sul tavolo: **scatola** di gessetti, **borraccia**, **flacone**.

**Riferimento in metri** (`metro.py`): origine nell'angolo del piano in basso a destra guardando il tavolo come nel
primo fotogramma di A; x lungo il lato corto (0,493 m) verso il fondo, y lungo il lato lungo (1,29 m), **z in su**;
piano del tavolo a z = 0, pavimento a −0,74 m. Centri della base misurati col metro (x, y in m): scatola (0,21; 0,297),
borraccia (0,21; 0,645; diametro 7 cm, alta 26,4 cm), flacone (0,21; 0,993). Lavorando in metri, **la scala è 1**.

### La catena, passo per passo

Ambienti: `cv` (Python 3.10, torch 2.4.1 + CUDA 12.4, gsplat 1.5.3), `hugs` (Python 3.8, torch 1.13.1, HUGS),
`colmap` (pycolmap con CUDA), `sam2` (SAM 2, solo per le maschere). Le cose pesanti (COLMAP denso, addestramenti) girano sulla VM Google Cloud
`scena-t4` (T4), con gli script in `progetto/vm/`.

| # | Script | Ambiente | Cosa fa | Uscita |
|---|---|---|---|---|
| 1 | `riprese.estrai_fotogrammi` | cv | fotogrammi di A e B, raddrizzati | `data/stanza2/immagini/` |
| 2 | `colmap.congiunto` | colmap | **un solo COLMAP con A e B**: stesso mondo, niente allineamenti | `data/stanza2/colmap/sparse/` |
| 3 | `riferimento.metro` | cv | angoli del tavolo triangolati + Umeyama verso le misure col metro | `data/stanza2/colmap/metrico/`, `export/stanza2_riferimento.npz` |
| 4 | `colmap.denso` + `scena.addestra_scena` (VM) | colmap, cv | COLMAP denso e splat gsplat di A e di B (`VARIANTE=_denso`) | `export/stanza2_scena_gsplat_A_denso.npz`, `..._B_denso.npz` |
| 5 | `selezione.maschere` + `selezione.voto_visibilita` | sam2, cv | clic su A/00000, SAM 2 propaga la maschera a una foto ogni 4 (`SECONDO_CLIC=<foto>` per un oggetto che esce e rientra); **voto con visibilita'** sulle gaussiane | `data/stanza2/maschere/<oggetto>/`, `export/stanza2_selezione.npy` |
| 6 | `localizzazione.localizza` | cv | PCA sulle gaussiane scelte: centro, dimensioni, asse, piano d'appoggio, punto di presa | `export/stanza2_localizzazione.npz` |
| 7 | `rimozione.rimuovi` | cv | toglie l'oggetto, salva l'oggetto da trasportare e la zona da riempire | `stanza2_scena_senza_oggetto.npz`, `stanza2_oggetto.npz`, `stanza2_zona_da_riempire.npz` |
| 8 | `riempimento.riempi` | cv | riempie la zona con le gaussiane di B (colore e altezza adattati su un anello attorno) | `export/stanza2_scena_riempita.npz` |
| 9 | `trasporto.posiziona` | hugs | mette l'avatar in piedi dietro il tavolo, davanti all'oggetto | `export/stanza2_smpl_f000.npz` |
| 10 | `trasporto.sequenza` | hugs | pose: avvicinamento, contatto, sollevamento (IK del braccio, mano ferma nel sollevamento) | `export/stanza2_sequenza_f000.npz` |
| 11 | `trasporto.veste` | hugs | gaussiane dell'avatar HUGS per ogni posa | `export/stanza2_sequenza_f000/` |
| 12 | `trasporto.video` | cv | video: scena originale fino al sollevamento, poi scena riempita + oggetto trasportato (μ → Rμ + t, Σ → RΣRᵀ, armoniche ruotate) | `output/progetto/trasporto/animazione_stanza2_*.mp4` |

I passi 5-12 li lancia `progetto/clicca_e_anima.sh <oggetto>` (`MASCHERE_PRONTE=1` salta il clic); i passi 1-4
si fanno una volta sola. Il codice ha **un solo percorso, per stanza2** (1 dicembre): i rami e gli script della vecchia sequenza `stanza` e
di `lab` sono stati tolti (si recuperano dall'etichetta git `prima-pulizia`). Ogni script si lancia senza variabili
d'ambiente, per esempio `python -m progetto.rimozione.rimuovi`. Restano per ora `progetto/persona/` e
`progetto/neuman/`: servono se rifacciamo l'avatar dal video C.

Funzioni comuni (`progetto/comune/`): `render_gsplat.py` (`gaussians_from_npz`, `covariances`, `render` → colore,
profondità attesa, alpha; `camera_from_npz` per gli script di controllo della VM), `colmap_metrico.py` (`viste_metriche("A/")` → lista di (nome, K, R, t),
`camera_gsplat(K, R, t)`, `proietta`), `armoniche.py` (rotazione delle armoniche sferiche).

### Le cartelle del codice (`progetto/`)

Niente `__init__.py`: da Python 3.3 una cartella senza si importa lo stesso (namespace
package), quindi `python -m progetto.<cartella>.<script>` e gli import tra cartelle funzionano uguale.

| Cartella | Cosa contiene |
|---|---|
| `riprese/` | dai video A e B alle immagini per COLMAP e gsplat |
| `colmap/` | COLMAP congiunto di A e B (ambiente colmap) e COLMAP denso |
| `riferimento/` | riferimento in metri: angoli del tavolo triangolati e portati sulle misure col metro (z in su) |
| `scena/` | addestramento gsplat della scena (A) e del tavolo vuoto (B) |
| `localizzazione/` | localizzazione con la PCA: piano del tavolo, centro, dimensioni, assi, punto di presa |
| `selezione/` | selezione 3D dalle maschere di SAM 2: voto semplice, con visibilita', pesato, e valutazione (Ludovica) |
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
- **Avatar (dal 12 dicembre): il nostro dal video C orizzontale** (`output/pretrained_models/persona_nuova`), con le
  gaussiane quasi bianche degli aloni tolte in `veste.py`. Prima si usava `citron` degli autori di HUGS
  (`MODELLO=output/pretrained_models/citron TOGLI_ALONI=0`), perche' i nostri primi avatar su C avevano il viso
  impastato (PSNR sulla maschera 16,9 dB contro 21,2 di citron).
- Presa: la mano arriva con il palmo verso l'oggetto e le dita orizzontali (`LAMBDA_PRESA` in `sequenza.py`); su
  borraccia, scatola e flacone nessuna gaussiana dell'avatar entra nell'oggetto. Un video per oggetto in
  `output/progetto/trasporto/animazione_stanza2_<oggetto>.mp4`.

## La selezione 3D (Ludovica)

**Contratto:** un array booleano `.npy`, una voce per gaussiana della scena `export/stanza2_scena_gsplat_A_denso.npz`
(campo `scene_xyz`, stesso ordine), `True` = gaussiana dell'oggetto. Ogni voto lo salva in
`export/stanza2_selezione_<voto>.npy`; la catena usa quello con visibilita', copiato in `export/stanza2_selezione.npy`,
che `localizza.py` e `rimuovi.py` leggono senza altre modifiche.

I tre metodi, sulle gaussiane (`progetto/selezione/`):
1. `voto.py`: il centro cade nella maschera di SAM 2 in almeno meta' delle viste che lo inquadrano;
2. `voto_visibilita.py`: come sopra, ma votano solo le viste in cui la gaussiana non e' coperta (profondita' della
   scena da `profondita/` del pacchetto, tolleranza 2%);
3. `voto_pesato.py` (solo con CUDA): come FlashSplat, peso di ogni gaussiana nei pixel dentro e fuori dalle maschere
   (gradiente di un render a colori costanti); `selezione_pesata.py` rifa' la scelta con una soglia.

**Valutazione** (`valutazione.py`): IoU sui punti e IoU pesato nelle viste tenute da parte (una maschera ogni 5, che
nessun voto usa; la verita' e' SAM 2), centro e dimensioni contro le misure col metro. Risultati (IoU / IoU pesato /
errore del centro):

| Oggetto | Semplice | Con visibilita' | Pesato |
|---|---|---|---|
| borraccia | 0,951 / 0,906 / 1,3 cm | **0,954 / 0,910** / 1,3 cm | 0,665 / 0,907 / 1,3 cm |
| scatola | 0,960 / 0,906 / 0,7 cm | **0,963 / 0,910** / 0,6 cm | 0,687 / 0,900 / 0,7 cm |
| flacone | 0,876 / 0,794 / 1,9 cm | **0,878 / 0,794** / 1,9 cm | 0,627 / 0,772 / 1,9 cm |

La scatola esce dall'inquadratura in A/01448 e SAM 2 non la riprende quando rientra: con un solo clic le maschere
sono vuote in 32 viste e il voto pesato crolla (IoU pesato 0,39); con `SECONDO_CLIC=02087` si sistema.

Dati: **`pacchetto_stanza2.zip`** (non su GitHub: lo passa Francesco a parte), fatto da
`progetto/dati/pacchetto_stanza2.py`; contenuto e convenzioni in `progetto/dati/LEGGIMI_stanza2.md`. Sul Mac gsplat
non gira: per questo il pacchetto contiene gia' profondita' e opacita' della scena da ogni vista; il voto pesato si
lancia sul PC di Francesco o sulla VM.

## Cosa resta (in ordine)

1. Valutazione della rimozione: PSNR/SSIM/LPIPS del tavolo riempito contro le foto di B, nella zona dell'oggetto.
2. Localizzazione (`localizza.py`) anche su scatola e flacone, per una tabella unica.
3. ~~Avatar dal nuovo video C~~: fatto, e' il predefinito dal 12 dicembre.
4. Video finale, relazione e slide. Consegna: 16 dicembre.
