# Compito: localizzazione dell'oggetto (branch `localizzazione`)

Leggi prima `CLAUDE.md` e `NOTE.md` nella cartella principale: valgono le stesse regole
(rispondi in italiano, spiega in due righe e chiedi conferma prima di modificare file o installare,
voce in `NOTE.md` alla fine).

## Contesto

- Siamo sul branch `localizzazione`, creato da `progetto`. Il codice nuovo va in `progetto/localizzazione/`.
- Ambiente: `cv` (gsplat). Riusa le funzioni di `progetto/comune/render_gsplat.py`
  (`camera_from_npz`, `gaussians_from_npz`, `covariances`, `render`): non modificarlo senza chiedere.
- Ludovica (la compagna) fa la selezione 3D sul branch `ludovica-selezione`. Il suo prototipo di
  localizzazione è in `~/ml-hugs-ludovica/progetto/selezione/localizzazione.py`: lavora sui punti
  sparsi di COLMAP della scena `counter` (pulizia con la mediana, centro = media, asse = autovettore
  più grande, disegno di controllo). **Leggilo per le idee, non modificarlo e non copiarlo nel branch.**
  Nei commenti del nostro codice scrivi che pulizia e PCA partono dalla sua versione.
- **Contratto con la selezione:** un array booleano `.npy` lungo quanto le gaussiane di
  `export/lab_scena.npz`, nello stesso ordine. Finché la sua selezione non lavora sulle gaussiane,
  usiamo una selezione provvisoria con una scatola (punto 1).

## Dati

- `export/lab_scena.npz`: gaussiane della scena (colore base) — `scene_xyz`, `scene_scales`,
  `scene_rotq`, `scene_opacity`, `scene_shs`, `scene_sh_degree`.
- `export/lab_fotogrammi/NNNNN.npz`: per fotogramma telecamera (`cam_*`), foto vera (`image`),
  persona in posa (`human_*`), `frame`, `split`.
- Se questi file mancano, vanno creati nell'ambiente `hugs` con l'esportazione "molti fotogrammi"
  di `progetto/esportazione/export_gaussians.py` (opzione `--frames`, oppure `--fotogrammi` se il file
  non è ancora stato sostituito con la versione in inglese: controlla). Chiedi prima di lanciarla.
- Scala di `lab`: 1 unità ≈ 12 cm (persona alta circa 14 unità). Tienila come parametro.

## Passi

### 1. Selezione provvisoria a scatola — `progetto/localizzazione/selezione_scatola.py`
- Mostra la foto di un fotogramma e fai cliccare un oggetto compatto della scena (se in `lab` non c'è
  un oggetto su un tavolo, va bene un qualsiasi oggetto compatto: serve solo per sviluppare).
- Dal clic ricava un punto 3D: profondità in quel pixel da `render([scena])`, poi
  retroproiezione con K e la matrice [R | t] della telecamera.
- Seleziona le gaussiane della scena dentro un cubo intorno a quel punto (lato come parametro,
  di partenza circa 3 unità) e salva `export/lab_selezione_scatola.npy`.
- Controllo: immagine con solo le gaussiane selezionate, disegnate dalla stessa telecamera e da
  un'altra, in `output/progetto/localizzazione/`.

### 2. Localizzazione — `progetto/localizzazione/localizza.py`
Funzioni riutilizzabili più una parte principale. Ingresso: file della scena + selezione.

1. **Pulizia:** togli le gaussiane quasi trasparenti (opacità sotto una soglia) e quelle enormi;
   poi, come nel prototipo di Ludovica, quelle lontane dalla mediana (distanza > 3 × distanza mediana).
2. **Centro e covarianza pesati con l'opacità**, includendo la forma di ogni gaussiana:
   `c = Σ wᵢ μᵢ / Σ wᵢ`, `C = Σ wᵢ [ (μᵢ − c)(μᵢ − c)ᵀ + Σᵢ ] / Σ wᵢ`, con `Σᵢ` da `covariances`
   (valore assoluto delle scale).
3. **Tre assi** dagli autovettori di `C`, dal più lungo al più corto, con verso coerente
   (terna destrorsa, asse verticale orientato come la normale del tavolo).
4. **Dimensioni** lungo i tre assi: percentili 2–98 delle posizioni dei centri proiettate su ogni
   asse; in unità e in centimetri.
5. **Normale del tavolo ("su"):** gaussiane in una scatola un po' più larga intorno all'oggetto, tolte
   quelle dell'oggetto e prese solo quelle vicine al fondo dell'oggetto → piano stimato con RANSAC
   sui centri; normale orientata verso il centro dell'oggetto.
6. **Punto di presa:** direzione orizzontale dall'oggetto verso la persona (centro delle
   `human_xyz` di un fotogramma); punto sul lato dell'oggetto rivolto alla persona, a metà altezza;
   direzione di avvicinamento orizzontale.
7. **Salvataggio** in `export/lab_localizzazione.npz`: centro, assi (3×3), dimensioni (unità e cm),
   normale del tavolo, punto di presa, direzione di avvicinamento, numero di gaussiane usate.
8. **Immagini di controllo** da 2–3 telecamere diverse (`output/progetto/localizzazione/`): rendering
   della scena con sopra centro, tre assi, scatola orientata dell'oggetto, normale del tavolo e punto
   di presa. Stampa a schermo i valori principali.

## Superato se
- Da tutte le telecamere la scatola orientata racchiude l'oggetto e il centro ci cade dentro.
- Le dimensioni in cm sono plausibili per l'oggetto scelto.
- La normale del tavolo punta verso l'alto e il punto di presa sta sul lato verso la persona.

## Alla fine
- Voce in `NOTE.md` (formato solito). Commit piccoli, aggiungendo i file **per nome**
  (`git add progetto/localizzazione/ NOTE.md`): **non** includere `submodules/simple-knn`, che risulta
  modificato per la compilazione. Niente dati o immagini nel commit.