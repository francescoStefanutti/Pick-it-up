# Compito: IK del braccio (branch `trasporto`)

Valgono le regole di `CONTESTO.md`. In più, per questo compito:
- **un gradino alla volta**: alla fine di ognuno ti fermi, mi spieghi cosa hai fatto e aspetti che io lo provi;
- **script lineari** come `progetto/localizzazione/localizza.py`: dall'alto in basso, costanti in cima,
  funzioni solo se indispensabili, niente argparse, niente controlli superflui, circa 100 righe al massimo;
- prima di scrivere codice, spiegami il piano in poche righe.

## Obiettivo

L'avatar di `lab` porta la mano destra sul punto di presa calcolato da `localizza.py`
(`export/lab_localizzazione.npz`: `punto_presa`, `avvicinamento`, `normale_tavolo`) e poi la solleva.
Metodo: IK per ottimizzazione. Si muovono solo le rotazioni del braccio destro di SMPL
(spalla 17, gomito 19, polso 21; eventualmente clavicola 14) e si minimizza
`|mano - bersaglio|^2 + lambda * |theta - theta_iniziale|^2` con Adam, in PyTorch.
Tutto nell'ambiente `hugs`, usando il modello SMPL e la messa in posa di HUGS.

## Gradino 0 — capire HUGS (solo lettura, nessun file modificato)

Leggi il codice di HUGS (modello della persona, `hugs/models/...`, e `_human` in
`progetto/esportazione/export_utils.py`) e spiegami:
1. dove sta il modello SMPL dentro `trainer.human_gs` e come si ottengono le **posizioni delle 24
   articolazioni**;
2. come HUGS porta SMPL nelle coordinate della scena: in che ordine e come usa `smpl_scale`,
   `transl`, `global_orient`;
3. in che formato è `body_pose` (asse-angolo? 23×3?) e se è un tensore che può avere il gradiente;
4. come verificare che articolazioni e gaussiane coincidano (per esempio: la mano SMPL cade in mezzo
   alle gaussiane della mano).
Rispondi con un riassunto e i riferimenti a file e righe. Niente codice ancora.

## Gradino 1 — articolazioni di un fotogramma

Script `progetto/trasporto/articolazioni.py` (ambiente `hugs`): carica il modello come
`export_gaussians.py`, prende i parametri SMPL del fotogramma 0, calcola le 24 articolazioni nelle
coordinate della scena e le salva insieme ai parametri SMPL in `export/lab_smpl_f000.npz`.
Controllo: immagine con la foto del fotogramma e le articolazioni proiettate sopra (punti) e la
distanza tra il polso destro SMPL e il centro delle gaussiane vicine.

## Gradino 2 — IK statica

Script `progetto/trasporto/ik.py` (ambiente `hugs`):
1. carica parametri SMPL e `lab_localizzazione.npz`;
2. se il punto di presa è fuori portata (più lontano della lunghezza del braccio dalla spalla),
   sposta l'avatar in orizzontale con `transl` verso l'oggetto, fino a una distanza raggiungibile:
   stampa di quanto lo hai spostato;
3. ottimizza le rotazioni del braccio destro (Adam, qualche centinaio di passi) per portare la
   **mano** (articolazione 23, o il polso 21 più un piccolo spostamento) sul punto di presa;
4. stampa la distanza finale in cm (scala 12 cm per unità);
5. mette in posa le gaussiane con `_human` e la nuova posa e salva `export/lab_presa.npz` nel formato
   di `export_frame` (persona + telecamera), così si disegna con `render_gsplat` nell'ambiente `cv`.
Controllo: rendering della scena con la persona nella posa di presa, da 2 telecamere.

## Gradino 3 — animazione (dopo)

Sequenza di N pose: dalla posa iniziale a quella di presa (interpolazione), poi sollevamento
(bersaglio che sale lungo `normale_tavolo` di circa 20 cm, IK ripetuta partendo dalla posa precedente).
Il trasporto dell'oggetto con il polso sarà il compito successivo.

## Alla fine di ogni gradino
Voce breve in `NOTE.md`, commit dei soli file nuovi (`git add progetto/trasporto/ NOTE.md`), niente
dati né immagini, niente `submodules/simple-knn`.