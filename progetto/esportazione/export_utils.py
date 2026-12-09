"""
export_utils.py - le gaussiane dell'avatar HUGS in una posa, salvate in un .npz (ambiente hugs).

Dentro HUGS gaussiane e pose sono tensori PyTorch sulla GPU, raccolti in dizionari. Queste funzioni chiedono a HUGS
la persona in una posa SMPL e la convertono in normali array numpy, un array con nome per campo (human_xyz,
human_opacity, ...): cosi' il nostro codice nell'ambiente cv (render_gsplat.py) le legge senza sapere niente di HUGS.
Le usa progetto/trasporto/veste.py, una volta per ogni posa della sequenza.

Funzioni:
    _human          la persona nella posa SMPL data (skinning di HUGS)
    _put_gaussians  mette un gruppo di gaussiane in un dizionario, con un prefisso ('human')
    _np             tensore -> array numpy
"""
import numpy as np
import torch


def _np(v):
    """Qualsiasi valore -> array numpy. Un tensore si stacca dal grafo dei gradienti, diventa float a 32 bit e si
    copia dalla GPU alla memoria normale; solo allora puo' diventare un array numpy."""
    if torch.is_tensor(v):
        return v.detach().float().cpu().numpy()
    return np.array(v)


def _human(trainer, data):
    """Le gaussiane della persona nella posa SMPL di `data`.

    Il modello della persona tiene le gaussiane canoniche, triplane + MLP e i pesi dello skinning. forward() calcola
    gli attributi delle gaussiane canoniche e le porta nella posa data con il linear blend skinning (ogni gaussiana
    segue le articolazioni secondo i suoi pesi). Parametri SMPL:
        global_orient  rotazione di tutto il corpo (articolazione radice)
        body_pose      rotazioni delle altre 23 articolazioni (theta)
        betas          forma del corpo (beta)
        transl         dove sta il corpo nel mondo
        smpl_scale     scala del corpo (1 per noi: la scena e' in metri come SMPL); [None] aggiunge la dimensione del lotto
    Gli ultimi tre argomenti vogliono dire "non stiamo addestrando": nessun indice di fotogramma (la posa la passiamo
    noi) e nessuna trasformazione esterna in piu'. `trainer` basta che abbia `human_gs` (il modello della persona).
    Nota: lo skinning fa la media di rotazioni, quindi i quaternioni della persona escono con norma < 1
    (vedi covariances in progetto/comune/render_gsplat.py).
    """
    return trainer.human_gs.forward(
        global_orient=data['global_orient'], body_pose=data['body_pose'],
        betas=data['betas'], transl=data['transl'],
        smpl_scale=data['smpl_scale'][None],
        dataset_idx=-1, is_train=False, ext_tfs=None,
    )


def _put_gaussians(out, name, g, base_color_only=False):
    """Mette il gruppo di gaussiane `g` (dizionario restituito da HUGS) nel dizionario `out`, con il prefisso `name`.

    Geometria, una riga per gaussiana (valori gia' "attivati" da HUGS):
        xyz      (N,3)  centro mu
        scales   (N,3)  dimensioni lungo i tre assi (valori veri, non in log; possono essere negative: contano al quadrato)
        rotq     (N,4)  rotazione come quaternione (w, x, y, z)
        opacity  (N,1)  opacita' in [0,1] (sigmoide gia' applicata)
    Colori: coefficienti delle armoniche sferiche, (N,K,3). Con base_color_only=True si tiene solo il primo (grado 0,
    il colore base, uguale da ogni direzione): l'avatar di HUGS si disegna comunque con il grado 0.
    """
    for k in ['xyz', 'scales', 'rotq', 'opacity']:
        out[f'{name}_{k}'] = _np(g[k])
    if base_color_only:
        out[f'{name}_shs'] = _np(g['shs'][:, :1])
        out[f'{name}_sh_degree'] = np.array(0)
    else:
        out[f'{name}_shs'] = _np(g['shs'])
        out[f'{name}_sh_degree'] = _np(g['active_sh_degree'])
