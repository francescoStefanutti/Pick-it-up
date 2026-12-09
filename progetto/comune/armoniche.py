"""
armoniche.py - rotazione dei coefficienti delle armoniche sferiche (SH) di una gaussiana, fino al grado 3.

Il colore di una gaussiana visto dalla direzione d (unitaria, dalla telecamera al centro) e' c(d) = sum_j k_j Y_j(d)
(piu' 0,5): 16 funzioni base Y_j, le stesse di Inria e gsplat (eval_sh in hugs/utils/spherical_harmonics.py).
Se la gaussiana ruota di R, il colore deve ruotare con lei: quello che ora si vede da d e' quello che prima si vedeva
da R^T d, cioe' sum_j k'_j Y_j(d) = sum_j k_j Y_j(R^T d) per ogni d.
Le armoniche di ogni grado si trasformano tra loro con una rotazione, quindi esiste una matrice M (16 x 16) con
k' = M k. Invece delle formule chiuse (matrici di Wigner) la si ricava ai minimi quadrati: si valutano le basi su
molte direzioni D (righe) e si risolve Y(D) M = Y(D R) (la riga d R e' R^T d scritto come riga). Il risultato e'
esatto a meno degli arrotondamenti, perche' la relazione vale per ogni direzione.
"""
import numpy as np

C0 = 0.28209479177387814
C1 = 0.4886025119029199
C2 = [1.0925484305920792, -1.0925484305920792, 0.31539156525252005, -1.0925484305920792, 0.5462742152960396]
C3 = [-0.5900435899266435, 2.890611442640554, -0.4570457994644658, 0.3731763325901154, -0.4570457994644658,
      1.445305721320277, -0.5900435899266435]
DIREZIONI = np.random.default_rng(0).normal(size=(256, 3))
DIREZIONI /= np.linalg.norm(DIREZIONI, axis=1, keepdims=True)


def basi(d):
    """Le 16 funzioni base (gradi 0-3) nelle direzioni unitarie d (N,3) -> (N,16), nell'ordine di Inria."""
    x, y, z = d[:, 0], d[:, 1], d[:, 2]
    xx, yy, zz, xy, yz, xz = x * x, y * y, z * z, x * y, y * z, x * z
    return np.stack([np.full_like(x, C0),
                     -C1 * y, C1 * z, -C1 * x,
                     C2[0] * xy, C2[1] * yz, C2[2] * (2 * zz - xx - yy), C2[3] * xz, C2[4] * (xx - yy),
                     C3[0] * y * (3 * xx - yy), C3[1] * xy * z, C3[2] * y * (4 * zz - xx - yy),
                     C3[3] * z * (2 * zz - 3 * xx - 3 * yy), C3[4] * x * (4 * zz - xx - yy),
                     C3[5] * z * (xx - yy), C3[6] * x * (xx - 3 * yy)], axis=1)


def matrice_rotazione(R):
    """M (16 x 16) tale che i coefficienti ruotati siano k' = M k (k: 16 per canale)."""
    # Y(D) M = Y(D R): allora per ogni d, Y(d) (M k) = Y(R^T d) k
    return np.linalg.lstsq(basi(DIREZIONI), basi(DIREZIONI @ R), rcond=None)[0]
