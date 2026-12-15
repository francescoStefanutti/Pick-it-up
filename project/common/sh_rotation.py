"""
sh_rotation.py - rotation of the spherical harmonics (SH) coefficients of a Gaussian, up to degree 3.

The colour of a Gaussian seen from direction d (unit, from the camera to the centre) is c(d) = sum_j k_j Y_j(d)
(plus 0.5): 16 basis functions Y_j, the same as Inria and gsplat (eval_sh in hugs/utils/spherical_harmonics.py).
If the Gaussian rotates by R, the colour must rotate with it: what is now seen from d is what was previously seen
from R^T d, i.e. sum_j k'_j Y_j(d) = sum_j k_j Y_j(R^T d) for every d.
The harmonics of each degree transform among themselves by a rotation, so there is a matrix M (16 x 16) with
k' = M k. Instead of the closed-form formulas (Wigner matrices) we obtain it by least squares: the bases are evaluated
on many directions D (rows) and we solve Y(D) M = Y(D R) (the row d R is R^T d written as a row). The result is
exact up to rounding, because the relation holds for every direction.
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
    """The 16 basis functions (degrees 0-3) at the unit directions d (N,3) -> (N,16), in Inria's order."""
    x, y, z = d[:, 0], d[:, 1], d[:, 2]
    xx, yy, zz, xy, yz, xz = x * x, y * y, z * z, x * y, y * z, x * z
    return np.stack([np.full_like(x, C0),
                     -C1 * y, C1 * z, -C1 * x,
                     C2[0] * xy, C2[1] * yz, C2[2] * (2 * zz - xx - yy), C2[3] * xz, C2[4] * (xx - yy),
                     C3[0] * y * (3 * xx - yy), C3[1] * xy * z, C3[2] * y * (4 * zz - xx - yy),
                     C3[3] * z * (2 * zz - 3 * xx - 3 * yy), C3[4] * x * (4 * zz - xx - yy),
                     C3[5] * z * (xx - yy), C3[6] * x * (xx - 3 * yy)], axis=1)


def matrice_rotazione(R):
    """M (16 x 16) such that the rotated coefficients are k' = M k (k: 16 per channel)."""
    # Y(D) M = Y(D R): then for every d, Y(d) (M k) = Y(R^T d) k
    return np.linalg.lstsq(basi(DIREZIONI), basi(DIREZIONI @ R), rcond=None)[0]
