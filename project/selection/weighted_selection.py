# Usage (cv environment, from the ml-hugs folder), after vote_weighted.py:
#     python -m project.selection.weighted_selection <object> <threshold> <minimum weight>
#     e.g.: python -m project.selection.weighted_selection borraccia 0.5 0
# Redoes only the choice from the saved weights (export/stanza2_pesi_<object>.npz), without recomputing the gradients.
# With threshold 0.5 and minimum weight 0 the choice is the same as vote_weighted.py (inside > outside).
import numpy as np
import sys
#basically inside and outside are how much the Gaussian weighs inside and outside the object,
#but it is not a selection yet, we have to make it boolean
oggetto = sys.argv[1]
soglia = float(sys.argv[2])
peso_min = float(sys.argv[3])

pesi = np.load(f"export/stanza2_pesi_{oggetto}.npz")
dentro = pesi["dentro"]
fuori = pesi["fuori"]
totale = dentro + fuori
score = dentro / np.maximum(totale, 1e-9)

scelti = (score >= soglia) & (totale > peso_min)
print(f"soglia {soglia}, peso minimo {peso_min}, scelte: {scelti.sum()}")
np.save(f"export/stanza2_selezione_pesato_{soglia}_{peso_min}.npy", scelti)
semplice = np.load("export/stanza2_selezione_voto.npy")
print("scelte dal semplice:", semplice.sum())
print("di queste, scelte anche dal pesato:", (semplice & scelti).sum())
print("score mediano sulle scelte del semplice:", np.median(score[semplice]))
print("peso totale mediano sulle scelte del semplice:", np.median(totale[semplice]))

# The simple vote chooses a Gaussian if it falls inside the mask, and that's it.
# The weighted vote chooses it if it really contributes to the render inside the mask.
# Many Gaussians are almost transparent or tiny: they are not visible in the image,
# but their centres still fall inside the mask. The simple vote takes them, the weighted one ignores them,
# because their contribution is practically zero.
# The IoU on points, however, counts every Gaussian as one, important or not.
# So the weighted vote "loses" about 40% of the points while having taken all the visible ones.
# In practice the metric rewards the method that most resembles how the metric itself works
# (counting the points in the mask), not the one that best describes what is seen.
