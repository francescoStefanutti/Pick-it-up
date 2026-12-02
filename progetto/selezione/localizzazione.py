import numpy as np
import matplotlib.pyplot as plt
from PIL import Image
from proiezione_veloce import proiezione_veloce
from colmap_io import load_views, read_points3d
def disegna_localizzazione(view, centro, asse, lunghezza):
    foto = np.array(Image.open(view["path"]))
    punti = np.array([centro, centro + lunghezza * asse, centro - lunghezza * asse])
    u, v, seen = proiezione_veloce(view["camera"], punti, view["width"], view["height"])

    plt.imshow(foto)
    plt.plot([u[1], u[2]], [v[1], v[2]], c="yellow", linewidth=2)
    plt.scatter(u[0], v[0], s=80, c="red")
    plt.title(view["name"])
    plt.show()
views = load_views("counter")
points, colors = read_points3d("counter/sparse_txt/points3D.txt")
scelti = np.load("counter/scelti.npy")
#teniamo solo le righe dei punti scelti
punti_oggetto = points[scelti]
print(punti_oggetto.shape)
#trovo la mediana di questi punti per rimuovere l'errore
mediano = np.median(punti_oggetto, axis=0)
#per ogni punto ho la distanza dalla mediana
d = np.linalg.norm(punti_oggetto - mediano, axis=1)
tenuti= d<3*np.median(d)
punti_oggetto = punti_oggetto[tenuti]
print("tolti:", len(tenuti) - tenuti.sum())
#ora troviamo centro e asse dei punti
#centro semplicemente la media dei punti rimasti
centro = punti_oggetto.mean(axis=0)
#asse è l'autovettore relativo all'autovalore massimo della matrice di covarianza
C = np.cov(punti_oggetto.T)
#già messi in ordine crescente
autovalori, autovettori = np.linalg.eigh(C)
#prendiamo come asse solo ultimo autovettore:
asse = autovettori[:,-1]
print(centro)
print(np.sqrt(autovalori))
#funzione di controllo per vedere se centro e asse sono giusti
lunghezza = 2 * np.sqrt(autovalori[-1])
for k in [1, 80, 160]:
    disegna_localizzazione(views[k], centro, asse, lunghezza)
    
    