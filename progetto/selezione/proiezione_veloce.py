##Funzione proiezione più veloce della precedete, utilizza numpy, ma 
#quello che fa è lo stesso (ovvero proiettare i punti sull'immagine)
import numpy as np
def proiezione_veloce(cam, points, width, height):
    x = cam.proj(points)
    u = np.where(x[:,2]>0,x[:,0]/x[:,2],-1)
    v = np.where(x[:,2]>0,x[:,1]/x[:,2],-1)
    M = np.where(x[:,2]>0,1,0)
    seen = np.where((M == 1) & (u>=0) & (u<width) & (v>=0) & (v<height),1,0)
    return u, v, seen