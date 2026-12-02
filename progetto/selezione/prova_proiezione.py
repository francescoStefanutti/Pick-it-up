import numpy as np
import matplotlib.pyplot as plt
from PIL import Image

from colmap_io import load_views, read_points3d
from proiezione_veloce import proiezione_veloce

scene = "counter"

views = load_views(scene)
points, colors = read_points3d(f"{scene}/sparse_txt/points3D.txt")

view = views[0]
photo = np.array(Image.open(view["path"]))
cam = view["camera"]

print(len(views), "foto,", len(points), "punti 3D")
print("foto scelta:", view["name"], view["width"], "x", view["height"])
print("centro della telecamera:", cam.center())
#quello che succede è che per ogni immagine facciamo 
#in modo che si proiettino sulla camera di quella foto (in quel momento)
#tutti i punti, e buttiamo via quelli che non rientrano nella cam
#ovvero quelli che hanno una profondità (3 componente) negativa.
#projecting points on the camera (all the points using all the photoes)
    # print(sum_el)
    # print(u[3])
    # print(v[3])
    # print(sum(seen))
u, v, seen = proiezione_veloce(cam, points, view["width"], view["height"])
print(seen.sum())
 ##facciamo un print di prova per vedere se tutto ha senso
u_vis = []
v_vis = []
col_vis = []
for i in range((len(seen))):
    if seen[i] == 1:
        u_vis.append(u[i])
        v_vis.append(v[i])
        col_vis.append(colors[i]/255)

plt.imshow(photo)
plt.scatter(u_vis,v_vis,s=0.5,c=col_vis)
plt.show()