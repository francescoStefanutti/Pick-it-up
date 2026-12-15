"""
addestra_scena.py - the stanza2 scene (room, table, objects) as Gaussians, trained with gsplat.

The recordings A (room with the objects) and B (empty table) have no people: one folder of images at a time is
trained on the COLMAP model in metres of progetto/riferimento/metro.py, so the Gaussians are already in the reference
frame of the table (metres, z up).

Steps:
1. cameras (PINHOLE) and undistorted images of the folder CARTELLA (A or B); the images stay in the memory of the
   PC and go to the GPU one at a time (406 images 1080x1928 = 2.5 GB); ESCLUSI: stretches with the shadow of the person filming,
   not used for training (the cameras stay in the COLMAP model); one image every 8 held out for evaluation;
2. initial points: the sparse COLMAP points (with VARIANTE=_denso also points from the dense depths);
3. initial Gaussians: centre = point, colour = colour of the point, scale = mean distance from the 3 nearest points;
4. training: at each step a random photo, rendering with gsplat, loss 0.8 L1 + 0.2 (1 - SSIM);
   densification and pruning with gsplat's DefaultStrategy;
   per-image colour correction (automatic exposure and white balance of the phone): the rendered
   image becomes gain_i * image + offset_i, 3 + 3 numbers per image learned with the Gaussians, with a
   small penalty towards (1, 0). The saved Gaussians have the "average" colour, without correction;
   checkpoint with the whole state every CKPT_OGNI steps: if there is one in the folder, the script restarts from there;
5. output: export/<SEQ>_scena_gsplat<VERSIONE>.npz with the scene_* fields (values already activated), saved before the
   evaluation;
6. evaluation (PSNR and SSIM) on the held-out images. They have no learned colour correction: it is estimated by
   least squares on the image itself (6 numbers, they do not touch the geometry) and the PSNR is printed with and without it.

Variant "_denso" (against the clouds in front of the cameras; output export/<SEQ>_scena_gsplat_A_denso.npz):
  - initial points also from the dense COLMAP depths (progetto/colmap/denso.py, one image every OGNI);
  - depth loss: where a view observed a COLMAP point, the rendered depth must
    match it (in disparity, 1/depth), with weight PESO_PROFONDITA;
  - free-space carving every SCAVO_OGNI steps on SCAVO_VISTE random views: if a camera observed a
    COLMAP point at distance D, the space in front of that point is empty; remove the Gaussians much closer to the
    camera than the points that view observed (the "clouds" in front of the blackboard).

Usage (cv environment, from the ml-hugs folder; on the VM with the scripts of progetto/vm/):
    VARIANTE=_denso python -m progetto.scena.addestra_scena               # A, the scene used by the chain
    CARTELLA=B VARIANTE=_denso python -m progetto.scena.addestra_scena    # B, the empty table
    PASSI=1000 python -m progetto.scena.addestra_scena                    # short test (memory and time)
"""
import os
import random
import time

import imageio.v2 as imageio
import numpy as np
import torch
import torch.nn.functional as F
from gsplat import rasterization
from gsplat.strategy import DefaultStrategy
from gsplat.strategy.ops import remove

# ---------- constants ----------
# which scene and which variant (chosen from the terminal)
SEQ = "stanza2"
CARTELLA = os.environ.get("CARTELLA", "A")     # reads from the terminal which folder to train on; if nothing is written it uses A. A (room with the objects) or B (empty table)
VARIANTE = os.environ.get("VARIANTE", "")      # "": sparse points only; "_denso": dense depths, depth loss, carving
VERSIONE = f"_{CARTELLA}{VARIANTE}"            # suffix of the output file
DENSO = VARIANTE == "_denso"                   # variable DENSO, true if _denso was given
# training
PASSI = int(os.environ.get("PASSI", 30_000))       # How many training steps: 30,000 by default.
MAX_GAUSSIANE = int(os.environ.get("MAX_GAUSSIANE", 0))   # 0 = no cap; beyond it, densification stops
SH_MAX = 3                      # maximum degree of the spherical harmonics (one more degree every 1000 steps)
BIANCO = 1.0                    # background colour, white
ESCLUSI = {"A": (1766, 2040), "B": (1909, 2200)}   # For each folder, a range of frames not to use for training (those with the shadow of the person filming)
PENALITA_COLORE = 0.01                         # How much the per-image colour correction is "held back"
# dense variant: initial points from the dense COLMAP depths
OGNI = 4                        # For the dense initial points: one photo every 4 is taken
PUNTI_PER_FOTO = 20_000         # and at most 20,000 points per frame
# dense variant: depth loss
PESO_PROFONDITA = 0.1 if DENSO else 0.0        # How much the depth loss weighs compared to the colour one (active only with denso)
# dense variant: free-space carving
SCAVO_OGNI, SCAVO_VISTE = 1000, 40             # free-space carving: every how many steps, on how many random views
SCAVO_CELLA, SCAVO_RAPPORTO, SCAVO_MIN, SCAVO_FRAZIONE = 16, 0.7, 3, 0.5   # the image is divided into 16x16 pixel cells; a Gaussian "violates" the free space if it is closer than 70% of the distance of the point the camera saw in that cell, and it is removed if it violates in at least 3 views and in at least half of those where it was checked.
# checkpoint
CKPT_OGNI = 5_000               # checkpoint with the whole state every so many steps; if there is one, training restarts from there
cartella_ckpt = f"output/progetto/scena/ckpt_{SEQ}{VERSIONE}"           # The checkpoint folder, different for each version
os.makedirs(cartella_ckpt, exist_ok=True)                               # makedirs creates it if it does not exist;
ckpt_salvati = sorted(f for f in os.listdir(cartella_ckpt) if f.endswith(".pt"))    # lists the .pt files in the folder, in name order
ckpt = torch.load(f"{cartella_ckpt}/{ckpt_salvati[-1]}", map_location="cuda") if ckpt_salvati else None     # if there is at least one checkpoint, load the last one ([-1]) directly on the GPU
# computation
dev = "cuda"                    # all the computations on the GPU
torch.manual_seed(0); random.seed(0); np.random.seed(0) # seeds: they fix the random number generators (of PyTorch, Python and NumPy)


# ---------- 1. cameras and images ----------
# Before training, the script must know where each photo was taken from and what is seen in each photo.
# So it reads from the metric COLMAP model the cameras of the chosen folder (A or B) and loads the undistorted photos.
m = f"data/{SEQ}/colmap/metrico"                  # m is the folder of the metric COLMAP model produced by metro.py
righe = [l.split() for l in open(f"{m}/images.txt") if not l.startswith("#")][::2]          # reads the lines skipping comments and keeps one line out of two (only number, quaternion, translation, camera, name)
righe = sorted([r for r in righe if r[9].startswith(f"{CARTELLA}/")], key=lambda r: r[9])   # The model contains the photos of A and B together, but training is on one folder only, so we keep only those starting with A or B, then sort them by name (i.e. by time in the video)
cam = {r[0]: r for r in [l.split() for l in open(f"{m}/cameras.txt") if not l.startswith("#")]}[righe[0][8]]    # reads cameras.txt and builds a dictionary: camera number → its split line; [righe[0][8]] immediately takes, from that dictionary, the camera of the first photo of the folder (r[8] is the camera number in the head). The first is enough because they all share the same lens
L, A = int(cam[2]), int(cam[3])                   # width and height of the photos
fx, fy, cx, cy = map(float, cam[4:8])             # width and height of the photos
K = torch.tensor([[fx, 0, cx], [0, fy, cy], [0, 0, 1]], device=dev)  # the camera matrix as a PyTorch tensor on the GPU
nomi, viste, ids = [], [], []       # Three empty lists to fill: the photo name, its pose (as a matrix), the number COLMAP gave it
for r in righe:                     
    ids.append(int(r[0]))
    qw, qx, qy, qz, tx, ty, tz = map(float, r[1:8])   # reads the 4 numbers of the quaternion and the 3 of the translation, and turns the quaternion into a rotation matrix R.
    R = np.array([[1 - 2 * (qy * qy + qz * qz), 2 * (qx * qy - qz * qw), 2 * (qx * qz + qy * qw)],
                  [2 * (qx * qy + qz * qw), 1 - 2 * (qx * qx + qz * qz), 2 * (qy * qz - qx * qw)],
                  [2 * (qx * qz - qy * qw), 2 * (qy * qz + qx * qw), 1 - 2 * (qx * qx + qy * qy)]])
    V = np.eye(4); V[:3, :3] = R; V[:3, 3] = [tx, ty, tz]  # Builds the 4 × 4 view matrix
    nomi.append(r[9]); viste.append(V)
viste = torch.tensor(np.array(viste), dtype=torch.float32, device=dev)      # Turns the list of matrices into a single tensor on the GPU, of shape (n, 4, 4): one matrix per photo.
n = len(nomi)                 # number of photos of the folder

# we split the photos into three groups: those to exclude (with the shadow of the person filming), those held out for evaluation, and those for training.
cartella_img = f"data/{SEQ}/colmap/raddrizzate/images"          # Loads all the undistorted photos of the folder
foto = torch.stack([torch.from_numpy(imageio.imread(f"{cartella_img}/{x}")[..., :3]) for x in nomi]).pin_memory()  # on the PC
# imageio.imread(...) reads an image as an array of pixels;
# [..., :3] keeps only the R, G, B channels (if there were a fourth transparency channel, it removes it);
# torch.from_numpy turns it into a tensor;
# torch.stack stacks them all: foto has shape (n, height, width, 3), with the pixels as integers from 0 to 255.
esclusi = [i for i, x in enumerate(nomi) if ESCLUSI[CARTELLA][0] <= int(x[2:7]) <= ESCLUSI[CARTELLA][1]]        # exclude the photos with the shadow of the person
val = [i for i in range(n) if i not in esclusi][4::8]         # one image every 8 (among the non-excluded ones) for evaluation
print(f"esclusi per l'ombra: {len(esclusi)} fotogrammi ({nomi[esclusi[0]]} - {nomi[esclusi[-1]]})")   # Prints how many photos are excluded, and the name of the first and the last, to check that the range is right.
addestramento = [i for i in range(n) if i not in val and i not in esclusi]      # all the other photos, i.e. neither held out nor excluded.
print(f"{n} fotogrammi {L}x{A}; addestramento {len(addestramento)}, validazione {val}") #Prints the summary:

# ---------- 2. initial points (only if not restarting from a checkpoint) ----------
# the Gaussians must start from a 3D point with a colour, and this block collects those points from two sources:
# the sparse COLMAP points, only where there were keypoints;
# the points from the dense depths of denso.py (if we started with DENSO)
tutti = [l.split() for l in open(f"{m}/points3D.txt") if not l.startswith("#")]   # Reads points3D.txt of the metric model and splits each line (they are the points of A and B together)
p = tutti if ckpt is None else []       # p are the points to use as a start (all of them if we have no checkpoint)
xyz = [np.array([[float(v) for v in r[1:4]] for r in p]).reshape(-1, 3)]        # the coordinates of the starting points. A list to which I will later add the points obtained from denso
rgb = [np.array([[float(v) for v in r[4:7]] for r in p]).reshape(-1, 3) / 255]  # the colour
if DENSO:                                                     # for each view, the sparse points it observed
    punti_sparsi = torch.tensor(np.array([[float(v) for v in r[1:4]] for r in tutti]), dtype=torch.float32, device=dev)   # The coordinates of all the sparse points, on the GPU. Unlike xyz, this variable is also needed when restarting from a checkpoint:
    osservati = {}                                            # Builds, for each photo, the list of the points that photo saw. It will be a dictionary: photo number → positions of the points it saw.
    for k, r in enumerate(tutti):                             # k is the position of the point in the list tutti
        for im in r[8::2]:                                    # take only the photo numbers, skipping the numbers of the 2D points
            osservati.setdefault(int(im), []).append(k)       # takes the list of photo im and, if it does not exist yet, creates it empty; .append(k) adds the point to it
    osservati = [torch.tensor(osservati.get(ids[i], []), dtype=torch.long, device=dev) for i in range(n)]   # Turns it into a list in the order of the photos of the folder


# Reads a depth map produced by denso.py
def leggi_profondita(nome):
    cartella = f"data/{SEQ}/colmap/denso/stereo/depth_maps"
    if not os.path.exists(f"{cartella}/{nome}.geometric.bin"):
        return None                                                    # If the map does not exist for that photo, it returns None, and the loop will skip it.
    with open(f"{cartella}/{nome}.geometric.bin", "rb") as f:
        intest = b""
        # The script reads the file one byte at a time (f.read(1)) until it has seen three &, then splits the text and gets the three numbers.
        while intest.count(b"&") < 3:
            intest += f.read(1)
        w, h, c = map(int, intest.decode().split("&")[:3])
        return np.fromfile(f, np.float32).reshape((w, h, c), order="F").transpose(1, 0, 2).squeeze() # it is an image z[row, column] with the depth in metres for each pixel, 0 where the filter discarded it.


for i in range(0, n, OGNI) if ckpt is None and DENSO else []:   # Runs over one photo every 4, but only when starting from scratch and with the dense variant
    z = leggi_profondita(nomi[i])   # Reads the map of the photo
    if z is None:
        continue                    # if missing, go to the next photo
    s = z.shape[1] / L              # the maps are reduced (denso.py): 560 / 1080
    v, u = np.nonzero(z > 0)        # gives rows (v) and columns (u) of the pixels with a valid depth
    scelti = np.random.choice(len(v), min(PUNTI_PER_FOTO, len(v)), replace=False)    # among these at most 20,000 are chosen at random
    v, u = v[scelti], u[scelti]
    zz = z[v, u]                    # depths of the chosen pixels
    cam_pt = np.stack([((u + 0.5) / s - 0.5 - cx) / fx * zz, ((v + 0.5) / s - 0.5 - cy) / fy * zz, zz], 1)   # each pixel with its depth becomes a 3D point in the camera frame
    Vi = viste[i].cpu().numpy()
    xyz.append((cam_pt - Vi[:3, 3]) @ Vi[:3, :3])               # from the camera frame to the world, and the result goes into the list xyz
    vv, uu = np.minimum((v / s).astype(int), A - 1), np.minimum((u / s).astype(int), L - 1)     # the colour of each point, taken from the real photo: the pixel of the reduced map is brought back to the full photo (divided by s, rounded to an integer) and, with np.minimum, we avoid going outside the image on the last row or column. Then the colour is read and brought between 0 and 1.
    rgb.append(foto[i, vv, uu].cpu().numpy() / 255)

# ---------- 3. initial Gaussians (or those of the checkpoint) ----------
# now that there are points, each point becomes a Gaussian: centre at the point, colour of the point, small, spherical and not very opaque. Then everything needed to train them is prepared
if ckpt is None:            # if starting from scratch we must turn the points into Gaussians
    xyz = torch.tensor(np.concatenate(xyz), dtype=torch.float32, device=dev)        # put the lists of pieces in a table and move it to the GPU
    rgb = torch.tensor(np.concatenate(rgb), dtype=torch.float32, device=dev)        # same
    print(f"punti iniziali: {len(p)} sparsi + {len(xyz) - len(p)} dalle profondita' dense")     # says how many points come from each source (sparse or dense)
    dist = []                                               # Each Gaussian must start as large as the distance from its neighbours:
    for blocco in torch.split(xyz, 128):                    # For each point the mean distance from the 3 nearest neighbours is computed, in blocks (128 x N distances)
        dd = torch.cdist(blocco, xyz)                       # computes the distances between the points of the block and all the points.
        dist.append(dd.topk(4, largest=False).values[:, 1:].mean(1))     # takes the 4 smallest distances of each row. They are 4 and not 3 because the smallest is always the point with itself. Then the mean
    dist = torch.cat(dist).clamp_min(1e-4)
    C0 = 0.28209479177387814                                              # spherical harmonic of degree 0
    # dictionary with the six initial parameters of each Gaussian, one row per Gaussian:
    iniziali = {
        "means": xyz,
        "scales": torch.log(dist)[:, None].repeat(1, 3),    # the scale is exactly the computed mean distance from the neighbours (it is a sphere)
        "quats": torch.tensor([1.0, 0, 0, 0], device=dev).repeat(len(xyz), 1),      # no rotation
        "opacities": torch.logit(torch.full((len(xyz),), 0.1, device=dev)),         # low opacity
        "sh0": ((rgb - 0.5) / C0)[:, None],                                         # colour of the point in harmonics format
        "shN": torch.zeros(len(xyz), (SH_MAX + 1) ** 2 - 1, 3, device=dev),         # no colour variation with direction
    }
else:                       
    iniziali = ckpt["params"]       #If restarting from a checkpoint, the initial parameters are the saved ones: the Gaussians as they were at that step.
#Turns each table into a PyTorch parameter, i.e. something to optimize: PyTorch will compute its gradient. params is the "model" of the scene.
params = torch.nn.ParameterDict({k: torch.nn.Parameter(v) for k, v in iniziali.items()})

centri = torch.linalg.inv(viste)[:, :3, 3]          # they are the positions of the phone in all the photos.
estensione = 1.1 * (centri - centri.mean(0)).norm(dim=1).max().item()    # the maximum distance of a camera from the centre of the path, plus 10%: a measure of "how big the scene is", in metres.
vel = {"means": 1.6e-4 * estensione, "scales": 5e-3, "quats": 1e-3, "opacities": 5e-2, "sh0": 2.5e-3, "shN": 2.5e-3 / 20}         #Each type of parameter has its own learning rate, i.e. how much Adam moves it at each step
ottimizzatori = {k: torch.optim.Adam([params[k]], lr=vel[k], eps=1e-15) for k in params}        # There is one Adam for each parameter
calo_centri = torch.optim.lr_scheduler.ExponentialLR(ottimizzatori["means"], gamma=0.01 ** (1 / PASSI))     # The learning rate of the centres decreases during training. At the start the Gaussians move a lot to find the right place; at the end only small touch-ups are made, and the scene stabilizes.
strategia = DefaultStrategy()       # DefaultStrategy is the 3DGS densification
stato = strategia.initialize_state(scene_scale=estensione)     # it is its memory: it accumulates, step after step, the gradients of each Gaussian to decide which ones to clone. scene_scale says how big the scene is
strategia.check_sanity(params, ottimizzatori)       # checks that params and optimizers have the names the strategy expects
# per-image colour correction: gain (1 at the start) and offset (0) per channel; outside params, which gsplat's strategy treats as Gaussians (it clones and prunes them)
colore = torch.nn.ParameterDict({"guadagno": torch.nn.Parameter(torch.ones(n, 3, device=dev)), "scarto": torch.nn.Parameter(torch.zeros(n, 3, device=dev))})
ottimizzatore_colore = torch.optim.Adam(colore.parameters(), lr=2.5e-3)

# restart from the checkpoint if present
inizio = 0      # the step the training loop starts from: 0, or the one of the checkpoint.
if ckpt is not None:                # restart: optimizers, decay, strategy
    if "colore" in ckpt:
        colore.load_state_dict(ckpt["colore"]); ottimizzatore_colore.load_state_dict(ckpt["ottimizzatore_colore"])
    for k, o in ottimizzatori.items():
        o.load_state_dict(ckpt["ottimizzatori"][k])
    calo_centri.load_state_dict(ckpt["calo_centri"])
    stato = ckpt["stato"]
    random.setstate(ckpt["random"])
    inizio = ckpt["passo"]
    print(f"ripartenza dal checkpoint {ckpt_salvati[-1]}: passo {inizio}, {len(params['means'])} gaussiane")
    del ckpt        # deletes the checkpoint from memory (del



#  the gsplat render from a camera, i.e. "what image the Gaussians produce from here"
def disegna(i, grado, profondita=False):        # It receives three things: which photo (i, i.e. from which camera to draw), up to which degree to use the spherical harmonics (it grows during training), and whether to compute the depth too.
    # we pass Gaussians, colours, cameras, harmonics degree, packed=True (a way of organizing the computations that uses less memory), render mode that adds a fourth channel (expected depth as the mean depth of the Gaussians)
    # returns the image (colours), alpha (how much each pixel is covered), and information about the render
    colori, alfa, info = rasterization(
        params["means"], params["quats"], torch.exp(params["scales"]), torch.sigmoid(params["opacities"]),
        torch.cat([params["sh0"], params["shN"]], 1), viste[i:i + 1], K[None], L, A, sh_degree=grado, packed=True,
        render_mode="RGB+ED" if profondita else "RGB")
    prof = colori[0, ..., 3] if profondita else None        # prof is the fourth channel, the depth, if requested.
    return colori[0, ..., :3] + (1 - alfa[0]) * BIANCO, info, prof  # where the Gaussians do not fully cover the pixel (alpha < 1), the missing part is filled with white

# Free-space carving
# If a camera saw a point of an object at 3 m in a certain direction, the space in between in that direction must be empty. If I find Gaussians in that space I remove them
@torch.no_grad()        # tells PyTorch not to prepare the gradients: nothing is learned here,
def scava(scelte):
    X = params["means"]                      #the centres of all the Gaussians
    nc, nr = (L + SCAVO_CELLA - 1) // SCAVO_CELLA, (A + SCAVO_CELLA - 1) // SCAVO_CELLA     # how many columns and rows of 16 × 16 pixel cells are needed to cover the image
    violazioni = torch.zeros(len(X), dtype=torch.int32, device=dev)  # Counter starting from 0 for the Gaussians that violate the space
    provate = torch.zeros_like(violazioni)                           # counter that says in how many views it was possible to check that Gaussian
    for j in scelte:                                             # For each view j
        R, t = viste[j, :3, :3], viste[j, :3, 3]
        q = punti_sparsi[osservati[j]] @ R.T + t                 # the sparse points that j observed (prepared in block 2) are taken and brought into the camera frame: q;
        u = (fx * q[:, 0] / q[:, 2] + cx).long() // SCAVO_CELLA  # they are projected into pixels with the pinhole formula; we find in which cell each one falls
        v = (fy * q[:, 1] / q[:, 2] + cy).long() // SCAVO_CELLA
        ok = (q[:, 2] > 0) & (u >= 0) & (u < nc) & (v >= 0) & (v < nr)      # keeps only the points in front of the camera (z > 0) and inside the image.
        griglia = torch.full((nr * nc,), float("inf"), device=dev)          # a depth grid is built: for each cell, the distance of the closest observed point in that cell.
        griglia.scatter_reduce_(0, (v * nc + u)[ok], q[ok, 2], reduce="amin")   # minimum depth per cell
        q = X @ R.T + t     # they are all brought into the frame of the same camera
        u, v = fx * q[:, 0] / q[:, 2] + cx, fy * q[:, 1] / q[:, 2] + cy         # projected into pixels
        dentro = (q[:, 2] > 0.05) & (u >= 0) & (u < L) & (v >= 0) & (v < A)     # keeps only those at least 5 cm in front of the camera and that fall inside the image:
        dd = griglia[(v.long().clamp(0, A - 1) // SCAVO_CELLA) * nc + u.long().clamp(0, L - 1) // SCAVO_CELLA]      # For each Gaussian, the depth of the surface in its cell is read from the grid
        dentro = dentro & torch.isfinite(dd)
        provate += dentro.int()     # +1 for each Gaussian that this view could judge.
        violazioni += (dentro & (q[:, 2] < SCAVO_RAPPORTO * dd)).int()          # +1 if the Gaussian is closer than 70% of the depth of the surface
    return (violazioni >= SCAVO_MIN) & (violazioni.float() >= SCAVO_FRAZIONE * provate.float())     # A Gaussian is removed if both conditions hold:


# SSIM compares two images as a person would look at them: not pixel by pixel, but area by area, looking at three things: mean brightness, contrast and structure
def ssim(a, b):
    # The "area" is an 11 × 11 pixel Gaussian window: the centre weighs more and the borders less.
    g = torch.exp(-((torch.arange(11, device=dev) - 5.0) ** 2) / (2 * 1.5 ** 2)); g = g / g.sum() # g is a 1D Gaussian on 11 values (from −5 to 5, standard deviation 1.5), normalized to sum 1;
    w = (g[:, None] * g[None, :]).expand(3, 1, 11, 11)              #  it turns it into an 11 × 11 2D window and then makes a copy for each of the 3 colour channels.
    a, b = a.permute(2, 0, 1)[None], b.permute(2, 0, 1)[None]       #  The images go from the shape (height, width, channels) to (1, channels, height, width), the one PyTorch's convolution wants.
    m = lambda x: F.conv2d(x, w, padding=5, groups=3)               # m is the local mean: the convolution with the window computes, for each pixel, the weighted mean of the 11 × 11 area around it
    ma, mb = m(a), m(b)
    va, vb, cab = m(a * a) - ma ** 2, m(b * b) - mb ** 2, m(a * b) - ma * mb
    return (((2 * ma * mb + 1e-4) * (2 * cab + 9e-4)) / ((ma ** 2 + mb ** 2 + 1e-4) * (va + vb + 9e-4))).mean()


# ---------- 4. training ----------
orologio = time.time()
for passo in range(inizio, PASSI):
    i = random.choice(addestramento)
    vera = foto[i].to(dev, non_blocking=True).float() / 255             # the photo goes to the GPU only now
    img, info, prof = disegna(i, min(passo // 1000, SH_MAX), profondita=DENSO)
    strategia.step_pre_backward(params, ottimizzatori, stato, passo, info)
    img = img * colore["guadagno"][i] + colore["scarto"][i]               # light and tint of this image
    perdita = 0.8 * (img - vera).abs().mean() + 0.2 * (1 - ssim(img, vera))
    if DENSO and len(osservati[i]):                                       # depths of the points observed by this view
        q = punti_sparsi[osservati[i]] @ viste[i, :3, :3].T + viste[i, :3, 3]
        u, v = fx * q[:, 0] / q[:, 2] + cx, fy * q[:, 1] / q[:, 2] + cy
        ok = (q[:, 2] > 0.1) & (u >= 0) & (u < L) & (v >= 0) & (v < A)
        disegnata = prof[v[ok].long(), u[ok].long()].clamp_min(0.05)
        perdita = perdita + PESO_PROFONDITA * (1 / disegnata - 1 / q[ok, 2]).abs().mean()   # in disparity (1/m)
    # colour correction without drift: close to gain 1, offset 0
    perdita = perdita + PENALITA_COLORE * (((colore["guadagno"][i] - 1) ** 2).sum() + (colore["scarto"][i] ** 2).sum())
    perdita.backward()
    for o in ottimizzatori.values():
        o.step(); o.zero_grad(set_to_none=True)
    ottimizzatore_colore.step(); ottimizzatore_colore.zero_grad(set_to_none=True)
    calo_centri.step()
    strategia.step_post_backward(params, ottimizzatori, stato, passo, info, packed=True)
    if MAX_GAUSSIANE and len(params["means"]) > MAX_GAUSSIANE and strategia.refine_stop_iter > passo:
        strategia.refine_stop_iter = passo                                # cap: no more densification (memory)
        print(f"passo {passo}: {len(params['means'])} gaussiane, oltre il tetto di {MAX_GAUSSIANE}: densificazione ferma")
    if DENSO and passo > 0 and passo % SCAVO_OGNI == 0 and passo < PASSI - 500:   # remove the clouds in front of the cameras
        via = scava(random.sample(addestramento, min(SCAVO_VISTE, len(addestramento))))
        remove(params, ottimizzatori, stato, via)
        print(f"passo {passo}: scavo dello spazio libero, tolte {via.sum().item()} gaussiane")
    if passo % 1000 == 0 or passo == PASSI - 1:
        print(f"passo {passo}: perdita {perdita.item():.4f}, gaussiane {len(params['means'])}, "
              f"memoria {torch.cuda.max_memory_allocated() / 2 ** 30:.1f} GB, {time.time() - orologio:.0f} s")
    if (passo + 1) % CKPT_OGNI == 0 and passo + 1 < PASSI:               # the whole state, to restart from here
        torch.save({"passo": passo + 1, "params": {k: v.detach() for k, v in params.items()},
                    "ottimizzatori": {k: o.state_dict() for k, o in ottimizzatori.items()},
                    "colore": colore.state_dict(), "ottimizzatore_colore": ottimizzatore_colore.state_dict(),
                    "calo_centri": calo_centri.state_dict(), "stato": stato, "random": random.getstate()},
                   f"{cartella_ckpt}/passo_{passo + 1:06d}.pt")
        print(f"checkpoint salvato: passo {passo + 1}")

# ---------- 5. output with the scene_* fields (before the evaluation, so it is not lost) ----------
with torch.no_grad():
    np.savez(f"export/{SEQ}_scena_gsplat{VERSIONE}.npz",
             scene_xyz=params["means"].cpu().numpy(),
             scene_scales=torch.exp(params["scales"]).cpu().numpy(),
             scene_rotq=F.normalize(params["quats"], dim=-1).cpu().numpy(),             # wxyz, like gsplat and Inria
             scene_opacity=torch.sigmoid(params["opacities"])[:, None].cpu().numpy(),
             scene_shs=torch.cat([params["sh0"], params["shN"]], 1).cpu().numpy(),
             scene_sh_degree=np.array(SH_MAX))
    g = colore["guadagno"].cpu().numpy()                                  # the learned correction, for the checks
    np.savez(f"export/{SEQ}_correzione_colore{VERSIONE}.npz", nomi=np.array(nomi), guadagno=g,
             scarto=colore["scarto"].cpu().numpy())
    print(f"correzione di colore imparata: guadagno R G B da {g.min(0).round(2)} a {g.max(0).round(2)}")
print(f"salvato export/{SEQ}_scena_gsplat{VERSIONE}.npz ({len(params['means'])} gaussiane)")

# ---------- 6. evaluation on the held-out images ----------
def psnr_ssim(img, vera):
    return (-10 * torch.log10(((img - vera) ** 2).mean())).item(), ssim(img, vera).item()


def adatta_colore(img, vera):
    """Per-channel gain and offset by least squares: real ~ a * img + b (for the held-out images)."""
    x, y = img.reshape(-1, 3), vera.reshape(-1, 3)
    mx, my = x.mean(0), y.mean(0)
    a = ((x - mx) * (y - my)).mean(0) / ((x - mx) ** 2).mean(0).clamp_min(1e-8)
    return (img * a + (my - a * mx)).clamp(0, 1)


risultati = {"gsplat": [], "gsplat, colore adattato": []}
os.makedirs("output/progetto/scena", exist_ok=True)
with torch.no_grad():
    for i in val:
        vera = foto[i].to(dev).float() / 255
        img = disegna(i, SH_MAX)[0].clamp(0, 1)
        risultati["gsplat"].append(psnr_ssim(img, vera))
        img = adatta_colore(img, vera)
        risultati["gsplat, colore adattato"].append(psnr_ssim(img, vera))
        if i in val[:2]:
            imageio.imwrite(f"output/progetto/scena/{SEQ}_{i:05d}_vera_gsplat{VERSIONE}.png",
                            (torch.cat([vera, img], 1) * 255).byte().cpu().numpy())
for k, v in risultati.items():
    v = np.array(v)
    print(f"scena {k}: PSNR {v[:, 0].mean():.2f}, SSIM {v[:, 1].mean():.3f} (immagini {val})")
print("immagini di confronto (vera | gsplat) in output/progetto/scena/")
