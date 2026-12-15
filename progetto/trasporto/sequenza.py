"""
sequenza.py - the skeleton poses for the animation: approach, pause at the contact, lift
(IK, step 3a). Only the SMPL skeleton, without loading HUGS; the Gaussians are put on by veste.py.

1. grasp pose with inverse kinematics (IK): we look for the rotations of the right arm and spine that bring
   the hand to the grasp point, correcting them a little at a time with Adam; the loss is the hand-target distance
   (in metres) plus a penalty for how far the pose moves from the initial one, so it stays natural;
2. approach: from the initial pose to the grasp pose, with "eased" time (it starts and ends slowly: 3s^2 - 2s^3).
   Each pose is an IK towards a target that goes from the initial hand to the grasp point along an arc that rises by
   ALZATA_CM halfway, (1 - s) start + s grasp + ALZATA sin(pi s) up; the reference pose is the slerp
   (interpolation of the rotations) between the initial pose and the grasp pose. With the slerp alone (until 2 December) the
   hand passed low over the table and the fingers went through it by up to 9 cm. The last pose is also an IK from the
   previous one, and it becomes the grasp pose of pause and lift (the pose of point 1 remains only as the end of the
   slerp). Until 3 December the last pose was replaced by the pose of point 1 and the IK used step 0.02: the hand
   stayed still (~1 cm per pose) but turned by 17-35 degrees per pose in the last four, i.e. the jump at the contact;
3. pause: the hand stays still on the target. `contatto` = index of the first pose in contact (t0 of the transport);
4. lift: the target rises along the table normal; at each pose the IK restarts from the previous one and
   regularizes towards the grasp pose, and keeps the hand still: term LAMBDA_MANO ||R_hand - R_hand(contact)||^2
   (Frobenius). Without it, the wrist turned by ~33 degrees and the object with it, showing it from never-filmed angles (bottom,
   sides at a slant), where the Gaussians are not constrained by any photo and the object seems to twist.
Table (since 2 December): in every IK a penalty LAMBDA_TAVOLO * sum max(0, MARGINE_TAVOLO - h)^2 on the SMPL
vertices of the right forearm, wrist and hand that are above the table rectangle (h = height above the plane). This way
at the contact the IK turns the wrist instead of sticking the fingers into the table (before: 2.3 cm below with the box).
Durations in seconds: the number of poses comes from FPS. It also saves joints and hand rotation of each pose
(needed for the transport of the object).

Usage (hugs environment, from the ml-hugs folder), after posiziona.py and localizza.py (scene in metres, scale 1):
    python -m progetto.trasporto.sequenza
"""
import os

import matplotlib.pyplot as plt
import numpy as np
import torch
from scipy.spatial.transform import Rotation, Slerp

from hugs.cfg.constants import SMPL_PATH
from hugs.models.modules.smpl_layer import SMPL

SEQ = "stanza2"
FOTOGRAMMA = 0                           # number in the file names: skeleton of posiziona.py (f000)
BRACCIO = [14, 17, 19, 21]               # right collar, shoulder, elbow, wrist
SCHIENA = [3, 6, 9]                      # spine: lets the avatar bend over the table
ARTICOLAZIONI = BRACCIO + SCHIENA        # the joints that the IK can rotate
LAMBDA_BRACCIO, LAMBDA_SCHIENA = 1e-3, 1e-2   # how much it "costs" to move away from the reference pose (m^2 per rad^2): rotating by 1 rad costs like having the hand ~3 cm (arm) or ~10 cm (back) from the target, so the body uses the arm first and bends only if that is not enough
PORTATA = 0.9                            # comfortable target within 90% of the arm length
PASSI_PRESA, PASSI_SOLLEVAMENTO, PASSO_ADAM = 500, 100, 0.02   # Adam corrections for the grasp pose and for each pose of the lift, and how big each one is
PASSO_ADAM_FINE = 0.005                  # approach and lift: we start from a pose that is already almost right, and Adam moves every
                                         # rotation by about lr at each correction even when the gradient is small; with 0.02
                                         # the hand jumped by 3-5 cm between pause and lift, and in the last poses
                                         # of the approach the arm turned by 20-35 degrees per pose with the hand almost still
FPS = 15                                 # poses per second (15 for tests, 25 in the final video)
DURATA_AVVICINAMENTO, PAUSA, DURATA_SOLLEVAMENTO = 2.0, 0.5, 1.5    # seconds
SOLLEVAMENTO_CM = 20.0                   # how much the hand rises with the object
MEZZA_MANO_CM = 2.0                      # the IK brings the hand joint there: the target is outside the object
LAMBDA_MANO = float(os.environ.get("LAMBDA_MANO", 0.1))   # lift: weight of the hand rotation (||dR||^2 ~ 2 theta^2: 5 degrees cost like the hand at ~4 cm)
LAMBDA_PRESA = float(os.environ.get("LAMBDA_PRESA", 0.1))  # grasp: weight of the hand orientation towards the desired one (palm towards the object, fingers horizontal)
SPALLA, GOMITO, MANO = 17, 19, 23        # indices of the joints used by name further on
LAMBDA_TAVOLO = 10.0                     # weight of the table penalty (m^-2): 1 cm below costs like the hand ~3 cm from the target
MARGINE_TAVOLO_CM = 0.5                  # the hand must stay at least this much above the plane
ALZATA_CM = 15.0                         # how much the arc of the approach rises halfway
PASSI_AVVICINAMENTO = 300                # Adam corrections for each pose of the approach (small step: more of them are needed)

scheletro = np.load(f"export/{SEQ}_smpl_f{FOTOGRAMMA:03d}.npz")    # the skeleton of the avatar in the scene, from posiziona.py
loc = np.load(f"export/{SEQ}_localizzazione.npz")                  # grasp point, table and scale, from localizza.py
su, p_tavolo = loc["normale_tavolo"], loc["punto_tavolo"]          # "up" is the table normal; p_tavolo is a point of the plane
bersaglio = loc["punto_presa"] - loc["avvicinamento"] * MEZZA_MANO_CM / float(loc["cm_per_unita"]) # target: grasp point moved outwards from the object (-approach) by half a hand, otherwise the hand joint ends up on the surface and half the hand goes into the object
scala = float(scheletro["scala"])                                  # scene units per metre: 1, scene in metres (posiziona.py); it is the smpl_scale with which HUGS poses the avatar
smpl = SMPL(SMPL_PATH)                                             # same model used in posiziona.py
forma = torch.from_numpy(scheletro["forma"]).float()[None]         # shape and orientation do not change during the animation
orientamento = torch.from_numpy(scheletro["orientamento"]).float()[None]
posa0 = torch.from_numpy(scheletro["posa"]).float().view(23, 3)    # the initial pose, one row per joint: row j-1 = joint j
righe = torch.tensor([j - 1 for j in ARTICOLAZIONI])               # rows of the joints that move
lam = torch.tensor([LAMBDA_SCHIENA if j in SCHIENA else LAMBDA_BRACCIO for j in ARTICOLAZIONI])[:, None]   # the lambda of each joint
# vertices of the right forearm, wrist and hand: those that follow joints 19, 21, 23 by more than half
VERTICI_MANO = torch.from_numpy(np.where(smpl.lbs_weights[:, [GOMITO, 21, MANO]].sum(1).numpy() > 0.5)[0])
rif = np.load(f"export/{SEQ}_riferimento.npz")                    # the table in the tape-measure frame: x in [0, short side],
LATI_TAVOLO = float(rif["lato_corto"]), float(rif["lato_lungo"])  # y in [0, long side]
su_t, p_tavolo_t = torch.from_numpy(su).float(), torch.from_numpy(p_tavolo).float()


def sotto_il_tavolo(V):
    """Table penalty (in m^2): for each vertex of VERTICI_MANO that is above the table rectangle,
    how far it goes below MARGINE_TAVOLO_CM from the plane, squared. V are the body vertices in the scene."""
    v = V[VERTICI_MANO]
    h = (v - p_tavolo_t) @ su_t / scala                                       # height above the plane, in metres
    sopra = (v[:, 0] > 0) & (v[:, 0] < LATI_TAVOLO[0]) & (v[:, 1] > 0) & (v[:, 1] < LATI_TAVOLO[1])
    return (torch.relu(MARGINE_TAVOLO_CM / 100 - h)[sopra] ** 2).sum()


def altezza_minima_mano(V):
    """The lowest point (cm above the plane) of forearm, wrist and hand above the table rectangle (inf if none)."""
    v = V[VERTICI_MANO].detach().numpy()
    sopra = (v[:, 0] > 0) & (v[:, 0] < LATI_TAVOLO[0]) & (v[:, 1] > 0) & (v[:, 1] < LATI_TAVOLO[1])
    return ((v[sopra] - p_tavolo) @ su * 100 / scala).min() if sopra.any() else np.inf


# Forward kinematics: given a pose, where the joints are in the scene. The same formula as HUGS is used
# (SMPL in metres, first 24 joints, x scale, + translation), so the skeleton matches the Gaussians
# posed by HUGS. It also returns the rigid transformations A of each joint: the rotation of the
# hand is needed for the transport of the object. Everything stays in PyTorch (no .detach()), so the IK can compute the gradient.
def scheletro_nella_scena(posa, spostamento):
    """Joints (24 x 3), rigid transformations (24 x 4 x 4) and vertices (6890 x 3) in the pose, as in HUGS:
    scale * SMPL + translation."""
    uscita = smpl(betas=forma, body_pose=posa.reshape(1, 69), global_orient=orientamento) # the SMPL model computes the body in the given pose, in metres, with the pelvis at the origin
    t = torch.from_numpy(spostamento).float()
    return uscita.joints[0, :24] * scala + t, uscita.A[0], uscita.vertices[0] * scala + t # returns: the 24 joints, and for each a 4 × 4 matrix: the rigid transformation (rotation + translation) that brings that body part from the rest pose to the current pose.


# Inverse kinematics (IK): we look for the rotations of the ARTICOLAZIONI that bring the hand to the target. There is no
# direct formula, so we proceed by corrections: at each step the hand is computed with scheletro_nella_scena,
# then the loss (hand-target distance^2 + lambda x distance^2 from the reference pose) and its gradient, and Adam
# corrects the rotations a little. It is a function because it is needed many times (grasp pose and every pose of the lift):
# `partenza` is the pose Adam starts from, `riferimento` the one the pose must not move too far from.
def ik(bersaglio, partenza, riferimento, spostamento, passi, rotazione_mano=None, passo=PASSO_ADAM, peso_presa=0.0):
    """Rotations of the ARTICOLAZIONI that bring the hand to the target: Adam starts from `partenza` and the loss
    keeps the pose close to `riferimento`; if rotazione_mano (3 x 3) is given, the hand orientation also stays
    close to it; with peso_presa > 0 the hand turns towards ROTAZIONE_PRESA (peso_presa x LAMBDA_PRESA).
    Returns the full pose (23 x 3)."""
    theta = partenza[righe].clone().requires_grad_(True)            # the unknowns: PyTorch tracks their computations
    ottimizzatore = torch.optim.Adam([theta], lr=passo)
    for _ in range(passi):
        J, A, V = scheletro_nella_scena(partenza.index_put((righe,), theta), spostamento)   # starting pose with the rows of ARTICOLAZIONI replaced
        errore = (J[MANO] - torch.from_numpy(bersaglio).float()) / scala                  # hand - target, in metres
        perdita = (errore ** 2).sum() + (lam * (theta - riferimento[righe]) ** 2).sum()   # distance^2 of the hand + how far we move from the reference
        perdita = perdita + LAMBDA_TAVOLO * sotto_il_tavolo(V)                          # no hand inside the table
        if rotazione_mano is not None:                                                   # the hand must not turn
            perdita = perdita + LAMBDA_MANO * ((A[MANO, :3, :3] - rotazione_mano) ** 2).sum()
        if peso_presa > 0:                                                               # the hand turns for the grasp
            perdita = perdita + peso_presa * LAMBDA_PRESA * ((A[MANO, :3, :3] - ROTAZIONE_PRESA) ** 2).sum()
        ottimizzatore.zero_grad()                                  # clears the gradients of the previous step
        perdita.backward()                                          # computes the gradients
        ottimizzatore.step()                                        # corrects theta
    return partenza.index_put((righe,), theta).detach()


# 1. grasp pose: first, if the target is too far horizontally, the whole avatar moves closer; then the IK
spostamento0 = scheletro["spostamento"]                            # where the body is in the frame
J0 = scheletro_nella_scena(posa0, spostamento0)[0].detach().numpy()   # skeleton in the initial pose
braccio = sum(np.linalg.norm(J0[a] - J0[b]) for a, b in [(17, 19), (19, 21), (21, 23)])  # arm length: shoulder->elbow, elbow->wrist, wrist->hand
d = bersaglio - J0[SPALLA]                                         # shoulder -> target vector
orizzontale = d - (d @ su) * su                                    # its horizontal part: d minus the vertical part
dist_orizz = np.linalg.norm(orizzontale)
spostamento_avatar = max(dist_orizz - PORTATA * braccio, 0) * orizzontale / dist_orizz   # how far to step forward to have the target at the limit of the comfortable reach
spostamento_presa = spostamento0 + spostamento_avatar              # where the body is in the grasp pose
# desired hand orientation at the grasp (since 11 December). Without it, the IK left the hand as in the initial pose:
# flat, palm towards the table, fingers forward and down, and the fingers went through the object. Now: palm towards
# the object (along the approach direction) and fingers horizontal, from the avatar towards the object; SMPL has no movable
# fingers, so the hand stays straight and rests sideways, tangent to the object.
# In the SMPL rest pose the right hand has the fingers towards -x and the palm towards -y; the rotation A of the hand brings
# these axes into the world, so the desired rotation has columns -fingers, -palm and their cross product.
dita = bersaglio - J0[0]                                           # from the pelvis of the avatar to the object...
dita = dita - (dita @ su) * su                                     # ...horizontal part only
dita /= np.linalg.norm(dita)
palmo = loc["avvicinamento"] - (loc["avvicinamento"] @ su) * su    # the palm faces the object: approach direction,
palmo = palmo - (palmo @ dita) * dita                              # horizontal and perpendicular to the fingers
palmo /= np.linalg.norm(palmo)
ROTAZIONE_PRESA = torch.from_numpy(np.stack([-dita, -palmo, np.cross(-dita, -palmo)], axis=1)).float()
posa_presa1 = ik(bersaglio, posa0, posa0, spostamento_presa, PASSI_PRESA, peso_presa=1.0)   # first pass: starts from the initial pose and stays close to it (natural pose, hand a few cm away)
# second pass, regularized towards itself: the hand really reaches the target, so the lift
# (regularized towards the grasp pose) does not start with a jump
posa_presa = ik(bersaglio, posa_presa1, posa_presa1, spostamento_presa, PASSI_PRESA, peso_presa=1.0)
cm = float(loc["cm_per_unita"])                     # cm per unit: 100, scene in metres (from localizza.py)
for nome, p in [("primo", posa_presa1), ("secondo", posa_presa)]:  # how far the hand is from the target after each pass
    mano = scheletro_nella_scena(p, spostamento_presa)[0][MANO].detach().numpy()
    print(f"posa di presa, {nome} passaggio: mano a {np.linalg.norm(mano - bersaglio) * cm:.1f} cm dal bersaglio")
for j in ARTICOLAZIONI:                                            # how much the second pass changed, joint by joint
    giro = (Rotation.from_rotvec(posa_presa1[j - 1].numpy()).inv() * Rotation.from_rotvec(posa_presa[j - 1].numpy())).magnitude()
    print(f"  secondo passaggio: articolazione {j:2d} ruotata di {np.degrees(giro):4.1f} gradi")
# the right elbow bends about its local y axis: a negative y would mean bent the wrong way
print(f"gomito destro (asse-angolo locale): iniziale {np.round(posa0[GOMITO - 1].numpy(), 2)}, "
      f"primo {np.round(posa_presa1[GOMITO - 1].numpy(), 2)}, secondo {np.round(posa_presa[GOMITO - 1].numpy(), 2)}")

# 2-4. the sequence: approach (eased slerp), pause at the contact, lift with repeated IK
n_avv, n_pausa, n_soll = [round(FPS * durata) for durata in (DURATA_AVVICINAMENTO, PAUSA, DURATA_SOLLEVAMENTO)]   # poses of each phase: seconds x poses per second
# for each moving joint, the interpolation between its initial rotation (s = 0) and the grasp one (s = 1)
interpolazioni = [Slerp([0, 1], Rotation.from_rotvec(np.stack([posa0[j - 1].numpy(), posa_presa[j - 1].numpy()])))
                  for j in ARTICOLAZIONI]
pose, spostamenti, bersagli, fasi = [], [], [], []                 # for each pose: the pose, where the body is, where the hand must be, the phase
mano_inizio = J0[MANO]                                             # where the hand starts (initial pose)
posa = posa0
for k in range(n_avv):                                             # 2. approach
    s = k / (n_avv - 1)                                            # from 0 (start) to 1 (grasp)
    s = 3 * s ** 2 - 2 * s ** 3                                    # eased time: it starts and ends slowly
    spostamento = spostamento0 + s * spostamento_avatar            # the body also moves forward with the same s
    b = (1 - s) * mano_inizio + s * bersaglio + ALZATA_CM / cm * np.sin(np.pi * s) * su   # the arc: it rises halfway
    if k == 0:
        posa = posa0                                               # first pose: the initial one
    else:
        riferimento = posa0.clone()
        riferimento[righe] = torch.from_numpy(np.stack([r([s]).as_rotvec()[0] for r in interpolazioni])).float()   # slerp at point s
        posa = ik(b, posa, riferimento, spostamento, PASSI_AVVICINAMENTO, passo=PASSO_ADAM_FINE,
                  peso_presa=s)                                    # starts from the previous pose; the hand turns gradually (weight s)
    pose.append(posa), spostamenti.append(spostamento), bersagli.append(b), fasi.append("avvicinamento")
posa_presa = posa                                                  # the grasp pose is the one the approach arrives at:
                                                                   # no jump towards the solution of point 1
contatto = n_avv - 1                                               # first pose with the hand on the target
for _ in range(n_pausa):                                           # 3. pause: the grasp pose repeated
    pose.append(posa_presa), spostamenti.append(spostamento_presa), bersagli.append(bersaglio), fasi.append("pausa")
salita = SOLLEVAMENTO_CM / float(loc["cm_per_unita"]) * su         # total displacement of the target, in units, upwards
posa = posa_presa
J_presa, A_presa, _ = scheletro_nella_scena(posa_presa, spostamento_presa)
rotazione_presa = A_presa[MANO, :3, :3].detach()                   # hand orientation at the contact
mano_presa = J_presa[MANO].detach().numpy()                        # where the hand really is at the contact: with low objects
                                                                   # it stays a little above the target (the fingers do not go into the table)
for k in range(1, n_soll + 1):                                     # 4. lift
    b = mano_presa + k / n_soll * salita                           # the target rises a little at each pose, from where the hand is
    posa = ik(b, posa, posa_presa, spostamento_presa, PASSI_SOLLEVAMENTO, rotazione_presa, PASSO_ADAM_FINE)   # starts from the previous pose, stays close to the grasp pose, hand that does not turn
    pose.append(posa), spostamenti.append(spostamento_presa), bersagli.append(b), fasi.append("sollevamento")

# joints and hand rotation of each pose, and checks
scheletri = [scheletro_nella_scena(p, t) for p, t in zip(pose, spostamenti)]   # the skeleton of each pose
articolazioni = np.stack([J.detach().numpy() for J, _, _ in scheletri])        # (poses x 24 x 3)
rotazioni_mano = np.stack([A[MANO, :3, :3].detach().numpy() for _, A, _ in scheletri])   # rotation of the hand in each pose: used to rotate the object with it
distanze = np.linalg.norm(articolazioni[:, MANO] - np.array(bersagli), axis=1) * cm   # hand - target in each pose, in cm
passi = np.linalg.norm(np.diff(articolazioni[:, MANO], axis=0), axis=1) * cm   # step k = from pose k to pose k+1: how much the hand moves (jumps)
fine_pausa = contatto + n_pausa
altezze = np.array([altezza_minima_mano(V) for _, _, V in scheletri])   # lowest point of forearm and hand above the table, in each pose
fasi = np.array(fasi)
print(f"{len(pose)} pose a {FPS} fps: {n_avv} avvicinamento, {n_pausa} pausa, {n_soll} sollevamento; contatto = posa {contatto}")
print(f"avatar spostato di {np.linalg.norm(spostamento_avatar) * cm:.0f} cm; mano al contatto a {distanze[contatto]:.1f} cm dal bersaglio")
print(f"punto piu' basso di avambraccio e mano sopra il tavolo: avvicinamento {altezze[:contatto].min():.1f} cm, "
      f"contatto {altezze[contatto]:.1f} cm, sollevamento {altezze[fine_pausa:].min():.1f} cm"
      + ("  <-- SOTTO IL TAVOLO" if altezze.min() < 0 else ""))
print(f"sollevamento: mano dal bersaglio in media {distanze[fasi == 'sollevamento'].mean():.1f} cm, "
      f"al massimo {distanze[fasi == 'sollevamento'].max():.1f} cm; alla fine a {distanze[-1]:.1f} cm")
print(f"spostamento della mano tra pose consecutive (cm): avvicinamento max {passi[:contatto].max():.1f}, "
      f"pausa max {passi[contatto:fine_pausa].max():.1f}, passaggio pausa->sollevamento {passi[fine_pausa]:.1f}, "
      f"sollevamento max {passi[fine_pausa + 1:].max():.1f}")
giri = [np.degrees(np.arccos(np.clip((np.trace(r @ rotazioni_mano[contatto].T) - 1) / 2, -1, 1))) for r in rotazioni_mano[contatto:]]
print(f"rotazione della mano dal contatto: al massimo {max(giri):.1f} gradi, alla fine {giri[-1]:.1f} (LAMBDA_MANO {LAMBDA_MANO})")
angolo = lambda a, b: np.degrees(np.arccos(np.clip(a @ b, -1, 1)))
R_contatto = rotazioni_mano[contatto]
print(f"mano al contatto (LAMBDA_PRESA {LAMBDA_PRESA}): palmo a {angolo(R_contatto @ [0, -1, 0], palmo):.0f} gradi "
      f"dalla direzione dell'oggetto, dita a {angolo(R_contatto @ [-1, 0, 0], dita):.0f} gradi da quelle volute; "
      f"scarto totale dalla rotazione voluta {np.degrees(np.arccos(np.clip((np.trace(R_contatto @ ROTAZIONE_PRESA.numpy().T) - 1) / 2, -1, 1))):.0f} gradi")
# everything needed by veste.py (poses, translations, shape, orientation, scale) and by the transport (contact, joints, hand rotations)
np.savez(f"export/{SEQ}_sequenza_f{FOTOGRAMMA:03d}.npz", pose=torch.stack(pose).reshape(-1, 69).numpy(),
         spostamenti=np.array(spostamenti), bersagli=np.array(bersagli), fasi=fasi, contatto=contatto, fps=FPS,
         articolazioni=articolazioni, rotazioni_mano=rotazioni_mano, orientamento=scheletro["orientamento"],
         forma=scheletro["forma"], scala=scala, fotogramma=FOTOGRAMMA)

# image: side view with some skeletons of the sequence (colour = time) and the path of the hand
parents = smpl.parents.numpy()                                     # the "parent" of each joint, to draw the bones
lato = orizzontale / dist_orizz                                    # horizontal, towards the object
x, y = (articolazioni - p_tavolo) @ lato * cm, (articolazioni - p_tavolo) @ su * cm   # side coordinates in cm: towards the object and above the table
colori = plt.cm.viridis(np.linspace(0, 1, len(pose)))
plt.figure(figsize=(8, 8))
for k in list(range(0, len(pose), 8)) + [contatto, len(pose) - 1]:   # one pose every 8, plus the contact and the last one
    for j in range(1, 24):
        plt.plot([x[k, j], x[k, parents[j]]], [y[k, j], y[k, parents[j]]], c=colori[k], lw=1.5)
plt.plot(x[:, MANO], y[:, MANO], "r.-", ms=3, label="mano")
bx, by = (np.array(bersagli) - p_tavolo) @ lato * cm, (np.array(bersagli) - p_tavolo) @ su * cm
plt.plot(bx, by, "k*", ms=6, label="bersagli")
plt.axhline(0, c="gray")                                           # the table plane
plt.gca().set_aspect("equal")
plt.xlabel("cm, in orizzontale verso l'oggetto")
plt.ylabel("cm sopra il tavolo")
plt.legend()
plt.title("sequenza (viola = inizio, giallo = fine)")
os.makedirs("output/progetto/trasporto", exist_ok=True)
plt.savefig(f"output/progetto/trasporto/sequenza_{SEQ}_f{FOTOGRAMMA:03d}.png", bbox_inches="tight", dpi=80)
print(f"salvati export/{SEQ}_sequenza_f{FOTOGRAMMA:03d}.npz e output/progetto/trasporto/sequenza_{SEQ}_f{FOTOGRAMMA:03d}.png")